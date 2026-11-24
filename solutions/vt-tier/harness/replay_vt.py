"""Offline replay and scorer for a vh3 run: re-merge VT's tier candidates under variant settings without re-running the pipeline.

Input: the fetched `vh/` folder of a vh3 kernel (answers.csv, tower.csv, sub_k_vt.csv, vt_lists.json, vt_strat.json, vt_settings.json,
optional vt_npx.json and scores.json). The kernel's own VT output is reproduced first, exactly, from vt_lists.json with VT's merge
(vt_merge.py, verbatim); the replay stops if a single list differs. A second check rebuilds the shipped candidate order from the
pre-re-order record (prior, s, neural raw scores) and compares it to the order the kernel used.

Variants (spec fields: w_lp, beta, w_npx, neural_scale, c1):
  V0  shipped: s = z(f.z) + W_LP * lp, neural re-order of the first 40, rank-1 gate c1 = 1.5
  V1  prior de-bias: s = z(f.z) + W_LP * (lp - beta * pc)              (pc = row is a PubChem compound)
  V2  V1 + NPX logit: + w_npx * clip(logit p_np, -4, 4)                 (p_np: the NPX model the pipeline trained in this run)
  V3  W_LP = 0 (optionally + NPX)       N0  neural scorers off       C   rank-1 gate c1 = 2.0 / inf
Limits (also in README.md): variants re-order the 50 candidates the kernel kept, and the neural re-order is re-applied to the same
first 40 (the only ones with raw scores); a variant cannot promote a candidate the shipped s ranked below 50 (40 for neural).
Per stratum: MRR of the pipeline list (tower), V0 and each variant; delta against V0 with a paired bootstrap 90% interval
(10,000 resamples of molecules, seed 20261124); wins / losses; correct rank-1 leaders demoted (truth at rank 1 under V0, not under
the variant); truths pushed from ranks 2-10 to rank >= 11 (or out of the 25); VT inserts (tier candidates not in the pipeline list)
at rank 1 / rank 2 / rank >= 3, summed over the stratum's lists. The V0 row is compared against the tower list instead.
usage: python solutions/vt-tier/harness/replay_vt.py <vh_dir> [--selection vh3_selection.json] [--out replay.json] [--md replay.md]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vt_merge import merge, neural_rerank  # noqa: E402

NEURAL_K = 40
SEED = 20261124
DEFAULT_VARIANTS = [
    dict(name='C_c1_2.0', c1=2.0), dict(name='C_c1_inf', c1=math.inf),
    dict(name='V1_b3', beta=3.0), dict(name='V1_b6', beta=6.0),
    dict(name='V2_b6_n0.1', beta=6.0, w_npx=0.1), dict(name='V2_b6_n0.25', beta=6.0, w_npx=0.25),
    dict(name='V3_wlp0', w_lp=0.0), dict(name='V3_wlp0_n0.25', w_lp=0.0, w_npx=0.25),
    dict(name='V1_b6_c1_inf', beta=6.0, c1=math.inf), dict(name='V3_wlp0_c1_inf', w_lp=0.0, c1=math.inf),
    dict(name='N0_neural_off', neural_scale=0.0),
]


def read_lists(path):
    with open(path, encoding='utf-8', newline='') as f:
        return {r['molecule_id']: r['smiles'] for r in csv.DictReader(f)}


def tautomer_keyfn():
    """Metric key (tautomer-canonical InChIKey-14, RDKit), cached."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    taut, cache = rdMolStandardize.TautomerEnumerator(), {}

    def key(s):
        if s not in cache:
            try:
                m = Chem.MolFromSmiles(s)
                cache[s] = Chem.MolToInchiKey(taut.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                cache[s] = None
        return cache[s]
    return key


class Run:
    """One fetched vh/ folder."""

    def __init__(self, vh_dir, keyfn=None):
        d = Path(vh_dir)
        self.keyfn = keyfn or tautomer_keyfn()
        rows = list(csv.DictReader(open(d / 'answers.csv', encoding='utf-8', newline='')))
        self.group = {r['molecule_id']: r['group'] for r in rows}
        self.ik14 = {r['molecule_id']: r['inchikey14'] for r in rows}
        self.truth = {r['molecule_id']: self.keyfn(r['smiles']) for r in rows}
        self.tower = read_lists(d / 'tower.csv')
        self.kernel = read_lists(d / 'sub_k_vt.csv')
        self.R = json.load(open(d / 'vt_lists.json'))
        s = json.load(open(d / 'vt_strat.json')) if (d / 'vt_strat.json').is_file() else None
        self.strat = None if s is None else set(s)
        st = json.load(open(d / 'vt_settings.json'))
        self.rule, self.cfg = st['VT_RULE'], st['VT_CFG']
        npx = json.load(open(d / 'vt_npx.json')) if (d / 'vt_npx.json').is_file() else None
        self.npx_p = npx['p'] if npx else None
        self.scores = json.load(open(d / 'scores.json')) if (d / 'scores.json').is_file() else None
        self.keymap = {}                                   # SMILES -> metric key, from the kernel's own records first
        for m, rec in self.R.items():
            self.keymap.update(zip(rec['smiles'], rec['keys']))
            self.keymap.update({s: k for s, k in zip(self.tower[m].split(';'), rec.get('tower_keys') or []) if s})
        assert set(self.tower) == set(self.kernel) == set(self.group), 'molecule sets differ'

    def key(self, smi):
        if smi not in self.keymap:
            self.keymap[smi] = self.keyfn(smi)
        return self.keymap[smi]


def npx_logit(run, smi, clip=4.0):
    p = None if run.npx_p is None else run.npx_p.get(smi)
    if p is None:
        return 0.0
    p = min(max(p, 1e-6), 1 - 1e-6)
    return max(-clip, min(clip, math.log(p / (1 - p))))


def variant_record(run, d, spec):
    """The record the merge would have seen under `spec` (a new dict; d is not modified)."""
    w_lp0 = float(run.cfg.get('W_LP', 0.0))
    spec = dict(dict(w_lp=w_lp0, beta=0.0, w_npx=0.0, neural_scale=1.0), **spec)
    keys7 = ('smiles', 'keys', 'fz', 'prior', 's', 'pc', 'nb')
    pre = d.get('pre') or {k: list(d[k]) for k in keys7}
    nz = d.get('nz') or []
    nw = d.get('nw') or []
    n_all = len(pre['smiles'])
    shipped = spec['w_lp'] == w_lp0 and spec['beta'] == 0.0 and spec['w_npx'] == 0.0
    if shipped:
        prior, s = list(pre['prior']), list(pre['s'])
    else:
        assert w_lp0 > 0 or spec['w_lp'] == 0.0, 'raw prior needs a non-zero shipped W_LP'
        lp = np.asarray(pre['prior'], np.float64) / w_lp0 if w_lp0 else np.zeros(n_all)
        pc = np.asarray(pre['pc'], np.float64)
        npx = np.array([npx_logit(run, x) for x in pre['smiles']])
        pv = spec['w_lp'] * (lp - spec['beta'] * pc) + spec['w_npx'] * npx
        prior = pv.tolist()
        s = ((np.asarray(pre['fz'], np.float64) - d['fz_mean']) / (d['fz_sd'] or 1.0) + pv).tolist()
    kn = min(NEURAL_K, n_all)
    order = [int(i) for i in np.argsort(-np.asarray(s[:kn], np.float64), kind='stable')] + list(range(kn, n_all))
    dv = {k: v for k, v in d.items() if k not in ('pre', 'nz', 'nw', 'sn')}
    for k in keys7:
        src = {'prior': prior, 's': s}.get(k, pre[k])
        dv[k] = [src[i] for i in order]
    if nz:
        scores = [np.array([np.nan if x is None else x for x in sc], np.float64)[[i for i in order[:kn]]] for sc in nz]
        neural_rerank(dv, scores, [w * spec['neural_scale'] for w in nw], NEURAL_K)
    return dv


def cell_list(mid, x, run, rule, d):
    """The VT cell's per-molecule logic (stratum, missing record, merge failure keep the pipeline list)."""
    L = [t for t in x.split(';') if t][:25]
    if run.strat is not None and mid not in run.strat:
        return x
    if d is None:
        return x
    try:
        M = merge(L, d, rule)
        assert 1 <= len(M) <= 25 and all(isinstance(t, str) and t and ';' not in t for t in M)
    except Exception:
        return x
    return ';'.join(M)


def run_variant(run, spec):
    rule = dict(run.rule)
    if 'c1' in spec:
        rule['c1'] = spec['c1']
    return {m: cell_list(m, x, run, rule, variant_record(run, run.R[m], spec) if m in run.R else None) for m, x in run.tower.items()}


def verify_v0(run):
    """Replay the kernel's VT output exactly; check the pre-re-order record reproduces the shipped order."""
    plain = {m: cell_list(m, x, run, run.rule, run.R.get(m)) for m, x in run.tower.items()}
    bad = [m for m in run.kernel if plain[m] != run.kernel[m]]
    assert not bad, f'replay differs from the kernel on {len(bad)} of {len(run.kernel)} lists, e.g. {bad[:3]}'
    rebuilt = run_variant(run, {})
    bad2 = [m for m in run.kernel if rebuilt[m] != run.kernel[m]]
    assert not bad2, f'shipped candidate order rebuilt from the pre-re-order record differs on {len(bad2)} lists, e.g. {bad2[:3]}'
    return dict(lists=len(run.kernel), equal=len(run.kernel), changed_by_vt=sum(run.kernel[m] != run.tower[m] for m in run.kernel))


def rank_of(run, lst, truth):
    ks = [run.key(x) for x in lst.split(';')[:25] if x]
    return ks.index(truth) + 1 if truth in ks else None


def inserts(run, mid, lst):
    d = run.R.get(mid)
    if d is None:
        return []
    vs, L = set(d['smiles']), set(run.tower[mid].split(';'))
    return [i + 1 for i, t in enumerate(x for x in lst.split(';')[:25] if x) if t in vs and t not in L]


def boot_ci(delta, B=10000, seed=SEED):
    delta = np.asarray(delta, np.float64)
    if len(delta) == 0:
        return (float('nan'), float('nan'))
    rng = np.random.default_rng(seed)
    m = delta[rng.integers(0, len(delta), (B, len(delta)))].mean(1)
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def compare(run, mids, base, var):
    rr = lambda lst, m: (lambda r: 1.0 / r if r else 0.0)(rank_of(run, lst, run.truth[m]))
    delta, dem, push, ins = [], 0, 0, [0, 0, 0]
    for m in mids:
        rb, rv = rank_of(run, base[m], run.truth[m]), rank_of(run, var[m], run.truth[m])
        delta.append((1.0 / rv if rv else 0.0) - (1.0 / rb if rb else 0.0))
        dem += rb == 1 and rv != 1
        push += rb is not None and 2 <= rb <= 10 and (rv is None or rv >= 11)
        for p in inserts(run, m, var[m]):
            ins[min(p, 3) - 1] += 1
    d = np.asarray(delta)
    lo, hi = boot_ci(d)
    return dict(n=len(mids), mrr_base=float(np.mean([rr(base[m], m) for m in mids])) if mids else float('nan'),
                mrr=float(np.mean([rr(var[m], m) for m in mids])) if mids else float('nan'),
                delta=float(d.mean()) if len(d) else float('nan'), ci90=[lo, hi], wins=int((d > 1e-12).sum()), losses=int((d < -1e-12).sum()),
                leaders_demoted=int(dem), pushed_2_10_to_11p=int(push), ins_rank1=ins[0], ins_rank2=ins[1], ins_rank3p=ins[2])


def strata(run, selection=None):
    S = {}
    groups = sorted(set(run.group.values()))
    for g in groups:
        S[g] = {m for m, x in run.group.items() if x == g}
    S['vh2_300'] = {m for m, x in run.group.items() if x != 'h3'}
    S['all'] = set(run.group)
    if run.strat is not None:
        for k in list(S):
            S[k + ' in VT stratum'] = S[k] & run.strat
    meta = (selection or {}).get('h3_meta') or {}
    h3 = sorted(S.get('h3', ()))
    if meta and h3:
        by = {m: meta.get(run.ik14[m]) for m in h3}
        for sv in (1, 3):
            S[f'h3 src{sv}'] = {m for m in h3 if by[m] and by[m].get('src') == sv}
        sims = sorted(v['nbr_sim'] for v in by.values() if v and v.get('nbr_sim') is not None)
        if len(sims) >= 3:
            c1, c2 = np.percentile(sims, [100 / 3, 200 / 3])
            S['h3 neighbour-sim tercile 1 (lowest)'] = {m for m in h3 if by[m] and by[m]['nbr_sim'] <= c1}
            S['h3 neighbour-sim tercile 2'] = {m for m in h3 if by[m] and c1 < by[m]['nbr_sim'] <= c2}
            S['h3 neighbour-sim tercile 3 (highest)'] = {m for m in h3 if by[m] and by[m]['nbr_sim'] > c2}
    return S


def stage_table(run):
    """MRR per stage snapshot and group from the kernel's scores.json, pooled groups by n-weighted mean (exact: MRR is a mean)."""
    if not run.scores:
        return []
    names = sorted(k for k in run.scores if k.startswith('sub_'))
    out = []
    for nme in names:
        g = run.scores[nme]
        pool = lambda ks: (sum(g[k]['n'] for k in ks if k in g), sum(g[k]['n'] * g[k]['mrr'] for k in ks if k in g))
        row = {k: dict(n=v['n'], mrr=v['mrr'], top1=v['top1']) for k, v in g.items()}
        n, w = pool([k for k in g if k != 'h3'])
        row['vh2_300'] = dict(n=n, mrr=round(w / n, 4) if n else None)
        out.append((nme, row))
    return out


def run_all(run, selection=None, variants=None, verbose=True):
    v0 = verify_v0(run)
    lists = {'tower': dict(run.tower), 'V0': dict(run.kernel)}
    specs = variants or DEFAULT_VARIANTS
    for sp in specs:
        lists[sp['name']] = run_variant(run, {k: v for k, v in sp.items() if k != 'name'})
    S = strata(run, selection)
    res = dict(verify=v0, strata={})
    for sname, mids in S.items():
        mids = sorted(mids)
        rows = {'V0 vs tower': compare(run, mids, lists['tower'], lists['V0'])}
        for sp in specs:
            rows[sp['name']] = compare(run, mids, lists['V0'], lists[sp['name']])
        res['strata'][sname] = rows
    res['stages'] = stage_table(run)
    return res


def markdown(res):
    f = lambda x: 'nan' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.4f}'
    out = [f"replay check: {res['verify']['equal']}/{res['verify']['lists']} lists identical to the kernel's VT output; VT changed {res['verify']['changed_by_vt']}", '']
    if res.get('stages'):
        gs = [g for g in ('nphard', 'npref0', 'e180', 'vh2_300', 'h3') if any(g in row for _, row in res['stages'])]
        out += ['### V0 at every stage snapshot: MRR@25 (top-1) per group', '', '| snapshot | ' + ' | '.join(f'{g} (n)' for g in gs) + ' |', '|---|' + '---|' * len(gs)]
        for nme, row in res['stages']:
            cell = lambda g: '-' if g not in row else (f"{row[g]['mrr']:.4f}" + (f" ({row[g]['top1']})" if 'top1' in row[g] else '') + f" ({row[g]['n']})")
            out.append(f'| {nme[4:-4]} | ' + ' | '.join(cell(g) for g in gs) + ' |')
        out += ['', 'h3 before `j1_h3_after` still holds the truth through the pool (leak); `j1` is 0 by construction; `k_vt` is VT.', '']
    for sname, rows in res['strata'].items():
        n = next(iter(rows.values()))['n']
        out += [f'### {sname} (n = {n})', '', '| row | MRR base | MRR | delta | 90% CI | W / L | leaders demoted | 2-10 -> 11+ | inserts @1 / @2 / @3+ |', '|---|---|---|---|---|---|---|---|---|']
        for name, r in rows.items():
            out.append(f"| {name} | {f(r['mrr_base'])} | {f(r['mrr'])} | {r['delta']:+.4f} | [{r['ci90'][0]:+.4f}, {r['ci90'][1]:+.4f}] | {r['wins']} / {r['losses']} | "
                       f"{r['leaders_demoted']} | {r['pushed_2_10_to_11p']} | {r['ins_rank1']} / {r['ins_rank2']} / {r['ins_rank3p']} |")
        out.append('')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('vh_dir')
    ap.add_argument('--selection', default=None)
    ap.add_argument('--variants', default=None, help='JSON list of {name, w_lp, beta, w_npx, neural_scale, c1} (c1 may be "inf")')
    ap.add_argument('--out', default=None)
    ap.add_argument('--md', default=None)
    a = ap.parse_args()
    sel = json.load(open(a.selection)) if a.selection else None
    var = None
    if a.variants:
        var = json.load(open(a.variants))
        for v in var:
            if v.get('c1') == 'inf':
                v['c1'] = math.inf
    res = run_all(Run(a.vh_dir), sel, var)
    md = markdown(res)
    print(md)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=lambda o: None))
    if a.md:
        Path(a.md).write_text(md + '\n')


if __name__ == '__main__':
    main()
