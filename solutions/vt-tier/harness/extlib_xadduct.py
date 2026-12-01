"""Diagnostic A: cross-adduct ExtLib rescue where the deployed 0.512 overlay abstains (2026-12-02).

Pre-registration and result: ../EXPERIMENTS.md, section "2026-12-02: diagnostic A, cross-adduct ExtLib rescue".
Gain arm: the 250 enveda-np-examples structures (R+ and truth references removed). Harm arm: the vh3 own run's 420
held-out molecules with their real final lists (scratch/vt-tier/own/vh/). Reuses extlib_conflict.py.
Usage: python extlib_xadduct.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extlib_conflict import (K_PEAKS, LEAK_COS, MAX_PPM, OUT, REPO, TAU, all_pairs, build_queries,  # noqa: E402
                             calc_cosine, exact_mw, load_panel, load_refs, picks, to_k14)

VH = REPO / 'scratch/vt-tier/own/vh'
STRIP_DA = 0.02
POS = frozenset({'[M+H]+', '[M+NH4]+', '[M-H2O+H]+'})
NEG = frozenset({'[M-H]-', '[M+CH2O2-H]-', '[M+HCOO]-', '[M+CHO2]-', '[M+CH3COO]-', '[M+Cl]-'})


def compatible(qa, ra):
    """Deployed _is_adduct_compatible with [M+Cl]- added to the negative group."""
    if qa and ra and qa == ra:
        return True
    if (qa in POS and ra in POS) or (qa in NEG and ra in NEG):
        return True
    if (not qa or qa == '[M+H]+') and (not ra or ra == '[M+H]+'):
        return True
    return (not qa or qa == '[M-H]-') and (not ra or ra == '[M-H]-')


def strip(mz, it, prec, nm):
    drop = np.zeros(len(mz), bool)
    for x in (prec, nm + 1.007276, nm - 1.007276):
        drop |= np.abs(mz - x) <= STRIP_DA
    return mz[~drop], it[~drop]


def nm_window(refs):
    order = np.argsort([r[4] for r in refs], kind='stable')
    return order, np.array([refs[i][4] for i in order])


def candidates(q, refs, order, index):
    tol = q['nm'] * 12e-6 + 0.002
    lo, hi = np.searchsorted(index, q['nm'] - tol, 'left'), np.searchsorted(index, q['nm'] + tol, 'right')
    return [ri for ri in order[lo:hi] if refs[ri][0] == q['mode'] and compatible(q['adduct'], refs[ri][3])]


def xadduct_leak(queries, refs, spec):
    """References that copy any query acquisition (raw cosine >= LEAK_COS) under a neutral-mass-compatible label."""
    order, index = nm_window(refs)
    leak = set()
    for q in queries:
        for ri in candidates(q, refs, order, index):
            cos, n = calc_cosine(q['mz'], q['it'], *spec[ri])
            if cos >= LEAK_COS and n >= K_PEAKS:
                leak.add(int(ri))
    return leak


def rescue(queries, refs, spec, mols, leak, drop_truth=None):
    """Rescue pick (smiles, key, cosine) per molecule in `mols`; drop_truth maps molecule -> truth key to exclude."""
    order, index = nm_window(refs)
    out = {}
    for mol in mols:
        best = (0.0, None, None)
        for q in (q for q in queries if q['mol'] == mol):
            qm, qit = strip(q['mz'], q['it'], q['prec'], q['nm'])
            for ri in candidates(q, refs, order, index):
                if int(ri) in leak:
                    continue
                ref = refs[ri]
                key = to_k14(ref[2])
                if drop_truth is not None and key == drop_truth.get(mol):
                    continue
                rm, rit = strip(*spec[ri], ref[1], ref[4])
                cos, n = calc_cosine(qm, qit, rm, rit)
                if n < K_PEAKS or cos < TAU or cos <= best[0]:
                    continue
                mw = exact_mw(ref[2])
                if mw is None or abs(mw - q['nm']) / q['nm'] > MAX_PPM * 1e-6:
                    continue
                same = abs(q['prec'] - ref[1]) <= q['prec'] * 10e-6 + 0.002
                best = (cos, ref[2], key, f"{q['adduct']} vs {ref[3]}", 'precursor stripping' if same else 'cross-adduct')
        if best[1] is not None:
            out[mol] = dict(smiles=best[1], key=best[2], cos=best[0], adducts=best[3], via=best[4])
    return out


def abstaining(pairs, queries, refs):
    """Molecules where the deployed overlay promotes nothing."""
    leak = set(pairs.r[pairs.cos >= LEAK_COS].tolist())
    res = picks(pairs[~pairs.r.isin(leak)], queries, refs)
    mols = {q['mol'] for q in queries}
    return {m for m in mols if not res.get(m, {}).get('old')}, leak


def gain_arm(refs, spec):
    queries = load_panel()
    pairs = all_pairs(queries, refs, spec, 'pairs')
    abst, leak = abstaining(pairs, queries, refs)
    leak |= xadduct_leak(queries, refs, spec)
    plus = rescue(queries, refs, spec, abst, leak)
    minus = rescue(queries, refs, spec, abst, leak, drop_truth={m: m for m in abst})
    right = sum(v['key'] == m for m, v in plus.items())
    return dict(molecules=len({q['mol'] for q in queries}), abstentions=len(abst), leak_refs=len(leak),
                rescues=len(plus), correct=int(right), wrong=int(len(plus) - right), rminus_rescues=len(minus),
                rescued=[dict(mol=m, correct=v['key'] == m, cos=round(v['cos'], 3), via=v['via'], adducts=v['adducts'])
                         for m, v in plus.items()],
                rminus=[dict(mol=m, cos=round(v['cos'], 3), via=v['via']) for m, v in minus.items()])


def rr(lst, truth):
    for i, s in enumerate(lst[:25]):
        if to_k14(s) == truth:
            return 1.0 / (i + 1)
    return 0.0


def harm_arm(refs, spec):
    te = pd.read_parquet(VH / 'test.parquet')
    ans = pd.read_csv(VH / 'answers.csv')
    truth = {m: to_k14(s) for m, s in zip(ans.molecule_id, ans.smiles)}
    group = dict(zip(ans.molecule_id, ans.group))
    final = {m: s.split(';') for m, s in pd.read_csv(VH / 'sub_k_vt.csv').itertuples(index=False)}
    queries = build_queries(te, 'molecule_id')
    pairs = all_pairs(queries, refs, spec, 'pairs_vh3')
    abst, leak = abstaining(pairs, queries, refs)
    leak |= xadduct_leak(queries, refs, spec)
    res = rescue(queries, refs, spec, abst, leak)
    rows = []
    for m in ans.molecule_id:
        old = final[m]
        new = old
        if m in res:
            new = [res[m]['smiles']] + [s for s in old if to_k14(s) != res[m]['key']]
        rows.append(dict(mol=m, group=group[m], old=rr(old, truth[m]), new=rr(new, truth[m]),
                         rescued=m in res, leader_right=rr(old, truth[m]) == 1.0))
    df = pd.DataFrame(rows)
    df['d'] = df.new - df.old
    per = {}
    for g, s in df.groupby('group'):
        per[g] = dict(n=len(s), abst=int(s.mol.isin(abst).sum()), rescues=int(s.rescued.sum()),
                      mrr_old=round(s.old.mean(), 4), mrr_new=round(s.new.mean(), 4), wins=int((s.d > 0).sum()),
                      losses=int((s.d < 0).sum()), right_leaders_demoted=int((s.leader_right & (s.d < 0)).sum()))
    rescued = [dict(mol=m, group=group[m], d=round(float(df.d[df.mol == m].iloc[0]), 3), via=v['via'], adducts=v['adducts'])
               for m, v in res.items()]
    return dict(groups=per, total_d=round(float(df.d.sum()), 4), leak_refs=len(leak), rescued=rescued)


def main():
    refs, spec = load_refs()
    g = gain_arm(refs, spec)
    h = harm_arm(refs, spec)
    np_demoted = sum(h['groups'].get(k, {}).get('right_leaders_demoted', 0) for k in ('nphard', 'npref0'))
    gates = dict(correct_ge3=g['correct'] >= 3, net_ge2=g['correct'] - g['wrong'] >= 2,
                 rminus_le1=g['rminus_rescues'] <= 1, vh3_no_net_loss=h['total_d'] >= 0, vh3_np_no_demotion=np_demoted == 0)
    summary = dict(gain=g, harm=h, gates=gates, PASS=all(gates.values()))
    print(json.dumps(summary, indent=2))
    (OUT / 'xadduct.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
