"""Equivalence checks of regenerated engine-2 row files against the public ones (design 5.5: E6, E1, E4, E5) -> data/r0/rows/EQUIV.md.

E6  per-column distributions (mean, std, KS D) of ours vs public per regime and per query set; the structural
    self-checks on both; the fingerprint-column scale (col 17 raw-max, col 15 z) and FP-only MRR per set.
E1  the runtime rankers fitted with the frozen casmi_engine.fit_pv_rankers / fit_rankers (eng_runner settings:
    W_A (0.35, 0.55), SEEDS (0, 1); pv priors (0.30, 0.60) x seeds 0-3), once on the public rows and once on ours;
    engine-2 MRR@25 on the evaluation molecules (none of them in any row file), per regime, per ranker and blended
    (frozen blend_scores, w = 0.88); lists ordered and deduplicated by tautomer-canonical InChIKey14 as eng_runner
    does. Paired bootstrap (2,000 resamples over molecules). Pass: mean difference >= -0.01 and 95 % lower bound > -0.02.
E4  ours at N_ANALOG 80 vs 200 (same evaluation features, N_ANALOG 200 as at run time).
E5  list overlap of public-row and our-row engine-2 lists: Jaccard@25, top-1 agreement, Spearman of blended scores.

    python solutions/fusion-v4n/r0/eng2/equiv.py [--rows data/r0/rows] [--eval-n 200] [--arms n80 n200 n80_c1q n200_c1q]
        [--out EQUIV.md] [--pairs Y:X ...]

An arm is ROWS or ROWS@EVAL (subfolders of --rows): the rankers are fitted on ROWS/ and scored on the evaluation features
of EVAL/eval_rows.npz instead of the default n<eval-n>/ (the public rows are always scored on the default). EVAL must
hold the same molecules, candidates and labels; only the feature values (e.g. FP columns from other nets) may differ.
--pairs Y:X adds paired differences Y - X between two arms (or `public`) with the same pass rule.
The JSON outputs are written next to --out: <stem>_E6.json and <stem>_verdict.json (default <rows>/EQUIV_*.json).

Row files are loaded with allow_pickle=False. Fitted scores are cached under <rows>/_equiv/ by file sha256.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
DATA = os.environ.get('CASMI_DATA', os.path.join(REPO, 'data'))
PUB_RANK = os.path.join(DATA, 'external', 'prvsiyan__casmi26-ranker-features', 'rank_train.npz')
PUB_SIM = os.path.join(DATA, 'external', 'megayak__casmi26-simulated-ranker-rows', 'sim_rank_rows_nofp.npz')
W_PV = 0.88
TOPK, ORDER_K = 25, 80
NBOOT = 2000
# column order of pv.rank_features (names after cubres FEATURE_COLUMNS.json) and of BLOCKS libx / anapol / fragx
BASE = ['lib', 'lib_rank', 'lib_max', 'lib_minus_max', 'lib_pos', 'ana3', 'ana3_rank', 'ana3_max', 'ana3_minus_max',
        'ana1', 'best_tan', 'top_tan', 'ana3_wmean', 'top_ana_sim', 'log_ncand',
        'fp_z_raw', 'fp_rank_raw', 'fp_raw_minus_max', 'fp_z_nrm', 'fp_rank_nrm', 'fp_is_max',
        'frag', 'frag_rank', 'frag_minus_max', 'frag_z',
        'lib_x_fp', 'ana_x_fp', 'agree_lib', 'agree_ana', 'agree_lib_x_max', 'corr_lib_fp']
EXTRA = ['libmean', 'libmean_rank', 'libmean_minus_max', 'libsh', 'libsh_rank', 'libsh_minus_max', 'log_libcnt',
         'log_libcnt_minus_max', 'anapol3', 'anapol3_rank', 'anapol3_minus_max', 'anapol6', 'anapol_top_sim',
         'frag_ad', 'frag_ad_rank', 'frag_ad_minus_max', 'frag_mean', 'frag_mean_rank', 'frag_mean_minus_max', 'frag_pol']
NAMES = dict(rank_train=BASE, sim=BASE + EXTRA)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def npz(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------------ E6
def ks(a, b):
    from scipy.stats import ks_2samp
    if len(a) == 0 or len(b) == 0:
        return float('nan')
    if len(a) > 50000:
        a = a[np.random.default_rng(0).choice(len(a), 50000, replace=False)]
    if len(b) > 50000:
        b = b[np.random.default_rng(1).choice(len(b), 50000, replace=False)]
    return float(ks_2samp(a, b).statistic)


def strata(kind, z):
    """{(set, regime): mask} of a row file; rank_train sets A (G < 250) / B, sim sets by Q."""
    R = z['M'] if kind == 'rank_train' else z['S']
    out = {}
    if kind == 'rank_train':
        A = z['G'] < 250
        for nm, m in (('A', A), ('B', ~A)):
            for r in (0, 1):
                out[(nm, r)] = m & (R == r)
    else:
        for qi, nm in enumerate(z['sets']):
            for r in (0, 1):
                out[(str(nm), r)] = (z['Q'] == qi) & (R == r)
    return out


def fp_only_mrr(z, mask):
    """MRR@25 of the truth by the FP rank-norm column (col 16) alone, per group."""
    Y = z['Y'].astype(bool)
    key = z['G'].astype(np.int64) * 2 + (z['M'] if 'M' in z else z['S']).astype(np.int64)
    rr = []
    for k in np.unique(key[mask]):
        g = mask & (key == k)
        n = g.sum()
        r = z['X'][g & Y, 16]
        if len(r):
            rank = int(round(float(r[0]) * max(1, n - 1)))
            rr.append(1.0 / (rank + 1) if rank < TOPK else 0.0)
    return float(np.mean(rr)) if rr else float('nan')


def e6(kind, pub, ours, names):
    sp, so = strata(kind, pub), strata(kind, ours)
    rows = []
    for key in sp:
        if key not in so:
            continue
        mp, mo = sp[key], so[key]
        Yp, Yo = pub['Y'][mp].astype(bool), ours['Y'][mo].astype(bool)
        for c in range(pub['X'].shape[1]):
            a, b = pub['X'][mp, c], ours['X'][mo, c]
            rows.append(dict(set=key[0], regime=key[1], col=c, name=names[c], mean_pub=float(a.mean()), mean_ours=float(b.mean()),
                             std_pub=float(a.std()), std_ours=float(b.std()), ks=ks(a, b),
                             ks_pos=ks(a[Yp], b[Yo]), pos_mean_pub=float(a[Yp].mean()), pos_mean_ours=float(b[Yo].mean())))
    return rows


def group_stats(kind, z):
    out = {}
    key = z['G'].astype(np.int64) * 2 + (z['M'] if kind == 'rank_train' else z['S']).astype(np.int64)
    for (s, r), m in strata(kind, z).items():
        _, cnt = np.unique(key[m], return_counts=True)
        pos = m & (z['Y'] == 1)
        out[(s, r)] = dict(groups=int(len(cnt)), rows=int(m.sum()), median=float(np.median(cnt)) if len(cnt) else 0,
                           max=int(cnt.max()) if len(cnt) else 0, truth_lib_pos=float(np.mean(z['X'][pos, 0] > 0)) if pos.any() else float('nan'),
                           truth_lib_rank1=float(np.mean(z['X'][pos, 1] == 0)) if pos.any() else float('nan'))
    return out


# ------------------------------------------------------------------------------------------------ E1 / E4 / E5
def fit_scores(E, rank_path, sim_path, ev, regs, cache_dir):
    """{regime: (pv scores, our scores)} per eval row, with the frozen fitting functions; cached by file sha."""
    tag = sha256(rank_path)[:16] + '_' + sha256(sim_path)[:16] + '_' + ev['_sha'][:16]
    cp = os.path.join(cache_dir, f'scores_{tag}.npz')
    if os.path.exists(cp):
        z = npz(cp)
        return {r: (z[f'pv_{r}'], z[f'ours_{r}']) for r in regs}, json.load(open(cp[:-4] + '.json'))
    t0 = time.time()
    E.RANK.W_A = (0.35, 0.55)
    E.RANK.SEEDS = (0, 1)
    pvr, nfeat = E.fit_pv_rankers(rank_path)
    t_pv = time.time() - t0
    ours, blocks = E.fit_rankers(sim_path)
    t_ours = time.time() - t0 - t_pv
    if blocks != ['base', 'libx', 'anapol', 'fragx'] or nfeat != 31:
        raise SystemExit(f'unexpected layout: blocks {blocks}, pv width {nfeat}')
    out, arr = {}, {}
    for r in regs:
        sp = np.mean([m.predict_proba(ev[f'X31_{r}'])[:, 1] for m in pvr], axis=0)
        so = np.mean([m.predict_proba(ev[f'X51_{r}'])[:, 1] for m in ours], axis=0)
        out[r] = (sp, so)
        arr[f'pv_{r}'], arr[f'ours_{r}'] = sp, so
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(cp, **arr)
    meta = dict(fit_pv_s=round(t_pv, 1), fit_ours_s=round(t_ours, 1), n_pv=len(pvr), n_ours=len(ours))
    json.dump(meta, open(cp[:-4] + '.json', 'w'))
    return out, meta


def canon_keys(E, smiles, cache, workers):
    if os.path.exists(cache):
        return np.load(cache, allow_pickle=False)
    from multiprocessing import Pool
    with Pool(workers) as p:
        ck = p.map(E.canon_key, list(smiles), chunksize=64)
    arr = np.array([c or '' for c in ck], dtype='<U14')
    np.save(cache, arr)
    return arr


def lists(ev, ck, scores):
    """Per molecule: (ordered deduplicated keys, top-25 list, RR@25) as eng_runner orders and dedups."""
    G = ev['G']
    starts = np.searchsorted(G, np.arange(len(ev['keys'])), 'left')
    ends = np.searchsorted(G, np.arange(len(ev['keys'])), 'right')
    out = []
    for i, (s, e) in enumerate(zip(starts, ends)):
        sc = scores[s:e]
        order = np.argsort(-sc, kind='mergesort')[:ORDER_K]
        keys, seen = [], set()
        for j in order:
            k = ck[s + j]
            if not k or k in seen:              # eng_runner skips candidates without a canonical key
                continue
            seen.add(k)
            keys.append(k)
        out.append(keys)
    return out


def rr(keys, truth):
    top = keys[:TOPK]
    return 1.0 / (top.index(truth) + 1) if truth in top else 0.0


def engine_rr(E, ev, ck, truth_ck, sp, so):
    G = ev['G']
    n = len(ev['keys'])
    starts = np.searchsorted(G, np.arange(n), 'left')
    ends = np.searchsorted(G, np.arange(n), 'right')
    blend = np.zeros_like(sp)
    for i, (s, e) in enumerate(zip(starts, ends)):
        blend[s:e] = E.blend_scores({0: sp[s:e]}, {0: so[s:e]}, W_PV)[0]
    res = {}
    for name, sc in (('pv', sp), ('ours', so), ('blend', blend)):
        L = lists(ev, ck, sc)
        res[name] = (np.array([rr(k, t) for k, t in zip(L, truth_ck)]), L, sc)
    return res


def boot(d, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (NBOOT, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def overlap(La, Lb, sa, sb, G):
    from scipy.stats import spearmanr
    jac, top1, rho = [], [], []
    n = len(La)
    starts = np.searchsorted(G, np.arange(n), 'left')
    ends = np.searchsorted(G, np.arange(n), 'right')
    for i in range(n):
        a, b = set(La[i][:TOPK]), set(Lb[i][:TOPK])
        jac.append(len(a & b) / max(1, len(a | b)))
        top1.append(float(La[i][:1] == Lb[i][:1]))
        s, e = starts[i], ends[i]
        if e - s > 2:
            rho.append(spearmanr(sa[s:e], sb[s:e]).statistic)
    return dict(jaccard25=float(np.mean(jac)), top1_agree=float(np.mean(top1)), spearman=float(np.nanmean(rho)))


# ------------------------------------------------------------------------------------------------ report
EV_SAME = ('Y', 'G', 'cand', 'truth_p', 'keys')


def parse_arm(spec):
    """'ROWS' or 'ROWS@EVAL' -> (rows subfolder, eval subfolder or None)."""
    rows, _, ev = spec.partition('@')
    if not rows or (spec.count('@') and not ev) or spec.count('@') > 1:
        raise SystemExit(f'bad arm {spec!r}: expected ROWS or ROWS@EVAL')
    return rows, ev or None


def parse_pair(spec):
    y, sep, x = spec.partition(':')
    if not sep or not y or not x:
        raise SystemExit(f'bad pair {spec!r}: expected Y:X')
    return y, x


def same_eval_layout(ev, other):
    """Names of the layout arrays (molecules, candidates, labels) in which two eval_rows files differ."""
    return [k for k in EV_SAME if k not in other or not np.array_equal(ev[k], other[k])]


def json_paths(out_md):
    stem = os.path.splitext(out_md)[0]
    return stem + '_E6.json', stem + '_verdict.json'


def paired_cells(res, y, x, regs):
    """(cells for pv / ours / blended, blended pass, blended within +-0.01) of y - x."""
    cells, ok, within = [], None, None
    for k in ('pv', 'ours', 'blend'):
        d = np.concatenate([res[y][q][k][0] - res[x][q][k][0] for q in regs])
        m, lo, hi = boot(d)
        cells.append(f'{m:+.4f} [{lo:+.4f}, {hi:+.4f}]')
        if k == 'blend':
            ok = m >= -0.01 and lo > -0.02
            within = abs(m) <= 0.01
    return cells, ok, within


def fmt(x, nd=4):
    return 'nan' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{nd}f}'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rows', default=os.path.join(DATA, 'r0', 'rows'))
    ap.add_argument('--arms', nargs='+', default=['n80', 'n200', 'n80_c1q', 'n200_c1q'])
    ap.add_argument('--eval-n', type=int, default=200)
    ap.add_argument('--eval-c1', default='c1', choices=('c1', 'c1q'))
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--out', default=None)
    ap.add_argument('--pairs', nargs='*', default=[], help='extra paired differences Y:X between arm labels (or public)')
    a = ap.parse_args(argv)
    import rows_cache as C
    import rows_checks as K
    from rows_engine import E
    t0 = time.time()
    rows_dir = a.rows
    out_md = a.out or os.path.join(rows_dir, 'EQUIV.md')
    cache_dir = os.path.join(rows_dir, '_equiv')
    os.makedirs(cache_dir, exist_ok=True)
    names = NAMES
    pub = dict(rank=npz(PUB_RANK), sim=npz(PUB_SIM))
    ev_dir = os.path.join(rows_dir, f'n{a.eval_n}')
    ev_path = os.path.join(ev_dir, 'eval_rows.npz')
    ev = npz(ev_path)
    ev['_sha'] = sha256(ev_path)
    build = json.load(open(os.path.join(ev_dir, 'BUILD.json')))
    evals = {None: (ev_path, ev, build)}
    arms, loaded = {}, {}
    for arm in a.arms:
        rsub, esub = parse_arm(arm)
        d = os.path.join(rows_dir, rsub)
        if not os.path.exists(os.path.join(d, 'rank_train.npz')):
            continue
        if esub is not None and esub not in evals:
            p = os.path.join(rows_dir, esub, 'eval_rows.npz')
            e = npz(p)
            diff = same_eval_layout(ev, e)
            if diff:
                raise SystemExit(f'{p} differs from {ev_path} in {diff}: not the same evaluation molecules')
            e['_sha'] = sha256(p)
            evals[esub] = (p, e, json.load(open(os.path.join(rows_dir, esub, 'BUILD.json'))))
        if d not in loaded:
            loaded[d] = dict(rank=npz(os.path.join(d, 'rank_train.npz')), sim=npz(os.path.join(d, 'sim_rank_rows_nofp.npz')),
                             build=json.load(open(os.path.join(d, 'BUILD.json'))), label=arm)
        arms[arm] = dict(dir=d, eval=esub, **{k: loaded[d][k] for k in ('rank', 'sim', 'build')}, e6=loaded[d]['label'] == arm)
    cache = build['inputs']['cache_manifest_sha256']
    work_cache = build['inputs']['cache']
    smiles = C.load_strs(os.path.join(work_cache, 'P_smiles'))
    ck_all_idx = np.unique(np.concatenate([ev['cand'], ev['truth_p']]))
    ckc = canon_keys(E, smiles[ck_all_idx], os.path.join(cache_dir, f'ck_{cache[:16]}_{ev["_sha"][:16]}.npy'), a.workers)
    ckmap = dict(zip(ck_all_idx.tolist(), ckc.tolist()))
    ck = np.array([ckmap[int(c)] for c in ev['cand']], dtype=object)
    truth_ck = [ckmap[int(t)] for t in ev['truth_p']]
    if not all(truth_ck):
        raise SystemExit(f'{sum(not t for t in truth_ck)} evaluation truths have no canonical key')
    regs = (a.eval_c1, 'c2')
    lines = [f'# Engine-2 row equivalence (generated {time.strftime("%Y-%m-%d %H:%M")})', '',
             f'Generated by `solutions/fusion-v4n/r0/eng2/equiv.py`. Public rows: `{os.path.relpath(PUB_RANK, REPO)}` '
             f'(sha256 `{sha256(PUB_RANK)[:16]}…`), `{os.path.relpath(PUB_SIM, REPO)}` (sha256 `{sha256(PUB_SIM)[:16]}…`). '
             f'Evaluation features: `{os.path.relpath(ev_path, REPO)}` ({len(ev["keys"])} molecules, N_ANALOG {a.eval_n}, '
             f'class-1 = `{a.eval_c1}`), none of them in any row file. Tables of the evaluation features: '
             f'{", ".join(sorted({os.path.dirname(v["path"]) for v in build["inputs"]["tables"].values()}))}.', '']
    if any(v['eval'] for v in arms.values()):
        def nets_of(b):
            return ', '.join(f'{n} `{x["sha256"][:16]}…`' for n, x in sorted(b['inputs']['nets'].items()))
        lines += ['| arm | ranker rows | rows nets | evaluation features | evaluation nets |', '|---|---|---|---|---|',
                  f'| public | public files | public | `{os.path.relpath(ev_path, REPO)}` | {nets_of(build)} |']
        for arm, v in arms.items():
            p, _, b = evals[v['eval']]
            lines.append(f"| {arm} | `{os.path.relpath(v['dir'], REPO)}` | {nets_of(v['build'])} | `{os.path.relpath(p, REPO)}` | {nets_of(b)} |")
        lines.append('')
    # ---------------- E6
    lines += ['## E6 structural self-checks', '', '| file | check | public | ' + ' | '.join(arms) + ' |',
              '|---|---|---|' + '---|' * len(arms)]
    for f, kind in (('rank', 'rank_train'), ('sim', 'sim')):
        cp = K.check_rows(kind, pub[f])
        co = {arm: {n: (ok, d) for n, ok, d in K.check_rows(kind, v[f])} for arm, v in arms.items()}
        for n, ok, d in cp:
            lines.append(f'| {kind} | {n} | {"PASS" if ok else "FAIL"}: {d} | ' +
                         ' | '.join(f'{"PASS" if co[arm][n][0] else "FAIL"}: {co[arm][n][1]}' for arm in arms) + ' |')
    lines += ['', '## E6 group sizes and truth library hits per set and regime', '',
              '| file | set | regime | public groups / median / max | public truth lib>0 | public truth lib rank 1 | ' +
              ' | '.join(f'{arm} groups / median / max | {arm} truth lib>0 | {arm} lib rank 1' for arm in arms) + ' |',
              '|---|---|---|---|---|---|' + '---|---|---|' * len(arms)]
    for f, kind in (('rank', 'rank_train'), ('sim', 'sim')):
        gp = group_stats(kind, pub[f])
        go = {arm: group_stats(kind, v[f]) for arm, v in arms.items()}
        for key, s in gp.items():
            cells = []
            for arm in arms:
                o = go[arm].get(key)
                cells.append('-' if o is None else f"{o['groups']} / {o['median']:.0f} / {o['max']} | {fmt(o['truth_lib_pos'], 3)} | {fmt(o['truth_lib_rank1'], 3)}")
            lines.append(f"| {kind} | {key[0]} | {key[1]} | {s['groups']} / {s['median']:.0f} / {s['max']} | {fmt(s['truth_lib_pos'], 3)} | "
                         f"{fmt(s['truth_lib_rank1'], 3)} | " + ' | '.join(cells) + ' |')
    lines += ['', '## E6 fingerprint-column scale (rank_train.npz)', '',
              '| set | regime | public col17 mean / std | public col15 std | public FP-only MRR@25 | ' +
              ' | '.join(f'{arm} col17 mean / std | {arm} FP-only MRR' for arm in arms) + ' |',
              '|---|---|---|---|---|' + '---|---|' * len(arms)]
    for key, m in strata('rank_train', pub['rank']).items():
        x = pub['rank']['X'][m]
        cells = []
        for arm, v in arms.items():
            mo = strata('rank_train', v['rank'])[key]
            xo = v['rank']['X'][mo]
            cells.append(f'{xo[:, 17].mean():.1f} / {xo[:, 17].std():.1f} | {fmt(fp_only_mrr(v["rank"], mo), 3)}')
        lines.append(f'| {key[0]} | {key[1]} | {x[:, 17].mean():.1f} / {x[:, 17].std():.1f} | {x[:, 15].std():.3f} | '
                     f'{fmt(fp_only_mrr(pub["rank"], m), 3)} | ' + ' | '.join(cells) + ' |')
    e6json = {}
    for arm, v in [(x, v) for x, v in arms.items() if v['e6']]:
        for f, kind, nm in (('rank', 'rank_train', names['rank_train']), ('sim', 'sim', names['sim'])):
            e6json[f'{arm}/{kind}'] = e6(kind, pub[f], v[f], nm)
    e6_json, verdict_json = json_paths(out_md)
    json.dump(e6json, open(e6_json, 'w'), indent=0)
    for arm in [x for x, v in arms.items() if v['e6']]:
        for kind in ('rank_train', 'sim'):
            rws = e6json[f'{arm}/{kind}']
            lines += ['', f'## E6 per-column comparison, {arm} vs public, {kind} (KS D, all rows / truth rows; worst stratum)', '',
                      '| col | name | max KS D (stratum) | max KS D truth rows | mean pub → ours (that stratum) |', '|---|---|---|---|---|']
            for c in sorted({r['col'] for r in rws}):
                rc = [r for r in rws if r['col'] == c]
                w = max(rc, key=lambda r: -1 if np.isnan(r['ks']) else r['ks'])
                wp = max(rc, key=lambda r: -1 if np.isnan(r['ks_pos']) else r['ks_pos'])
                lines.append(f"| {c} | {w['name']} | {fmt(w['ks'], 3)} ({w['set']}, {'c1' if w['regime'] == 0 else 'c2'}) | "
                             f"{fmt(wp['ks_pos'], 3)} ({wp['set']}, {'c1' if wp['regime'] == 0 else 'c2'}) | "
                             f"{w['mean_pub']:.4g} → {w['mean_ours']:.4g} |")
    # ---------------- E1 / E4 / E5
    res = {}
    fits = {}
    arm_paths = [('public', PUB_RANK, PUB_SIM, None)] + [(arm, os.path.join(v['dir'], 'rank_train.npz'),
                                                         os.path.join(v['dir'], 'sim_rank_rows_nofp.npz'), v['eval'])
                                                        for arm, v in arms.items()]
    for arm, rp, spth, esub in arm_paths:
        sc, meta = fit_scores(E, rp, spth, evals[esub][1], regs, cache_dir)
        fits[arm] = meta
        res[arm] = {r: engine_rr(E, ev, ck, truth_ck, *sc[r]) for r in regs}
        print(arm, {r: {k: round(float(v[0].mean()), 4) for k, v in res[arm][r].items()} for r in regs}, flush=True)
    lines += ['', f'## E1 engine-2 MRR@25 on the evaluation molecules (N_ANALOG {a.eval_n} features, as at run time)', '',
              '| rows | regime | pv ranker | ours ranker | blended (0.88) |', '|---|---|---|---|---|']
    for arm in res:
        for r in regs:
            lines.append(f"| {arm} | {r} | {fmt(res[arm][r]['pv'][0].mean())} | {fmt(res[arm][r]['ours'][0].mean())} | {fmt(res[arm][r]['blend'][0].mean())} |")
    verdict = {}
    lines += ['', '## E1 paired differences vs public (ours − public; mean [95 % bootstrap CI]; pass = mean ≥ −0.01 and lower > −0.02)', '',
              '| rows | regime | pv ranker | ours ranker | blended | blended pass | blended within ±0.01 |', '|---|---|---|---|---|---|---|']
    for arm in arms:
        for r in list(regs) + ['both']:
            cells, ok, within = [], None, None
            for k in ('pv', 'ours', 'blend'):
                if r == 'both':
                    d = np.concatenate([res[arm][x][k][0] - res['public'][x][k][0] for x in regs])
                else:
                    d = res[arm][r][k][0] - res['public'][r][k][0]
                m, lo, hi = boot(d)
                cells.append(f'{m:+.4f} [{lo:+.4f}, {hi:+.4f}]')
                if k == 'blend':
                    ok = m >= -0.01 and lo > -0.02
                    within = abs(m) <= 0.01
            verdict[(arm, r)] = ok
            lines.append(f"| {arm} | {r} | {' | '.join(cells)} | {'PASS' if ok else 'FAIL'} | {'yes' if within else 'no'} |")
    pairs = [(x, y) for x, y in (('n80', 'n200'), ('n80_c1q', 'n200_c1q')) if x in arms and y in arms]
    if pairs:
        lines += ['', '## E4 N_ANALOG 80 vs 200 (n200 − n80, paired, evaluation features at N_ANALOG ' + str(a.eval_n) + ')', '',
                  '| pair | regime | pv ranker | ours ranker | blended |', '|---|---|---|---|---|']
        for x, y in pairs:
            for r in list(regs) + ['both']:
                cells = []
                for k in ('pv', 'ours', 'blend'):
                    if r == 'both':
                        d = np.concatenate([res[y][q][k][0] - res[x][q][k][0] for q in regs])
                    else:
                        d = res[y][r][k][0] - res[x][r][k][0]
                    m, lo, hi = boot(d)
                    cells.append(f'{m:+.4f} [{lo:+.4f}, {hi:+.4f}]')
                lines.append(f"| {y} − {x} | {r} | {' | '.join(cells)} |")
    pairs_x = [parse_pair(p) for p in a.pairs]
    for y, x in pairs_x:
        if y not in res or x not in res:
            raise SystemExit(f'--pairs {y}:{x}: unknown arm (have {sorted(res)})')
    if pairs_x:
        lines += ['', '## E1 paired differences between arms (Y − X; mean [95 % bootstrap CI]; pass = mean ≥ −0.01 and lower > −0.02)', '',
                  '| Y − X | regime | pv ranker | ours ranker | blended | blended pass | blended within ±0.01 |', '|---|---|---|---|---|---|---|']
        for y, x in pairs_x:
            for r in list(regs) + ['both']:
                cells, ok, within = paired_cells(res, y, x, regs if r == 'both' else (r,))
                verdict[(f'{y} - {x}', r)] = ok
                lines.append(f"| {y} − {x} | {r} | {' | '.join(cells)} | {'PASS' if ok else 'FAIL'} | {'yes' if within else 'no'} |")
    lines += ['', '## E5 list overlap with the public-row engine-2 lists (blended; reported, not gated)', '',
              '| rows | regime | Jaccard@25 | top-1 agreement | Spearman of blended scores |', '|---|---|---|---|---|']
    for arm in arms:
        for r in regs:
            o = overlap(res['public'][r]['blend'][1], res[arm][r]['blend'][1], res['public'][r]['blend'][2], res[arm][r]['blend'][2], ev['G'])
            lines.append(f"| {arm} | {r} | {o['jaccard25']:.3f} | {o['top1_agree']:.3f} | {o['spearman']:.3f} |")
    lines += ['', '## Fit times (s)', '', '| rows | 8 pv HGB | 4 ours HGB |', '|---|---|---|']
    for arm, m in fits.items():
        lines.append(f"| {arm} | {m['fit_pv_s']} | {m['fit_ours_s']} |")
    lines += ['', f'Total equiv.py wall time {time.time() - t0:.0f} s (fits cached under `{os.path.relpath(cache_dir, REPO)}`).', '']
    open(out_md, 'w').write('\n'.join(lines))
    json.dump({f'{k[0]}/{k[1]}': v for k, v in verdict.items()}, open(verdict_json, 'w'), indent=1)
    print('wrote', out_md)


if __name__ == '__main__':
    main()
