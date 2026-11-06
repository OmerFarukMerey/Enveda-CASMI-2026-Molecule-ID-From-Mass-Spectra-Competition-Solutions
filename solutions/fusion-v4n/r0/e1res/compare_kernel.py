"""Content comparison of our rebuilt fe_v4 res/{fragnet,derivation} tables (and spectrum cache) with the published ones; runs in a private Kaggle CPU kernel.

  python compare_kernel.py --pub <casmi26-v4b-models> --ours <our upload> [--spec <casmi26-spec-cache>] --out compare.json

Kaggle: mounts ahmedberatozer/casmi26-v4b-models, ahmedberatozer/casmi26-spec-cache, metric/rdkit-2026-3-3-wheel and
our private upload; with no arguments it finds them under /kaggle/input and writes /kaggle/working/compare.json.
Comparisons (README section 5 of the training code: not bit-exact by design, so contents are compared):
  fragnet  sets.pkl field by field; countsA.npz keys exact, counts max abs diff; stageA.npz keys exact, LLR max abs diff
           (+ llr on 5,000 random fragment records, as fitA's reload check); featB.npz column by column; stageB.txt:
           predictions of both boosters on the AUTHOR'S featB part V (and on ours): Pearson / Spearman, within-formula
           MRR of each (res_fragnet._mrr), difference with a bootstrap 95 % interval over groups (2,000 resamples,
           seed 0); rec_*.npy exact when present in the upload.
  derivation  prior_tables.pkl: glob, tf and env tables key by key (counts exact), meta shown; parity_fixture.pkl of
           the published dataset re-evaluated with OUR tables (fams.derivation.Priors, RDKit 2026.03.3).
  spec cache  sha256 of spec_{mz,it,off}.npy, split.parquet; spec_meta.parquet by DataFrame equality.
"""
import argparse, glob, hashlib, json, os, pickle, subprocess, sys, time

T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


def sha256(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(bs), b''):
            h.update(b)
    return h.hexdigest()


def find_dir(marker):
    hits = sorted(glob.glob(f'/kaggle/input/**/{marker}', recursive=True), key=len)
    return hits[0][:-len(marker)].rstrip('/') if hits else None


def cmp_sets(pub, ours):
    import numpy as np
    a = pickle.load(open(pub, 'rb')); b = pickle.load(open(ours, 'rb'))
    out = dict(n_pub=len(a), n_ours=len(b), parts_pub={}, parts_ours={})
    for s in a:
        out['parts_pub'][s['part']] = out['parts_pub'].get(s['part'], 0) + 1
    for s in b:
        out['parts_ours'][s['part']] = out['parts_ours'].get(s['part'], 0) + 1
    bad = {}
    for x, y in zip(a, b):
        for k in set(x) | set(y):
            if k not in x or k not in y or not np.array_equal(np.asarray(x[k]), np.asarray(y[k])):
                bad[k] = bad.get(k, 0) + 1
    out['field_mismatch_sets'] = bad
    out['identical'] = len(a) == len(b) and not bad
    return out


def cmp_npz(pub, ours, exact_prefix=('k_', '_k')):
    import numpy as np
    a = np.load(pub, allow_pickle=True); b = np.load(ours, allow_pickle=True)
    ka, kb = set(a.files), set(b.files)
    out = dict(only_pub=sorted(ka - kb), only_ours=sorted(kb - ka), arrays={})
    worst = 0.0; all_exact = not (ka ^ kb)
    for k in sorted(ka & kb):
        x, y = a[k], b[k]
        r = dict(shape_pub=list(x.shape), shape_ours=list(y.shape), dtype=str(x.dtype))
        if x.shape != y.shape:
            r['equal'] = False; all_exact = False
        elif x.dtype == object:
            r['equal'] = bool(repr(x.tolist()) == repr(y.tolist()))
        elif np.issubdtype(x.dtype, np.number) and not np.issubdtype(x.dtype, np.integer) and x.dtype != bool:
            d = np.abs(x.astype(np.float64) - y.astype(np.float64))
            r['equal'] = bool(np.array_equal(x, y)); r['max_abs_diff'] = float(d.max()) if d.size else 0.0
            sc = np.abs(x.astype(np.float64)).max() if x.size else 0.0
            r['max_abs_pub'] = float(sc); worst = max(worst, r['max_abs_diff'])
        else:
            r['equal'] = bool(np.array_equal(x, y))
            if not r['equal'] and x.size:
                r['n_diff'] = int((x != y).sum())
        all_exact &= r['equal']
        out['arrays'][k] = r
    out['all_exact'] = bool(all_exact); out['max_abs_diff_float'] = worst
    return out


def featB_detail(pub, ours, F):
    """Where the featB aggregates differ: per AGG column the rows and groups that differ, by part, and the share of rows
    whose values differ by at most 1 float32 ulp-level tolerance."""
    import numpy as np
    a = np.load(pub, allow_pickle=True); b = np.load(ours, allow_pickle=True)
    sets = a['set']; part = a['part']
    out = dict(rows=int(len(sets)))
    for cfg in ('agg_AH80', 'agg_A80'):
        x = a[cfg].astype(np.float64); y = b[cfg].astype(np.float64)
        d = np.abs(x - y); tol = 1e-5 * np.maximum(1.0, np.abs(x))
        rowbad = (d > tol).any(1)
        col = {nm: dict(n_rows=int((d[:, i] > tol[:, i]).sum()), max_abs=float(d[:, i].max()))
               for i, nm in enumerate(F.AGG)}
        g = np.unique(sets[rowbad])
        out[cfg] = dict(rows_differing=int(rowbad.sum()), groups_differing=int(len(g)),
                        groups_total=int(len(np.unique(sets))),
                        rows_differing_by_part={str(p): int((rowbad & (part == p)).sum()) for p in np.unique(part)},
                        columns=col)
    return out


def groups(sets):
    import numpy as np
    ch = np.r_[True, sets[1:] != sets[:-1]]
    st = np.flatnonzero(ch)
    return st, np.r_[st[1:], len(sets)]


def rr_per_group(score, y, same, st, en, mask):
    """Reciprocal rank of the truth among same-formula candidates per masked group (= res_fragnet._mrr terms)."""
    import numpy as np
    r = []
    for a_, b_ in zip(st, en):
        if not mask[a_]:
            continue
        m = same[a_:b_]; sc = score[a_:b_][m]; yy = y[a_:b_][m]
        t = sc[yy > 0][0]; o = sc[yy == 0]
        r.append(1.0 / (1 + (o > t).sum() + 0.5 * (o == t).sum()))
    return np.array(r)


def stageB_eval(F, lgb, featB, b_pub, b_ours, label):
    import numpy as np
    from scipy.stats import spearmanr, pearsonr
    z = dict(np.load(featB, allow_pickle=True))
    sets = z['set']; y = z['y']; same = z['same'].astype(bool); part = z['part']
    st, en = groups(sets)
    agg = z['agg_AH80'].astype(np.float64)
    X = np.zeros((len(y), len(F.BNAMES)), np.float32)
    for a_, b_ in zip(st, en):
        X[a_:b_] = F.stageB_features(agg[a_:b_])
    V = part == 'V'
    p1 = b_pub.predict(X, num_threads=4); p2 = b_ours.predict(X, num_threads=4)
    r1 = rr_per_group(p1, y, same, st, en, V); r2 = rr_per_group(p2, y, same, st, en, V)
    rng = np.random.default_rng(0); n = len(r1)
    boot = np.array([(r2[ix] - r1[ix]).mean() for ix in (rng.integers(0, n, n) for _ in range(2000))])
    sp_g = []
    for a_, b_ in zip(st, en):
        if V[a_] and b_ - a_ > 2:
            s = spearmanr(p1[a_:b_], p2[a_:b_]).correlation
            if np.isfinite(s):
                sp_g.append(s)
    raw = agg[:, F.AGG.index('pk')] + 0.02 * agg[:, F.AGG.index('fc_u')]
    return dict(featB=label, v_groups=int(n), v_rows=int(V.sum()),
                pearson_V=float(pearsonr(p1[V], p2[V])[0]), spearman_V=float(spearmanr(p1[V], p2[V]).correlation),
                spearman_within_group_mean=float(np.mean(sp_g)), spearman_within_group_min=float(np.min(sp_g)),
                mrr_pub=float(r1.mean()), mrr_ours=float(r2.mean()), mrr_diff=float(r2.mean() - r1.mean()),
                mrr_diff_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                mrr_stageA_pk_fcu=float(rr_per_group(raw, y, same, st, en, V).mean()),
                top1_agree=float(np.mean([np.argmax(p1[a_:b_]) == np.argmax(p2[a_:b_]) for a_, b_ in zip(st, en) if V[a_]])))


def cmp_fragnet(pub, ours, code):
    import numpy as np
    out = {}
    for f in sorted(os.listdir(pub)):
        o = os.path.join(ours, f)
        out.setdefault('sha256', {})[f] = dict(pub=sha256(os.path.join(pub, f)), ours=sha256(o) if os.path.exists(o) else None)
    log('fragnet: sets'); out['sets'] = cmp_sets(f'{pub}/sets.pkl', f'{ours}/sets.pkl')
    log('fragnet: countsA'); out['countsA'] = cmp_npz(f'{pub}/countsA.npz', f'{ours}/countsA.npz')
    log('fragnet: stageA'); out['stageA'] = cmp_npz(f'{pub}/stageA.npz', f'{ours}/stageA.npz')
    sys.path[:0] = [code, os.path.join(code, 'fe_v4'), os.path.join(code, 'fe_v4', 'fams')]
    import fragnet as F
    import lightgbm as lgb
    ma, mb = F.StageA(f'{pub}/stageA.npz'), F.StageA(f'{ours}/stageA.npz')
    rng = np.random.default_rng(0)
    fd = {k: rng.integers(0, F.CARD[k], 5000) for k in F.CARD}
    fd['c2'][:2500] = 0
    la, lb = ma.llr(fd), mb.llr(fd)
    out['stageA']['llr_random5000_max_abs_diff'] = float(np.abs(la - lb).max())
    out['stageA']['llr_random5000_max_abs_pub'] = float(np.abs(la).max())
    log('fragnet: featB'); out['featB'] = cmp_npz(f'{pub}/featB.npz', f'{ours}/featB.npz')
    out['featB_detail'] = featB_detail(f'{pub}/featB.npz', f'{ours}/featB.npz', F)
    log('fragnet: stageB')
    bp = lgb.Booster(model_file=f'{pub}/stageB.txt'); bo = lgb.Booster(model_file=f'{ours}/stageB.txt')
    out['stageB'] = dict(lightgbm=lgb.__version__, trees_pub=bp.num_trees(), trees_ours=bo.num_trees(),
                         features_equal=bp.feature_name() == bo.feature_name(),
                         eval_on_author_partV=stageB_eval(F, lgb, f'{pub}/featB.npz', bp, bo, 'author'),
                         eval_on_our_partV=stageB_eval(F, lgb, f'{ours}/featB.npz', bp, bo, 'ours'))
    rec = {}
    for nm in ('ok', 'aoff', 'atom', 'boff', 'bond'):
        o = f'{ours}/rec_{nm}.npy'
        if os.path.exists(o):
            x, y = np.load(f'{pub}/rec_{nm}.npy'), np.load(o)
            rec[nm] = dict(equal=bool(x.shape == y.shape and np.array_equal(x, y)), dtype_pub=str(x.dtype),
                           dtype_ours=str(y.dtype), values_equal=bool(x.shape == y.shape and (x.astype(np.int64) == y.astype(np.int64)).all()))
    out['rec'] = rec or 'not uploaded (compared by sha256 against MANIFEST.json locally)'
    return out


def cmp_tables(pub, ours):
    a = pickle.load(open(pub, 'rb')); b = pickle.load(open(ours, 'rb'))
    out = dict(meta_pub=a.get('meta'), meta_ours=b.get('meta'), glob_pub=a['glob'], glob_ours=b['glob'],
               glob_equal=a['glob'] == b['glob'])
    def d(x, y):
        kx, ky = set(x), set(y)
        com = kx & ky
        return dict(n_pub=len(x), n_ours=len(y), only_pub=len(kx - ky), only_ours=len(ky - kx),
                    value_mismatch=sum(x[k] != y[k] for k in com),
                    max_abs_count_diff=max([max(abs(x[k][0] - y[k][0]), abs(x[k][1] - y[k][1])) for k in com] or [0.0]))
    out['tf'] = d(a['tf'], b['tf'])
    out['env'] = {str(r): d(a['env'][r], b['env'][r]) for r in (1, 2, 3)}
    out['tables_identical'] = bool(out['glob_equal'] and all(v['only_pub'] == v['only_ours'] == v['value_mismatch'] == 0
                                                              for v in [out['tf']] + list(out['env'].values())))
    return out


def fixture_check(code, fixture, tables_ours, tables_pub):
    sys.path[:0] = [code, os.path.join(code, 'fe_v4')]
    from fams import derivation as D
    import rdkit
    fx = pickle.load(open(fixture, 'rb'))
    res = dict(rdkit=rdkit.__version__, fixture_rdkit=fx.get('rdkit'), cases=len(fx['cases']))
    for nm, path in (('ours', tables_ours), ('pub', tables_pub)):
        pr = D.Priors(path); bad = 0
        for (psmi, combo, prod), fm, gm in fx['cases']:
            g = pr.group(psmi, combo)
            if pr.features(psmi, prod, combo) != fm or {k: dict(v) for k, v in g.items()} != gm:
                bad += 1
        res[f'mismatch_{nm}'] = bad
    return res


def cmp_spec(spec, ours):
    import pandas as pd
    out = {}
    for f in ('spec_mz.npy', 'spec_it.npy', 'spec_off.npy', 'split.parquet', 'spec_meta.parquet'):
        out[f] = dict(sha256_author=sha256(os.path.join(spec, f)))
    if os.path.exists(os.path.join(ours, 'split.parquet')):
        x = pd.read_parquet(os.path.join(spec, 'split.parquet')); y = pd.read_parquet(os.path.join(ours, 'split.parquet'))
        out['split.parquet'].update(sha256_ours=sha256(os.path.join(ours, 'split.parquet')), frame_equal=bool(x.equals(y)),
                                    columns_pub=list(x.columns), columns_ours=list(y.columns), shape=list(x.shape),
                                    fold_counts_pub=x.fold.value_counts().to_dict(), fold_counts_ours=y.fold.value_counts().to_dict(),
                                    values_equal_sorted=bool(x.sort_values('sid').reset_index(drop=True).astype(str).equals(
                                        y.sort_values('sid').reset_index(drop=True).astype(str))))
    a = pd.read_parquet(os.path.join(spec, 'spec_meta.parquet')); b = pd.read_parquet(os.path.join(ours, 'spec_meta.parquet'))
    out['spec_meta.parquet'].update(sha256_ours=sha256(os.path.join(ours, 'spec_meta.parquet')), frame_equal=bool(a.equals(b)),
                                    columns_equal=list(a.columns) == list(b.columns), dtypes_equal=bool((a.dtypes == b.dtypes).all()),
                                    shape=list(a.shape))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pub'); ap.add_argument('--ours'); ap.add_argument('--spec'); ap.add_argument('--out')
    a = ap.parse_args()
    kag = os.path.isdir('/kaggle/input')
    if kag:
        tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
        whl = [w for w in glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True) if tag in w]
        r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)
        log('rdkit wheel', whl[:1], r.returncode)
    pub = a.pub or find_dir('code/fe_v4/res/fragnet/stageB.txt')
    ours = a.ours or find_dir('e1res_upload.json')
    spec = a.spec or find_dir('cache/spec_meta.parquet')
    spec = os.path.join(spec, 'cache') if spec and os.path.isdir(os.path.join(spec, 'cache')) else spec
    outp = a.out or '/kaggle/working/compare.json'
    log('pub', pub, 'ours', ours, 'spec', spec)
    code = os.path.join(pub, 'code'); res = os.path.join(code, 'fe_v4', 'res')
    R = dict(inputs=dict(pub=pub, ours=ours, spec=spec), upload=json.load(open(os.path.join(ours, 'e1res_upload.json'))))
    R['fragnet'] = cmp_fragnet(os.path.join(res, 'fragnet'), os.path.join(ours, 'fragnet'), code)
    json.dump(R, open(outp, 'w'), indent=1, default=str)
    log('derivation')
    R['derivation'] = dict(sha256=dict(pub=sha256(f'{res}/derivation/prior_tables.pkl'),
                                       ours=sha256(f'{ours}/derivation/prior_tables.pkl')),
                           tables=cmp_tables(f'{res}/derivation/prior_tables.pkl', f'{ours}/derivation/prior_tables.pkl'))
    try:
        R['derivation']['fixture'] = fixture_check(code, f'{res}/derivation/parity_fixture.pkl',
                                                   f'{ours}/derivation/prior_tables.pkl', f'{res}/derivation/prior_tables.pkl')
    except Exception as e:  # recorded, not hidden
        R['derivation']['fixture'] = dict(error=repr(e))
    if spec and os.path.exists(os.path.join(ours, 'spec_meta.parquet')):
        log('spec cache'); R['spec_cache'] = cmp_spec(spec, ours)
    R['wall_s'] = round(time.time() - T0, 1)
    json.dump(R, open(outp, 'w'), indent=1, default=str)
    log('wrote', outp)


if __name__ == '__main__':
    main()
