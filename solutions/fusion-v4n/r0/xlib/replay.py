"""Offline replay of the external-library promotion step on the two R0a validation runs on disk (no GPU): paired MRR@25, promotions right / wrong, rank-1 changes, and the adoption rule of the 2026-11-06 decision.

usage: python -I solutions/fusion-v4n/r0/xlib/replay.py [--rule outside|overlay] [--runs data/r0/kernel-out/val/r0a-val data/r0/kernel-out/val/r0a-pc-val]
           [--compact data/r0/xlib/compact] [--work <scratch dir for the rebuilt train copy>] [--out data/r0/xlib/replay]

Per run (its val_dump.tar.gz extracted to <run>/x/; read as data, nothing imported from it):
  validation set   <run>/x/val_set/{test.parquet, val_labels.csv, VAL_SET.json}
  final list       <run>/x/lists/final_midx.csv (the chain's submitted list)
  chain lib match  <run>/x/neural_candidate_features.parquet: per molecule the maximum of library_max, the LIB_MAX
                   the MIDX layer's gate reads (the chain's own value, not a stand-in)
  train copy       not in the dump (the kernel deletes it). Rebuilt here with r0/val_set.py build_val_set from the
                   same train.parquet and train_structs.parquet with the run's n, seed and max_spec; accepted only if
                   its val_labels.csv has the sha256 and its counts and ids the values the run's VAL_SET.json records
                   and its test spectra equal the dumped ones value by value (the parquet bytes depend on the pyarrow
                   version). The run's train keys are the metric keys of the copy's normalized_smiles
                   (promote.xlib_train_keys, the step's own function); every purged answer must be absent from them.
                   Kept answers whose train rows all became test spectra have no train row left; they are counted.
The step is promote.py's code, the same the notebook cell runs (xlib_load, xlib_search, xlib_promote) at strict
(0.96 / 8) and primary (0.87 / 6), chain gate 0.87. MRR@25 per molecule with tools/metric.py (RDKit 2026.03.3);
paired bootstrap of the mean difference over molecules, 2,000 resamples, numpy RandomState(0), 2.5 / 97.5 percentiles.
Adoption (decision text, applied literally): strict is adopted if wrong promotions on kept molecules are at most 1 % in
both runs and the gain's 95 % lower bound is above 0 in at least one; primary is recorded, not adopted.
Output: <out>/REPLAY.json and a printed table.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
R0 = os.path.dirname(HERE)
SOL = os.path.dirname(R0)
REPO = os.path.dirname(os.path.dirname(SOL))
sys.path.insert(0, HERE)
import promote as PR  # noqa: E402

BOOT_N, BOOT_SEED = 2000, 0
KEPT_WRONG_MAX = 0.01


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def bootstrap(diff, n=BOOT_N, seed=BOOT_SEED):
    import numpy as np
    diff = np.asarray(diff, dtype=float)
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def train_copy(run_dir, vs, work, train, structs):
    """Path of the rebuilt train copy of a run, checked against the run's VAL_SET.json hashes (cached in work/)."""
    val_set = _load('_r0_val_set', os.path.join(R0, 'val_set.py'))
    d = os.path.join(work, f'n{vs["n"]}-s{vs["seed"]}-m{vs["max_spec"]}')
    rec_p = os.path.join(d, 'VAL_SET.json')
    if not os.path.isfile(rec_p):
        val_set.build_val_set(train, structs, d, n=vs['n'], seed=vs['seed'], max_spec=vs['max_spec'])
    rec = json.load(open(rec_p))
    for k in ('labels_sha256', 'train_rows_in', 'train_rows_out', 'train_rows_purged', 'purged_inchikey14', 'spectra',
              'groups', 'ids'):
        if rec[k] != vs[k]:
            raise SystemExit(f'{run_dir}: rebuilt validation set differs from the run in {k}: {rec[k]} != {vs[k]}')
    if sha256(os.path.join(run_dir, 'x', 'val_set', 'test.parquet')) != vs['test_sha256']:
        raise SystemExit(f'{run_dir}: dumped test.parquet does not have the sha256 its VAL_SET.json records')
    # the parquet bytes depend on the pyarrow version (Kaggle's differs from ours): the test spectra are compared by value
    import numpy as np
    import pandas as pd
    a = pd.read_parquet(os.path.join(d, 'test.parquet'))
    b = pd.read_parquet(os.path.join(run_dir, 'x', 'val_set', 'test.parquet'))
    same = list(a.columns) == list(b.columns) and len(a) == len(b) and all(
        all(np.array_equal(np.asarray(u), np.asarray(v)) if isinstance(u, (list, np.ndarray)) else (u == v or (u != u and v != v))
            for u, v in zip(a[c], b[c])) for c in a.columns)
    if not same:
        raise SystemExit(f'{run_dir}: rebuilt test spectra differ from the dumped ones')
    rec['test_equal_by_value'] = True
    return os.path.join(d, 'train.parquet'), rec


def replay_run(run_dir, compact, work, train, structs, metric):
    import numpy as np
    import pandas as pd
    t0 = time.time()
    x = os.path.join(run_dir, 'x')
    vs = json.load(open(os.path.join(x, 'val_set', 'VAL_SET.json')))
    labels = pd.read_csv(os.path.join(x, 'val_set', 'val_labels.csv'), dtype=str, keep_default_na=False)
    copy_path, rec = train_copy(run_dir, vs, work, train, structs)
    key_fn = metric.ik14
    lib, smiles_of_key, info = PR.xlib_load(os.path.join(compact, 'xlib_compact.parquet'),
                                            os.path.join(compact, 'train_keys.parquet'), copy_path, key_fn)
    # the run's train keys again, for the purged / kept check
    import pyarrow.parquet as pq
    tk = pd.read_parquet(os.path.join(compact, 'train_keys.parquet'))
    tkeys, _ = PR.xlib_train_keys(pq.read_table(copy_path, columns=['normalized_smiles']).column(0).unique().to_pylist(),
                                  dict(zip(tk.normalized_smiles, tk.key)), key_fn)
    labels['answer_key'] = [key_fn(s) for s in labels.smiles]
    cls = dict(zip(labels.molecule_id, labels.val_class))
    purged = labels[labels.val_class == 'purged']
    kept = labels[labels.val_class == 'kept']
    check = dict(purged_answers_in_train_copy=int(purged.answer_key.isin(tkeys).sum()), purged=len(purged),
                 kept_answers_in_train_copy=int(kept.answer_key.isin(tkeys).sum()), kept=len(kept))
    if check['purged_answers_in_train_copy'] != 0:
        raise SystemExit(f'{run_dir}: train copy check failed {check}')
    # a kept molecule whose train rows were all taken as its test spectra (at most max_spec rows in train) has no train
    # row left: in that run it is not a train structure. Counted apart; the adoption rule still counts all kept molecules.
    kept_absent = set(kept.molecule_id[~kept.answer_key.isin(tkeys)])
    check['kept_answers_without_train_row'] = len(kept_absent)
    full_lib = pd.read_parquet(os.path.join(compact, 'xlib_compact.parquet'), columns=['key'])
    lib_keys = set(full_lib.key)
    outside = set(lib.key)
    check.update(purged_answers_in_library=int(purged.answer_key.isin(lib_keys).sum()),
                 purged_answers_searchable=int(purged.answer_key.isin(outside).sum()),
                 kept_answers_in_library=int(kept.answer_key.isin(lib_keys).sum()),
                 kept_answers_searchable=int(kept.answer_key.isin(outside).sum()))
    q = pd.read_parquet(os.path.join(x, 'val_set', 'test.parquet'),
                        columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    q['molecule_id'] = q.molecule_id.astype(str)
    nf = pd.read_parquet(os.path.join(x, 'neural_candidate_features.parquet'), columns=['molecule_id', 'library_max'])
    lib_max = {str(m): float(v) for m, v in nf.groupby('molecule_id', sort=False).library_max.max().items()}
    fin = pd.read_csv(os.path.join(x, 'lists', 'final_midx.csv'), dtype=str, keep_default_na=False)
    lists = {m: [s for s in v.split(';') if s] for m, v in zip(fin.molecule_id, fin.smiles)}
    sol = labels[['molecule_id', 'smiles']]
    rr0 = metric.per_molecule_rr(sol, fin)
    ids = list(rr0.index)
    out = dict(run=os.path.relpath(run_dir, REPO), kernel=json.load(open(os.path.join(run_dir, 'val_summary.json')))['kernel'],
               train_copy=dict(rebuilt_from=os.path.relpath(train, REPO) if train.startswith(REPO) else train,
                               rows=rec['train_rows_out'], purged_rows=rec['train_rows_purged'],
                               labels_sha256_matches=True, test_spectra_equal_by_value=rec['test_equal_by_value'],
                               test_parquet_bytes_note='the rebuilt test.parquet has other bytes (pyarrow version), the same values',
                               **check),
               library=info, lib_match_source='chain: max library_max per molecule in neural_candidate_features.parquet (LIB_MAX of the MIDX layer)',
               lib_match_molecules=len(lib_max), lib_below_gate=int(sum(lib_max.get(m, 0.0) < PR.XLIB_CHAIN_GATE for m in ids)),
               mrr_before=round(float(rr0.mean()), 6), modes={})
    for mode, (t, k) in PR.XLIB_THRESHOLDS.items():
        ts = time.time()
        props = PR.xlib_search(q, lib, k)
        new, recs = PR.xlib_promote(lists, props, lib_max, t, PR.XLIB_CHAIN_GATE, key_fn, smiles_of_key)
        sub = pd.DataFrame({'molecule_id': fin.molecule_id, 'smiles': [';'.join(new[m]) for m in fin.molecule_id]})
        rr1 = metric.per_molecule_rr(sol, sub)
        diff = (rr1 - rr0).reindex(ids).to_numpy()
        lo, hi = bootstrap(diff)
        akey = dict(zip(labels.molecule_id, labels.answer_key))
        for r in recs:
            r['right'] = r['key'] == akey[r['molecule_id']]
            r['val_class'] = cls[r['molecule_id']]
            r['kept_without_train_row'] = r['molecule_id'] in kept_absent
            row = lib.iloc[r.pop('row')]
            r.update(source=row['source'], record_id=row['record_id'])
        prom = pd.DataFrame(recs, columns=['molecule_id', 'key', 'right', 'val_class', 'kept_without_train_row', 'action',
                                           'score', 'n', 'lib'])
        kab = prom[prom.kept_without_train_row.astype(bool)]
        g = {c: prom[prom.val_class == c] for c in ('purged', 'kept')}
        r0_1 = (rr0 == 1.0).reindex(ids).to_numpy(); r1_1 = (rr1 == 1.0).reindex(ids).to_numpy()
        top1_changed = int(sum(new[m][0] != lists[m][0] for m in ids))
        by_class = {}
        for c in ('purged', 'kept'):
            sel = [m for m in ids if cls[m] == c]
            by_class[c] = dict(mrr_before=round(float(rr0[sel].mean()), 6), mrr_after=round(float(rr1[sel].mean()), 6))
        res = dict(threshold=t, min_peaks=k, molecules_with_proposal=len(props),
                   proposals_above_threshold=int(sum(p['score'] >= t for p in props.values())),
                   promotions=len(recs), lists_changed=int(sum(new[m] != lists[m] for m in ids)),
                   right_purged=int(g['purged'].right.sum()), wrong_purged=int((~g['purged'].right.astype(bool)).sum()),
                   right_kept=int(g['kept'].right.sum()), wrong_kept=int((~g['kept'].right.astype(bool)).sum()),
                   wrong_kept_share=round(float((~g['kept'].right.astype(bool)).sum()) / len(kept), 4),
                   kept_without_train_row_right_wrong=[int(kab.right.sum()), int((~kab.right.astype(bool)).sum())],
                   rank1_changed=top1_changed, rank1_wins=int((r1_1 & ~r0_1).sum()), rank1_losses=int((r0_1 & ~r1_1).sum()),
                   mrr_before=round(float(rr0.mean()), 6), mrr_after=round(float(rr1.mean()), 6),
                   gain=round(float(diff.mean()), 6), ci95=[round(lo, 6), round(hi, 6)], by_class=by_class,
                   seconds=round(time.time() - ts, 1), records=recs)
        out['modes'][mode] = res
    out['seconds'] = round(time.time() - t0, 1)
    return out


def replay_overlay_run(run_dir, raw_path, metric, sources='default'):
    """The in-train overlay (overlay.py, the same functions the notebook cell runs) on one R0a validation run: paired
    MRR@25 against the run's final list, by validation class and by whether the answer is in the searched library at
    all. Needs no train copy: the rule searches every library structure. sources: 'default' (overlay.OVERLAY_SOURCES),
    None (every source) or a tuple."""
    import numpy as np
    import pandas as pd
    t0 = time.time()
    import overlay as OV
    x = os.path.join(run_dir, 'x')
    labels = pd.read_csv(os.path.join(x, 'val_set', 'val_labels.csv'), dtype=str, keep_default_na=False)
    key_fn = metric.ik14
    labels['answer_key'] = [key_fn(s) for s in labels.smiles]
    cls = dict(zip(labels.molecule_id, labels.val_class))
    lib, refs, smiles_of_key, info = OV.overlay_load(raw_path, OV.OVERLAY_SOURCES if sources == 'default' else sources)
    lib_keys = set(lib.key)
    in_lib = {m: k in lib_keys for m, k in zip(labels.molecule_id, labels.answer_key)}
    q = pd.read_parquet(os.path.join(x, 'val_set', 'test.parquet'),
                        columns=['molecule_id', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    q['molecule_id'] = q.molecule_id.astype(str)
    nf = pd.read_parquet(os.path.join(x, 'neural_candidate_features.parquet'), columns=['molecule_id', 'library_max'])
    lib_max = {str(m): float(v) for m, v in nf.groupby('molecule_id', sort=False).library_max.max().items()}
    fin = pd.read_csv(os.path.join(x, 'lists', 'final_midx.csv'), dtype=str, keep_default_na=False)
    lists = {m: [s for s in v.split(';') if s] for m, v in zip(fin.molecule_id, fin.smiles)}
    sol = labels[['molecule_id', 'smiles']]
    rr0 = metric.per_molecule_rr(sol, fin)
    ids = list(rr0.index)
    ts = time.time()
    props = OV.overlay_search(q, refs, OV.OVERLAY_K)
    search_s = round(time.time() - ts, 1)
    new, recs = PR.xlib_promote(lists, props, lib_max, OV.OVERLAY_T, OV.OVERLAY_GATE, key_fn, smiles_of_key)
    sub = pd.DataFrame({'molecule_id': fin.molecule_id, 'smiles': [';'.join(new[m]) for m in fin.molecule_id]})
    rr1 = metric.per_molecule_rr(sol, sub)
    diff = (rr1 - rr0).reindex(ids)
    akey = dict(zip(labels.molecule_id, labels.answer_key))
    qby = {m: g for m, g in q.groupby('molecule_id', sort=False)}
    for r in recs:
        m = r['molecule_id']
        row = lib.iloc[r.pop('row')]
        r.update(right=r['key'] == akey[m], val_class=cls[m], answer_in_library=in_lib[m], in_train=bool(row['in_train']),
                 source=row['source'], record_id=row['record_id'], rr_before=float(rr0[m]), rr_after=float(rr1[m]))
        # a verbatim copy of one of the molecule's query spectra in the library would make the replay a leak
        lm, li = np.asarray(row['mz'], float), np.asarray(row['intensity'], float)
        r['query_copy'] = any(len(lm) == len(np.asarray(a)) and np.allclose(np.sort(np.asarray(a, float)), np.sort(lm), atol=1e-3)
                              and np.allclose(np.sort(np.asarray(b, float) / max(np.max(b), 1e-12)), np.sort(li / max(li.max(), 1e-12)), atol=1e-3)
                              for a, b in zip(qby[m].ms2_mzs, qby[m].ms2_normalized_intensities))

    def cell(sel):
        sel = [m for m in sel if m in diff.index]
        if not sel:
            return dict(n=0)
        d = diff[sel].to_numpy()
        lo, hi = bootstrap(d)
        return dict(n=len(sel), mrr_before=round(float(rr0[sel].mean()), 6), mrr_after=round(float(rr1[sel].mean()), 6),
                    gain=round(float(d.mean()), 6), ci95=[round(lo, 6), round(hi, 6)],
                    better=int((d > 0).sum()), worse=int((d < 0).sum()))
    groups = {'all': ids,
              'kept': [m for m in ids if cls[m] == 'kept'],
              'purged': [m for m in ids if cls[m] == 'purged'],
              'kept, answer in library': [m for m in ids if cls[m] == 'kept' and in_lib[m]],
              'purged, answer in library': [m for m in ids if cls[m] == 'purged' and in_lib[m]],
              'answer in no library': [m for m in ids if not in_lib[m]]}
    r0_1 = (rr0 == 1.0).reindex(ids).to_numpy(); r1_1 = (rr1 == 1.0).reindex(ids).to_numpy()
    prom = pd.DataFrame(recs)
    return dict(run=os.path.relpath(run_dir, REPO), kernel=json.load(open(os.path.join(run_dir, 'val_summary.json')))['kernel'],
                library=info, rule=dict(threshold=OV.OVERLAY_T, min_peaks=OV.OVERLAY_K, chain_gate=OV.OVERLAY_GATE,
                                        tol=OV.OVERLAY_TOL, ppm=OV.OVERLAY_PPM, da=OV.OVERLAY_DA),
                lib_below_gate=int(sum(lib_max.get(m, 0.0) < OV.OVERLAY_GATE for m in ids)),
                molecules_with_proposal=len(props),
                proposals_above_threshold=int(sum(p['score'] >= OV.OVERLAY_T for p in props.values())),
                promotions=len(recs), lists_changed=int(sum(new[m] != lists[m] for m in ids)),
                right=int(prom.right.sum()) if len(prom) else 0, wrong=int((~prom.right.astype(bool)).sum()) if len(prom) else 0,
                promoted_in_train=int(prom.in_train.sum()) if len(prom) else 0,
                query_copies=int(prom.query_copy.sum()) if len(prom) else 0,
                rank1_wins=int((r1_1 & ~r0_1).sum()), rank1_losses=int((r0_1 & ~r1_1).sum()),
                groups={k: cell(v) for k, v in groups.items()}, search_seconds=search_s,
                seconds=round(time.time() - t0, 1), records=recs)


def main_overlay(a, metric):
    import rdkit
    raw = os.path.join(a.compact, 'xlib_raw.parquet')
    sources = 'default' if a.sources == 'default' else (None if a.sources == 'all' else tuple(a.sources.split(',')))
    runs = [replay_overlay_run(r, raw, metric, sources) for r in a.runs]
    res = dict(script='solutions/fusion-v4n/r0/xlib/replay.py --rule overlay', sources=a.sources, rdkit=rdkit.__version__,
               raw_sha256=sha256(raw), bootstrap=dict(n=BOOT_N, seed=BOOT_SEED), runs=runs)
    os.makedirs(a.out, exist_ok=True)
    name = 'REPLAY_OVERLAY.json' if a.sources == 'default' else f'REPLAY_OVERLAY.{a.sources.replace(",", "+")}.json'
    with open(os.path.join(a.out, name), 'w') as f:
        json.dump(res, f, indent=1, default=str)
    for r in runs:
        name = os.path.basename(r['run'])
        print(f'{name}: proposals {r["molecules_with_proposal"]}, above threshold {r["proposals_above_threshold"]}, '
              f'below the chain gate {r["lib_below_gate"]}, promotions {r["promotions"]} (right {r["right"]}, wrong '
              f'{r["wrong"]}, in train {r["promoted_in_train"]}, query copies {r["query_copies"]}), lists changed '
              f'{r["lists_changed"]}, rank 1 +{r["rank1_wins"]}/-{r["rank1_losses"]}, search {r["search_seconds"]} s')
        for g, c in r['groups'].items():
            if c['n']:
                print(f'  {g:<28} n {c["n"]:>3}  {c["mrr_before"]:.4f} -> {c["mrr_after"]:.4f}  {c["gain"]:+.4f} '
                      f'[{c["ci95"][0]:+.4f}, {c["ci95"][1]:+.4f}]  {c["better"]}/{c["worse"]}')
    return 0


def adoption(runs):
    """The decision's rule for strict, literally: wrong promotions on kept molecules <= 1 % in both runs, and the gain's
    95 % lower bound > 0 in at least one."""
    s = [r['modes']['strict'] for r in runs]
    c1 = all(x['wrong_kept_share'] <= KEPT_WRONG_MAX for x in s)
    c2 = any(x['ci95'][0] > 0 for x in s)
    return dict(condition_wrong_kept_at_most_1pct_both_runs=dict(passed=c1, values=[x['wrong_kept_share'] for x in s]),
                condition_lower_bound_above_0_in_one_run=dict(passed=c2, values=[x['ci95'][0] for x in s]),
                strict_adopted=bool(c1 and c2),
                primary='recorded, not adopted (decision: only a later written decision can adopt it)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    data = os.environ.get('CASMI_DATA', os.path.join(REPO, 'data'))
    ap.add_argument('--runs', nargs='+', default=[os.path.join(data, 'r0', 'kernel-out', 'val', r) for r in ('r0a-val', 'r0a-pc-val')])
    ap.add_argument('--compact', default=os.path.join(data, 'r0', 'xlib', 'compact'))
    ap.add_argument('--train', default=os.path.join(data, 'raw', 'train.parquet'))
    ap.add_argument('--structs', default=os.path.join(data, 'input', 'datasets', 'ahmedberatozer', 'casmi26-v2-pool', 'train_structs.parquet'))
    ap.add_argument('--work', help='scratch folder for the rebuilt train copy (about 3 GB; not in the repo); --rule outside only')
    ap.add_argument('--out', default=os.path.join(data, 'r0', 'xlib', 'replay'))
    ap.add_argument('--sources', default='default', help="--rule overlay: 'default' (overlay.OVERLAY_SOURCES), 'all', or a comma list")
    ap.add_argument('--rule', choices=['outside', 'overlay'], default='outside',
                    help='outside: strict / primary on structures outside train (promote.py); overlay: the in-train overlay (overlay.py)')
    a = ap.parse_args(argv)
    metric = _load('_fusion_metric', os.path.join(SOL, 'tools', 'metric.py'))
    if a.rule == 'overlay':
        return main_overlay(a, metric)
    if not a.work:
        ap.error('--work is required with --rule outside')
    import rdkit
    runs = [replay_run(r, a.compact, a.work, a.train, a.structs, metric) for r in a.runs]
    res = dict(script='solutions/fusion-v4n/r0/xlib/replay.py', rdkit=rdkit.__version__,
               compact_build_sha256=sha256(os.path.join(a.compact, 'BUILD.json')),
               rule=dict(thresholds=PR.XLIB_THRESHOLDS, chain_gate=PR.XLIB_CHAIN_GATE, bootstrap=dict(n=BOOT_N, seed=BOOT_SEED)),
               runs=runs, adoption=adoption(runs))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'REPLAY.json'), 'w') as f:
        json.dump(res, f, indent=1, default=str)
    hdr = f'{"run":<12} {"mode":<8} {"prom":>4} {"chg":>4} {"R/W purged":>10} {"R/W kept":>8} {"r1 +/-":>7} {"MRR before":>10} {"after":>7} {"gain":>8} {"95% CI":>20}'
    print(hdr)
    for r in runs:
        name = os.path.basename(r['run'])
        for mode, x in r['modes'].items():
            print(f'{name:<12} {mode:<8} {x["promotions"]:>4} {x["lists_changed"]:>4} {x["right_purged"]:>4}/{x["wrong_purged"]:<5} '
                  f'{x["right_kept"]:>3}/{x["wrong_kept"]:<4} {x["rank1_wins"]:>3}/{x["rank1_losses"]:<3} {x["mrr_before"]:>10.4f} '
                  f'{x["mrr_after"]:>7.4f} {x["gain"]:>+8.4f} [{x["ci95"][0]:+.4f}, {x["ci95"][1]:+.4f}]')
        c = r['train_copy']
        print(f'  {name}: purged answers in the library {c["purged_answers_in_library"]}/{c["purged"]} (searchable '
              f'{c["purged_answers_searchable"]}); kept answers in the library {c["kept_answers_in_library"]}/{c["kept"]} '
              f'(searchable {c["kept_answers_searchable"]}, without a train row {c["kept_answers_without_train_row"]}); outside-train library {r["library"]["outside_structures"]} '
              f'structures / {r["library"]["outside_spectra"]} spectra; lib match: {r["lib_match_source"]}; '
              f'molecules below the gate {r["lib_below_gate"]}; {r["seconds"]} s')
    ad = res['adoption']
    for k, v in ad.items():
        if isinstance(v, dict):
            print(f'{k}: {"PASS" if v["passed"] else "FAIL"} {v["values"]}')
    print(f'strict adopted: {ad["strict_adopted"]}; primary: {ad["primary"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
