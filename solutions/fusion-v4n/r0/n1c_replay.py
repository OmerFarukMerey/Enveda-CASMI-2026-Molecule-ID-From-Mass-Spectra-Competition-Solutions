"""Offline replay of the N-1c network rerank on the R0a validation runs on disk (no GPU): N-1c then the in-train overlay against the overlay alone, paired MRR@25, rank-1 wins and losses, and the pre-registered adoption rule.

usage: .venv/bin/python -I solutions/fusion-v4n/r0/n1c_replay.py [--runs data/r0/kernel-out/val/r0a-val data/r0/kernel-out/val/r0a-pc-val]
           [--lams 0.25 0.35] [--raw data/r0/xlib/compact/xlib_raw.parquet] [--out data/r0/n1c/replay]

Per run (its val_dump.tar.gz extracted to <run>/x/): the final list (lists/final_midx.csv), the test spectra
(val_set/test.parquet), the chain's library match (max library_max per molecule in neural_candidate_features.parquet,
the MIDX layer's LIB_MAX) and the answers (val_set/val_labels.csv). Arm A = n1c.n1c_rerank at LAM, then the overlay
(r0/xlib/overlay.py with promote.xlib_promote, the notebook's functions); arm B = the overlay alone, i.e. R0a-xov's
chain. MRR@25 per molecule with tools/metric.py (RDKit 2026.03.3); paired bootstrap, 2,000 resamples, RandomState(0).
Adoption (EXPERIMENTS.md, 2026-11-16, pre-registered, LAM 0.25 only): mean A - B >= 0 in both runs, rank-1 wins >=
losses in both runs, and no validation class with its 95 % interval entirely below 0.
Output: <out>/REPLAY.json and a printed table.
"""
import argparse
import importlib.util
import json
import os
import sys
import time

R0 = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(R0)
REPO = os.path.dirname(os.path.dirname(SOL))
sys.path.insert(0, R0)
sys.path.insert(0, os.path.join(R0, 'xlib'))
import n1c as N1  # noqa: E402
import overlay as OV  # noqa: E402
import promote as PR  # noqa: E402
import replay as RP  # noqa: E402  (bootstrap)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def overlay_lists(lists, q, refs, lib_max, key_fn, smiles_of_key):
    props = OV.overlay_search(q, refs, OV.OVERLAY_K)
    new, _ = PR.xlib_promote(lists, props, lib_max, OV.OVERLAY_T, OV.OVERLAY_GATE, key_fn, smiles_of_key)
    return new


def replay_run(run_dir, lams, ov, metric):
    import numpy as np
    import pandas as pd
    t0 = time.time()
    x = os.path.join(run_dir, 'x')
    labels = pd.read_csv(os.path.join(x, 'val_set', 'val_labels.csv'), dtype=str, keep_default_na=False)
    cls = dict(zip(labels.molecule_id, labels.val_class))
    test = pd.read_parquet(os.path.join(x, 'val_set', 'test.parquet'))
    q = test[['molecule_id', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']].copy()
    q['molecule_id'] = q.molecule_id.astype(str)
    nf = pd.read_parquet(os.path.join(x, 'neural_candidate_features.parquet'), columns=['molecule_id', 'library_max'])
    lib_max = {str(m): float(v) for m, v in nf.groupby('molecule_id', sort=False).library_max.max().items()}
    fin = pd.read_csv(os.path.join(x, 'lists', 'final_midx.csv'), dtype=str, keep_default_na=False)
    lists = {str(m): [s for s in v.split(';') if s] for m, v in zip(fin.molecule_id, fin.smiles)}
    lib, refs, smiles_of_key, info = ov
    key_fn = metric.ik14
    sol = labels[['molecule_id', 'smiles']]

    def rr(ls):
        sub = pd.DataFrame({'molecule_id': fin.molecule_id, 'smiles': [';'.join(ls[str(m)]) for m in fin.molecule_id]})
        return metric.per_molecule_rr(sol, sub)
    ts = time.time()
    spectra = N1.n1c_spectra(test[test.molecule_id.astype(str).isin(set(lists))])
    edges = N1.n1c_edges(spectra)
    net_s = round(time.time() - ts, 1)
    base_ov = overlay_lists(lists, q, refs, lib_max, key_fn, smiles_of_key)
    rr_b = rr(base_ov)
    ids = list(rr_b.index)
    fp_fn, sim_fn = N1.n1c_fingerprints()
    out = dict(run=os.path.relpath(run_dir, REPO), molecules=len(lists), with_spectra=len(spectra),
               with_neighbours=len(edges), edges=sum(len(v) for v in edges.values()) // 2, network_seconds=net_s,
               neighbours_by_class={c: int(sum(1 for m in edges if cls.get(m) == c)) for c in ('kept', 'purged')},
               mrr_overlay_alone=round(float(rr_b.mean()), 6), lams={})
    for lam in lams:
        new, changed, top1 = N1.n1c_rerank(lists, edges, lam, fp_fn, sim_fn)
        rr_n = rr(new)                                   # N-1c alone, against the final list
        rr_a = rr(overlay_lists(new, q, refs, lib_max, key_fn, smiles_of_key))
        rr_0 = rr(lists)
        d = (rr_a - rr_b).reindex(ids)
        lo, hi = RP.bootstrap(d.to_numpy())
        by = {}
        for c in ('kept', 'purged'):
            sel = [m for m in ids if cls[m] == c]
            dd = d[sel].to_numpy()
            l2, h2 = RP.bootstrap(dd)
            by[c] = dict(n=len(sel), gain=round(float(dd.mean()), 6), ci95=[round(l2, 6), round(h2, 6)],
                         better=int((dd > 0).sum()), worse=int((dd < 0).sum()))
        a1 = (rr_a == 1.0).reindex(ids).to_numpy(); b1 = (rr_b == 1.0).reindex(ids).to_numpy()
        dn = (rr_n - rr_0).reindex(ids)
        out['lams'][str(lam)] = dict(lists_changed=changed, top1_changed=top1,
                                     n1c_alone_gain=round(float(dn.mean()), 6),
                                     n1c_alone_better_worse=[int((dn > 0).sum()), int((dn < 0).sum())],
                                     gain=round(float(d.mean()), 6), ci95=[round(lo, 6), round(hi, 6)],
                                     better=int((d > 0).sum()), worse=int((d < 0).sum()),
                                     rank1_wins=int((a1 & ~b1).sum()), rank1_losses=int((b1 & ~a1).sum()),
                                     by_class=by)
    out['seconds'] = round(time.time() - t0, 1)
    return out


def adoption(runs, lam='0.25'):
    xs = [r['lams'][lam] for r in runs]
    c1 = all(x['gain'] >= 0 for x in xs)
    c2 = all(x['rank1_wins'] >= x['rank1_losses'] for x in xs)
    c3 = all(c['ci95'][1] >= 0 for x in xs for c in x['by_class'].values())
    return dict(lam=float(lam), mean_not_below_0_both_runs=dict(passed=c1, values=[x['gain'] for x in xs]),
                rank1_wins_not_fewer_both_runs=dict(passed=c2, values=[[x['rank1_wins'], x['rank1_losses']] for x in xs]),
                no_class_clearly_worse=dict(passed=c3), adopted=bool(c1 and c2 and c3))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    data = os.environ.get('CASMI_DATA', os.path.join(REPO, 'data'))
    ap.add_argument('--runs', nargs='+', default=[os.path.join(data, 'r0', 'kernel-out', 'val', r) for r in ('r0a-val', 'r0a-pc-val')])
    ap.add_argument('--lams', nargs='+', type=float, default=[N1.N1C_LAM, 0.35])
    ap.add_argument('--raw', default=os.path.join(data, 'r0', 'xlib', 'compact', 'xlib_raw.parquet'))
    ap.add_argument('--out', default=os.path.join(data, 'r0', 'n1c', 'replay'))
    a = ap.parse_args(argv)
    metric = _load('_fusion_metric', os.path.join(SOL, 'tools', 'metric.py'))
    import rdkit
    ov = OV.overlay_load(a.raw)
    runs = [replay_run(r, a.lams, ov, metric) for r in a.runs]
    res = dict(script='solutions/fusion-v4n/r0/n1c_replay.py', rdkit=rdkit.__version__, raw_sha256=RP.sha256(a.raw),
               rule=dict(lam=N1.N1C_LAM, tau=N1.N1C_TAU, min_pairs=N1.N1C_MIN_PAIRS), runs=runs, adoption=adoption(runs))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'REPLAY.json'), 'w') as f:
        json.dump(res, f, indent=1)
    for r in runs:
        print(f"{os.path.basename(r['run'])}: {r['molecules']} molecules, {r['with_spectra']} with [M+H]+/[M-H]- spectra, "
              f"{r['with_neighbours']} with neighbours ({r['neighbours_by_class']}), {r['edges']} edges, network {r['network_seconds']} s; "
              f"overlay alone {r['mrr_overlay_alone']:.4f}")
        for lam, x in r['lams'].items():
            print(f"  LAM {lam}: lists changed {x['lists_changed']}, top1 changed {x['top1_changed']}; N-1c alone {x['n1c_alone_gain']:+.4f} "
                  f"{x['n1c_alone_better_worse']}; with overlay vs overlay alone {x['gain']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] "
                  f"{x['better']}/{x['worse']}, rank 1 +{x['rank1_wins']}/-{x['rank1_losses']}; "
                  + ', '.join(f"{c} {v['gain']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for c, v in x['by_class'].items()))
    ad = res['adoption']
    print('adoption (LAM 0.25):', {k: (v['passed'] if isinstance(v, dict) else v) for k, v in ad.items()})
    return 0


if __name__ == '__main__':
    sys.exit(main())
