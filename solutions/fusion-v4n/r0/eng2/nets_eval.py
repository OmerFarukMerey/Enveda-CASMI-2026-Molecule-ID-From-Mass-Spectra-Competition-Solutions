"""Acceptance comparison of two engine-2 network pairs (design 5.2 metrics 1-3): channel-only MRR@25, trainer validation, logit scale.

Directory A is the reference (e.g. the public casmi26-fp-models-v2 files), B the candidate (our pair R). Each directory
holds fp_*.pt files and is loaded with the runtime loader pv_fp.load_fp_models (a basename containing "merged" goes to
the merged group, everything else to the single group, as at run time).

Queries (both held out by both pairs: the published VAL structures of the legacy cache):
  np    all enveda-np-examples structures (split.pkl "forced"); query spectra = that structure's cache spectra in the
        enveda-np-examples library;
  extra --n_extra structures drawn with default_rng(--seed) from sorted(VAL - forced - --exclude); query library = the
        library of the structure's first cache spectrum (rule of cubres' hard_logits_* writers).
  At most --max_spec spectra per query (first by raw row). Spectra are the raw train.parquet peaks cut at precursor + 2.0
  and scaled to base peak 1, with parse_ce'd CE, as casmi_engine.compute_channels hands them to molecule_logits; except
  that a null CE (28 % of the validation spectra) becomes 25 eV, the trainers' convention, by default (--ce_null 25):
  the runtime passes NaN, which makes the single view's logits NaN; --ce_null nan reproduces that (NaN scores = miss).
Metric 1: rank of the truth by f.z (f = candidate's 6,930 pool bits, z = raw logits) among the legacy-pool rows within
  +-10 ppm of the truth's pool mass (truth included; candidates are distinct inchikey14, tautomer twins are not merged);
  RR@25 per query; views single (single nets, mean over spectra), merged (merged nets on merge_peaks of the spectra,
  median precursor, CE 25) and mean (their average = molecule_logits). Paired bootstrap of B - A over queries;
  pass = mean difference >= -0.02 and 95 % CI lower bound > -0.04.
Metric 2: the trainers' validation lines (hardneg-top1) from train.log files found in each directory, if any.
Metric 3: logit scale on the np queries, mean view: mean / std of raw - max(raw) over each candidate list (ranker column
  17; public rank_train.npz set A mean about -928), mean / std of z, and of raw / sqrt(nbits).

    python solutions/fusion-v4n/r0/eng2/nets_eval.py --a <public dir> --b <pair R dir> [--out report.json]
"""
import argparse
import glob
import importlib.util
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(SOL))
DATA = os.environ.get('CASMI_DATA', os.path.join(REPO, 'data'))
sys.path.insert(0, HERE)
import nets_export  # noqa: E402

PPM = 10.0
TOPK = 25
PASS_MEAN, PASS_LO = -0.02, -0.04


def load_pv_fp(path=None):
    if path is None:
        frozen = os.path.join(HERE, 'frozen', 'pv_fp.py')
        path = frozen if os.path.exists(frozen) else os.path.join(SOL, 'nb', 'embed', 'eng', 'pv_fp.py')
    spec = importlib.util.spec_from_file_location('pv_fp', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod, path


def parse_ce(v):
    """= casmi_engine.parse_ce (frozen engine 2): mean |CE|, 25 for an empty list, NaN for a null value."""
    try:
        a = np.abs(np.atleast_1d(np.asarray(v, float)))
        return float(a.mean()) if len(a) else 25.0
    except Exception:
        return 25.0


def rank_of_truth(scores, t):
    """1 + number of candidates scoring strictly higher, plus ties counted against the truth."""
    s = scores[t]
    if not np.isfinite(s):
        return int(len(scores) + 1)
    return int(1 + (scores > s).sum() + ((scores == s).sum() - 1))


def rr_at(rank, k=TOPK):
    return 1.0 / rank if rank <= k else 0.0


def paired_bootstrap(a, b, n_boot=2000, seed=0):
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    m = float(d.mean())
    return dict(n=int(len(d)), a=float(a.mean()), b=float(b.mean()), diff=m, ci95=[float(lo), float(hi)],
                pass_=bool(m >= PASS_MEAN and lo > PASS_LO))


def select_queries(keys, six, is_val, src, lib, val, forced, n_extra, seed, max_spec, exclude=()):
    """Returns {'np': [(key, rows)], 'extra': [(key, rows)]}; rows = raw train.parquet row indices (cache spectra only)."""
    order = np.argsort(src, kind='stable')
    by = {}
    for j in order:
        if is_val[j]:
            by.setdefault(int(six[j]), []).append(int(src[j]))
    k2s = {k: i for i, k in enumerate(keys)}
    out = {'np': [], 'extra': []}
    for k in sorted(forced):
        rows = [r for r in by.get(k2s.get(k, -1), []) if lib[r] == 'enveda-np-examples']
        if rows:
            out['np'].append((k, rows[:max_spec]))
    pool = np.array(sorted(set(val) - set(forced) - set(exclude)))
    pick = sorted(np.random.default_rng(seed).choice(pool, size=min(n_extra, len(pool)), replace=False).tolist()) if len(pool) else []
    for k in pick:
        rows = by.get(k2s.get(k, -1), [])
        if rows:
            l0 = lib[rows[0]]
            out['extra'].append((k, [r for r in rows if lib[r] == l0][:max_spec]))
    return out


class Pool:
    def __init__(self, cache):
        self.fp = np.load(os.path.join(cache, 'pool_fp.npy'), mmap_mode='r')
        self.mass = np.load(os.path.join(cache, 'pool_mass.npy'))
        pm = pickle.load(open(os.path.join(cache, 'pool_meta.pkl'), 'rb'))
        self.nbits = int(pm['nbits']); self.k2p = {k: i for i, k in enumerate(pm['keys'])}

    def window(self, p):
        m = self.mass[p]; tol = m * PPM / 1e6
        lo = int(np.searchsorted(self.mass, m - tol, 'left')); hi = int(np.searchsorted(self.mass, m + tol, 'right'))
        return lo, hi, np.unpackbits(np.asarray(self.fp[lo:hi]), axis=1)[:, :self.nbits].astype(np.float32)


def load_dir(pv_fp, d, device):
    paths = sorted(glob.glob(os.path.join(d, 'fp_*.pt')))
    if not paths:
        raise SystemExit(f'no fp_*.pt in {d}')
    single, merged, nbits = pv_fp.load_fp_models(paths, device)
    logs = sorted(glob.glob(os.path.join(d, '**', '*.log'), recursive=True))
    val = {os.path.relpath(p, d): {k: v for k, v in nets_export.parse_log(open(p).read().split('\n')).items() if k != 'val'} for p in logs}
    return dict(paths=[os.path.basename(p) for p in paths], single=single, merged=merged, nbits=nbits, trainer_val=val)


def query_inputs(rows, L, ce_col, ce_null=25.0):
    specs, prec, ad, ins, ce, mode = [], [], [], [], [], []
    for r in rows:
        a, b = int(L['off'][r]), int(L['off'][r + 1])
        mz = np.asarray(L['mz'][a:b], np.float32); it = np.asarray(L['in'][a:b], np.float32)
        p = float(L['meta']['precursor_mz'][r]); k = mz <= p + 2.0; mz, it = mz[k], it[k]
        specs.append((mz, it / it.max() if len(it) and it.max() > 0 else it))
        prec.append(p); ad.append(str(L['meta']['adduct'][r])); ins.append(str(L['meta']['instrument_type'][r]))
        c = parse_ce(ce_col[r]); ce.append(c if np.isfinite(c) else ce_null); mode.append(1.0 if str(L['meta']['ionization_mode'][r]) == 'positive' else -1.0)
    return specs, np.array(prec, np.float32), ad, ins, np.array(ce, np.float32), np.array(mode, np.float64)


def views(pv_fp, M, q, device):
    specs, prec, ad, ins, ce, mode = q
    out = {}
    if M['single']:
        out['single'] = pv_fp.molecule_logits((M['single'], [], device), specs, prec, ad, ins, ce, mode)
    if M['merged']:
        out['merged'] = pv_fp.molecule_logits(([], M['merged'], device), specs, prec, ad, ins, ce, mode)
    if 'single' in out and 'merged' in out and out['single'] is not None and out['merged'] is not None:
        out['mean'] = np.mean([out['single'], out['merged']], axis=0)      # = molecule_logits with both groups
    return out


def evaluate(a_dir, b_dir, cache, work, train, n_extra=500, seed=0, max_spec=8, exclude=(), n_boot=2000, device='cpu',
             pv_fp_path=None, n_np=None, ce_null=25.0, log=print):
    t0 = time.time()
    pv_fp, pv_path = load_pv_fp(pv_fp_path)
    A, B = load_dir(pv_fp, a_dir, device), load_dir(pv_fp, b_dir, device)
    P = Pool(cache)
    assert A['nbits'] == B['nbits'] == P.nbits, (A['nbits'], B['nbits'], P.nbits)
    keys = list(pickle.load(open(os.path.join(cache, 'up_train', 'fp_meta.pkl'), 'rb'))['keys'])
    sp = pickle.load(open(os.path.join(cache, 'ds', 'split.pkl'), 'rb'))
    z = np.load(os.path.join(cache, 'ds', 'spec.npz'))
    meta = pickle.load(open(os.path.join(work, 'data', 'lib_meta.pkl'), 'rb'))
    L = dict(off=np.load(os.path.join(work, 'data', 'lib_off.npy')), mz=np.load(os.path.join(work, 'data', 'lib_mz.npy'), mmap_mode='r'),
             **{'in': np.load(os.path.join(work, 'data', 'lib_in.npy'), mmap_mode='r')}, meta=meta)
    import pyarrow.parquet as pq
    ce_col = pq.read_table(train, columns=['collision_energy_ev']).column(0).to_pylist()
    Q = select_queries(keys, z['six'], z['is_val'], z['src'], meta['ingest_lib'], sp['VAL'], sp['forced'], n_extra, seed, max_spec, exclude)
    if n_np is not None:
        Q['np'] = Q['np'][:n_np]
    log(f"queries: np {len(Q['np'])}, extra {len(Q['extra'])} ({time.time() - t0:.0f}s)")
    res, scale, skipped, null_ce = {}, {'A': [], 'B': []}, 0, 0
    for qs, items in Q.items():
        for qi, (k, rows) in enumerate(items):
            p = P.k2p.get(k)
            if p is None:
                skipped += 1; continue
            lo, hi, F = P.window(p); t = p - lo
            q = query_inputs(rows, L, ce_col, ce_null)
            null_ce += any(not np.isfinite(parse_ce(ce_col[r])) for r in rows)
            for tag, M in (('A', A), ('B', B)):
                for v, zz in views(pv_fp, M, q, device).items():
                    if zz is None:
                        continue
                    raw = F @ zz.astype(np.float32)
                    res.setdefault((qs, v, tag), []).append((k, rr_at(rank_of_truth(raw, t)), rank_of_truth(raw, t), hi - lo))
                    if qs == 'np' and v == 'mean':
                        scale[tag].append((raw - raw.max(), zz, raw / np.sqrt(len(zz))))
            if qi % 100 == 0:
                log(f'  {qs} {qi}/{len(items)} ({time.time() - t0:.0f}s)')
    metric1 = {}
    for (qs, v, tag) in sorted(res):
        if tag != 'A' or (qs, v, 'B') not in res:
            continue
        ra, rb = res[(qs, v, 'A')], res[(qs, v, 'B')]
        assert [x[0] for x in ra] == [x[0] for x in rb]
        r = paired_bootstrap([x[1] for x in ra], [x[1] for x in rb], n_boot, seed)
        r.update(top1_a=float(np.mean([x[2] == 1 for x in ra])), top1_b=float(np.mean([x[2] == 1 for x in rb])),
                 median_candidates=float(np.median([x[3] for x in ra])))
        metric1[f'{qs}/{v}'] = r
    metric3 = {}
    for tag, rows in scale.items():
        if rows:
            c17 = np.concatenate([r[0] for r in rows]); zz = np.concatenate([r[1] for r in rows]); nrm = np.concatenate([r[2] for r in rows])
            metric3[tag] = dict(col17_raw_minus_max_mean=float(c17.mean()), col17_std=float(c17.std()), z_mean=float(zz.mean()),
                                z_std=float(zz.std()), nrm_mean=float(nrm.mean()), nrm_std=float(nrm.std()), queries=len(rows))
    return dict(a=os.path.abspath(a_dir), b=os.path.abspath(b_dir), a_files=A['paths'], b_files=B['paths'], loader=pv_path,
                queries={k: len(v) for k, v in Q.items()}, skipped_truth_not_in_pool=skipped, ce_null=ce_null, queries_with_null_ce=null_ce, max_spec=max_spec, seed=seed,
                n_boot=n_boot, pass_rule=f'diff >= {PASS_MEAN} and CI95 low > {PASS_LO}',
                metric1_mrr25=metric1, metric2_trainer_val=dict(A=A['trainer_val'], B=B['trainer_val']), metric3_logit_scale=metric3,
                all_pass=bool(metric1) and all(r['pass_'] for r in metric1.values()), seconds=round(time.time() - t0, 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--a', required=True, help='reference directory (fp_*.pt)')
    ap.add_argument('--b', required=True, help='candidate directory (fp_*.pt)')
    ap.add_argument('--cache', default=os.path.join(DATA, 'r0', 'eng2', 'cache'))
    ap.add_argument('--work', default=os.path.join(DATA, 'r0', 'eng2', 'work'))
    ap.add_argument('--train', default=os.path.join(DATA, 'raw', 'train.parquet'))
    ap.add_argument('--n_extra', type=int, default=500); ap.add_argument('--n_np', type=int, default=None)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--max_spec', type=int, default=8)
    ap.add_argument('--exclude', default=None, help='file of inchikey14 to keep out of the extra set (e.g. keys used by row files)')
    ap.add_argument('--boot', type=int, default=2000); ap.add_argument('--device', default='cpu')
    ap.add_argument('--pv_fp', default=None, help='runtime pv_fp.py (default: r0/eng2/frozen/pv_fp.py, else nb/embed/eng/pv_fp.py)')
    ap.add_argument('--ce_null', default='25', choices=['25', 'nan'], help='CE used for a null collision_energy_ev')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    exclude = [l.strip() for l in open(a.exclude) if l.strip()] if a.exclude else ()
    rep = evaluate(a.a, a.b, a.cache, a.work, a.train, a.n_extra, a.seed, a.max_spec, exclude, a.boot, a.device, a.pv_fp, a.n_np, float(a.ce_null))
    print(f"{'set/view':16s} {'n':>4s} {'A':>7s} {'B':>7s} {'B-A':>7s} {'CI95':>17s} pass")
    for k, r in rep['metric1_mrr25'].items():
        print(f"{k:16s} {r['n']:4d} {r['a']:7.4f} {r['b']:7.4f} {r['diff']:+7.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] {r['pass_']}")
    print('logit scale:', json.dumps(rep['metric3_logit_scale']))
    print('trainer validation:', json.dumps(rep['metric2_trainer_val']))
    print('ALL PASS' if rep['all_pass'] else 'NOT ALL PASS')
    if a.out:
        json.dump(rep, open(a.out, 'w'), indent=1)
    return rep


if __name__ == '__main__':
    main()
