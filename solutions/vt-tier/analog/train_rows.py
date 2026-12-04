"""Training rows for our analog ranker: held-out library structures as queries, V66AG's candidates and features, labels.

Recipe (pre-registered in ../EXPERIMENTS.md, "WS1"): queries = structures of the fold-safe split's `hold` fold that are in
the analog library, minus the vh3 answers and the enveda-np-examples structures, 3,000 sampled with seed 0. Each query
uses its own library spectra with the structure removed from the library (`exclude_struct`); label 1 for the candidate
with the query's InChIKey14. FP features come from `fpnet_fold0` in both slots (it never saw these structures).
Usage: python train_rows.py [--n 3000] [--workers 8] [--tag _full]   ->   scratch/analog/train_rows<tag>.parquet
"""
from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import common as C

FOLD = DATA_FOLD = C.DATA / 'input/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet'
CODE = C.DATA / 'input/datasets/ahmedberatozer/casmi26-v3-models/code'
BITS = C.DATA / 'input/datasets/ahmedberatozer/casmi26-v2-pool/fp_bits.npy'
VH = C.REPO / 'scratch/vt-tier/own/vh'
OUT = C.REPO / 'scratch/analog'
COLS = ['inchikey14', 'ms2_mzs', 'ms2_normalized_intensities', 'base_peak_intensity', 'adduct', 'ionization_mode',
        'precursor_mz', 'collision_energy_ev', 'ingest_lib']

_LIB = None
BATCH = 1500


def fp_logits(frame: pd.DataFrame, name: str) -> dict:
    """fpnet_fold0 logits per molecule_id in both slots, via V66AG's analog_fpnet.py."""
    src, dst = OUT / f'{name}_spectra.parquet', OUT / f'{name}_logits.npz'
    if not dst.exists():
        frame.to_parquet(src)
        f0 = str(FOLD / 'fpnet_fold0.pt')
        r = subprocess.run([sys.executable, str(C.HERE / 'analog_fpnet.py'), str(src), str(dst), str(CODE), f0, f0],
                           capture_output=True, text=True)
        print(r.stdout[-500:], r.stderr[-1500:], flush=True)
    z = np.load(dst)
    return {str(k): (a.astype(np.float32), b.astype(np.float32)) for k, a, b in zip(z['keys'], z['ab'], z['f0'])}


def _work(args):
    key, sidx, q = args
    try:
        dm, f = C.query_features(_LIB, q, exclude_struct=sidx)
    except Exception as exc:  # noqa: BLE001 - one query must not stop the batch
        return key, None, repr(exc)
    if f is None:
        return key, None, 'no candidates'
    f['label'] = (f.ik14 == key).astype(int)
    f['qid'] = key
    f['direct'] = dm
    return key, f, ''


def main():
    global _LIB
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=3000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--tag', default='', help='suffix for the cached query logits and the rows file')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    _LIB = lib = C.load_library()
    hold = set(pd.read_parquet(FOLD / 'split.parquet').query("fold == 'hold'").inchikey14)
    vh3 = set(pd.read_csv(VH / 'answers.csv').inchikey14)
    np_ex = set(pq.read_table(C.TRAIN, columns=['inchikey14'],
                              filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().inchikey14)
    sidx = {k: i for i, k in enumerate(lib.structs.ik14)}
    pool = sorted((hold & set(sidx)) - vh3 - np_ex)
    keys = list(np.random.default_rng(0).choice(pool, size=min(a.n, len(pool)), replace=False))
    print(f'eligible {len(pool):,}, sampled {len(keys):,}', flush=True)
    spec = pq.read_table(C.TRAIN, columns=COLS, filters=[('inchikey14', 'in', keys)]).to_pandas()
    spec = spec[spec.ingest_lib != 'enveda-180']
    logits = fp_logits(spec.assign(molecule_id=spec.inchikey14), f'train_queries{a.tag}')
    by_key = {k: C.qspecs_of(g) for k, g in spec.groupby('inchikey14')}
    jobs = [(k, sidx[k], by_key.get(k, [])) for k in keys]
    del spec, by_key
    bits = np.load(BITS)
    parts = OUT / f'train_rows{a.tag}_parts'
    parts.mkdir(exist_ok=True)
    fails = {}
    gc.collect()
    gc.freeze()  # forked workers must not copy the parent's heap by touching GC headers
    for b in range(0, len(jobs), BATCH):
        part = parts / f'{b // BATCH:03d}.parquet'
        if part.exists():
            continue
        frames = []
        with mp.get_context('fork').Pool(a.workers) as pool_:
            for key, f, err in pool_.imap_unordered(_work, jobs[b:b + BATCH], chunksize=4):
                if f is None:
                    fails[err[:40]] = fails.get(err[:40], 0) + 1
                    continue
                z = logits.get(key)
                frames.append(C.ac.add_fp_features(f, z[0] if z else None, z[1] if z else None, bits))
        pd.concat(frames, ignore_index=True).astype({'path_code': str}).to_parquet(part)
        print(f'  {min(b + BATCH, len(jobs))}/{len(jobs)} queries', flush=True)
    rows = pd.concat([pd.read_parquet(p) for p in sorted(parts.glob('*.parquet'))], ignore_index=True)
    rows.to_parquet(OUT / f'train_rows{a.tag}.parquet')
    pos = rows.groupby('qid').label.max()
    print(f'rows {len(rows):,}, queries {rows.qid.nunique():,}, with the answer among candidates {int(pos.sum()):,}; '
          f'failures this run {fails}', flush=True)


if __name__ == '__main__':
    main()
