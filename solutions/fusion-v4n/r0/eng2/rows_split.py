"""Published validation split of the public engine-2 networks, recomputed: VAL = all enveda-np-examples structures + 2,500 drawn.

Rule source: github.com/cubres/enveda-casmi-2026, reproduction/legacy-v2/public_source/build_dataset.py (Apache-2.0;
vendored unchanged in ../eng2/legacy/public_source/). The rule, as that file applies it:
  * usable spectra: finite precursor_mz, >= 3 raw peaks, not (finite precursor_error_ppm and |ppm| > 20), and the row's
    inchikey14 is a fingerprinted training structure (build_fps.py: first non-empty SMILES per key, fingerprint succeeds);
  * np_keys = sorted keys of usable rows whose ingest_lib is in NP_LIBS and whose key is in cleaned COCONUT
    (build_coconut.py `norm` over the COCONUT CSV, unique ik14);
  * forced = keys of usable enveda-np-examples rows; pool = np_keys minus forced (sorted order kept);
  * val_extra = default_rng(0).choice(pool, size=min(2500, len(pool)), replace=False); VAL = forced | val_extra.
The vendored build_coconut.norm and build_fps.one are imported, not copied, so the per-structure logic is the original.

    python solutions/fusion-v4n/r0/eng2/rows_split.py [--out data/r0/rows/split] [--workers 3]

Writes <out>/val_keys.txt (sorted VAL), <out>/forced_keys.txt, <out>/val_extra_keys.txt (draw order), <out>/SPLIT.json,
and caches <out>/coconut_clean_ik14.txt. When data/r0/eng2/val_keys.txt exists (written by the network agent), the list
is compared with it and every difference is reported; nothing is reconciled here.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
DATA = os.environ.get('CASMI_DATA', os.path.join(REPO, 'data'))
LEGACY = os.path.join(HERE, 'legacy', 'public_source')

NP_LIBS = {'enveda-np-examples', 'riken', 'gnps', 'massbank', 'mona', 'spectraverse', 'msdial', 'drug_plus', 'masaryk'}
N_EXTRA = 2500


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def _legacy(name):
    if LEGACY not in sys.path:
        sys.path.insert(0, LEGACY)
    return __import__(name)


def _norm(args):
    return _legacy('build_coconut').norm(args)


def _fp_ok(smi):
    return _legacy('build_fps').one(smi) is not None


def coconut_clean_keys(src, workers, cache):
    """Unique ik14 of build_coconut.py's cleaned COCONUT (norm over canonical_smiles, np_likeness)."""
    if os.path.exists(cache):
        return set(open(cache).read().split())
    if src.endswith('.zip'):
        with zipfile.ZipFile(src) as z:
            name = [n for n in z.namelist() if n.endswith('.csv')][0]
            with z.open(name) as f:
                df = pd.read_csv(f, usecols=['canonical_smiles', 'molecular_formula', 'np_likeness'], low_memory=False)
    else:
        df = pd.read_csv(src, usecols=['canonical_smiles', 'molecular_formula', 'np_likeness'], low_memory=False)
    args = list(zip(df.canonical_smiles.astype(str), df.np_likeness.fillna(0).astype(float)))
    with Pool(workers) as p:
        res = p.map(_norm, args, chunksize=400)
    keys = sorted({r[0] for r in res if r})
    tmp = cache + '.tmp'
    with open(tmp, 'w') as f:
        f.write('\n'.join(keys) + '\n')
    os.replace(tmp, cache)
    return set(keys)


def train_meta(train):
    f = pq.ParquetFile(train)
    parts = []
    for i in range(f.num_row_groups):
        t = f.read_row_group(i, columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'precursor_mz',
                                         'precursor_error_ppm', 'ms2_mzs'])
        npk = pc.list_value_length(t.column('ms2_mzs')).to_numpy(zero_copy_only=False)
        d = t.drop(['ms2_mzs']).to_pandas()
        d['npk'] = np.nan_to_num(npk.astype(float), nan=0.0)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def compute(train, coconut, workers, out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    meta = train_meta(train)
    # build_fps.py: unique keys, first truthy SMILES per truthy key, fingerprint must succeed
    seen = {}
    for k, s in zip(meta.inchikey14.values, meta.normalized_smiles.values):
        if isinstance(k, str) and k and isinstance(s, str) and s and k not in seen:
            seen[k] = s
    keys = sorted(seen)
    with Pool(workers) as p:
        ok = p.map(_fp_ok, [seen[k] for k in keys], chunksize=500)
    struct = {k for k, o in zip(keys, ok) if o}
    prec = meta.precursor_mz.values.astype(float)
    ppm = meta.precursor_error_ppm.values.astype(float)
    use = np.isfinite(prec) & (meta.npk.values >= 3)
    use &= ~(np.isfinite(ppm) & (np.abs(ppm) > 20))
    use &= meta.inchikey14.isin(struct).values
    coco = coconut_clean_keys(coconut, workers, os.path.join(out, 'coconut_clean_ik14.txt'))
    u = meta[use]
    np_keys = np.array(sorted(set(u.inchikey14[u.ingest_lib.isin(NP_LIBS) & u.inchikey14.isin(coco)])))
    forced = set(u.inchikey14[u.ingest_lib == 'enveda-np-examples'])
    rng = np.random.default_rng(0)
    pool = np.array([k for k in np_keys if k not in forced])
    extra = rng.choice(pool, size=min(N_EXTRA, len(pool)), replace=False).tolist()
    val = sorted(forced | set(extra))
    for name, lst in (('val_keys.txt', val), ('forced_keys.txt', sorted(forced)), ('val_extra_keys.txt', extra)):
        with open(os.path.join(out, name), 'w') as f:
            f.write('\n'.join(lst) + '\n')
    info = dict(rule='cubres/enveda-casmi-2026 reproduction/legacy-v2/public_source/build_dataset.py (Apache-2.0)',
                train=dict(path=os.path.abspath(train), sha256=sha256(train)),
                coconut=dict(path=os.path.abspath(coconut), sha256=sha256(coconut)),
                counts=dict(spectra=len(meta), usable=int(use.sum()), structures=len(keys), fingerprinted=len(struct),
                            coconut_clean_ik14=len(coco), np_keys=len(np_keys), forced=len(forced), pool=len(pool),
                            val_extra=len(extra), val=len(val)),
                val_keys_sha256=sha256(os.path.join(out, 'val_keys.txt')), seconds=round(time.time() - t0, 1))
    json.dump(info, open(os.path.join(out, 'SPLIT.json'), 'w'), indent=1)
    return info


def compare(ours, theirs):
    """Differences between our VAL list and the network agent's (both one key per line)."""
    a = [x for x in open(ours).read().split() if x]
    b = [x for x in open(theirs).read().split() if x]
    return dict(equal=a == b, ours=len(a), theirs=len(b), only_ours=sorted(set(a) - set(b))[:50],
                only_theirs=sorted(set(b) - set(a))[:50], n_only_ours=len(set(a) - set(b)), n_only_theirs=len(set(b) - set(a)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--train', default=os.path.join(DATA, 'raw', 'train.parquet'))
    ap.add_argument('--coconut', default=os.path.join(DATA, 'external', 'coconut-2026-09', 'coconut_csv_lite-09-2026.zip'))
    ap.add_argument('--out', default=os.path.join(DATA, 'r0', 'rows', 'split'))
    ap.add_argument('--theirs', default=os.path.join(DATA, 'r0', 'eng2', 'val_keys.txt'))
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args(argv)
    info = compute(a.train, a.coconut, a.workers, a.out)
    print(json.dumps(info['counts']), flush=True)
    if os.path.exists(a.theirs):
        c = compare(os.path.join(a.out, 'val_keys.txt'), a.theirs)
        info['compare_network_agent'] = dict(path=os.path.abspath(a.theirs), **c)
        json.dump(info, open(os.path.join(a.out, 'SPLIT.json'), 'w'), indent=1)
        print('network agent list:', 'EQUAL' if c['equal'] else f"DIFFERENT {c}", flush=True)


if __name__ == '__main__':
    main()
