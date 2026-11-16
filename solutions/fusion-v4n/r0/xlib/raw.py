"""Raw-peak copy of the external library for the in-train overlay (xlib_promote=overlay): one row per spectrum with its peaks as deposited, next to the compact copy, which stays unchanged.

usage: python solutions/fusion-v4n/r0/xlib/raw.py [--xlib data/r0/xlib] [--out data/r0/xlib/compact]

Input: <xlib>/xlib.parquet (r0/xlib/build.py). Output, in the folder r0/datasets.py assembles into casmi26-r0-xlib/xlib/:
  xlib_raw.parquet   every library spectrum, in library order: key (metric key), smiles (one per key, the rule of
                     compact.smiles_per_key), adduct, ionization_mode, precursor_mz, mz / intensity (the record's peaks
                     as float32, unfiltered: the overlay's own reading in r0/xlib/overlay.py drops non-positive values),
                     source, sublib, record_id, licence, in_train
  RAW_BUILD.json     this script's record: inputs with sha256, counts, the output's sha256
xlib_compact.parquet, train_keys.parquet and BUILD.json of compact.py are not touched, so strict and primary builds keep
their pinned files.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(SOL))
sys.path.insert(0, HERE)
import compact  # noqa: E402

COLUMNS = ['key', 'smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'mz', 'intensity', 'source', 'sublib',
           'record_id', 'licence', 'in_train']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def raw_table(lib):
    """The raw-peak table (pyarrow) from the library frame (columns of xlib.parquet)."""
    import numpy as np
    import pyarrow as pa
    smi = compact.smiles_per_key(lib.key.to_numpy(), lib.parent_smiles.to_numpy())
    f32 = pa.list_(pa.float32())
    mz = pa.array([np.asarray(v, dtype=np.float32) for v in lib.ms2_mzs], type=f32)
    it = pa.array([np.asarray(v, dtype=np.float32) for v in lib.ms2_normalized_intensities], type=f32)
    cols = dict(key=pa.array(lib.key.to_numpy(), pa.string()),
                smiles=pa.array(lib.key.map(smi).to_numpy(), pa.string()),
                adduct=pa.array(lib.adduct.to_numpy(), pa.string()),
                ionization_mode=pa.array(lib.ionization_mode.to_numpy(), pa.string()),
                precursor_mz=pa.array(lib.precursor_mz.to_numpy(dtype=np.float64), pa.float64()),
                mz=mz, intensity=it,
                source=pa.array(lib.source.to_numpy(), pa.string()), sublib=pa.array(lib.sublib.to_numpy(), pa.string()),
                record_id=pa.array(lib.record_id.to_numpy(), pa.string()),
                licence=pa.array(lib.licence.to_numpy(), pa.string()),
                in_train=pa.array(lib.in_train.to_numpy(dtype=bool), pa.bool_()))
    return pa.table([cols[c] for c in COLUMNS], names=COLUMNS)


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    import pandas as pd
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    data = os.environ.get('CASMI_DATA', os.path.join(REPO, 'data'))
    ap.add_argument('--xlib', default=os.path.join(data, 'r0', 'xlib'))
    ap.add_argument('--out', default=None, help='default <xlib>/compact')
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.xlib, 'compact')
    t0 = time.time()
    src = os.path.join(a.xlib, 'xlib.parquet')
    lib = pd.read_parquet(src, columns=['key', 'parent_smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs',
                                        'ms2_normalized_intensities', 'source', 'sublib', 'record_id', 'licence', 'in_train'])
    t = raw_table(lib)
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, 'xlib_raw.parquet')
    pq.write_table(t, dst, compression='zstd', row_group_size=65536)
    peaks = lib.ms2_mzs.map(len)
    rec = dict(script='solutions/fusion-v4n/r0/xlib/raw.py', commit=git_commit(),
               command=' '.join(['python', 'solutions/fusion-v4n/r0/xlib/raw.py'] + list(argv if argv is not None else sys.argv[1:])),
               inputs={'xlib.parquet': sha256(src), 'BUILD.json': sha256(os.path.join(a.xlib, 'BUILD.json'))},
               counts=dict(spectra=int(len(lib)), structures=int(lib.key.nunique()),
                           structures_in_train=int(lib.loc[lib.in_train, 'key'].nunique()),
                           structures_outside_train=int(lib.loc[~lib.in_train, 'key'].nunique()),
                           peaks=int(peaks.sum()), spectra_with_fewer_than_3_peaks=int((peaks < 3).sum()),
                           spectra_without_key=int(lib.key.isna().sum())),
               files={'xlib_raw.parquet': dict(sha256=sha256(dst), bytes=os.path.getsize(dst))},
               seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, 'RAW_BUILD.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
