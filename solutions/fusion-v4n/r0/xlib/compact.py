"""Compact copy of the external library for the notebook's promotion step: one row per spectrum with cleaned peaks, one SMILES per structure, the train key table and the provenance records.

usage: python solutions/fusion-v4n/r0/xlib/compact.py [--xlib data/r0/xlib] [--out data/r0/xlib/compact]

Inputs: <xlib>/xlib.parquet, <xlib>/train_keys.parquet and <xlib>/BUILD.json (r0/xlib/build.py), and the
PROVENANCE.json of each source folder that BUILD.json names. Output folder (assembled into the private dataset
casmi26-r0-xlib by r0/datasets.py assemble --only xlib, folder xlib/):
  xlib_compact.parquet   every library spectrum, in library order: key (metric key), smiles (one per key: the most
                         frequent parent_smiles of the key, ties to the lexicographically smallest), adduct,
                         ionization_mode, neutral_mass, precursor_mz, mz / intensity (peaks cleaned with promote.xlib_prep,
                         the measurement rule's cleaning), source, sublib, record_id, licence, in_train
  train_keys.parquet     normalized_smiles -> metric key of every train structure (RDKit 2026.03.3, tools/metric.py ik14)
  LIBRARY_BUILD.json     the library's BUILD.json, verbatim
  PROVENANCE.<source>.json   the three sources' download records, verbatim
  BUILD.json             this script's record: inputs with sha256, counts, outputs with sha256
The whole library ships (with its licence column), so the step computes "outside train" from the run's train copy.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(SOL))
sys.path.insert(0, HERE)
import promote  # noqa: E402

COLUMNS = ['key', 'smiles', 'adduct', 'ionization_mode', 'neutral_mass', 'precursor_mz', 'mz', 'intensity', 'source',
           'sublib', 'record_id', 'licence', 'in_train']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def smiles_per_key(keys, smiles):
    """{key: SMILES}: the most frequent SMILES of each key, ties to the lexicographically smallest."""
    import pandas as pd
    d = pd.DataFrame(dict(key=keys, smiles=smiles))
    c = d.groupby(['key', 'smiles'], sort=False).size().rename('n').reset_index()
    c = c.sort_values(['key', 'n', 'smiles'], ascending=[True, False, True], kind='stable')
    return dict(zip(c.drop_duplicates('key').key, c.drop_duplicates('key').smiles))


def compact_frame(lib):
    """The compact table from the library frame (columns of xlib.parquet)."""
    import pandas as pd
    smi = smiles_per_key(lib.key.to_numpy(), lib.parent_smiles.to_numpy())
    P = [promote.xlib_prep(m, i, p) for m, i, p in zip(lib.ms2_mzs, lib.ms2_normalized_intensities, lib.precursor_mz)]
    out = pd.DataFrame(dict(key=lib.key.to_numpy(), smiles=lib.key.map(smi).to_numpy(), adduct=lib.adduct.to_numpy(),
                            ionization_mode=lib.ionization_mode.to_numpy(), neutral_mass=lib.neutral_mass.to_numpy(),
                            precursor_mz=lib.precursor_mz.to_numpy(), mz=[p[0] for p in P], intensity=[p[1] for p in P],
                            source=lib.source.to_numpy(), sublib=lib.sublib.to_numpy(), record_id=lib.record_id.to_numpy(),
                            licence=lib.licence.to_numpy(), in_train=lib.in_train.to_numpy()))
    return out[COLUMNS]


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    data = os.environ.get('CASMI_DATA', os.path.join(REPO, 'data'))
    ap.add_argument('--xlib', default=os.path.join(data, 'r0', 'xlib'))
    ap.add_argument('--out', default=None, help='default <xlib>/compact')
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.xlib, 'compact')
    t0 = time.time()
    build = json.load(open(os.path.join(a.xlib, 'BUILD.json')))
    provs = {}
    for s, v in sorted(build['sources'].items()):
        p = os.path.join(REPO, v['folder'], 'PROVENANCE.json')
        if not os.path.isfile(p):
            raise SystemExit(f'{p} missing: the library cannot ship without its provenance')
        provs[s] = p
    lib = pd.read_parquet(os.path.join(a.xlib, 'xlib.parquet'))
    c = compact_frame(lib)
    tk = pd.read_parquet(os.path.join(a.xlib, 'train_keys.parquet'), columns=['normalized_smiles', 'key'])
    tk = tk[tk.key.notna()].sort_values('normalized_smiles', kind='stable').reset_index(drop=True)
    os.makedirs(out, exist_ok=True)
    c.to_parquet(os.path.join(out, 'xlib_compact.parquet'), index=False, compression='zstd', row_group_size=65536)
    tk.to_parquet(os.path.join(out, 'train_keys.parquet'), index=False, compression='zstd')
    shutil.copyfile(os.path.join(a.xlib, 'BUILD.json'), os.path.join(out, 'LIBRARY_BUILD.json'))
    for s, p in provs.items():
        shutil.copyfile(p, os.path.join(out, f'PROVENANCE.{s}.json'))
    files = {n: dict(sha256=sha256(os.path.join(out, n)), bytes=os.path.getsize(os.path.join(out, n)))
             for n in sorted(os.listdir(out)) if n != 'BUILD.json'}
    rec = dict(script='solutions/fusion-v4n/r0/xlib/compact.py', commit=git_commit(),
               command=' '.join(['python', 'solutions/fusion-v4n/r0/xlib/compact.py'] + list(argv if argv is not None else sys.argv[1:])),
               inputs={'xlib.parquet': sha256(os.path.join(a.xlib, 'xlib.parquet')),
                       'train_keys.parquet': sha256(os.path.join(a.xlib, 'train_keys.parquet')),
                       'BUILD.json': sha256(os.path.join(a.xlib, 'BUILD.json')),
                       **{f'PROVENANCE.{s}.json': sha256(p) for s, p in provs.items()}},
               library_commit=build.get('commit'), rdkit=build.get('rdkit'),
               counts=dict(spectra=int(len(c)), structures=int(c.key.nunique()),
                           structures_not_in_train=int(c.loc[~c.in_train, 'key'].nunique()),
                           spectra_without_scoring_peaks=int((c.mz.map(len) == 0).sum()), train_smiles=int(len(tk))),
               licences=c.licence.value_counts().to_dict(), files=files, seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, 'BUILD.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != 'files'}, indent=1))
    for n, f in files.items():
        print(f'  {f["sha256"]}  {f["bytes"]:>12}  {n}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
