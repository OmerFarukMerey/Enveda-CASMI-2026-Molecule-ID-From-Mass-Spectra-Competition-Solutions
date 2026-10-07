"""Stage the private Kaggle dataset for fm-adapt kernels (ms-pred at the pin + patch, code, checkpoint, panels, msp/).

Usage: package_data.py [--out DIR] [--dest DIR] [--slug casmi26-fmadapt-data] [--title T] [--msp-dir DIR] [--no-msp]
Recreates <dest>/ (default <out>/kaggle_dataset) with:
  ms-pred/                 `git archive <MSPRED_COMMIT>` of the pinned checkout, unpatched (kernels apply the patch)
  patches/                 ms-pred-708148c.patch
  src/                     fmadapt/*.py, tools/{gate1,paths}.py,
                           isoranker/{__init__,constants,evaluate,identity,spectra}.py
  ckpt/best.ckpt           extracted from ckpt/GLACIER_checkpoint.zip after checking its sha256 against the contract
  panels/                  every file of <out>/panels (hard links)
  msp/                     only what train_joint.py reads (labels.tsv, splits/split.tsv,
                           magma_outputs/magma_tree_with_inten.hdf5) plus every manifest.json under msp/, whichever
                           exist (hard links); spec_files.hdf5, subformulae/ and magma_tree.hdf5 are not read there
  dataset-metadata.json    id ilkeryasin8/<slug>, licence other; the dataset stays private (never pass -u/--public)
  manifest.json            id, ms-pred commit, zip sha256, files with bytes + sha256 (kernels find the dataset by it)
The checkpoint ships extracted because Kaggle may unpack uploaded zip archives; fmadapt.score reads both forms.
Upload with `--dir-mode tar` so each subfolder keeps its layout (printed at the end). Nothing is uploaded here.
"""
import argparse
import glob
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile

import paths
from fmadapt.constants import GLACIER_ZIP_SHA256, MSPRED_COMMIT

USER = 'ilkeryasin8'
DATASET_SLUG = 'casmi26-fmadapt-data'
PATCH = 'patches/ms-pred-708148c.patch'
ISORANKER_MODULES = ('__init__', 'constants', 'evaluate', 'identity', 'spectra')
TOOLS = ('gate1.py', 'paths.py')
MSP_TRAIN_REQUIRED = ('labels.tsv', 'splits/split.tsv', 'magma_outputs/magma_tree_with_inten.hdf5')


def msp_files(msp_dir):
    """Relative paths to package from an ms-pred dataset dir: the MSP_TRAIN_REQUIRED files that exist plus every
    manifest.json below it."""
    present = [rel for rel in MSP_TRAIN_REQUIRED if os.path.isfile(os.path.join(msp_dir, rel))]
    manifests = sorted(os.path.relpath(p, msp_dir).replace(os.sep, '/')
                       for p in glob.glob(os.path.join(msp_dir, '**', 'manifest.json'), recursive=True))
    return present + manifests


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def code_files(solution=paths.SOLUTION):
    """{destination relative path: source path} for the embedded code (fmadapt, tools, isoranker subset, patch)."""
    isoranker = os.path.join(os.path.dirname(solution), 'isomer-ranker', 'isoranker')
    fmadapt = sorted(glob.glob(os.path.join(solution, 'fmadapt', '*.py')))
    out = {f'src/fmadapt/{os.path.basename(p)}': p for p in fmadapt}
    out.update({f'src/tools/{t}': os.path.join(solution, 'tools', t) for t in TOOLS})
    out.update({f'src/isoranker/{m}.py': os.path.join(isoranker, f'{m}.py') for m in ISORANKER_MODULES})
    out[PATCH] = os.path.join(solution, PATCH)
    return out


def extract_mspred(mspred_dir, dest, commit=MSPRED_COMMIT):
    """Unpack `git archive <commit>` of the checkout into dest; return the number of files."""
    tar_bytes = subprocess.run(['git', '-C', mspred_dir, 'archive', '--format=tar', commit], check=True,
                               capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tf:
        members = [m for m in tf.getmembers() if m.isfile() or m.isdir()]
        tf.extractall(dest, members=members, filter='data')
    return sum(m.isfile() for m in members)


def extract_checkpoint(zip_path, dest_ckpt, expected_sha=GLACIER_ZIP_SHA256):
    """Verify the official zip's sha256, then write its best.ckpt to dest_ckpt; return the zip sha256."""
    sha = sha256_file(zip_path)
    if sha != expected_sha:
        sys.exit(f'package_data: {zip_path} sha256 {sha} != contract {expected_sha}')
    os.makedirs(os.path.dirname(dest_ckpt), exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith('best.ckpt'))
        with zf.open(member) as src, open(dest_ckpt, 'wb') as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
    return sha


def _link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def package(out, dest, slug=DATASET_SLUG, title='CASMI26 fm-adapt data', mspred_dir=None, include_msp=True,
            commit=MSPRED_COMMIT, zip_sha256=GLACIER_ZIP_SHA256, msp_dir=None):
    """Recreate dest; return the manifest dict (also written to dest/manifest.json). msp_dir (default <out>/msp, e.g.
    <out>/msp-sample for an early probe) is packaged as msp/."""
    t0 = time.time()
    mspred_dir = mspred_dir or os.path.join(out, 'ms-pred')
    panel_files = sorted(p for p in glob.glob(os.path.join(out, 'panels', '*')) if os.path.isfile(p))
    zip_path = os.path.join(out, 'ckpt', 'GLACIER_checkpoint.zip')
    missing = [p for p in (zip_path, mspred_dir) if not os.path.exists(p)] + ([] if panel_files else ['panels/*'])
    if missing:
        sys.exit(f'package_data: missing {", ".join(missing)}')
    if os.path.lexists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    n_mspred = extract_mspred(mspred_dir, os.path.join(dest, 'ms-pred'), commit)
    for rel, src in code_files().items():
        _link(src, os.path.join(dest, rel))
    zip_sha = extract_checkpoint(zip_path, os.path.join(dest, 'ckpt', 'best.ckpt'), zip_sha256)
    for p in panel_files:
        _link(p, os.path.join(dest, 'panels', os.path.basename(p)))
    msp_present = []
    if include_msp:
        msp_src = msp_dir or os.path.join(out, 'msp')
        msp_present = msp_files(msp_src) if os.path.isdir(msp_src) else []
        for rel in msp_present:
            _link(os.path.join(msp_src, rel), os.path.join(dest, 'msp', rel))
    meta = {'title': title, 'id': f'{USER}/{slug}', 'licenses': [{'name': 'other'}]}
    with open(os.path.join(dest, 'dataset-metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    files = []
    for root, _, names in os.walk(dest):
        for n in sorted(names):
            rel = os.path.relpath(os.path.join(root, n), dest).replace(os.sep, '/')
            if rel in ('dataset-metadata.json', 'manifest.json') or rel.startswith('ms-pred/'):
                continue
            path = os.path.join(dest, rel)
            files.append({'path': rel, 'bytes': os.path.getsize(path), 'sha256': sha256_file(path)})
    manifest = {'id': meta['id'], 'mspred_commit': commit, 'mspred_files': n_mspred,
                'glacier_zip_sha256': zip_sha, 'msp_files': msp_present,
                'msp_trainable': all(r in msp_present for r in MSP_TRAIN_REQUIRED),
                'files': sorted(files, key=lambda e: e['path']), 'total_bytes': sum(e['bytes'] for e in files),
                'source': os.path.abspath(out), 'seconds': round(time.time() - t0, 1)}
    with open(os.path.join(dest, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=paths.OUT)
    ap.add_argument('--dest')
    ap.add_argument('--slug', default=DATASET_SLUG)
    ap.add_argument('--title', default='CASMI26 fm-adapt data')
    ap.add_argument('--msp-dir', help='ms-pred dataset dir packaged as msp/ (default <out>/msp)')
    ap.add_argument('--no-msp', action='store_true', help='leave the training dataset out (scoring-only package)')
    args = ap.parse_args(argv)
    dest = args.dest or os.path.join(args.out, 'kaggle_dataset')
    man = package(args.out, dest, args.slug, args.title, include_msp=not args.no_msp, msp_dir=args.msp_dir)
    print(f"{len(man['files'])} files + ms-pred ({man['mspred_files']} files), {man['total_bytes'] / 1e9:.2f} GB -> "
          f"{dest} (id {man['id']}, private); msp: {man['msp_files'] or 'absent'} trainable={man['msp_trainable']}")
    print('first upload (private by default; never add -u/--public):')
    print(f'  kaggle datasets create -p {dest} --dir-mode tar -t')
    print('new versions:')
    print(f'  kaggle datasets version -p {dest} -m "<message>" --dir-mode tar -t')
    return 0


if __name__ == '__main__':
    sys.exit(main())
