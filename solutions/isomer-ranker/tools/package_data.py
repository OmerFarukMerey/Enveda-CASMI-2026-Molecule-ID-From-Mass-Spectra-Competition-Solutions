"""Stage the isoranker data products as a private Kaggle dataset folder (hard links + dataset-metadata.json).

Usage: package_data.py [--data DIR] [--dest DIR] [--slug casmi26-isoranker-data] [--title T]
Writes <dest>/ (default <data>/kaggle_dataset) holding hard links to the contract files, dataset-metadata.json and
PACKAGE.json (file list, sizes, sha256 taken from the source manifests), then prints the kaggle upload commands.

The data is derived from CC BY-NC competition data: the dataset stays private (never pass --public / -u).
Upload uses `--dir-mode tar`: `skip` would drop peaks/, pool/ and panels/; `tar` uploads each subfolder uncompressed
and Kaggle unpacks it into a directory of the same name, preserving the layout. `-t` keeps parquet files as parquet.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

USER = 'ilkeryasin8'
FILES = ('rows.parquet', 'structures.parquet', 'train_rows.npy', 'split.json',
         'peaks/offsets.npy', 'peaks/mz.npy', 'peaks/it.npy', 'pool/pool.parquet', 'pool/fp.npy',
         'structures.manifest.json', 'peaks/manifest.json', 'pool/manifest.json', 'split.manifest.json',
         'panels/manifest.json')
OPTIONAL = ('pool/neighbors.npy', 'pool/neighbors.manifest.json')   # tools/build_neighbors.py; packaged when present
MANIFESTS = tuple(f for f in FILES + OPTIONAL if f.endswith('manifest.json'))
HASH_DIRECTLY = 1 << 20   # files below 1 MiB (manifests, split.json) are hashed here; larger ones only via manifests


def contract_files(data):
    """Relative paths of every file to package (OPTIONAL files only when present); panels/*.parquet are globbed. Exit 2
    naming any missing required file."""
    files = list(FILES) + [f for f in OPTIONAL if os.path.isfile(os.path.join(data, f))]
    panels = sorted(os.path.relpath(p, data).replace(os.sep, '/')
                    for p in glob.glob(os.path.join(data, 'panels', '*.parquet')))
    missing = [f for f in files if not os.path.isfile(os.path.join(data, f))]
    if not panels:
        missing.append('panels/*.parquet')
    if missing:
        sys.exit(f'package_data: missing files under {data}: {", ".join(missing)}')
    return files + panels


def _hexes(node, base, out):
    """Collect {relative path: sha256} from manifest dicts mapping file basenames to 64-char hex digests."""
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(v, str) and len(v) == 64 and all(c in '0123456789abcdef' for c in v) and '.' in k:
                out.setdefault(f'{base}{k}', v)
            else:
                _hexes(v, base, out)
    elif isinstance(node, list):
        for v in node:
            _hexes(v, base, out)


def manifest_hashes(data):
    """sha256 of output files as recorded in the source manifests (keys relative to the data dir)."""
    out = {}
    for m in MANIFESTS:
        if m in OPTIONAL and not os.path.isfile(os.path.join(data, m)):
            continue
        base = os.path.dirname(m)
        with open(os.path.join(data, m)) as f:
            man = json.load(f)
        for key in ('sha256', 'outputs', 'panels'):   # outputs only; 'inputs' sections point at other files
            if key in man:
                _hexes(man[key], f'{base}/' if base else '', out)
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def package(data, dest, slug, title):
    """Recreate dest with links to the contract files and the metadata; return the PACKAGE.json dict."""
    files = contract_files(data)
    hashes = manifest_hashes(data)
    if os.path.lexists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    entries, copied = [], []
    for rel in files:
        src, dst = os.path.join(data, rel), os.path.join(dest, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.link(src, dst)
        except OSError as e:
            shutil.copy2(src, dst)
            copied.append(f'{rel} ({e.strerror or e})')
        size = os.path.getsize(src)
        sha = hashes.get(rel) or (_sha256(src) if size < HASH_DIRECTLY else None)
        entries.append({'path': rel, 'bytes': size, 'sha256': sha})
    meta = {'title': title, 'id': f'{USER}/{slug}', 'licenses': [{'name': 'other'}]}
    with open(os.path.join(dest, 'dataset-metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    pkg = {'id': meta['id'], 'source': os.path.abspath(data), 'files': entries,
           'total_bytes': sum(e['bytes'] for e in entries), 'copied_not_linked': copied}
    with open(os.path.join(dest, 'PACKAGE.json'), 'w') as f:
        json.dump(pkg, f, indent=2)
    return pkg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', default=paths.OUT)
    ap.add_argument('--dest')
    ap.add_argument('--slug', default='casmi26-isoranker-data')
    ap.add_argument('--title', default='CASMI26 isoranker data')
    args = ap.parse_args(argv)
    dest = args.dest or os.path.join(args.data, 'kaggle_dataset')
    pkg = package(args.data, dest, args.slug, args.title)
    for c in pkg['copied_not_linked']:
        print(f'copied (hard link failed): {c}')
    print(f"{len(pkg['files'])} files, {pkg['total_bytes'] / 1e9:.2f} GB -> {dest} (id {pkg['id']}, private)")
    print('first upload (private by default; never add -u/--public):')
    print(f'  kaggle datasets create -p {dest} --dir-mode tar -t')
    print('new versions:')
    print(f'  kaggle datasets version -p {dest} -m "<message>" --dir-mode tar -t')
    return 0


if __name__ == '__main__':
    sys.exit(main())
