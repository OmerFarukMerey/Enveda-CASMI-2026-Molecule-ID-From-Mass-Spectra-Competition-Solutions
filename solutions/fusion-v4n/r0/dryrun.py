"""Local dry run of the R0 guard: a mock /kaggle/input tree from a preset's built manifest, then the guard in strict mode.

usage: python solutions/fusion-v4n/r0/dryrun.py --preset r0a [--variant NAME ...] [--switch KEY=VALUE ...] [--upload data/r0/upload] [--root DIR]
       [--validation ext [--val-ext-dir data/r0/upload/casmi26-r0-valext]]   (the manifest of an ext build: valext added)

The tree uses the newer mount layout (datasets/<owner>/<slug>/, competitions/<slug>/). Files of our assembled datasets
(<upload>/<slug>/... with a BUILD.json or PROVENANCE.json naming the dataset) are hard-linked, so their real sha256 is checked against the manifest. Every other artifact (the
kept third-party files, the competition files) is a placeholder with dummy content at its correct relative path;
directory artifacts get the file their `resolves` entries point at plus one more. For placeholders only, the manifest
copy given to the guard carries the placeholder's sha256 and size (the bundle pins follow from them), so every
remaining check is real: mounts against the whitelist, every lookup under the pipeline's own rule, forbidden patterns.
The guard runs strict; any violation fails the dry run (control variants, variants.CONTROLS, validate non-strict).
Without --upload (tests) ours are placeholders too.
"""
import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile

R0 = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(R0)
if SOL not in sys.path:
    sys.path.insert(0, SOL)

from r0 import build_r0 as B  # noqa: E402
from r0 import guard_cell as G  # noqa: E402
from r0 import manifest as M  # noqa: E402
from r0 import patches as P  # noqa: E402
from r0 import validation as VAL  # noqa: E402
from r0 import variants as V  # noqa: E402


def built_manifest(preset, variants=(), switches=None):
    """The manifest exactly as build_r0.py embeds it (variants, switches, select, effective)."""
    m = M.load(B.manifest_path(preset))
    for v in variants:
        m = V.VARIANTS[v](m)
    if switches:
        m = dict(m, switches={**M.switches(m), **switches})
    return P.effective_manifest(M.select(m))


def mount_dir(root, dataset_id):
    owner, slug = dataset_id.split('/', 1)
    return os.path.join(root, 'competitions' if owner == 'competitions' else os.path.join('datasets', owner), slug)


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)


def placeholder_files(a):
    """Relative files (below the artifact path) a placeholder must hold so that its lookups resolve."""
    if not M.is_tree(a['path']):
        return ['']
    rels = {'PLACEHOLDER'}
    for e in a['resolves']:
        if e.get('up'):
            rels.add('/'.join(e['pattern'].split('/')[-e['up']:]))
    return sorted(rels)


def mock_tree(m, root, upload=None):
    """Create the tree; return the manifest copy with placeholder hashes."""
    m = copy.deepcopy(m)
    pytag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    ours = {}
    if upload:
        for slug in sorted(os.listdir(upload)):
            # BUILD.json of r0/datasets.py; PROVENANCE.json of a dataset taken from a kernel output (casmi26-r0-scorer-s80)
            b = next((p for p in (os.path.join(upload, slug, n) for n in ('BUILD.json', 'PROVENANCE.json')) if os.path.isfile(p)), None)
            if b and os.path.isfile(os.path.join(upload, slug, 'dataset-metadata.json')):
                ours[json.load(open(b))['dataset']] = os.path.join(upload, slug)
    for dataset_id, src in ours.items():
        if dataset_id not in M.mounted_datasets(m):
            continue
        for dirpath, _, names in os.walk(src):
            for n in names:
                s = os.path.join(dirpath, n)
                d = os.path.join(mount_dir(root, dataset_id), os.path.relpath(s, src))
                os.makedirs(os.path.dirname(d), exist_ok=True)
                os.link(s, d) if os.stat(s).st_dev == os.stat(os.path.dirname(d)).st_dev else shutil.copy2(s, d)
    for d in M.mounted_datasets(m) + [M.competition_id(m)]:
        os.makedirs(mount_dir(root, d), exist_ok=True)
    for a in m['artifacts']:
        if a['dataset'] in ours:
            continue
        base = os.path.join(mount_dir(root, a['dataset']), a['path'].replace('{pytag}', pytag))
        lines = []
        for rel in placeholder_files(a):
            data = f'placeholder {a["id"]} {rel}\n'.encode()
            path = os.path.join(base, rel) if rel else base
            _write(path, data)
            lines.append((rel, hashlib.sha256(data).hexdigest(), len(data)))
        if M.is_tree(a['path']):
            a['sha256'] = hashlib.sha256(''.join(f'{r}\t{h}\n' for r, h, _ in lines).encode()).hexdigest()
            a['size'] = sum(n for _, _, n in lines)
        else:
            a['sha256'], a['size'] = lines[0][1], lines[0][2]
    return m


def run(preset='r0a', upload=None, root=None, variants=(), switches=None, ext_dir=None):
    m = built_manifest(preset, variants, switches)
    if ext_dir:
        m = VAL.ext_manifest(m, VAL.load_ext_build(ext_dir))
    M.validate(m, strict=not any(v in V.CONTROLS for v in variants))
    tmp = None
    if root is None:
        tmp = tempfile.mkdtemp(prefix='r0-dryrun-')
        root = os.path.join(tmp, 'input')
    try:
        mm = mock_tree(m, root, upload)
        report = G.guard_run(mm, strict=True, input_root=root, report_path=os.path.join(os.path.dirname(root), 'provenance_report.json'))
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--preset', default='r0a')
    ap.add_argument('--variant', action='append', choices=sorted(V.VARIANTS), help='as build_r0.py --variant, repeatable')
    ap.add_argument('--upload', default=os.path.join(os.path.dirname(os.path.dirname(SOL)), 'data', 'r0', 'upload'))
    ap.add_argument('--switch', action='append', metavar='KEY=VALUE', help='as build_r0.py --switch, repeatable')
    ap.add_argument('--root', help='keep the mock tree here (default: a temporary directory, removed afterwards)')
    ap.add_argument('--validation', choices=('ext',), help='as build_r0.py --validation ext: the valext dataset is listed')
    ap.add_argument('--val-ext-dir', default=VAL.EXT_BUILD_DIR)
    a = ap.parse_args(argv)
    if a.root and os.path.exists(a.root):
        raise SystemExit(f'{a.root} exists')
    rep = run(a.preset, a.upload if os.path.isdir(a.upload) else None, a.root, variants=tuple(a.variant or ()),
              switches=B.parse_sets(a.switch) or None, ext_dir=a.val_ext_dir if a.validation == 'ext' else None)
    res = [(r['id'], r.get('resolved_dataset'), r.get('resolved_path', '')[-90:]) for r in rep['artifacts']]
    for row in res:
        print(f'  {row[0]:<34} {str(row[1]):<58} ...{row[2]}')
    ours = sum(1 for r in rep['artifacts'] if r['origin'] == 'ours')
    print(f'dry run {rep["preset"]}: ok={rep["ok"]}, {len(rep["mounts"])} mounts, {len(rep["artifacts"])} artifacts '
          f'({ours} ours with real hashes), forbidden hits {sum(len(f["hits"]) for f in rep["forbidden"])}, violations {len(rep["violations"])}')
    return 0 if rep['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
