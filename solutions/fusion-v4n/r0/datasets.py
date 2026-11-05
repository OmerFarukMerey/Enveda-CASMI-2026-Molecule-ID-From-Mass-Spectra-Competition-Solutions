"""Assemble upload-ready private Kaggle dataset folders for R0 from data/r0/ (nothing is uploaded; the commands are printed).

usage: python solutions/fusion-v4n/r0/datasets.py engine2 --rows-variant n80 --nets DIR [--data data/r0] [--out data/r0/upload]
                                                            [--owner ilkeryasin8] [--force]

engine2 -> <out>/casmi26-r0-engine2/, the folder names engine 2's lookups need (manifest.r0a.json, #17-#22):
  coconut-casmi26-candidates/       coco_fp.npy coco_mass.npy coco_meta.pkl fp_bits.npy   from <data>/coconut-casmi26-candidates/
  casmi-chebi-lmsd-structures/      bio_fp.npy bio_mass.npy bio_meta.pkl                  from <data>/casmi-chebi-lmsd-structures/
  casmi26-pubchemlite-cc0-candidate-fingerprints/  pubchemlite_{fp,mass}.npy pubchemlite_meta.pkl   from <data>/<same>/
  casmi26-ranker-features/          rank_train.npz                                        from <data>/rows/<variant>/
  casmi26-simulated-ranker-rows/    sim_rank_rows_nofp.npz                                from <data>/rows/<variant>/
  casmi26-fp-models-v2/             fp_*.pt (at least one single and one with 'merged' in the name)   from --nets
Every input folder must hold its BUILD.json (else the assembly is refused); it is copied next to the files, with
VERIFY.json where present. The dataset root gets dataset-metadata.json (isPrivate true) and BUILD.json: sha256 and size
of every included file, the sha256 and content of each input BUILD.json, the command and git commit. Files are hard
links when possible, copies otherwise.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ENGINE2_SLUG = 'casmi26-r0-engine2'
TABLES = {'coconut-casmi26-candidates': ('coco_fp.npy', 'coco_mass.npy', 'coco_meta.pkl', 'fp_bits.npy'),
          'casmi-chebi-lmsd-structures': ('bio_fp.npy', 'bio_mass.npy', 'bio_meta.pkl'),
          'casmi26-pubchemlite-cc0-candidate-fingerprints': ('pubchemlite_fp.npy', 'pubchemlite_mass.npy', 'pubchemlite_meta.pkl')}
ROWS = {'casmi26-ranker-features': 'rank_train.npz', 'casmi26-simulated-ranker-rows': 'sim_rank_rows_nofp.npz'}
NETS_FOLDER = 'casmi26-fp-models-v2'
SIDECARS = ('BUILD.json', 'VERIFY.json')


class AssemblyError(RuntimeError):
    """An input is missing or incomplete; nothing is written."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _need(folder, names):
    if not os.path.isfile(os.path.join(folder, 'BUILD.json')):
        raise AssemblyError(f'{folder} has no BUILD.json (build not finished or not ours)')
    missing = [n for n in names if not os.path.isfile(os.path.join(folder, n))]
    if missing:
        raise AssemblyError(f'{folder} lacks {missing}')


def plan_engine2(data, rows_variant, nets):
    """[(source folder, target folder, file names)], after checking every input."""
    plan = []
    for folder, names in TABLES.items():
        src = os.path.join(data, folder)
        _need(src, names)
        plan.append((src, folder, list(names)))
    rows = os.path.join(data, 'rows', rows_variant)
    _need(rows, ROWS.values())
    for folder, name in ROWS.items():
        plan.append((rows, folder, [name]))
    if not os.path.isdir(nets):
        raise AssemblyError(f'{nets} is not a directory')
    pts = sorted(n for n in os.listdir(nets) if n.startswith('fp_') and n.endswith('.pt'))
    _need(nets, pts)
    if not any('merged' in n for n in pts) or all('merged' in n for n in pts):
        raise AssemblyError(f'{nets}: need at least one single and one merged fp_*.pt (eng_runner picks the role by name), got {pts}')
    plan.append((nets, NETS_FOLDER, pts))
    return plan


def _place(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def assemble(plan, out, owner, slug, command, force=False):
    root = os.path.join(out, slug)
    if os.path.exists(root):
        if not force:
            raise AssemblyError(f'{root} exists (use --force to replace it)')
        shutil.rmtree(root)
    files, inputs = {}, {}
    os.makedirs(root)
    for src, folder, names in plan:
        dst = os.path.join(root, folder)
        os.makedirs(dst, exist_ok=True)
        for n in list(names) + [s for s in SIDECARS if os.path.isfile(os.path.join(src, s))]:
            _place(os.path.join(src, n), os.path.join(dst, n))
            files[f'{folder}/{n}'] = dict(sha256=sha256(os.path.join(dst, n)), bytes=os.path.getsize(os.path.join(dst, n)))
        b = os.path.join(src, 'BUILD.json')
        inputs[folder] = dict(source=os.path.relpath(src, REPO), build_sha256=sha256(b), build=json.load(open(b)))
    meta = {'title': slug, 'id': f'{owner}/{slug}', 'licenses': [{'name': 'other'}], 'isPrivate': True,
            'subtitle': 'R0 rebuilds for CASMI26 engine 2; provenance in BUILD.json'}
    with open(os.path.join(root, 'dataset-metadata.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    build = dict(dataset=f'{owner}/{slug}', built_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                 command=command, git_commit=git_commit(), files=dict(sorted(files.items())), inputs=inputs)
    with open(os.path.join(root, 'BUILD.json'), 'w') as f:
        json.dump(build, f, indent=1)
    return root, build


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=['engine2'])
    ap.add_argument('--data', default=os.path.join(REPO, 'data', 'r0'))
    ap.add_argument('--rows-variant', required=True, help='subfolder of <data>/rows/ (e.g. n80)')
    ap.add_argument('--nets', required=True, help='folder with the fp_*.pt networks and their BUILD.json')
    ap.add_argument('--out', default=None, help='default <data>/upload')
    ap.add_argument('--owner', default='ilkeryasin8')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.data, 'upload')
    try:
        plan = plan_engine2(a.data, a.rows_variant, a.nets)
        root, build = assemble(plan, out, a.owner, ENGINE2_SLUG, ['python', 'solutions/fusion-v4n/r0/datasets.py'] + list(argv or sys.argv[1:]),
                               force=a.force)
    except AssemblyError as e:
        raise SystemExit(f'refused: {e}')
    print(f'assembled {root}: {len(build["files"])} files, {sum(f["bytes"] for f in build["files"].values()) / 1e9:.2f} GB')
    for rel, f in build['files'].items():
        print(f'  {f["sha256"]}  {f["bytes"]:>12}  {rel}')
    print('not uploaded. To create the private dataset (first time; no --public) or a new version; --dir-mode tar keeps the')
    print('subfolders the lookups need (skip would drop them):')
    print(f'  kaggle datasets create -p {root} --dir-mode tar')
    print(f'  kaggle datasets version -p {root} -m "<message>" --dir-mode tar')
    print('then pin the manifest artifacts (#17-#22) to these sha256 values and paths.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
