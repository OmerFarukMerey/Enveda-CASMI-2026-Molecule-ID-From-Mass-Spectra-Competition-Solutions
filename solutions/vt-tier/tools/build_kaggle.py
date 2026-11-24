"""Build private, offline CPU Kaggle jobs from the checked-in virtual-tier tools."""
from __future__ import annotations

import argparse
import base64
import zlib
from pathlib import Path

from paths import MODELS, OWN, PC_SUPPLEMENT, POOL, PUBCHEM, REFERENCE, REPO, WHEEL

IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
ACCOUNT = 'ilkeryasin8'
WORKING = '/kaggle/working'
DEFAULT_BUILD = REPO / 'scratch/vt-tier/kaggle'


def build(directory: Path, slug: str, program: str, argv: list[str], datasets: list[str],
          kernels: list[str] = ()) -> None:
    from json import dumps

    directory.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent
    modules = {p.name: base64.b85encode(zlib.compress(p.read_bytes())).decode('ascii')
               for p in sorted(source.glob('*.py')) if p.name != Path(__file__).name}
    bootstrap = f'''"""Run the checked-in VT {program} tool with the official RDKit wheel."""
import base64
import os
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

MODULES = {modules!r}
KAGGLE_INPUT = Path('/kaggle/input')
WHEEL_DIRS = (KAGGLE_INPUT / 'datasets/{WHEEL}', KAGGLE_INPUT / '{WHEEL}',
              KAGGLE_INPUT / '{WHEEL.split('/')[-1]}')
if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f'CPU image must use Python 3.12 for the official RDKit wheel: {{sys.version}}')
wheels = set(wheel.resolve() for d in WHEEL_DIRS for wheel in d.rglob('rdkit-2026.3.3-cp312-*.whl'))
if len(wheels) != 1:
    raise RuntimeError(f'Expected one official RDKit wheel: {{wheels}}')
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', str(wheels.pop())], check=True)
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
with tempfile.TemporaryDirectory(prefix='casmi26-vt-code-') as tmp:
    tools = Path(tmp) / 'solutions' / 'vt-tier' / 'tools'
    tools.mkdir(parents=True)
    for name, data in MODULES.items():
        (tools / name).write_bytes(zlib.decompress(base64.b85decode(data)))
    subprocess.run([sys.executable, '-u', str(tools / {program!r}), *{argv!r}], check=True)
'''
    (directory / 'run.py').write_text(bootstrap)
    (directory / 'kernel-metadata.json').write_text(dumps({
        'id': f'{ACCOUNT}/{slug}', 'title': slug, 'code_file': 'run.py',
        'language': 'python', 'kernel_type': 'script', 'is_private': True,
        'enable_gpu': False, 'enable_tpu': False, 'enable_internet': False,
        'dataset_sources': list(dict.fromkeys([WHEEL, *datasets])),
        'kernel_sources': list(kernels), 'competition_sources': [], 'model_sources': [],
        'docker_image': IMAGE,
    }, indent=2) + '\n')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_BUILD)
    sub = p.add_subparsers(dest='stage', required=True)
    probe = sub.add_parser('probe')
    probe.add_argument('--parents', type=int, default=500)
    sub.add_parser('probe-pool')
    sub.add_parser('probe-cut')
    for name in ('routes', 'pc', 'compare-index'):
        s = sub.add_parser(name)
        s.add_argument('--shard', type=int, required=True)
        s.add_argument('--shards', type=int, required=True)
        s.add_argument('--policy-json')
    merge = sub.add_parser('merge')
    merge.add_argument('--policy-json', required=True)
    merge.add_argument('--route-shards', type=int, required=True)
    merge.add_argument('--limits-json', default='{"max_parent_mass": 1100.0}')
    merge.add_argument('--pc-shards', type=int, required=True)
    report = sub.add_parser('compare-report')
    report.add_argument('--shards', type=int, required=True)
    args = p.parse_args()
    out = f'{WORKING}'
    if args.stage == 'probe':
        slug, program = 'casmi26-vt-probe', 'probe.py'
        argv, datasets, kernels = ['--out', f'{out}/semantics.json', '--parents', str(args.parents)], [
            REFERENCE, POOL, MODELS, PUBCHEM, PC_SUPPLEMENT], []
    elif args.stage == 'probe-pool':
        slug, program = 'casmi26-vt-probe-pool', 'probe_pool.py'
        argv, datasets, kernels = ['--out', f'{out}/pool_semantics.json'], [REFERENCE, POOL, MODELS], []
    elif args.stage == 'probe-cut':
        slug, program = 'casmi26-vt-probe-cut', 'probe_cut.py'
        argv, datasets, kernels = ['--out', f'{out}/cut_semantics.json'], [REFERENCE, POOL, MODELS], []
    elif args.stage in ('routes', 'pc'):
        slug, program = f'casmi26-vt-{args.stage}-{args.shard:02d}', 'generate.py'
        argv = [args.stage, '--policy-json', args.policy_json, '--out', out,
                '--shard', str(args.shard), '--shards', str(args.shards)]
        datasets, kernels = ([POOL, MODELS] if args.stage == 'routes' else [PUBCHEM, PC_SUPPLEMENT]), []
    elif args.stage == 'merge':
        slug, program = 'casmi26-vt-merge', 'generate.py'
        argv = ['merge', '--policy-json', args.policy_json, '--out', out, '--tmp', '/kaggle/temp/vt',
                '--limits-json', args.limits_json]
        datasets = [POOL]
        kernels = [*(f'{ACCOUNT}/casmi26-vt-routes-{i:02d}' for i in range(args.route_shards)),
                   *(f'{ACCOUNT}/casmi26-vt-pc-{i:02d}' for i in range(args.pc_shards))]
    elif args.stage == 'compare-index':
        slug, program = f'casmi26-vt-cmp-index-{args.shard:02d}', 'compare.py'
        argv = ['index', '--out', out, '--shard', str(args.shard), '--shards', str(args.shards)]
        datasets, kernels = [REFERENCE, POOL], [OWN]
    else:
        slug, program = 'casmi26-vt-cmp-report', 'compare.py'
        argv = ['report', '--out', out]
        datasets = [REFERENCE, POOL]
        kernels = [OWN, *(f'{ACCOUNT}/casmi26-vt-cmp-index-{i:02d}' for i in range(args.shards))]
    directory = args.root / slug
    build(directory, slug, program, argv, datasets, kernels)
    print(f'.venv/bin/kaggle kernels push -p {directory}')


if __name__ == '__main__':
    main()
