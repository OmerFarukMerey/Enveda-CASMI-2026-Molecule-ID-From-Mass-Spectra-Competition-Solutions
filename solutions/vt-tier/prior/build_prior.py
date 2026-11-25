"""Build the private offline CPU Kaggle script for the virtual-tier prior."""
from __future__ import annotations

import argparse
import base64
import json
import sys
import zlib
from pathlib import Path

PRIOR = Path(__file__).resolve().parent
TOOLS = PRIOR.parent / 'tools'
sys.path.insert(0, str(TOOLS))
from build_kaggle import ACCOUNT, DEFAULT_BUILD, IMAGE, WORKING  # noqa: E402
from paths import MODELS, OWN, POOL, REFERENCE, WHEEL  # noqa: E402

SLUG = 'casmi26-vt-prior'
REFERENCE_PRIOR = 'ishankarnick/casmi26-vtlp'
SELECTION = Path('harness/vh3_selection.json')


def build(directory, selection):
    files = {f'tools/{name}': (TOOLS / name).read_bytes() for name in ('paths.py', 'tier.py', 'generate.py', 'shards.py')}
    files.update({f'prior/{p.name}': p.read_bytes() for p in sorted(PRIOR.glob('*.py')) if p.name != Path(__file__).name})
    files[str(SELECTION)] = selection.read_bytes()
    encoded = {name: base64.b85encode(zlib.compress(content)).decode('ascii') for name, content in files.items()}
    bootstrap = f'''"""Run checked-in virtual-tier prior training and scoring with the official RDKit wheel."""
import base64
import os
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

FILES = {encoded!r}
KAGGLE_INPUT = Path('/kaggle/input')
WHEEL_DIRS = (KAGGLE_INPUT / 'datasets/{WHEEL}', KAGGLE_INPUT / '{WHEEL}',
              KAGGLE_INPUT / '{WHEEL.split('/')[-1]}')
if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f'CPU image must use Python 3.12 for the official RDKit wheel: {{sys.version}}')
wheels = {{p.resolve() for d in WHEEL_DIRS for p in d.rglob('rdkit-2026.3.3-cp312-*.whl')}}
if len(wheels) != 1:
    raise RuntimeError(f'Expected one official RDKit wheel: {{wheels}}')
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', str(wheels.pop())], check=True)
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
with tempfile.TemporaryDirectory(prefix='casmi26-vt-prior-') as tmp:
    solution = Path(tmp) / 'solutions' / 'vt-tier'
    for name, data in FILES.items():
        file = solution / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(zlib.decompress(base64.b85decode(data)))
    subprocess.run([sys.executable, '-u', str(solution / 'prior/train_prior.py'), '--out', {WORKING!r}], check=True)
'''
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'run.py').write_text(bootstrap)
    (directory / 'kernel-metadata.json').write_text(json.dumps({
        'id': f'{ACCOUNT}/{SLUG}', 'title': SLUG, 'code_file': 'run.py',
        'language': 'python', 'kernel_type': 'script', 'is_private': True,
        'enable_gpu': False, 'enable_tpu': False, 'enable_internet': False,
        'dataset_sources': [WHEEL, POOL, MODELS, REFERENCE, REFERENCE_PRIOR],
        'kernel_sources': [OWN], 'competition_sources': [], 'model_sources': [], 'docker_image': IMAGE,
    }, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_BUILD)
    p.add_argument('--selection', type=Path, default=PRIOR.parent / SELECTION)
    args = p.parse_args()
    directory = args.root / SLUG
    build(directory, args.selection)
    print(f'.venv/bin/kaggle kernels push -p {directory}')


if __name__ == '__main__':
    main()
