"""Local and Kaggle input paths for the reproducible virtual tier."""
from __future__ import annotations

import os
from pathlib import Path

SOLUTION = Path(__file__).resolve().parents[1]
REPO = SOLUTION.parents[1]
DATA = Path(os.environ.get('CASMI_DATA', REPO / 'data'))
KAGGLE_INPUT = Path('/kaggle/input')
POOL = 'ahmedberatozer/casmi26-v2-pool'
MODELS = 'ahmedberatozer/casmi26-v4b-models'
PUBCHEM = 'ahmedberatozer/casmi26-pubchem-tier'
PC_SUPPLEMENT = 'dmitriigluzdov/casmi26-pubchem-popularity-prior'
REFERENCE = 'ishankarnick/casmi26-vt0'
OWN = 'ilkeryasin8/casmi26-vt-merge'   # kernel source: mounts at /kaggle/input/notebooks/<owner>/<slug>/
WHEEL = 'metric/rdkit-2026-3-3-wheel'


def dataset_file(dataset: str, name: str, root: Path | None = None) -> Path:
    """Resolve a unique file by its dataset-qualified path, not a global basename."""
    root = root if root is not None else KAGGLE_INPUT if KAGGLE_INPUT.is_dir() else DATA / 'input'
    slug = dataset.split('/')[-1]
    for base in (root / 'datasets' / dataset, root / 'notebooks' / dataset, root / dataset, root / slug,
                 root.parent / 'external' / dataset.replace('/', '__')):
        if not base.is_dir():
            continue
        hits = sorted(p for p in base.rglob(name) if p.is_file())
        if len(hits) > 1:
            raise ValueError(f'Ambiguous {dataset}/{name}: {hits}')
        if hits:
            return hits[0]
    raise FileNotFoundError(f'{dataset}/{name} beneath {root}')
