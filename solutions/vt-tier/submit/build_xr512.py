"""Build the xr512 kernel: ishankarnick's public 0.512 notebook (Apache 2.0) plus the ExtLib rescue cell as the last cell.

Input: the public notebook pulled with `kaggle kernels pull ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence -m`.
Output: kernels/<slug>/ (notebook + kernel-metadata.json) for `kaggle kernels push`. Deterministic.
Usage: python build_xr512.py <pulled folder> [--out DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_ID = 'ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence'
OWNER = 'ilkeryasin8'
SLUG = 'casmi26-sub-xr512'
CELL = HERE / 'xadduct_cell.py'
NEEDED = {'taeyangg4/casmi26-extlib-gnps-full', 'samartalwar/casmi-2026-spectral-library-massbankharmonized'}


def build(src: Path, out: Path) -> Path:
    meta_in = json.loads((src / 'kernel-metadata.json').read_text())
    if meta_in['id'] != SOURCE_ID or not NEEDED.issubset(meta_in['dataset_sources']):
        raise SystemExit(f'unexpected source notebook {meta_in["id"]}')
    nb = json.loads((src / meta_in['code_file']).read_text())
    last = ''.join(nb['cells'][-1]['source'])
    if 'VIRTUAL NATURAL-PRODUCT TIER' not in last:
        raise SystemExit('the source notebook no longer ends with the VT cell')
    cell = CELL.read_text()
    nb['cells'].append(dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                            source=cell.splitlines(keepends=True)))
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
    folder = out / SLUG
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{SLUG}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file=f'{SLUG}.ipynb', language='python', kernel_type='notebook',
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=[],
                dataset_sources=meta_in['dataset_sources'], kernel_sources=meta_in['kernel_sources'],
                competition_sources=meta_in['competition_sources'], model_sources=[],
                docker_image=meta_in['docker_image'], machine_shape=meta_in['machine_shape'])
    (folder / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
    print(f'{folder}: {len(nb["cells"])} cells, rescue cell sha256 {hashlib.sha256(cell.encode()).hexdigest()[:16]}')
    return folder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('--out', type=Path, default=HERE / 'kernels')
    a = ap.parse_args()
    build(a.src, a.out)


if __name__ == '__main__':
    main()
