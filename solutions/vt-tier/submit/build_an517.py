"""Build the an517own kernel: dennis6886's public 0.517 V66AG reproduction with OUR analog ranker in place of the
published analog_ranker3.txt, plus the dataset that carries our ranker and the code that trains it.

The notebook is unchanged except: one inserted cell after the analog-file cell copies `own_ranker.txt` (sha256 checked)
from our dataset into the analog input folder, and `ANALOG_MODEL` points at it. Usage:
  python build_an517.py <pulled dennis6886 folder> [--out DIR]   ->   DIR/{kernel/, dataset/}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SOURCE_ID = 'dennis6886/casmi26-parent-spectrum-reranking'
OWNER = 'ilkeryasin8'
SLUG = 'casmi26-sub-an517own'
DATA_SLUG = 'casmi26-analog-own'
RANKER = REPO / 'scratch/analog/own_ranker.txt'
CODE = ['common.py', 'train_rows.py', 'train_ranker.py', 'eval_vh3.py']
OLD = "ANALOG_MODEL = 'analog_ranker3.txt'"
NEW = "ANALOG_MODEL = 'own_ranker.txt'           # ours: trained by train_ranker.py in ilkeryasin8/casmi26-analog-own"

COPY_CELL = '''# Our analog ranker (ilkeryasin8/casmi26-analog-own, trained by its train_rows.py / train_ranker.py) next to the
# V66AG analog files, so the analog cell below loads it instead of the published analog_ranker3.txt.
import glob as _own_glob, hashlib as _own_hash, shutil as _own_shutil
_own_src = sorted(_own_glob.glob('/kaggle/input/**/own_ranker.txt', recursive=True), key=len)[0]
assert _own_hash.sha256(open(_own_src, 'rb').read()).hexdigest() == {sha!r}, _own_src
_own_shutil.copyfile(_own_src, _v66ag_input / 'own_ranker.txt')
print('[analog] own ranker', _own_src)
'''


def build(src: Path, out: Path) -> None:
    meta_in = json.loads((src / 'kernel-metadata.json').read_text())
    if meta_in['id'] != SOURCE_ID:
        raise SystemExit(f'unexpected source {meta_in["id"]}')
    nb = json.loads((src / meta_in['code_file']).read_text())
    cells = nb['cells']
    writer = [i for i, c in enumerate(cells) if "_v66ag_input = _v66ag_path('/kaggle/working/_v66ag_public_analog_input')"
              in ''.join(c['source'])]
    model = [i for i, c in enumerate(cells) if ''.join(c['source']).count(OLD) == 1]
    if len(writer) != 1 or len(model) != 1 or model[0] <= writer[0]:
        raise SystemExit(f'cell layout changed: writer {writer}, model {model}')
    sha = hashlib.sha256(RANKER.read_bytes()).hexdigest()
    m = cells[model[0]]
    m['source'] = ''.join(m['source']).replace(OLD, NEW).splitlines(keepends=True)
    cells.insert(writer[0] + 1, dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                                     source=COPY_CELL.format(sha=sha).splitlines(keepends=True)))
    for c in cells:
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
    kdir = out / 'kernel'
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / f'{SLUG}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file=f'{SLUG}.ipynb', language='python', kernel_type='notebook',
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=[],
                dataset_sources=meta_in['dataset_sources'] + [f'{OWNER}/{DATA_SLUG}'],
                kernel_sources=meta_in['kernel_sources'], competition_sources=meta_in['competition_sources'],
                model_sources=[], docker_image=meta_in['docker_image'], machine_shape=meta_in['machine_shape'])
    (kdir / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
    ddir = out / 'dataset'
    ddir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RANKER, ddir / 'own_ranker.txt')
    for name in CODE:
        shutil.copyfile(REPO / 'solutions/vt-tier/analog' / name, ddir / name)
    (ddir / 'README.md').write_text(
        '# casmi26-analog-own\n\n`own_ranker.txt`: LightGBM lambdarank analog ranker for the V66AG analog channel, trained by '
        '`train_rows.py` (held-out `hold`-fold library structures as queries, V66AG candidate generation and features, '
        'fpnet_fold0 logits) and `train_ranker.py` (the published model\'s parameters). The scripts run inside the team '
        'repository (`solutions/vt-tier/analog/`, paths from `solutions/vt-tier/tools/paths.py`); inputs are '
        '`train.parquet`, `dmitriigluzdov/casmi26-fold-safe-fpnet`, `ahmedberatozer/casmi26-v3-models` and the V66AG '
        'analog code (Apache 2.0).\n')
    (ddir / 'dataset-metadata.json').write_text(json.dumps(dict(
        title=DATA_SLUG, id=f'{OWNER}/{DATA_SLUG}', licenses=[dict(name='Apache 2.0')]), indent=1) + '\n')
    size = (kdir / f'{SLUG}.ipynb').stat().st_size
    print(f'{kdir}: {len(cells)} cells, {size:,} bytes; ranker sha256 {sha[:16]}; dataset {ddir}')
    if size > 1_048_576:
        raise SystemExit('notebook exceeds 1 MiB')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('--out', type=Path, default=REPO / 'scratch/an517')
    a = ap.parse_args()
    build(a.src, a.out)


if __name__ == '__main__':
    main()
