"""Build a probe kernel from any pulled V66AG-line notebook: optionally swap in our analog ranker, apply literal line
patches. Generalises build_an517.py (which stays as the record of the an517own build).

Our ranker: one inserted cell after the V66AG analog-file writer copies the ranker file (`--ranker`, default
own_ranker.txt; sha256 checked) from ilkeryasin8/casmi26-analog-own into the analog input folder and `ANALOG_MODEL` points
at it. Patches: `--patch OLD=>NEW` replaces a line that occurs exactly once in the decoded notebook (packed cells are
decoded to plain source when touched).
Usage: python build_swap.py <pulled folder> --slug SLUG [--own [--ranker FILE]] [--patch "OLD=>NEW" ...] [--out DIR]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OWNER = 'ilkeryasin8'
DATA = f'{OWNER}/casmi26-analog-own'
RANKERS = REPO / 'scratch/analog'
WRITER = "_v66ag_input = _v66ag_path('/kaggle/working/_v66ag_public_analog_input')"
MODEL_OLD = "ANALOG_MODEL = 'analog_ranker3.txt'"
MODEL_NEW = "ANALOG_MODEL = {name!r}           # ours: trained by train_ranker.py in ilkeryasin8/casmi26-analog-own"
COPY_CELL = '''# Our analog ranker (ilkeryasin8/casmi26-analog-own, trained by its train_rows.py / train_ranker.py) next to the
# V66AG analog files, so the analog cell below loads it instead of the published analog_ranker3.txt.
import glob as _own_glob, hashlib as _own_hash, shutil as _own_shutil
_own_src = sorted(_own_glob.glob('/kaggle/input/**/{name}', recursive=True), key=len)[0]
assert _own_hash.sha256(open(_own_src, 'rb').read()).hexdigest() == {sha!r}, _own_src
_own_shutil.copyfile(_own_src, _v66ag_input / {name!r})
print('[analog] own ranker', _own_src)
'''


def decoded(c):
    s = ''.join(c['source'])
    m = re.search(r"b85decode\('([^']+)'\)", s)
    return (lzma.decompress(base64.b85decode(m.group(1))).decode(), True) if m else (s, False)


def replace_once(cells, old, new, what):
    hits = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and decoded(c)[0].count(old) == 1]
    total = sum(decoded(c)[0].count(old) for c in cells if c['cell_type'] == 'code')
    if len(hits) != 1 or total != 1:
        raise SystemExit(f'{what}: "{old}" occurs {total} times')
    src, _ = decoded(cells[hits[0]])
    cells[hits[0]]['source'] = src.replace(old, new).splitlines(keepends=True)
    return hits[0]


def build(src: Path, slug: str, own: bool, patches: list[str], out: Path, ranker: str = 'own_ranker.txt') -> None:
    meta_in = json.loads((src / 'kernel-metadata.json').read_text())
    nb = json.loads((src / meta_in['code_file']).read_text())
    cells = nb['cells']
    for p in patches:
        old, new = p.split('=>', 1)
        replace_once(cells, old, new, 'patch')
    data = [d for d in meta_in['dataset_sources'] if d]
    if own:
        sha = hashlib.sha256((RANKERS / ranker).read_bytes()).hexdigest()
        writer = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and WRITER in decoded(c)[0]]
        if len(writer) != 1:
            raise SystemExit(f'analog writer: {len(writer)} matches')
        replace_once(cells, MODEL_OLD, MODEL_NEW.format(name=ranker), 'ANALOG_MODEL')
        cells.insert(writer[0] + 1, dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                                         source=COPY_CELL.format(sha=sha, name=ranker).splitlines(keepends=True)))
        data.append(DATA)
    for c in cells:
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
    kdir = out / slug
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / f'{slug}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file=f'{slug}.ipynb', language='python', kernel_type='notebook',
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=[],
                dataset_sources=data, kernel_sources=meta_in['kernel_sources'],
                competition_sources=meta_in['competition_sources'], model_sources=[],
                docker_image=meta_in['docker_image'], machine_shape=meta_in['machine_shape'])
    (kdir / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
    size = (kdir / f'{slug}.ipynb').stat().st_size
    print(f'{kdir}: source {meta_in["id"]}, {len(cells)} cells, {size:,} bytes, own ranker {own}, patches {len(patches)}')
    if size > 1_048_576:
        raise SystemExit('notebook exceeds 1 MiB')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('--slug', required=True)
    ap.add_argument('--own', action='store_true')
    ap.add_argument('--ranker', default='own_ranker.txt', help='ranker file in scratch/analog and the dataset')
    ap.add_argument('--patch', action='append', default=[])
    ap.add_argument('--out', type=Path, default=REPO / 'scratch/probes')
    a = ap.parse_args()
    build(a.src, a.slug, a.own, a.patch, a.out, a.ranker)


if __name__ == '__main__':
    main()
