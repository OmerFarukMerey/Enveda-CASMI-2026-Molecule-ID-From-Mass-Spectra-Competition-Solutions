"""Build the an375 kernel: an517own (0.517 V66AG line with our analog ranker) + the four changes exp375 makes to the
public 0.512 notebook (public 0.516), each copied byte for byte from shalukumari456's exp375 code cells.

exp375 vs ishankarnick 0.512, measured cell by cell: (1) NPX_LAM 0.35 -> 0.38, (2) an NLC neutral-loss-consistency cell
right before VT, (3) a formula-consensus evidence overlay after VT, (4) the guarded ICEBERG/GLACIER v2 isomer re-rank
last. Placement here: the NPX weight is set as a global before the NPX cell (the cell reads globals().get), NLC before
the analog/VT block, the V66AG agreement stays immediately after VT (its exact-merge guard needs VT's own output), then
dennis6886's tail restore, then exp375's two cells, then the proof cell.
Usage: python build_an375.py <an517own kernel dir> <pulled exp375 folder> [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OWNER = 'ilkeryasin8'
SLUG = 'casmi26-sub-an375'
EXP375_ID = 'shalukumari456/casmi26-exp375-parent512-0516-h1n1'
EXTRA_DATA = ['ahmedberatozer/casmi26-glacier', 'ahmedberatozer/casmi26-iceberg']


def code(cells):
    return [''.join(c['source']) for c in cells if c['cell_type'] == 'code']


def body(c):
    """A code cell's source; dennis6886 packs large cells as lzma + base85 behind a sha256 check, so decode those."""
    import base64
    import lzma
    import re
    s = ''.join(c['source'])
    m = re.search(r"b85decode\('([^']+)'\)", s)
    return lzma.decompress(base64.b85decode(m.group(1))).decode() if m else s


def one(cells, pred, what):
    hits = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and pred(body(c))]
    if len(hits) != 1:
        raise SystemExit(f'{what}: {len(hits)} matches')
    return hits[0]


def cell(src):
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))


def build(an517: Path, exp: Path, out: Path) -> None:
    meta_a = json.loads((an517 / 'kernel-metadata.json').read_text())
    nb = json.loads((an517 / meta_a['code_file']).read_text())
    meta_e = json.loads((exp / 'kernel-metadata.json').read_text())
    if meta_e['id'] != EXP375_ID:
        raise SystemExit(f'unexpected exp375 source {meta_e["id"]}')
    ex = code(json.loads((exp / meta_e['code_file']).read_text())['cells'])
    nlc = [c for c in ex if c.startswith('# ===== NLC: neutral-loss consistency')]
    fc = [c for c in ex if c.startswith('"""Bounded shortlist rerankers; inputs contain no query labels."""')]
    fw = [c for c in ex if c.startswith('# ===== Forward MS/MS Isomer Fusion v2 (guarded)')]
    npx = [c for c in ex if "_NPX_LAM = float(globals().get('NPX_LAM', 0.38))" in c]
    if not (len(nlc) == len(fc) == len(fw) == len(npx) == 1):
        raise SystemExit(f'exp375 layout changed: nlc {len(nlc)} fc {len(fc)} fw {len(fw)} npx {len(npx)}')
    cells = nb['cells']
    i_npx = one(cells, lambda s: "_NPX_LAM = float(globals().get('NPX_LAM', 0.35))" in s, 'NPX')
    i_writer = one(cells, lambda s: "_v66ag_input = _v66ag_path('/kaggle/working/_v66ag_public_analog_input')" in s,
                   'analog writer')
    i_tail = one(cells, lambda s: s.startswith('"""Label-free interventions for a completed V66AG prediction run."""'),
                 'tail restore')
    i_proof = one(cells, lambda s: "000-v66ag-proof.json" in s, 'proof')
    if not (i_npx < i_writer < i_tail < i_proof):
        raise SystemExit(f'order changed: {i_npx} {i_writer} {i_tail} {i_proof}')
    # insert from the back so earlier indices stay valid
    cells[i_tail + 1:i_tail + 1] = [cell(fc[0]), cell(fw[0])]
    cells.insert(i_writer, cell(nlc[0]))
    cells.insert(i_npx, cell("NPX_LAM = 0.38   # exp375 (public 0.516): NPX weight 0.35 -> 0.38; the NPX cell reads this global\n"))
    for c in cells:
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
    kdir = out / 'kernel'
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / f'{SLUG}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    meta = dict(meta_a, id=f'{OWNER}/{SLUG}', title=SLUG, code_file=f'{SLUG}.ipynb',
                dataset_sources=meta_a['dataset_sources'] + [d for d in EXTRA_DATA if d not in meta_a['dataset_sources']])
    (kdir / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
    size = (kdir / f'{SLUG}.ipynb').stat().st_size
    print(f'{kdir}: {len(cells)} cells, {size:,} bytes')
    if size > 1_048_576:
        raise SystemExit('notebook exceeds 1 MiB')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('an517', type=Path)
    ap.add_argument('exp375', type=Path)
    ap.add_argument('--out', type=Path, default=REPO / 'scratch/an375')
    a = ap.parse_args()
    build(a.an517, a.exp375, a.out)


if __name__ == '__main__':
    main()
