"""Build the private vt9 submission candidate, swapping only its virtual tier and route prior."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from difflib import unified_diff
from pathlib import Path

LAND = Path(__file__).resolve().parents[3] / 'scratch/land1124'
PUBLIC = 'casmi26-lb-0-509-47-7m-virtual-natural-products'
SLUG = 'casmi26-sub-vt9own'
OWNER = 'ilkeryasin8'
TIER_SOURCE = f'{OWNER}/casmi26-vt-merge'
PRIOR_SOURCE = f'{OWNER}/casmi26-vt-prior'
REFERENCE_SOURCES = {'ishankarnick/casmi26-vt0', 'ishankarnick/casmi26-vtlp'}
TIER_ROWS = 47_703_618
MERGE_SHA256 = '44a564c791b7ed8f24ac43ca96fbf44e7e713f87432499f1c4194e4c162888b5'
MOUNT = '/kaggle/input/notebooks'

PATCHES = (
    ("'LP': 'vt_lp_e1.npy'", "'LP': 'vt_lp_full.npy'"),
    ("vt = os.path.dirname(_vt_find('vt_tfmask.npy'))   # the single-step tier (the only one with route columns)",
     f'vt = {f"{MOUNT}/{TIER_SOURCE}"!r}'),
    ("    if cfg.get('LP'):                          # learned route prior file (glob below /kaggle/input)\n"
     "        cfg['LP_PATH'] = _vt_find(cfg.pop('LP')); print('[vt] prior', cfg['LP_PATH'], flush=True)",
     "    if cfg.get('LP'):                          # learned route prior from our CPU kernel\n"
     "        import hashlib\n"
     f"        lp_dir = {f'{MOUNT}/{PRIOR_SOURCE}'!r}\n"
     "        cfg['LP_PATH'] = os.path.join(lp_dir, cfg.pop('LP'))\n"
     "        with open(os.path.join(vt, 'MANIFEST.json'), 'rb') as manifest:\n"
     "            merge_sha = hashlib.file_digest(manifest, 'sha256').hexdigest()\n"
     f"        assert merge_sha == {MERGE_SHA256!r}, 'Unexpected VT merge manifest'\n"
     "        with open(os.path.join(lp_dir, 'vt_prior_report.json'), encoding='utf-8') as prior_report:\n"
     "            report = json.load(prior_report)\n"
     "        assert report['merge_manifest_sha256'] == merge_sha, 'VT prior does not match the merge manifest'\n"
     "        mass_shape = np.load(os.path.join(vt, 'vt_mass.npy'), mmap_mode='r', allow_pickle=False).shape\n"
     "        prior_shape = np.load(cfg['LP_PATH'], mmap_mode='r', allow_pickle=False).shape\n"
     f"        assert mass_shape == prior_shape == ({TIER_ROWS},), (mass_shape, prior_shape)\n"
     "        print('[vt] prior', cfg['LP_PATH'], flush=True)"),
)


def _escaped(text: str) -> bytes:
    """Match the original notebook's JSON string without reserializing any surrounding bytes."""
    return json.dumps(text, ensure_ascii=False)[1:-1].encode('utf-8')


def _replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected exactly one VT patch anchor: {old!r}')
    return text.replace(old, new, 1)


def patch_notebook(raw: bytes) -> tuple[bytes, str]:
    before = json.loads(raw)
    vt_cells = [i for i, cell in enumerate(before['cells']) if cell['cell_type'] == 'code'
                and isinstance(cell['source'], str) and cell['source'].startswith('# ===== VIRTUAL NATURAL-PRODUCT TIER ')]
    if len(vt_cells) != 1:
        raise ValueError(f'Expected exactly one VT code cell with string source: {vt_cells}')
    index, = vt_cells
    old_cell = new_cell = before['cells'][index]['source']
    patched = raw
    for old, new in PATCHES:
        new_cell = _replace_once(new_cell, old, new)
        patched = _replace_once(patched, _escaped(old), _escaped(new))
    compile(new_cell, f'{SLUG}: cell {index}', 'exec')

    expected = copy.deepcopy(before)
    expected['cells'][index]['source'] = new_cell
    if json.loads(patched) != expected:
        raise ValueError('Notebook changed outside the expected VT cell edits')
    if len(patched) >= 1 << 20:
        raise ValueError(f'Kaggle notebook must be under 1 MiB, got {len(patched)} bytes')
    diff = unified_diff(old_cell.splitlines(keepends=True), new_cell.splitlines(keepends=True),
                        fromfile=f'vt9:cell-{index}', tofile=f'vt9own:cell-{index}', n=0)
    return patched, ''.join(diff)


def build(src: Path, out: Path) -> None:
    source_meta = json.loads((src / 'kernel-metadata.json').read_bytes())
    raw = (src / source_meta['code_file']).read_bytes()
    notebook, diff = patch_notebook(raw)
    datasets = source_meta['dataset_sources']
    if not REFERENCE_SOURCES.issubset(datasets) or not source_meta['enable_gpu'] or source_meta['machine_shape'] != 'NvidiaTeslaT4':
        raise ValueError('Expected the vt9 T4 notebook and its two reference tier datasets')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file=f'{SLUG}.ipynb', language='python', kernel_type='notebook',
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=[],
                dataset_sources=[source for source in datasets if source not in REFERENCE_SOURCES],
                kernel_sources=list(dict.fromkeys([*source_meta['kernel_sources'], TIER_SOURCE, PRIOR_SOURCE])),
                competition_sources=source_meta['competition_sources'], model_sources=[],
                docker_image=source_meta['docker_image'], machine_shape=source_meta['machine_shape'])
    out.mkdir(parents=True, exist_ok=True)
    (out / meta['code_file']).write_bytes(notebook)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
    sys.stdout.write(diff)
    print(f'Notebook: {len(notebook):,} bytes; sha256 {hashlib.sha256(notebook).hexdigest()}')
    print(f'.venv/bin/kaggle kernels push -p {out}')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src', type=Path, default=LAND / PUBLIC, help='directory of the pulled public notebook or its vt9 copy')
    p.add_argument('--out', type=Path, default=LAND / 'vt9own')
    args = p.parse_args()
    build(args.src, args.out)


if __name__ == '__main__':
    main()
