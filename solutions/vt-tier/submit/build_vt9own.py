"""Build the private vt9 submission candidate, swapping only its virtual tier and route prior."""
from __future__ import annotations

import argparse
import ast
import base64
import copy
import hashlib
import json
import sys
from difflib import unified_diff
from pathlib import Path

LAND = Path(__file__).resolve().parents[3] / 'scratch/land1124'
PUBLIC = 'casmi26-lb-0-509-47-7m-virtual-natural-products'
SLUG = 'casmi26-sub-vt9own'
D100_SLUG = 'casmi26-sub-vt9d100'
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


def patch_d100(cell: str) -> str:
    """Embed the D100-only change in VT. Keep FR model loading in the existing fr3to25 cell."""
    models, = (line for line in cell.splitlines() if line.startswith('_VT_FILES = '))
    files = ast.literal_eval(models.split(' = ', 1)[1])
    runner = base64.b64decode(files['vt_runner.py']).decode()
    runner = _replace_once(runner, 'or sum(okf) < 2:', 'or sum(okf) < 1:')
    runner = _replace_once(runner, '                    vc.neural_rerank(d, scores, wts, NEURAL_K)\n',
                           "                    d['d_nz'] = [[float(v) if np.isfinite(v) else None for v in sc] for sc in scores]\n"
                           "                    d['d_nw'] = wts\n")
    runner = _replace_once(runner, "top-1 changed {top_moved}, ", '')
    runner = _replace_once(runner, "print(f'neural rerank {nre}", "print(f'D100 raw neural scores {nre}")
    runner = _replace_once(runner, "            if MAXM:\n                raise\n            print('NEURAL RERANK FAILED: plain channel order kept', flush=True)\n",
                           '            raise\n')
    compile(runner, 'vt_runner.py', 'exec')
    files['vt_runner.py'] = base64.b64encode(runner.encode()).decode()
    cell = _replace_once(cell, models, f'_VT_FILES = {files!r}')
    cell = _replace_once(cell, "'BUDGET_S': 6000, 'NEURAL'", "'BUDGET_S': 6000, 'K': 100, 'NEURAL_K': 100, 'NEURAL'")
    cell = _replace_once(cell, 'def _vt_overlay(is_rerun):',
                         Path(__file__).with_name('vt_d100.py').read_text().strip() + '\n\n\ndef _vt_overlay(is_rerun):')
    start = cell.index("    _t0 = globals().get('NB_T0')")
    end = cell.index('    cmd = ', start)
    cell = cell[:start] + """    # Preserve the session's 8.5 h overlay cutoff, with a separate allowance for CPU FRNet.
    deadline = min(t0 + 7500, float(globals().get('NB_T0', t0)) + 8.5 * 3600)
    remaining = deadline - time.time()
    assert remaining > 600, 'session nearly over: D100+FR skipped'
    cfg['BUDGET_S'] = min(cfg['BUDGET_S'], remaining - min(1500, remaining / 4) - 30)
    print(f"[vt] D100+FR: runner budget {cfg['BUDGET_S']:.0f}s, overlay remaining {remaining:.0f}s", flush=True)
""" + cell[end:]
    start = cell.index('    p = subprocess.Popen(cmd')
    end = cell.index('    new, changed, firsts, bad', start)
    cell = cell[:start] + """    subprocess.run(cmd, check=True, timeout=cfg['BUDGET_S'])
    with open(out) as f:
        R = json.load(f)
    ids = pd.read_parquet(test, columns=['molecule_id']).molecule_id.drop_duplicates().astype(str).tolist()
    expected = set(ids if is_rerun else ids[:VT_SMOKE_N])
    assert expected and set(R) == expected, f'incomplete D100 runner: {len(R)}/{len(expected)}'
    assert expected <= set(sub.molecule_id), 'D100 runner output has unknown molecules'
""" + cell[end:]
    check = "    _probe = VT_RULE.get('mode')"
    start = cell.index(check)
    cell = cell[:start] + """    fr_start = time.time()
    fr_deadline = min(deadline, fr_start + 1500)
    assert _f3_audit['status'] in ('applied', 'fast commit: dry run only, submission.csv unchanged') and len(_f3_nets) == 1
    fr_molecules = fr_rows = fr_finite = 0
""" + cell[start:]
    start = cell.index('        try:                                   # one molecule')
    end = cell.index("        vs = set(d['smiles'])", start)
    cell = cell[:start] + """        fr = _vt_d100_fr(_f3_specs[str(mid)], d['smiles'], fr_deadline)
        fr_molecules += 1
        fr_rows += len(fr)
        fr_finite += int(np.isfinite(fr).sum())
        M = _vt_d100_merge(L, d, fr, vt_core, VT_RULE)
        assert 1 <= len(M) <= 25 and all(isinstance(t, str) and t and ';' not in t for t in M), (mid, M[:3])
""" + cell[end:]
    cell = _replace_once(cell, "    res = sub.copy(); res['smiles'] = new\n",
                         "    print(f'[vt] FRNet {fr_molecules} queries, {fr_finite}/{fr_rows} finite logits, {time.time()-fr_start:.1f}s on cpu', flush=True)\n"
                         "    assert is_rerun or (len(R) == VT_SMOKE_N and fr_finite > 0 and any(d.get('d_nz') for d in R.values()))\n"
                         "    res = sub.copy(); res['smiles'] = new\n")
    cell = _replace_once(cell, "    res.to_csv(sub_path + '.vt_tmp', index=False); os.replace(sub_path + '.vt_tmp', sub_path)\n",
                         "    res.to_csv(sub_path + '.vt_tmp', index=False)\n")
    marker = '\n\n_vt_rerun = '
    return _replace_once(cell, marker, "\n    assert time.time() < deadline, 'D100+FR deadline before publish'\n"
                                     "    os.replace(sub_path + '.vt_tmp', sub_path)\n" + marker)


def patch_notebook(raw: bytes, *, d100: bool = False) -> tuple[bytes, str]:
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
    if d100:
        d100_cell = patch_d100(new_cell)
        patched = _replace_once(patched, _escaped(new_cell), _escaped(d100_cell))
        new_cell = d100_cell
    compile(new_cell, f'{SLUG}: cell {index}', 'exec')

    expected = copy.deepcopy(before)
    expected['cells'][index]['source'] = new_cell
    if json.loads(patched) != expected:
        raise ValueError('Notebook changed outside the expected VT cell edits')
    if len(patched) >= 1 << 20:
        raise ValueError(f'Kaggle notebook must be under 1 MiB, got {len(patched)} bytes')
    diff = unified_diff(old_cell.splitlines(keepends=True), new_cell.splitlines(keepends=True),
                        fromfile=f'vt9:cell-{index}', tofile=f'{"vt9d100" if d100 else "vt9own"}:cell-{index}', n=0)
    return patched, ''.join(diff)


def build(src: Path, out: Path, *, d100: bool = False) -> None:
    source_meta = json.loads((src / 'kernel-metadata.json').read_bytes())
    raw = (src / source_meta['code_file']).read_bytes()
    notebook, diff = patch_notebook(raw, d100=d100)
    datasets = source_meta['dataset_sources']
    if not REFERENCE_SOURCES.issubset(datasets) or not source_meta['enable_gpu'] or source_meta['machine_shape'] != 'NvidiaTeslaT4':
        raise ValueError('Expected the vt9 T4 notebook and its two reference tier datasets')
    slug = D100_SLUG if d100 else SLUG
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file=f'{slug}.ipynb', language='python', kernel_type='notebook',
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
    p.add_argument('--d100', action='store_true', help='test D100+FR in the VT cell')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    build(args.src, args.out or LAND / ('vt9d100' if args.d100 else 'vt9own'), d100=args.d100)


if __name__ == '__main__':
    main()
