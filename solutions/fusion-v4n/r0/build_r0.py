"""Build an R0 Kaggle notebook: the stored MIDX notebook, patched as the preset's manifest says, with the provenance guard.

usage: python solutions/fusion-v4n/r0/build_r0.py --preset r0a --out DIR [--slug [OWNER/]SLUG] [--strict] [--set KEY=VALUE ...]
       [--variant keep-external-spectra]   (control: the base's external reference spectra kept)

Steps: load reference/midx/<base>.ipynb and check its sha256 against the manifest; decode FROZEN_B64 (the embedded 0.465
pipeline notebook); apply the patch table (patches.py: manifest-derived pins and --set config values) to the frozen and
outer code cells, each anchor exactly as often as expected; re-encode FROZEN_B64 and recompute FROZEN_SHA256 when the
frozen payload changed; insert the guard cell (guard_cell.py + the embedded manifest) as the first code cell and a
notice cell listing every change; clear outputs; write DIR/<slug>.ipynb and DIR/kernel-metadata.json (private,
internet off, GPU and docker image as the base, dataset_sources = the manifest's attached datasets, competition kept).
Nothing is pushed.
"""
import argparse
import base64
import copy
import hashlib
import json
import os
import re
import sys

R0 = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(R0)
if SOL not in sys.path:
    sys.path.insert(0, SOL)

from r0 import manifest as M  # noqa: E402
from r0 import patches as P  # noqa: E402

FROZEN_CELL = 8                       # outer code cell holding FROZEN_B64 / FROZEN_SHA256 / MODEL_PINS
GUARD_CELL_ID = 'r0-provenance-guard'
NOTICE_CELL_ID = 'r0-notice'
_B64 = re.compile(r"^FROZEN_B64 = '([A-Za-z0-9+/=]+)'$", re.M)
_SHA = re.compile(r"^FROZEN_SHA256 = '([0-9a-f]{64})'$", re.M)


class PatchError(RuntimeError):
    """An anchor matched a different number of times than its patch expects."""


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def src(cell):
    s = cell['source']
    return ''.join(s) if isinstance(s, list) else s


def set_src(cell, text):
    cell['source'] = text.splitlines(keepends=True) if isinstance(cell['source'], list) else text


def manifest_path(preset):
    return os.path.join(R0, f'manifest.{preset}.json')


def load_base(m):
    """(notebook, kernel metadata) of the stored base, after checking the notebook's sha256."""
    path = os.path.join(SOL, m['base_notebook']['file'])
    raw = open(path, 'rb').read()
    got = sha256_bytes(raw)
    if got != m['base_notebook']['sha256']:
        raise ValueError(f'base notebook {path} has sha256 {got}, manifest expects {m["base_notebook"]["sha256"]}')
    meta = json.load(open(os.path.join(os.path.dirname(path), 'kernel-metadata.json'), encoding='utf-8'))
    if meta['docker_image'] != m['docker_image']:
        raise ValueError(f'manifest docker_image {m["docker_image"]} differs from the base pin {meta["docker_image"]}')
    return json.loads(raw.decode('utf-8')), meta


def decode_frozen(nb):
    """(frozen notebook dict, raw bytes) of the FROZEN_B64 payload; checks it against FROZEN_SHA256."""
    text = src(nb['cells'][FROZEN_CELL])
    b64, pin = _B64.findall(text), _SHA.findall(text)
    if len(b64) != 1 or len(pin) != 1:
        raise ValueError(f'outer cell {FROZEN_CELL} must hold one FROZEN_B64 and one FROZEN_SHA256')
    raw = base64.b64decode(b64[0])
    if sha256_bytes(raw) != pin[0]:
        raise ValueError('FROZEN_B64 does not match FROZEN_SHA256 in the base')
    return json.loads(raw), raw


def encode_frozen(frozen):
    """Bytes in the payload's own serialisation (compact, ASCII): a decode/encode round trip is byte-identical."""
    return json.dumps(frozen, separators=(',', ':'), ensure_ascii=True).encode('utf-8')


def _code_cells(nb, scope_index):
    cells = [(i, c) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']
    if scope_index is None:
        return cells
    hit = [(i, c) for i, c in cells if i == scope_index]
    if not hit:
        raise PatchError(f'cell {scope_index} is not a code cell')
    return hit


def apply(nbs, patches):
    """Apply `patches` in order to nbs = {'outer': nb, 'frozen': nb}; returns [(patch, count)]. Raises PatchError."""
    done = []
    for p in patches:
        part, _, idx = p.scope.partition(':')
        if part not in nbs:
            raise PatchError(f'unknown scope {p.scope!r}')
        cells = _code_cells(nbs[part], int(idx) if idx else None)
        count = sum(src(c).count(p.anchor) for _, c in cells)
        if count != p.expected_count:
            raise PatchError(f'{p.scope}: anchor {p.anchor[:120]!r} found {count} times, expected {p.expected_count}')
        for _, c in cells:
            if p.anchor in src(c):
                set_src(c, src(c).replace(p.anchor, p.replacement))
        done.append((p, count))
    return done


def guard_source(m, strict):
    """Code of the guard cell: guard_cell.py, the manifest as JSON, and the call."""
    code = open(os.path.join(R0, 'guard_cell.py'), encoding='utf-8').read().rstrip('\n')
    blob = json.dumps(m, sort_keys=True, separators=(',', ':'))
    return (f'{code}\n\n\n'
            f'# Embedded by solutions/fusion-v4n/r0/build_r0.py: manifest of preset {m["preset"]} '
            f'(sha256 {sha256_bytes(blob.encode())[:16]}), strict={bool(strict)}\n'
            f'GUARD_MANIFEST = json.loads({blob!r})\n'
            f"GUARD_REPORT = guard_run(GUARD_MANIFEST, strict={bool(strict)}, input_root='/kaggle/input',\n"
            f"                         report_path='/kaggle/working/provenance_report.json')\n")


def notice_source(m, base_meta, applied, frozen_sha, strict, guard):
    base_ds = set(base_meta['dataset_sources'])
    ours = set(M.mounted_datasets(m))
    lines = [f'**R0 build, preset `{m["preset"]}`** (generated by `solutions/fusion-v4n/r0/build_r0.py`; do not edit by hand).',
             '',
             f'This is a modified copy of [{m["base_notebook"]["slug"]}](https://www.kaggle.com/code/{m["base_notebook"]["slug"]}) '
             f'({m["base_notebook"]["version"]}), Apache License 2.0. Changes against it:',
             '']
    if guard:
        lines.append(f'- first code cell: provenance guard (dataset whitelist by owner/slug, sha256 pins, path resolution; '
                     f'strict={bool(strict)}), report in `/kaggle/working/provenance_report.json`')
    for p, n in applied:
        lines.append(f'- `{p.scope}`: {p.why or "patch"} ({n}x)')
    if frozen_sha:
        lines.append(f'- embedded 0.465 pipeline re-encoded, `FROZEN_SHA256 = {frozen_sha}`')
    for d in sorted(base_ds - ours):
        lines.append(f'- dataset not attached: `{d}`')
    for d in sorted(ours - base_ds):
        lines.append(f'- dataset attached: `{d}`')
    if not applied and not (base_ds ^ ours):
        lines.append('- no code patch, same datasets')
    lines += ['', 'Every other line of code is the base notebook\'s.']
    return '\n'.join(lines) + '\n'


def build(m, base_nb, base_meta, patches, guard=True, strict=False):
    """(notebook, info). With patches=[] and guard=False every code cell equals the base's."""
    nb = copy.deepcopy(base_nb)
    frozen, raw = decode_frozen(nb)
    frozen_patches = [p for p in patches if p.scope.startswith('frozen')]
    outer_patches = [p for p in patches if p.scope.startswith('outer')]
    applied = apply({'frozen': frozen}, frozen_patches)
    new_sha = None
    if frozen_patches:
        new_raw = encode_frozen(frozen)
        new_sha = sha256_bytes(new_raw)
        cell = nb['cells'][FROZEN_CELL]
        text = src(cell)
        text = _B64.sub(lambda _: f"FROZEN_B64 = '{base64.b64encode(new_raw).decode('ascii')}'", text, count=1)
        text = _SHA.sub(lambda _: f"FROZEN_SHA256 = '{new_sha}'", text, count=1)
        set_src(cell, text)
    elif encode_frozen(frozen) != raw:
        raise ValueError('frozen payload does not round-trip byte for byte')
    applied += apply({'outer': nb}, outer_patches)
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            c['outputs'] = []
            c['execution_count'] = None
    if guard:
        first = next(i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code')
        nb['cells'].insert(first, dict(id=GUARD_CELL_ID, cell_type='code', metadata={}, outputs=[], execution_count=None,
                                       source=guard_source(P.effective_manifest(m), strict)))
    nb['cells'].insert(0, dict(id=NOTICE_CELL_ID, cell_type='markdown', metadata={},
                               source=notice_source(m, base_meta, applied, new_sha, strict, guard)))
    return nb, dict(applied=applied, frozen_sha256=new_sha or sha256_bytes(raw))


def kernel_metadata(m, base_meta, owner, slug):
    return {
        'id': f'{owner}/{slug}',
        'title': slug,
        'code_file': f'{slug}.ipynb',
        'language': 'python',
        'kernel_type': 'notebook',
        'is_private': True,
        'enable_gpu': bool(base_meta['enable_gpu']),
        'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': M.mounted_datasets(m),
        'kernel_sources': [],
        'competition_sources': list(base_meta['competition_sources']),
        'model_sources': [],
        'docker_image': base_meta['docker_image'],
        'machine_shape': base_meta.get('machine_shape', 'NvidiaTeslaT4'),
    }


KNOWLEDGE_TABLE = 'dmitriigluzdov/casmi26-natural-product-knowledge-table'


def keep_external_spectra(m):
    """Control variant: the base's external reference spectra (audit #14) are kept. The knowledge table is attached
    at the base's place in the dataset list, so V43_DATASET_SOURCES equals the base list again (no inventory patch),
    and the #14 forbidden patterns are dropped. Everything else, guard included, is the preset's."""
    m = copy.deepcopy(m)
    if KNOWLEDGE_TABLE in {d['id'] for d in m['datasets']}:
        raise ValueError(f'{KNOWLEDGE_TABLE} is already listed')
    entry = dict(id=KNOWLEDGE_TABLE, why='control only: external reference spectra kept (audit #14, frozen cell 36)',
                 planned=False, frozen_inventory=True)
    ids = [d['id'] for d in m['datasets']]
    after = P.BASE_INVENTORY[P.BASE_INVENTORY.index(KNOWLEDGE_TABLE) + 1]
    at = ids.index(after) if after in ids else len(ids)
    m['datasets'].insert(at, entry)
    m['forbidden'] = [f for f in m['forbidden'] if 'external_delta' not in f['pattern'] and 'knowledge-table' not in f['pattern']]
    m['preset'] = m['preset'] + '+keep-external-spectra'
    return m


VARIANTS = {'keep-external-spectra': keep_external_spectra}


def parse_sets(items):
    out = {}
    for item in items or []:
        k, sep, v = item.partition('=')
        if not sep:
            raise SystemExit(f'--set expects KEY=VALUE, got {item!r}')
        out[k.strip()] = v.strip()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--preset', required=True, help='r0a or r0b (reads r0/manifest.<preset>.json)')
    ap.add_argument('--out', required=True, help='output directory (created)')
    ap.add_argument('--slug', help='[owner/]kernel slug (default: <kaggle_owner>/casmi26-<preset>)')
    ap.add_argument('--strict', action='store_true', help='reject planned artifacts; the guard raises on any violation')
    ap.add_argument('--variant', choices=sorted(VARIANTS), help='control variant of the preset (not for submission)')
    ap.add_argument('--set', action='append', metavar='KEY=VALUE', help=f'config constant ({", ".join(P.SETTABLE)})')
    a = ap.parse_args(argv)
    m = M.validate(M.load(manifest_path(a.preset)), strict=a.strict)
    if m['preset'] != a.preset:
        raise SystemExit(f'manifest preset {m["preset"]!r} != {a.preset!r}')
    if a.variant:
        m = M.validate(VARIANTS[a.variant](m), strict=a.strict)
    base_nb, base_meta = load_base(m)
    owner, _, slug = (a.slug or f'casmi26-{a.preset}').rpartition('/')
    owner = owner or m['kaggle_owner']
    sets = parse_sets(a.set)
    patches = P.manifest_patches(m) + (P.config_patches(src(base_nb['cells'][P.CONFIG_CELL]), sets) if sets else [])
    nb, info = build(m, base_nb, base_meta, patches, guard=True, strict=a.strict)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f'{slug}.ipynb'), 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write('\n')
    with open(os.path.join(a.out, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(kernel_metadata(m, base_meta, owner, slug), f, indent=2)
        f.write('\n')
    print(f'wrote {a.out}/{slug}.ipynb ({owner}/{slug}); preset {a.preset}, strict={a.strict}, '
          f'FROZEN_SHA256 {info["frozen_sha256"]}')
    for p, n in info['applied']:
        print(f'  patched {p.scope:<10} x{n}  {p.why}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
