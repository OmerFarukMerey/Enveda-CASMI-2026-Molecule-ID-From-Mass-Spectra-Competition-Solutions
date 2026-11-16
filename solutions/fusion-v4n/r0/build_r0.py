"""Build an R0 Kaggle notebook: the stored MIDX notebook, patched as the preset's manifest says, with the provenance guard.

usage: python solutions/fusion-v4n/r0/build_r0.py --preset r0a --out DIR [--slug [OWNER/]SLUG] [--strict] [--set KEY=VALUE ...]
       [--switch growth_supplement=keep|neutralise] [--switch spectral_library_bit=keep|zero|own-mask]
       [--switch xlib_promote=off|strict|primary] [--switch scorer=public|s80|blend-s80] [--variant NAME ...]
       [--validation mix [--val-n 400] [--val-seed 0] [--val-max-spec 4] [--val-pool-purge]]
       [--validation ext --val-n N [--val-seed 0] [--val-max-spec 4] [--val-ext-dir data/r0/upload/casmi26-r0-valext]]
Variants (r0/variants.py): v4g-bundle (the V4G layout of the 2026-11-05 parity runs), keep-external-spectra and
public-engine2 (controls), own-engine2 (r0a with our engine-2 nets and the rows built with them; default slug casmi26-r0a-e2own).
--switch xlib_promote=strict|primary (r0/xlib_step.py) inserts the external-library promotion cell after the MIDX final
layer and attaches ilkeryasin8/casmi26-r0-xlib; off (the default) changes nothing.
--switch network_rerank=n1c|n1c-035 (r0/n1c_step.py) inserts the in-test network rerank after the MIDX final layer,
before the library step. --switch scorer=s80|blend-s80 (r0/scorer_step.py) attaches ilkeryasin8/casmi26-r0-scorer-s80: s80 re-pins MODEL_PINS to
our 80-epoch bundle (the #3 dataset is not attached), blend-s80 inserts the second-scorer cell after base cell 9;
public (the default) changes nothing.
--validation (r0/validation.py): the same build plus a held-out validation set built in the kernel, the scoring-rerun path
forced on it, and a dump cell; default slug <slug>-val; never a submission. --validation ext runs the same on the
shipped set of Enveda-180 structures absent from train (r0/val_set_ext.py; ilkeryasin8/casmi26-r0-valext attached and
added to the guard's manifest; --val-n/--val-seed/--val-max-spec must equal the set's); default slug <slug>-ext-val.

Steps: load reference/midx/<base>.ipynb and check its sha256 against the manifest; decode FROZEN_B64 (the embedded 0.465
pipeline notebook); apply the patch table (patches.py: manifest-derived pins and --set config values) to the frozen and
outer code cells, each anchor exactly as often as expected; re-encode FROZEN_B64 and recompute FROZEN_SHA256 when the
frozen payload changed; insert the guard cell (guard_cell.py + the embedded manifest) as the first code cell and a
notice cell listing every change; clear outputs; write DIR/<slug>.ipynb and DIR/kernel-metadata.json (private,
internet off, GPU and docker image as the base, dataset_sources = the manifest's attached datasets, competition kept),
and DIR/BUILD.json (variants, switches, patches, hashes, the assembled datasets the manifest was pinned from). Nothing is pushed.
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
from r0 import validation as VAL  # noqa: E402
from r0 import scorer_step as SS  # noqa: E402
from r0 import variants as V  # noqa: E402
from r0 import xlib_step as XS  # noqa: E402
from r0 import n1c_step as NS  # noqa: E402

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


def notice_source(m, base_meta, applied, frozen_sha, strict, guard, inserted=()):
    base_ds = set(base_meta['dataset_sources'])
    ours = set(M.mounted_datasets(m))
    lines = [f'**R0 build, preset `{m["preset"]}`** (generated by `solutions/fusion-v4n/r0/build_r0.py`; do not edit by hand).',
             '']
    if any(cid == 'r0-val-ext-set' for _, cid, _, _ in inserted):
        lines += ['**VALIDATION BUILD: not a submission.** It replaces the test with Enveda-180 molecules whose structures '
                  'are not in train (`ilkeryasin8/casmi26-r0-valext`), refuses to run on a scoring rerun and leaves no '
                  '`submission.csv`.', '']
    elif any(cid.startswith('r0-val') for _, cid, _, _ in inserted):
        lines += ['**VALIDATION BUILD: not a submission.** It replaces the test with held-out train molecules, refuses to '
                  'run on a scoring rerun and leaves no `submission.csv`.', '']
    lines += [
             f'This is a modified copy of [{m["base_notebook"]["slug"]}](https://www.kaggle.com/code/{m["base_notebook"]["slug"]}) '
             f'({m["base_notebook"]["version"]}), Apache License 2.0. Changes against it:',
             '']
    if guard:
        lines.append(f'- first code cell: provenance guard (dataset whitelist by owner/slug, sha256 pins, path resolution; '
                     f'strict={bool(strict)}), report in `/kaggle/working/provenance_report.json`')
    for p, n in applied:
        lines.append(f'- `{p.scope}`: {p.why or "patch"} ({n}x)')
    for after, cid, _, why in inserted:
        lines.append(f'- new cell `{cid}` ' + (f'after base cell {after}' if after is not None else 'at the end') + f': {why}')
    if frozen_sha:
        lines.append(f'- embedded 0.465 pipeline re-encoded, `FROZEN_SHA256 = {frozen_sha}`')
    for d in sorted(base_ds - ours):
        lines.append(f'- dataset not attached: `{d}`')
    for d in sorted(ours - base_ds):
        lines.append(f'- dataset attached: `{d}`')
    if not applied and not inserted and not (base_ds ^ ours):
        lines.append('- no code patch, same datasets')
    lines += ['', 'Every other line of code is the base notebook\'s.']
    return '\n'.join(lines) + '\n'


def insert_cells(nb, inserts):
    """Insert new code cells: inserts = [(after base cell index, or None for the end, cell id, source, why)]; indices
    refer to the cells as they are before any insertion."""
    n = len(nb['cells'])
    for after, cid, source, _ in sorted(inserts, key=lambda x: n if x[0] is None else x[0], reverse=True):
        at = n if after is None else after + 1
        if not 0 < at <= n:
            raise PatchError(f'cannot insert {cid} after cell {after}')
        nb['cells'].insert(at, dict(id=cid, cell_type='code', metadata={}, outputs=[], execution_count=None, source=source))


def build(m, base_nb, base_meta, patches, guard=True, strict=False, inserts=()):
    """(notebook, info). With patches=[], inserts=() and guard=False every code cell equals the base's."""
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
    insert_cells(nb, inserts)
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            c['outputs'] = []
            c['execution_count'] = None
    if guard:
        first = next(i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code')
        nb['cells'].insert(first, dict(id=GUARD_CELL_ID, cell_type='code', metadata={}, outputs=[], execution_count=None,
                                       source=guard_source(P.effective_manifest(m), strict)))
    nb['cells'].insert(0, dict(id=NOTICE_CELL_ID, cell_type='markdown', metadata={},
                               source=notice_source(m, base_meta, applied, new_sha, strict, guard, inserts)))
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


def git_head():
    import subprocess
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=SOL, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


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
    ap.add_argument('--variant', action='append', choices=sorted(V.VARIANTS), help='control variant (r0/variants.py), repeatable')
    ap.add_argument('--switch', action='append', metavar='KEY=VALUE', help=f'override a manifest switch ({M.SWITCHES})')
    ap.add_argument('--set', action='append', metavar='KEY=VALUE', help=f'config constant ({", ".join(P.SETTABLE)})')
    ap.add_argument('--validation', choices=VAL.MODES, help='full-size validation build (r0/validation.py); never a submission')
    ap.add_argument('--val-n', type=int, default=400, help='validation molecules (5/8 NP panel, 3/8 enveda-180)')
    ap.add_argument('--val-seed', type=int, default=0)
    ap.add_argument('--val-max-spec', type=int, default=4, help='test spectra per validation molecule (at most)')
    ap.add_argument('--val-pool-purge', action='store_true',
                    help='purged answers also leave the pool and the engine lists: only the PubChem channel can list them')
    ap.add_argument('--val-ext-dir', default=VAL.EXT_BUILD_DIR,
                    help='local folder of the valext dataset (BUILD.json, valext/); --validation ext only')
    a = ap.parse_args(argv)
    m = M.load(manifest_path(a.preset))
    if m['preset'] != a.preset:
        raise SystemExit(f'manifest preset {m["preset"]!r} != {a.preset!r}')
    for name in a.variant or []:
        m = V.VARIANTS[name](m)
    if a.switch:
        m = dict(m, switches={**M.switches(m), **parse_sets(a.switch)})
    m = M.validate(M.select(m), strict=a.strict)
    ext = None
    if a.validation == 'ext':
        if a.val_pool_purge:
            raise SystemExit('--val-pool-purge cannot be used with --validation ext (the answers are not in train)')
        ext = VAL.load_ext_build(a.val_ext_dir)
        if (ext['n'], ext['seed'], ext['max_spec']) != (a.val_n, a.val_seed, a.val_max_spec):
            raise SystemExit(f"the valext set is n={ext['n']} seed={ext['seed']} max_spec={ext['max_spec']}; "
                             f"--val-n/--val-seed/--val-max-spec say {a.val_n}/{a.val_seed}/{a.val_max_spec}")
        m = M.validate(VAL.ext_manifest(m, ext), strict=a.strict)
    base_nb, base_meta = load_base(m)
    default_slug = f'casmi26-{a.preset}' + ''.join(V.SLUG_SUFFIX.get(v, '') for v in a.variant or [])
    if a.val_pool_purge and not a.validation:
        raise SystemExit('--val-pool-purge needs --validation')
    if a.validation:
        default_slug += (VAL.POOL_PURGE_SLUG if a.val_pool_purge else '') + (VAL.EXT_SLUG if ext else '') + VAL.SLUG_SUFFIX
    owner, _, slug = (a.slug or default_slug).rpartition('/')
    owner = owner or m['kaggle_owner']
    if a.validation and not slug.endswith(VAL.SLUG_SUFFIX):
        raise SystemExit(f'a validation build needs a slug ending in {VAL.SLUG_SUFFIX!r}, got {slug!r}')
    if not a.validation and slug.endswith(VAL.SLUG_SUFFIX):
        raise SystemExit(f'slug {slug!r} ends in {VAL.SLUG_SUFFIX!r}, which marks validation builds only')
    if a.validation and bool(ext) != slug.endswith(VAL.EXT_SLUG + VAL.SLUG_SUFFIX):
        raise SystemExit(f'slug {slug!r}: {VAL.EXT_SLUG + VAL.SLUG_SUFFIX!r} marks --validation ext builds, and only them')
    sets = parse_sets(a.set)
    cfg = src(base_nb['cells'][P.CONFIG_CELL])
    patches = P.manifest_patches(m) + P.switch_patches(m, cfg) + (P.config_patches(cfg, sets) if sets else [])
    val = None
    if a.validation:
        val = dict(mode=a.validation, n=a.val_n, seed=a.val_seed, max_spec=a.val_max_spec)
        if a.val_pool_purge:
            val['pool_purge'] = True             # only when set: older validation builds stay byte-identical
        if ext:
            val.update(dataset=VAL.EXT_DATASET, val_set_sha256=ext['val_set_sha256'], set_commit=ext['git_commit'])
        fp = VAL.frozen_patch(pool_purge=a.val_pool_purge)
        patches.append(P.Patch(*fp[:3], 1, fp[3]))
        if a.val_pool_purge:
            patches += [P.Patch(scope, anchor, repl, 1, why) for scope, anchor, repl, why in VAL.POOL_PURGE_PATCHES]
    inserts = XS.inserts(m) + NS.inserts(m) + SS.inserts(m)   # NS after XS: insert_cells puts it before the xlib cell
    if val:
        inserts += VAL.inserts(f'{owner}/{slug}', a.val_n, a.val_seed, a.val_max_spec,
                               dict(val, preset=m['preset'], variants=a.variant or [], strict=a.strict, git_commit=git_head()),
                               **({'mode': 'ext'} if ext else {}))
    nb, info = build(m, base_nb, base_meta, patches, guard=True, strict=a.strict, inserts=tuple(inserts))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f'{slug}.ipynb'), 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write('\n')
    with open(os.path.join(a.out, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(kernel_metadata(m, base_meta, owner, slug), f, indent=2)
        f.write('\n')
    record = dict(kernel=f'{owner}/{slug}', preset=m['preset'], variants=a.variant or [], switches=M.switches(m), strict=a.strict,
                  **({'validation': val} if val else {}), set=sets, base_notebook=m['base_notebook'], frozen_sha256=info['frozen_sha256'],
                  notebook_sha256=sha256_bytes(open(os.path.join(a.out, f'{slug}.ipynb'), 'rb').read()),
                  manifest_sha256=sha256_bytes(json.dumps(P.effective_manifest(m), sort_keys=True, separators=(',', ':')).encode()),
                  patches=[dict(scope=p.scope, why=p.why) for p, _ in info['applied']],
                  dataset_sources=M.mounted_datasets(m), assembled=m.get('assembled', {}), git_commit=git_head(),
                  command=['python', 'solutions/fusion-v4n/r0/build_r0.py'] + list(argv if argv is not None else sys.argv[1:]))
    with open(os.path.join(a.out, 'BUILD.json'), 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=1)
        f.write('\n')
    print(f'wrote {a.out}/{slug}.ipynb ({owner}/{slug}); preset {m["preset"]}, switches {M.switches(m)}, strict={a.strict}, '
          f'FROZEN_SHA256 {info["frozen_sha256"]}')
    for p, n in info['applied']:
        print(f'  patched {p.scope:<10} x{n}  {p.why}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
