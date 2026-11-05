"""R0 patch table: anchored text patches of the MIDX notebook, derived from a manifest (pins) and from --set (config).

A patch is (scope, anchor, replacement, expected_count). scope is 'outer' or 'frozen' (every code cell of the outer
notebook or of the decoded FROZEN_B64 payload) or 'outer:N' / 'frozen:N' (one code cell, index in that notebook).
build_r0.apply() replaces every occurrence of the anchor and fails unless it occurs exactly expected_count times.

Every patch here is derived, so pinning a new artifact needs a manifest edit and no code edit. A site is patched only
when the manifest's value differs from the base notebook's; for artifact pins only when every artifact carrying the pin
is `pinned` (a planned artifact leaves the base code as it is and the guard reports it). Sites (evidence: the base
notebook stored in reference/midx/, frozen cell numbers as in the decoded payload):

  inventory       frozen 54 `V43_DATASET_SOURCES`: the receipt hashes these mounts and asserts that every one of them
                  is mounted; value = datasets with frozen_inventory=true that are attached in this build
  fold0_sha256    frozen 26 `assert sha256(FOLD0_PATH) == '...'`                         (artifact sha256)
  model_pins/*    outer 8 `MODEL_PINS`, one line per bundle file                           (artifact sha256)
  v3_marker       frozen 26 `V3MOD = os.path.dirname(find('casmi26-v3-models/**/ranker_0.pkl'))` (resolves[0].pattern)
  e2_fp_filter    frozen 32 eng_runner `if 'casmi26-fp-models-v2' in p` (escaped inside a string literal) (resolves[0].contains)
  full1_glob      frozen 37 `glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', ...)`  (resolves[0].pattern)

effective_manifest() is the manifest the guard embeds: pattern pins that are not applied yet carry the base value.
"""
import ast
import copy
from dataclasses import dataclass

BASE_INVENTORY = ['dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets', 'dmitriigluzdov/casmi26-pubchem-popularity-prior',
                  'dmitriigluzdov/casmi26-natural-product-panel-benchmark', 'dmitriigluzdov/casmi26-natural-product-knowledge-table',
                  'dmitriigluzdov/casmi26-fold-safe-fpnet']

# pin key -> (scope, template, base value, why); the anchor is template.format(base), the replacement template.format(new)
PIN_SITES = {
    'fold0_sha256': ('frozen:26', "'{}'", 'ddf6eaaa8e541a16e3f0357ed30f0346e529054f75d5619aedb6024dcb1bd7f0',
                     'fold-safe FPNet checkpoint sha256 pin'),
    'model_pins/features.py': ('outer:8', '"features.py": "{}"', 'a97ad9b3ab3711517864d56e497e1672cb29bb05683c72b52db9f9b0a17b1455',
                               'neural bundle pin (MODEL_PINS)'),
    'model_pins/model.py': ('outer:8', '"model.py": "{}"', '2547418857386d1c2513fd1ab6c70961e6a96e73d9d495bbfe3052197e69dc39',
                            'neural bundle pin (MODEL_PINS)'),
    'model_pins/config.json': ('outer:8', '"config.json": "{}"', '563fb2a2a81ca48ea094f9ab78c157a48a6e9a5503e85e6ce8f0fb3615c1cc03',
                               'neural bundle pin (MODEL_PINS)'),
    'model_pins/final_model.pt': ('outer:8', '"final_model.pt": "{}"', '44436b2daec64373e66f9120dd2389c24fc83dd9430ebeeac18e3cb49dcb9642',
                                  'neural bundle pin (MODEL_PINS)'),
    'v3_marker': ('frozen:26', "find('{}')", 'casmi26-v3-models/**/ranker_0.pkl', 'folder marker of the PubChem-channel FPNets'),
    'e2_fp_filter': ('frozen:32', "if \\'{}\\' in p", 'casmi26-fp-models-v2', 'engine-2 FP model folder filter'),
    'full1_glob': ('frozen:37', "glob.glob('/kaggle/input/**/{}', recursive=True)", 'casmi26-fpnet-full1/**/fpnet_full1.pt',
                   'engine-1 FP bank glob'),
}
# dataset whose copy the base pattern of these pins finds; a pinned artifact elsewhere must name its own dataset slug
PATH_PINS = ('v3_marker', 'e2_fp_filter', 'full1_glob')
BASE_PIN_DATASET = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'
INVENTORY_SITE = ('frozen:54', 'V43_DATASET_SOURCES = {!r}')

CONFIG_CELL = 1          # outer code cell holding the configuration constants
SETTABLE = ('VARIANT', 'RRF_OFFSET', 'COMMIT_MODE', 'OUTSIDERS_PER_MOLECULE', 'TIME_GUARD_HOURS', 'QUIET_LOGS',
            'ENABLE_TAIL_SLOT', 'PHYSICAL_POST_SECONDS', 'PHYSICAL', 'PROVENANCE', 'FRAG_ON_V2', 'ENABLE_K14_DEDUP',
            'POP_W', 'SPEC_W', 'NP_W', 'LIB_HIT_GATE', 'PIN_OLD_LEADER', 'OUTSIDER_FILL')


@dataclass(frozen=True)
class Patch:
    scope: str
    anchor: str
    replacement: str
    expected_count: int = 1
    why: str = ''


def pin_value(art, key):
    e = art['resolves'][0]
    if key == 'e2_fp_filter':
        return e.get('contains')
    if key in ('v3_marker', 'full1_glob'):
        return e['pattern']
    return art['sha256']


def inventory(manifest):
    """V43_DATASET_SOURCES for this build: frozen-inventory datasets that are attached."""
    return [d['id'] for d in manifest['datasets'] if d['frozen_inventory'] and not d['planned']]


def pin_states(manifest):
    """{pin key: (value, applied)}: applied when every artifact with the pin is pinned and they agree on a value."""
    by_pin = {}
    for a in manifest['artifacts']:
        if a.get('pin'):
            by_pin.setdefault(a['pin'], []).append(a)
    out = {}
    for key, arts in sorted(by_pin.items()):
        values = {pin_value(a, key) for a in arts}
        value = next(iter(values)) if len(values) == 1 else None
        out[key] = (value, value is not None and all(a['status'] == 'pinned' for a in arts))
    return out


def manifest_patches(manifest):
    """Patches implied by the manifest; empty when it matches the base notebook."""
    out = []
    inv = inventory(manifest)
    if inv != BASE_INVENTORY:
        scope, tmpl = INVENTORY_SITE
        out.append(Patch(scope, tmpl.format(BASE_INVENTORY), tmpl.format(inv), 1,
                         'receipt inventory = attached frozen-inventory datasets'))
    for key, (value, applied) in pin_states(manifest).items():
        scope, tmpl, base, why = PIN_SITES[key]
        if applied and value != base:
            out.append(Patch(scope, tmpl.format(base), tmpl.format(value), 1, f'{why}: {key} -> {value}'))
    return out


def effective_manifest(manifest):
    """The manifest as the built code behaves, for the guard: a pattern/contains pin that is not applied yet (an
    artifact is still planned) leaves the base code in place, so its target value is set back to the base value in
    every resolves entry (pattern, within, contains) that uses it."""
    m = copy.deepcopy(manifest)
    for key, (value, applied) in pin_states(m).items():
        base = PIN_SITES[key][2]
        if key not in ('v3_marker', 'e2_fp_filter', 'full1_glob') or applied or value in (None, base):
            continue
        for a in m['artifacts']:
            for e in a['resolves']:
                for field in ('pattern', 'within', 'contains'):
                    if e.get(field) == value:
                        e[field] = base
    return m


def _literal(text):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def config_patches(cell_source, sets):
    """Patches for --set KEY=VALUE on the outer config cell. `sets` maps names in SETTABLE to value strings."""
    bad = sorted(set(sets) - set(SETTABLE))
    if bad:
        raise KeyError(f'not settable: {bad}; settable: {", ".join(SETTABLE)}')
    tree = ast.parse(cell_source)
    stmts = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        t = node.targets[0]
        names = [t.id] if isinstance(t, ast.Name) else (
            [x.id for x in t.elts] if isinstance(t, ast.Tuple) and all(isinstance(x, ast.Name) for x in t.elts) else [])
        for n in names:
            stmts[n] = (node, names)
    out, done = [], set()
    for key in sets:
        if key not in stmts:
            raise KeyError(f'{key} is not assigned in the config cell')
        node, names = stmts[key]
        if id(node) in done:
            continue
        done.add(id(node))
        old = ast.get_source_segment(cell_source, node)
        values = ast.literal_eval(node.value)
        values = list(values) if len(names) > 1 else [values]
        for i, n in enumerate(names):
            if n in sets:
                values[i] = _literal(sets[n])
        new = f'{", ".join(names)} = {", ".join(repr(v) for v in values)}'
        out.append(Patch(f'outer:{CONFIG_CELL}', old, new, 1, f'--set {", ".join(n for n in names if n in sets)}'))
    return out
