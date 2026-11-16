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

Switches (manifest `switches`, defaults = base behaviour 'keep'): growth_supplement=neutralise applies GROWTH_SITES,
spectral_library_bit=zero applies SRC_SITE and SPEC_W = 0.0 in the outer config, spectral_library_bit=own-mask applies
OWN_MASK_SITES (our NIST-free pc_src_mask.npy and pool_popularity.csv, bonus weights unchanged) (switch_patches).

effective_manifest() is the manifest the guard embeds: pattern pins that are not applied yet carry the base value,
growth_pc_* artifacts are marked role 'unused' when the growth supplement is neutralised, and with xlib_promote=off
the switch and the library's `assembled` entry are left out (builds stay byte-identical to those before the switch).
The xlib_promote switch patches no code: it inserts a cell (xlib_step.py). Likewise with scorer=public the switch and
the `scorer` key of every `when` are left out. scorer=s80 needs no code of its own: its four artifacts carry the
model_pins/* pins, so MODEL_PINS (outer 8) is re-pinned by manifest_patches; scorer=blend-s80 inserts a cell
(scorer_step.py).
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
# datasets whose file the base pattern of these pins finds (the V4G copy or the original); a pinned artifact anywhere
# else must name its own dataset slug in the pin value
V4G = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'
PATH_PINS = {'v3_marker': {V4G, 'ahmedberatozer/casmi26-v3-models'},
             'e2_fp_filter': {V4G, 'prvsiyan/casmi26-fp-models-v2'},
             'full1_glob': {V4G, 'ahmedberatozer/casmi26-fpnet-full1'},
             'own_src_mask': {'dmitriigluzdov/casmi26-pubchem-popularity-prior'},
             'own_pool_popularity': {'dmitriigluzdov/casmi26-pubchem-popularity-prior'}}

# switches (manifest `switches`): site list per non-default value; evidence docs/competition/yellow-closure-2026-11-06.md 1.4, 1.5
GROWTH_SITES = [
    ('frozen:34', "for prefix in (\\'delta_pc\\', \\'growth_pc\\'):", "for prefix in (\\'delta_pc\\',):",
     'growth_supplement=neutralise: the PubChem store union skips growth_pc_* (V17_PATCH, frozen cell 34)'),
    ('frozen:26', "for _n in ('delta_pc_mass.npy', 'growth_pc_mass.npy', 'delta_pc_lsynonyms.npy', 'growth_pc_lsynonyms.npy'):",
     "for _n in ('delta_pc_mass.npy', 'delta_pc_lsynonyms.npy'):", 'growth_supplement=neutralise: no presence assert on growth_pc_*'),
    ('frozen:26', "len(_np.load(POP / 'growth_pc_mass.npy', mmap_mode='r'))", '0',
     'growth_supplement=neutralise: the printed growth row count is 0, growth_pc_mass.npy is not opened'),
]
# spectral_library_bit=own-mask: every reader of the two NIST-bearing files, pointed at our rebuilt copies. {} = the
# pattern of the artifact with pin own_src_mask / own_pool_popularity (it names our dataset, so the shortest match is ours).
# pool_src_mask.npy has no reader in the chain (only pool_popularity.csv, built from it, is read).
OWN_MASK_SITES = [
    ('own_src_mask', 'frozen:26',
     "assert os.path.exists(os.path.join(os.environ['CASMI_POP_DIR'], 'pc_src_mask.npy')), 'pc_src_mask.npy missing'",
     "os.environ['CASMI_SRC_MASK'] = find('{}'); assert os.path.exists(os.environ['CASMI_SRC_MASK']), 'pc_src_mask.npy missing'",
     'own-mask: pc_src_mask.npy found by its own pattern (frozen 26 existence assert), handed on as CASMI_SRC_MASK'),
    ('own_src_mask', 'frozen:34', "np.load(os.path.join(_POP_DIR, \\'pc_src_mask.npy\\'), mmap_mode=\\'r\\')",
     "np.load(os.environ[\\'CASMI_SRC_MASK\\'], mmap_mode=\\'r\\')",
     'own-mask: the PubChem-channel worker loads CASMI_SRC_MASK (V17_PATCH init_worker)'),
    ('own_pool_popularity', 'outer:15', "glob.glob(str(input_root / '**/pool_popularity.csv'), recursive=True)",
     "glob.glob(str(input_root / '**/{}'), recursive=True)", 'own-mask: MIDX final layer reads our pool_popularity.csv'),
    ('own_pool_popularity', 'frozen:12', "pd.read_csv(POP / 'pool_popularity.csv', usecols=cols)",
     "pd.read_csv(sorted(glob.glob('/kaggle/input/**/{}', recursive=True), key=len)[0], usecols=cols)",
     'own-mask: the display table of frozen cell 12 reads our pool_popularity.csv'),
]
SRC_SITE = ('frozen:26', 'SRC_BONUS, SRC_BITS = 0.5, 1', 'SRC_BONUS, SRC_BITS = 0, 1',
            'spectral_library_bit=zero: no PubChem-channel bonus for the spectral-library depositor bit (includes NIST MSDC)')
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
    if key in ('v3_marker', 'full1_glob', 'own_src_mask', 'own_pool_popularity'):
        return e['pattern']
    return art['sha256']


def inventory(manifest):
    """V43_DATASET_SOURCES for this build: frozen-inventory datasets that are attached."""
    return [d['id'] for d in manifest['datasets'] if d['frozen_inventory'] and not d['planned']]


def pin_states(manifest):
    """{pin key: (value, applied)}: applied when every artifact with the pin is pinned and they agree on a value. Only
    the artifacts the manifest's switches select count (manifest.select), so the public #3 bundle and ours (switch
    scorer) never compete for MODEL_PINS."""
    from r0 import manifest as M
    by_pin = {}
    for a in M.select(manifest)['artifacts']:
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
        if key not in PIN_SITES:
            continue                                       # switch-driven pins (own_*): see switch_patches
        scope, tmpl, base, why = PIN_SITES[key]
        if applied and value != base:
            out.append(Patch(scope, tmpl.format(base), tmpl.format(value), 1, f'{why}: {key} -> {value}'))
    return out


def switch_patches(manifest, config_cell_source):
    """Patches of the manifest's switches (patches for the base value 'keep' are none)."""
    from r0 import manifest as M
    sw = M.switches(manifest)
    out = []
    if sw['growth_supplement'] == 'neutralise':
        out += [Patch(scope, a, r, 1, why) for scope, a, r, why in GROWTH_SITES]
    if sw['spectral_library_bit'] == 'own-mask':
        states = pin_states(manifest)
        for key, scope, anchor, repl, why in OWN_MASK_SITES:
            value, applied = states.get(key, (None, False))
            if not applied:
                raise ValueError(f'spectral_library_bit=own-mask needs a pinned artifact with pin {key}')
            out.append(Patch(scope, anchor, repl.format(value), 1, f'{why} ({value})'))
    if sw['spectral_library_bit'] == 'zero':
        scope, a, r, why = SRC_SITE
        out.append(Patch(scope, a, r, 1, why))
        p = config_patches(config_cell_source, {'SPEC_W': '0.0'})[0]
        out.append(Patch(p.scope, p.anchor, p.replacement, 1, 'spectral_library_bit=zero: SPEC_W 0.0 in the MIDX final layer'))
    return out


def effective_manifest(manifest):
    """The manifest as the built code behaves, for the guard: a pattern/contains pin that is not applied yet (an
    artifact is still planned) leaves the base code in place, so its target value is set back to the base value in
    every resolves entry (pattern, within, contains) that uses it."""
    from r0 import manifest as M
    from r0 import scorer_step as SS
    from r0 import xlib_step as XS
    m = copy.deepcopy(manifest)
    if M.switches(m)[SS.SWITCH] == 'public':
        # builds with the public scorer embed the manifest as it was before the switch existed (byte identity): no
        # switch entry, no s80 entry (select() leaves them out already; done here too for an unselected manifest) and
        # no `scorer` condition on the public #3 entries
        if SS.SWITCH in (m.get('switches') or {}):
            del m['switches'][SS.SWITCH]
        public = lambda e: 'public' in M._when_values((e.get('when') or {}).get(SS.SWITCH, 'public'))
        m['datasets'] = [d for d in m['datasets'] if public(d)]
        m['artifacts'] = [a for a in m['artifacts'] if public(a)]
        for e in m['datasets'] + m['artifacts']:
            w = e.get('when')
            if w and SS.SWITCH in w:
                del w[SS.SWITCH]
                if not w:
                    del e['when']
    if M.switches(m)['network_rerank'] == 'off' and 'network_rerank' in (m.get('switches') or {}):
        del m['switches']['network_rerank']   # off builds embed the manifest as before the switch existed
    if M.switches(m)[XS.SWITCH] == 'off':
        # builds without the promotion step embed the manifest as it was before the switch existed (byte identity):
        # no switch entry, no record of the library's assembly (its dataset and artifacts are left out by select())
        if XS.SWITCH in (m.get('switches') or {}):
            del m['switches'][XS.SWITCH]
        if XS.DATASET in (m.get('assembled') or {}):
            del m['assembled'][XS.DATASET]
    if M.switches(m)['growth_supplement'] == 'neutralise':
        for a in m['artifacts']:
            if a['path'].startswith('growth_pc_'):
                a['role'] = 'unused'                       # mounted, but the patched code reads none of them
    if M.switches(m)['spectral_library_bit'] == 'own-mask':
        for a in m['artifacts']:
            if a['id'] in ('#13-pop-pc-src-mask', '#13-pop-pool-popularity'):
                a['role'] = 'unused'                       # the author's copies; ours are read instead
    for key, (value, applied) in pin_states(m).items():
        if key not in ('v3_marker', 'e2_fp_filter', 'full1_glob') or applied or value in (None, PIN_SITES[key][2]):
            continue
        base = PIN_SITES[key][2]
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
