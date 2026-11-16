"""R0 provenance manifest: schema constants, load and validate (one JSON file per preset, r0/manifest.<preset>.json).

A manifest names the base notebook, the docker image, every mounted dataset and every file the notebook loads
("artifact"), with where the file came from and how the pipeline finds it. Schema (all keys required unless marked):

  preset, summary (optional), kaggle_owner, competition,
  base_notebook {slug, version, sha256, file}      file = path of the stored copy, relative to solutions/fusion-v4n
  docker_image                                     must equal the base kernel's pin
  datasets [{id: owner/slug, why, planned: bool, frozen_inventory: bool, interim (optional): bool}]
                                                   interim = public original of a planned artifact, attached until ours
                                                   is pinned (strict builds refuse it)
                                                   uploaded (optional) = {version, dataset_id, created_utc, checked}:
                                                   the Kaggle version of our dataset the pins were checked against
  switches (optional) {growth_supplement: keep|neutralise, spectral_library_bit: keep|zero|own-mask,
                       xlib_promote: off|strict|primary|overlay, scorer: public|s80|blend-s80,
                       network_rerank: off|n1c|n1c-035}   see patches.py, xlib_step.py, n1c_step.py
                                                   and scorer_step.py
  assembled (optional) {dataset id: summary of the r0/datasets.py BUILD.json it was pinned from}
  when (optional, on a dataset or artifact) {switch: value or [values]}: present only in builds with that switch
                                                   value (one of the values) (select())
  bundle (optional) {why, dataset, position, map {original id: [host id, folder/]}, extra_artifacts, artifacts,
                     planned_datasets}: the V4G layout of the parity runs, built by variants.v4g_bundle
  forbidden [{pattern, why}]                       glob patterns that must match nothing under /kaggle/input
  artifacts [{
    id        '#<audit row>-<name>' (audit rows 1-23), '#d-<name>' display-only, '#c-<name>' competition file,
              '#v-<name>' validation-only (added by validation.ext_manifest in --validation ext builds)
    dataset   a datasets[].id, or 'competitions/<competition>'
    path      inside the dataset; a trailing '/' (or './') marks a directory ("tree": all files below it)
    exclude   (optional, trees) relative prefixes left out of the tree digest
    sha256, size   null allowed while planned (or before the first hashing run, non-strict only)
    status    pinned | planned
    origin    official | author-code | ours
    producer  ours: {script, commit, command} (planned: script or plan); others: {code, ...}
    inputs    [{name, version, sha256}], licence, evidence; an input whose name is another artifact's id must carry
              that artifact's sha256 (e.g. #21 rows -> the #20 nets they were built with)
    resolves  [{pattern, rule, within, within_up, up, contains}]: how the pipeline finds the file (see guard_cell.py)
    pin       (optional) a key of PIN_KEYS: this artifact drives a code pin of the notebook (see patches.py)
    variable  (optional, competition files) content differs between the commit run and the scoring rerun
    role      (optional) decision | marker | check | display | unused
    also_reproduced_by (optional) [{script, result}]: our script that rebuilds this third-party file, and how close
  }]

validate() rejects unknown origins/statuses/rules/pins, missing producers, duplicate ids, unknown datasets and, with
strict=True, any planned artifact or dataset and any artifact without sha256/size.
"""
import json
import re

ORIGINS = ('official', 'author-code', 'ours')
STATUSES = ('pinned', 'planned')
RULES = ('shortest', 'sorted', 'unique', 'all', 'bundle')
ROLES = ('decision', 'marker', 'check', 'display', 'unused')
SWITCHES = {'growth_supplement': ('keep', 'neutralise'), 'spectral_library_bit': ('keep', 'zero', 'own-mask'),
            'xlib_promote': ('off', 'strict', 'primary', 'overlay'), 'scorer': ('public', 's80', 'blend-s80'),
            'network_rerank': ('off', 'n1c', 'n1c-035')}
SWITCH_DEFAULTS = {'growth_supplement': 'keep', 'spectral_library_bit': 'keep', 'xlib_promote': 'off',
                   'scorer': 'public', 'network_rerank': 'off'}   # = the base notebook's behaviour
PIN_KEYS = ('fold0_sha256', 'model_pins/features.py', 'model_pins/model.py', 'model_pins/config.json',
            'model_pins/final_model.pt', 'v3_marker', 'e2_fp_filter', 'full1_glob', 'own_src_mask', 'own_pool_popularity')
TOP_KEYS = ('preset', 'kaggle_owner', 'competition', 'base_notebook', 'docker_image', 'datasets', 'forbidden', 'artifacts')
ART_KEYS = ('id', 'dataset', 'path', 'sha256', 'size', 'status', 'origin', 'producer', 'inputs', 'licence', 'evidence',
            'resolves')
ENTRY_KEYS = {'pattern', 'rule', 'within', 'within_up', 'up', 'contains'}

_ID = re.compile(r'^#(\d+|d|c|v)-[A-Za-z0-9_.+-]+$')
_DATASET = re.compile(r'^[a-z0-9][a-z0-9-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$')
_SHA = re.compile(r'^[0-9a-f]{64}$')
_UNSAFE = re.compile(r"['\"\\\n]")


class ManifestError(ValueError):
    """Raised by validate() with every problem found, one per line."""


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def switches(m):
    """Switch values of the manifest, defaults filled in."""
    return {**SWITCH_DEFAULTS, **(m.get('switches') or {})}


def competition_id(m):
    return 'competitions/' + m['competition']


def mounted_datasets(m):
    """Dataset ids attached to the kernel: every listed dataset that is not planned."""
    return [d['id'] for d in m['datasets'] if not d.get('planned')]


def is_tree(path):
    return path.endswith('/') or path in ('.', './')


def entry_key(e):
    """Identity of a resolves entry: artifacts sharing it form one 'all' group."""
    return (e['pattern'], e.get('rule', 'shortest'), e.get('within'), e.get('within_up', 0), e.get('up', 0),
            e.get('contains'))


def _nonempty(v):
    return isinstance(v, str) and v.strip() != ''


def problems(m, strict=False):
    """Every schema violation of manifest `m` as a list of strings (empty = valid)."""
    out = []
    if not isinstance(m, dict):
        return ['manifest is not a JSON object']
    for k in TOP_KEYS:
        if k not in m:
            out.append(f'missing top-level key {k!r}')
    if out:
        return out
    b = m['base_notebook']
    for k in ('slug', 'version', 'sha256', 'file'):
        if not _nonempty(b.get(k)):
            out.append(f'base_notebook.{k} missing')
    if _nonempty(b.get('sha256')) and not _SHA.match(b['sha256']):
        out.append('base_notebook.sha256 is not a sha256 hex digest')
    if not _nonempty(m['docker_image']):
        out.append('docker_image missing')
    if not _nonempty(m['competition']):
        out.append('competition missing')

    ds_ids = set()
    for d in m['datasets']:
        i = d.get('id')
        if not isinstance(i, str) or not _DATASET.match(i):
            out.append(f'dataset id {i!r} is not owner/slug')
            continue
        if i in ds_ids:
            out.append(f'duplicate dataset {i}')
        ds_ids.add(i)
        if not _nonempty(d.get('why')):
            out.append(f'dataset {i}: why missing')
        for flag in ('planned', 'frozen_inventory'):
            if not isinstance(d.get(flag), bool):
                out.append(f'dataset {i}: {flag} must be true or false')
        if strict and d.get('planned'):
            out.append(f'dataset {i} is planned (strict)')
        out.extend(_when_problems(f'dataset {i}', d))
        if 'interim' in d and not isinstance(d['interim'], bool):
            out.append(f'dataset {i}: interim must be true or false')
        if strict and d.get('interim'):
            out.append(f'dataset {i} is interim (strict)')
    slugs = [i.split('/', 1)[1] for i in ds_ids]
    for s in sorted({s for s in slugs if slugs.count(s) > 1}):
        out.append(f'two datasets share the slug {s!r}: the legacy mount layout cannot tell them apart')

    for k, v in (m.get('switches') or {}).items():
        if k not in SWITCHES or v not in SWITCHES[k]:
            out.append(f'switch {k}={v!r} unknown (allowed: {SWITCHES})')
    if 'bundle' in m:
        bd = m['bundle']
        host_ok = ds_ids | {bd.get('dataset', {}).get('id')}
        for orig, hp in (bd.get('map') or {}).items():
            if not _DATASET.match(orig) or not (isinstance(hp, list) and len(hp) == 2 and hp[0] in host_ok and hp[1].endswith('/')):
                out.append(f'bundle map {orig}: needs [listed host id, folder/]')
        for k in ('extra_artifacts', 'artifacts', 'planned_datasets'):
            if not isinstance(bd.get(k, []), list):
                out.append(f'bundle {k} must be a list')
    for f in m['forbidden']:
        if not _nonempty(f.get('pattern')) or not _nonempty(f.get('why')):
            out.append(f'forbidden entry {f!r} needs pattern and why')

    valid_ds = ds_ids | {competition_id(m)}
    planned_ds = {d['id'] for d in m['datasets'] if d.get('planned')}
    seen, patterns = set(), set()
    for a in m['artifacts']:
        for e in a.get('resolves') or []:
            if isinstance(e, dict) and _nonempty(e.get('pattern')):
                patterns.add(e['pattern'])
    pin_values = {}
    for a in m['artifacts']:
        aid = a.get('id')
        tag = f'artifact {aid}'
        missing = [k for k in ART_KEYS if k not in a]
        if missing:
            out.append(f'{tag}: missing {", ".join(missing)}')
            continue
        if not isinstance(aid, str) or not _ID.match(aid):
            out.append(f'{tag}: id must look like #<row>-<name>, #d-<name> or #c-<name>')
        if aid in seen:
            out.append(f'duplicate artifact id {aid}')
        seen.add(aid)
        if a['dataset'] not in valid_ds:
            out.append(f'{tag}: dataset {a["dataset"]!r} is not listed')
        p = a['path']
        if not _nonempty(p) or p.startswith('/') or '..' in p.split('/') or _UNSAFE.search(p):
            out.append(f'{tag}: path {p!r} must be relative, without .. or quotes')
        if 'exclude' in a and (not is_tree(p) or not all(_nonempty(x) for x in a['exclude'])):
            out.append(f'{tag}: exclude is only for directory artifacts')
        if a['status'] not in STATUSES:
            out.append(f'{tag}: unknown status {a["status"]!r}')
        if a['origin'] not in ORIGINS:
            out.append(f'{tag}: unknown origin {a["origin"]!r}')
        if a['sha256'] is not None and not (isinstance(a['sha256'], str) and _SHA.match(a['sha256'])):
            out.append(f'{tag}: sha256 is not a hex digest')
        if a['size'] is not None and not (isinstance(a['size'], int) and a['size'] >= 0):
            out.append(f'{tag}: size must be a non-negative integer')
        variable = bool(a.get('variable'))
        if variable and a['dataset'] != competition_id(m):
            out.append(f'{tag}: only competition files may be variable')
        if a['status'] == 'pinned' and a['dataset'] in planned_ds:
            out.append(f'{tag}: pinned in a planned dataset')
        if strict:
            if a['status'] == 'planned':
                out.append(f'{tag}: planned (strict)')
            elif not variable and (a['sha256'] is None or a['size'] is None):
                out.append(f'{tag}: sha256/size missing (strict)')
        out.extend(_producer_problems(tag, a, strict))
        if not isinstance(a['inputs'], list) or not all(isinstance(x, dict) and _nonempty(x.get('name')) for x in a['inputs']):
            out.append(f'{tag}: inputs must be a list of {{name, version, sha256}}')
        if not _nonempty(a['licence']):
            out.append(f'{tag}: licence missing')
        if not _nonempty(a['evidence']):
            out.append(f'{tag}: evidence missing')
        out.extend(_when_problems(tag, a))
        for r in a.get('also_reproduced_by', []):
            if not (isinstance(r, dict) and _nonempty(r.get('script')) and _nonempty(r.get('result'))):
                out.append(f'{tag}: also_reproduced_by entries need script and result')
        if 'role' in a and a['role'] not in ROLES:
            out.append(f'{tag}: unknown role {a["role"]!r}')
        out.extend(_resolve_problems(tag, a, patterns))
        if 'pin' in a:
            if a['pin'] not in PIN_KEYS:
                out.append(f'{tag}: unknown pin {a["pin"]!r}')
            else:
                pin_values.setdefault(a['pin'], []).append((_pin_value(a), a.get('when')))
    out.extend(_path_pin_problems(m))
    out.extend(_input_problems(m, strict))
    for k, vals in sorted(pin_values.items()):
        # artifacts that can be in one build (compatible `when`) must agree; e.g. the public #3 bundle (scorer public |
        # blend-s80) and ours (scorer s80) carry the same model_pins/* keys with other sha256
        clash = sorted({str(v) for i, (v, w) in enumerate(vals) for v2, w2 in vals[i + 1:] if v != v2 and _when_compatible(w, w2)}
                       | {str(v2) for i, (v, w) in enumerate(vals) for v2, w2 in vals[i + 1:] if v != v2 and _when_compatible(w, w2)})
        if clash:
            out.append(f'pin {k}: artifacts disagree ({clash})')
    return out


def _when_compatible(w1, w2):
    """True when some switch setting selects both entries (their `when` values overlap on every shared switch)."""
    w1, w2 = w1 or {}, w2 or {}
    return all(set(_when_values(w1[k])) & set(_when_values(w2[k])) for k in set(w1) & set(w2))


def _pin_value(a):
    e = (a.get('resolves') or [{}])[0]
    if a['pin'] == 'e2_fp_filter':
        return e.get('contains')
    if a['pin'] in ('v3_marker', 'full1_glob', 'own_src_mask', 'own_pool_popularity'):
        return e.get('pattern')
    return a.get('sha256')


def _when_problems(tag, entry):
    w = entry.get('when')
    if w is None:
        return []
    if not isinstance(w, dict) or not w or any(k not in SWITCHES or not _when_values(v) or
                                                any(x not in SWITCHES[k] for x in _when_values(v)) for k, v in w.items()):
        return [f'{tag}: when must map switch names to allowed values (one or a list), got {w!r}']
    return []


def _when_values(v):
    """The values a `when` entry accepts: a single value or a non-empty list of them."""
    if isinstance(v, str):
        return [v]
    return list(v) if isinstance(v, list) and v and all(isinstance(x, str) for x in v) else []


def select(m):
    """The manifest as built: datasets and artifacts whose `when` does not match the switches are left out."""
    import copy
    sw = switches(m)
    keep = lambda e: all(sw[k] in _when_values(v) for k, v in (e.get('when') or {}).items())
    m = copy.deepcopy(m)
    m['datasets'] = [d for d in m['datasets'] if keep(d)]
    m['artifacts'] = [a for a in m['artifacts'] if keep(a)]
    return m


def _path_pin_problems(m):
    """A pinned artifact outside the base dataset whose pin is a path (fp filter, FP-bank glob, v3 marker) must carry
    its own dataset slug in the pin value: '/<slug>/<folder>/' for the filter, '<slug>/...' for the patterns. Otherwise
    the patched code would still match the base dataset's copies too (the filter keeps every match, the FP-bank glob
    takes an unsorted [0])."""
    from r0 import patches as P
    out = []
    for a in m['artifacts']:
        key = a.get('pin')
        if key not in P.PATH_PINS or a.get('status') != 'pinned' or a.get('dataset') in P.PATH_PINS[key]:
            continue
        slug = a['dataset'].split('/', 1)[1]
        e = (a.get('resolves') or [{}])[0]
        value = e.get('contains') if key == 'e2_fp_filter' else e.get('pattern')
        folder = a['path'].rsplit('/', 1)[0] if '/' in a['path'] else ''
        if key == 'e2_fp_filter':
            ok = value == f'/{slug}/{folder}/'
        else:
            ok = isinstance(value, str) and value.startswith(f'{slug}/')
        if not ok:
            want = f"'/{slug}/{folder}/'" if key == 'e2_fp_filter' else f"'{slug}/...'"
            out.append(f"artifact {a['id']}: pin {key} must name its dataset ({want}), got {value!r}")
    return out


def _input_problems(m, strict):
    """An input named after another artifact of the manifest (e.g. #21-rank-train built with '#20-fp-single-s2') must
    record that artifact's sha256: rows built with other nets than the ones mounted are refused. Strict: recorded at all."""
    out = []
    sha = {a.get('id'): a.get('sha256') for a in m['artifacts']}
    for a in m['artifacts']:
        for x in a.get('inputs') or []:
            if not isinstance(x, dict) or x.get('name') not in sha:
                continue
            want, got = sha[x['name']], x.get('sha256')
            if got is None:
                if strict:
                    out.append(f"artifact {a['id']}: input {x['name']} has no sha256 (strict)")
            elif want is not None and got != want:
                out.append(f"artifact {a['id']}: built with {x['name']} sha256 {got}, but the manifest has {want}")
    return out


def _producer_problems(tag, a, strict):
    p = a['producer']
    if not isinstance(p, dict):
        return [f'{tag}: producer must be an object']
    if a['origin'] == 'ours':
        if strict and not all(_nonempty(p.get(k)) for k in ('script', 'commit', 'command')):
            return [f'{tag}: producer needs script, commit and command (strict)']
        if _nonempty(p.get('script')):
            return []
        if a['status'] == 'planned' and _nonempty(p.get('plan')):
            return []
        return [f'{tag}: producer missing (ours needs a script, or a plan while planned)']
    if not _nonempty(p.get('code')):
        return [f'{tag}: producer.code missing (where the author\'s code lives)']
    return []


def _resolve_problems(tag, a, patterns):
    out = []
    rs = a['resolves']
    if not isinstance(rs, list) or not rs:
        return [f'{tag}: resolves must be a non-empty list']
    for e in rs:
        if not isinstance(e, dict) or not _nonempty(e.get('pattern')):
            out.append(f'{tag}: resolves entry {e!r} needs a pattern')
            continue
        extra = set(e) - ENTRY_KEYS
        if extra:
            out.append(f'{tag}: unknown resolves keys {sorted(extra)}')
        if e.get('rule', 'shortest') not in RULES:
            out.append(f'{tag}: unknown rule {e.get("rule")!r}')
        for k in ('pattern', 'within', 'contains'):
            if e.get(k) is not None and (not isinstance(e[k], str) or _UNSAFE.search(e[k])):
                out.append(f'{tag}: resolves.{k} must be a string without quotes or backslashes')
        for k in ('up', 'within_up'):
            if not isinstance(e.get(k, 0), int) or e.get(k, 0) < 0:
                out.append(f'{tag}: resolves.{k} must be a non-negative integer')
        w = e.get('within')
        if w is not None and w not in patterns:
            out.append(f'{tag}: within {w!r} is not the pattern of any artifact (the anchor file must be tracked)')
    return out


def validate(m, strict=False):
    """Return `m` if it is valid, else raise ManifestError listing every problem."""
    found = problems(m, strict=strict)
    if found:
        raise ManifestError('\n'.join(found))
    return m
