"""Variants of an R0 manifest (build_r0.py --variant NAME): control layouts of earlier runs, and one step towards r0b.

  v4g-bundle              every original listed in the manifest's `bundle.map` is read from its copy in V4G (or in the
                          popularity prior), V4G is attached at `bundle.position`, the bundle-only artifacts come back,
                          `bundle.artifacts` replace the same ids (engine-2 #17-#22 planned, as then) and
                          `bundle.planned_datasets` are detached again.
                          With --switch growth_supplement=keep --switch spectral_library_bit=keep this is the layout of
                          the parity runs casmi26-r0-parity / -nodecoy of 2026-11-05.
  keep-external-spectra   the knowledge table is attached again at the base's place (audit row #14 kept): the control
                          of casmi26-r0-parity-ctl.
  own-engine2             r0a with our engine-2 nets (#20) and the ranker rows built with them (#21, #22) instead of the
                          public nets and the public-net rows, nothing else: the data is r0/variant.own-engine2.json
                          (pinned by `datasets.py pin`). Each of its datasets takes the place of the one it `replaces`
                          (same position, so the receipt inventory keeps its order), artifacts of a replaced dataset move
                          to the new one (#17-#19: same files, same sha256), its artifacts replace the same ids, and its
                          forbidden patterns are added (any public fp_*.pt under its folder name). Nets and rows come
                          only together: the variant refuses data that lacks one of NETS_AND_ROWS, and validate() checks
                          that #21 names the sha256 of the #20 nets it was built with. Not combinable with v4g-bundle
                          (its bundle describes the public-net layout and is dropped).
  public-engine2          control: r0a with the PUBLIC engine-2 candidate tables #17-#19 and ranker rows #21/#22
                          (r0/variant.public-engine2.json: prvsiyan, sergiomalv, franciscoangulo, megayak; sha256 and size
                          as the guard of casmi26-r0-debundle hashed them) instead of ours. The five datasets take the place
                          of ilkeryasin8/casmi26-r0-engine2 (receipt inventory in that order), nothing else changes (nets
                          #20 are the public ones in r0a already). The T arm of the full-size validation; default slug
                          casmi26-r0a-pube2. Applies to r0a only, not combinable with own-engine2 or v4g-bundle.
v4g-bundle, keep-external-spectra and public-engine2 are controls (CONTROLS), not submission presets; own-engine2 builds
and dry-runs strict.
"""
import copy
import json
import os

from r0 import patches as P

KNOWLEDGE_TABLE = 'dmitriigluzdov/casmi26-natural-product-knowledge-table'
OWN_ENGINE2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'variant.own-engine2.json')
PUBLIC_ENGINE2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'variant.public-engine2.json')
PUBLIC_E2_IDS = ('#17-coco-coco-fp', '#17-coco-coco-mass', '#17-coco-coco-meta', '#17-coco-fp-bits', '#18-bio-bio-fp',
                 '#18-bio-bio-mass', '#18-bio-bio-meta', '#19-pubchemlite-fp', '#19-pubchemlite-mass', '#19-pubchemlite-meta',
                 '#21-rank-train', '#22-sim-rank-rows-nofp')
NETS_AND_ROWS = ('#20-fp-single-s2', '#20-fp-merged-m1', '#21-rank-train', '#22-sim-rank-rows-nofp')


def v4g_bundle(m):
    if 'bundle' not in m:
        raise ValueError('manifest has no bundle section')
    m = copy.deepcopy(m)
    b = m.pop('bundle')
    host = b['map']
    m['datasets'] = [d for d in m['datasets'] if d['id'] not in host]
    m['datasets'].insert(b['position'], copy.deepcopy(b['dataset']))
    for a in m['artifacts']:
        if a['dataset'] in host:
            ds, folder = host[a['dataset']]
            a['dataset'] = ds
            a['path'] = folder if a['path'] in ('./', '.') else folder + a['path']
    swap = {a['id']: copy.deepcopy(a) for a in b.get('artifacts', [])}       # as they were in the parity layout
    m['artifacts'] = copy.deepcopy(b['extra_artifacts']) + [swap.pop(a['id'], a) for a in m['artifacts']] + list(swap.values())
    for d in m['datasets']:
        if d['id'] in b.get('planned_datasets', []):
            d['planned'] = True
    m['preset'] += '+v4g-bundle'
    return m


def keep_external_spectra(m):
    m = copy.deepcopy(m)
    if KNOWLEDGE_TABLE in {d['id'] for d in m['datasets']}:
        raise ValueError(f'{KNOWLEDGE_TABLE} is already listed')
    entry = dict(id=KNOWLEDGE_TABLE, why='control only: external reference spectra kept (audit #14, frozen cell 36)',
                 planned=False, frozen_inventory=True)
    ids = [d['id'] for d in m['datasets']]
    after = P.BASE_INVENTORY[P.BASE_INVENTORY.index(KNOWLEDGE_TABLE) + 1]
    m['datasets'].insert(ids.index(after) if after in ids else len(ids), entry)
    m['forbidden'] = [f for f in m['forbidden'] if 'external_delta' not in f['pattern'] and 'knowledge-table' not in f['pattern']]
    m['preset'] += '+keep-external-spectra'
    return m


def own_engine2(m, data=None):
    """`m` with the datasets and artifacts of r0/variant.own-engine2.json (or `data`, the same structure) swapped in."""
    v = copy.deepcopy(data) if data is not None else json.load(open(OWN_ENGINE2, encoding='utf-8'))
    if m['preset'] != v['applies_to']:
        raise ValueError(f"own-engine2 applies to preset {v['applies_to']!r} as shipped, got {m['preset']!r} "
                         f'(apply it first; r0b carries these artifacts itself)')
    ids = sorted(a['id'] for a in v['artifacts'])
    if ids != sorted(NETS_AND_ROWS):
        raise ValueError(f'own-engine2 must replace the nets and the rows together {sorted(NETS_AND_ROWS)}, got {ids}')
    m = copy.deepcopy(m)
    m.pop('bundle', None)
    replaced = {}
    for d in v['datasets']:
        old = d.pop('replaces')
        pos = [i for i, x in enumerate(m['datasets']) if x['id'] == old]
        if len(pos) != 1:
            raise ValueError(f'own-engine2: dataset {old} to replace is not listed once')
        m['datasets'][pos[0]] = d
        replaced[old] = d['id']
    new = {a['id']: a for a in v['artifacts']}
    missing = sorted(set(new) - {a['id'] for a in m['artifacts']})
    if missing:
        raise ValueError(f'own-engine2: {missing} are not artifacts of {m["preset"]}')
    arts = []
    for a in m['artifacts']:
        a = new.get(a['id'], a)
        if a['dataset'] in replaced:
            a = dict(a, dataset=replaced[a['dataset']])
        arts.append(a)
    left = sorted({a['id'] for a in arts if a['dataset'] in replaced})
    if left:
        raise ValueError(f'own-engine2: {left} still point at a replaced dataset')
    m['artifacts'] = arts
    m['forbidden'] = m['forbidden'] + v.get('forbidden', [])
    assembled = {k: x for k, x in (m.get('assembled') or {}).items() if k not in replaced}
    m['assembled'] = dict(sorted({**assembled, **(v.get('assembled') or {})}.items()))
    m['preset'] += '+own-engine2'
    return m


def public_engine2(m, data=None):
    """`m` (r0a as shipped) with the public engine-2 tables and rows of r0/variant.public-engine2.json (or `data`)."""
    v = copy.deepcopy(data) if data is not None else json.load(open(PUBLIC_ENGINE2, encoding='utf-8'))
    if m['preset'] != v['applies_to']:
        raise ValueError(f"public-engine2 applies to preset {v['applies_to']!r} as shipped, got {m['preset']!r}")
    ids = sorted(a['id'] for a in v['artifacts'])
    if ids != sorted(PUBLIC_E2_IDS):
        raise ValueError(f'public-engine2 must replace exactly {sorted(PUBLIC_E2_IDS)}, got {ids}')
    m = copy.deepcopy(m)
    m.pop('bundle', None)
    old = v['replaces']
    pos = [i for i, d in enumerate(m['datasets']) if d['id'] == old]
    if len(pos) != 1:
        raise ValueError(f'public-engine2: dataset {old} to replace is not listed once')
    m['datasets'][pos[0]:pos[0] + 1] = v['datasets']
    new = {a['id']: a for a in v['artifacts']}
    have = {a['id']: a for a in m['artifacts']}
    missing = sorted(set(new) - set(have))
    if missing:
        raise ValueError(f'public-engine2: {missing} are not artifacts of {m["preset"]}')
    arts = []
    for a in m['artifacts']:
        if a['id'] in new:
            a = dict(a, **{k: x for k, x in new[a['id']].items()}, inputs=[])
        arts.append(a)
    left = sorted(a['id'] for a in arts if a['dataset'] == old)
    if left:
        raise ValueError(f'public-engine2: {left} still point at {old}')
    m['artifacts'] = arts
    m['assembled'] = {k: x for k, x in (m.get('assembled') or {}).items() if k != old}
    m['preset'] += '+public-engine2'
    return m


VARIANTS = {'v4g-bundle': v4g_bundle, 'keep-external-spectra': keep_external_spectra, 'own-engine2': own_engine2,
            'public-engine2': public_engine2}
CONTROLS = ('v4g-bundle', 'keep-external-spectra', 'public-engine2')   # dryrun.py: the guard of these is not strict
SLUG_SUFFIX = {'own-engine2': '-e2own', 'public-engine2': '-pube2'}   # default slug casmi26-<preset><suffix>, never the preset's own
