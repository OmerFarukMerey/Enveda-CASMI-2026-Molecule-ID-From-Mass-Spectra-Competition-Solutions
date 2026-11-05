"""Control variants of an R0 manifest (build_r0.py --variant NAME): layouts and inputs of the earlier verification runs.

  v4g-bundle              every original listed in the manifest's `bundle.map` is read from its copy in V4G (or in the
                          popularity prior), V4G is attached at `bundle.position`, the bundle-only artifacts come back,
                          `bundle.artifacts` replace the same ids (engine-2 #17-#22 planned, as then) and
                          `bundle.planned_datasets` are detached again.
                          With --switch growth_supplement=keep --switch spectral_library_bit=keep this is the layout of
                          the parity runs casmi26-r0-parity / -nodecoy of 2026-11-05.
  keep-external-spectra   the knowledge table is attached again at the base's place (audit row #14 kept): the control
                          of casmi26-r0-parity-ctl.
Neither is a submission preset.
"""
import copy

from r0 import patches as P

KNOWLEDGE_TABLE = 'dmitriigluzdov/casmi26-natural-product-knowledge-table'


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


VARIANTS = {'v4g-bundle': v4g_bundle, 'keep-external-spectra': keep_external_spectra}
