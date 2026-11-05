"""R0 manifests (r0/manifest.py, r0/manifest.r0a.json, r0/manifest.r0b.json): schema validation and coverage of the base.

Pinned without data: (1) both shipped manifests validate (non-strict) and fail strict only for planned or unhashed
entries; (2) validate() rejects unknown origins, statuses, rules and pins, missing producers, duplicate ids, unknown
datasets, anchors (`within`) that no artifact tracks, and, strict, planned artifacts/datasets and missing hashes;
(3) every file the base notebook loads appears: each glob pattern of the frozen and outer code that the chain map lists
(A.5) is the pattern of some artifact or forbidden entry; (4) r0a replaces exactly the engine-2 artifacts without
code (#17-#22), r0b additionally #3, #5, #6, #7, #9, and the knowledge table (#14) is mounted in neither.
usage: python tests/test_r0_manifest.py   (or pytest)
"""
import copy, os, sys

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SOL)
from r0 import build_r0 as B  # noqa: E402
from r0 import manifest as M  # noqa: E402

A = M.load(os.path.join(SOL, 'r0', 'manifest.r0a.json'))
Bm = M.load(os.path.join(SOL, 'r0', 'manifest.r0b.json'))
KT = 'dmitriigluzdov/casmi26-natural-product-knowledge-table'


def art(m, aid):
    return next(a for a in m['artifacts'] if a['id'] == aid)


def has(problems, text):
    return any(text in p for p in problems)


def test_shipped_manifests_validate():
    for m in (A, Bm):
        assert M.problems(m) == [], M.problems(m)
        strict = M.problems(m, strict=True)
        assert strict and all('(strict)' in p for p in strict), [p for p in strict if '(strict)' not in p]


def test_rejections():
    m = copy.deepcopy(A)
    art(m, '#5-fpnet-fold0')['origin'] = 'downloaded'
    assert has(M.problems(m), "unknown origin 'downloaded'")
    m = copy.deepcopy(A)
    art(m, '#5-fpnet-fold0')['status'] = 'done'
    assert has(M.problems(m), "unknown status 'done'")
    m = copy.deepcopy(A)
    art(m, '#5-fpnet-fold0')['producer'] = {}
    assert has(M.problems(m), 'producer.code missing')
    m = copy.deepcopy(A)
    p = art(m, '#21-rank-train')['producer']
    p.pop('plan')
    assert has(M.problems(m), 'producer missing (ours needs a script')
    p['script'] = 'solutions/fusion-v4n/r0/x.py'
    assert not M.problems(m)
    assert has(M.problems(m, strict=True), 'producer needs script, commit and command (strict)')
    m = copy.deepcopy(A)
    m['artifacts'].append(copy.deepcopy(m['artifacts'][0]))
    assert has(M.problems(m), 'duplicate artifact id')
    m = copy.deepcopy(A)
    art(m, '#5-fpnet-fold0')['dataset'] = 'someone/stray'
    assert has(M.problems(m), "dataset 'someone/stray' is not listed")
    m = copy.deepcopy(A)
    art(m, '#5-fpnet-fold0')['resolves'][0]['rule'] = 'first'
    assert has(M.problems(m), "unknown rule 'first'")
    m = copy.deepcopy(A)
    art(m, '#5-fpnet-fold0')['resolves'][0]['within'] = 'untracked/MODEL_INPUTS.json'
    assert has(M.problems(m), 'is not the pattern of any artifact')
    m = copy.deepcopy(A)
    art(m, '#5-fpnet-fold0')['pin'] = 'some_sha'
    assert has(M.problems(m), "unknown pin 'some_sha'")
    m = copy.deepcopy(A)
    art(m, '#5-fpnet-fold0')['sha256'] = 'xyz'
    assert has(M.problems(m), 'sha256 is not a hex digest')
    m = copy.deepcopy(A)
    art(m, '#5-fpnet-fold0')['path'] = '../escape.pt'
    assert has(M.problems(m), 'must be relative')
    m = copy.deepcopy(A)
    m['datasets'].append({'id': 'other/casmi26-fold-safe-fpnet', 'why': 'x', 'planned': False, 'frozen_inventory': False})
    assert has(M.problems(m), 'share the slug')
    m = copy.deepcopy(A)
    del m['artifacts'][0]['resolves']
    assert has(M.problems(m), 'missing resolves')
    m = copy.deepcopy(A)
    art(m, '#5-fpnet-fold0')['variable'] = True
    assert has(M.problems(m), 'only competition files may be variable')
    try:
        M.validate(m)
    except M.ManifestError as e:
        assert 'variable' in str(e)
    else:
        raise AssertionError('validate did not raise')


def test_strict_cases():
    m = copy.deepcopy(A)
    s = M.problems(m, strict=True)
    assert has(s, '#17-coco-coco-fp: planned (strict)') and has(s, 'dataset ilkeryasin8/casmi26-r0-engine2 is planned (strict)')
    m['artifacts'] = [a for a in m['artifacts'] if a['status'] == 'pinned']
    m['datasets'] = [d for d in m['datasets'] if not d['planned']]
    for a in m['artifacts']:
        a['sha256'] = a['sha256'] or '0' * 64
        a['size'] = 0 if a['size'] is None else a['size']
    assert M.problems(m, strict=True) == []
    art(m, '#c-test')['sha256'] = None                      # variable competition file: no hash required
    assert M.problems(m, strict=True) == []
    art(m, '#23-train')['sha256'] = None
    assert M.problems(m, strict=True) == ['artifact #23-train: sha256/size missing (strict)']


def test_every_base_glob_is_covered():
    """Patterns read from the base code (chain-map A.5 plus the ones found while building R0)."""
    loaded = ['casmi26-attributed-v4g-reproduction-assets/ATTRIBUTION.md', 'casmi26-pubchem-popularity-prior/pc_lsid.npy',
              'casmi26-natural-product-panel-benchmark/panel.parquet', 'casmi26-fold-safe-fpnet/MODEL_INPUTS.json',
              'casmi26-v4b-models/**/casmi/engine.py', 'casmi26-v4b-models/**/MANIFEST.json', 'casmi26-v3-models/**/casmi/engine.py',
              'casmi26-v3-models/**/ranker_0.pkl', 'pool_meta.parquet', 'pc_smiles.npy', 'test.parquet', 'pool_lsid.npy',
              'pool_lpmid.npy', 'casmi26-fpnet-full1/**/fpnet_full1.pt', 'coco_fp.npy', 'casmi-chebi-lmsd-structures/bio_fp.npy',
              'casmi26-pubchemlite-cc0-candidate-fingerprints/pubchemlite_fp.npy', 'fp_*.pt', 'sim_rank_rows_nofp.npz',
              'rank_train.npz', 'pool_popularity.csv', 'final_model.pt', 'rdkit-2026.3.3-{pytag}-*.whl', 'rdkit-2025.3.6-*.whl',
              'fpnet_*.pt', 'dreams_np_mass.npy', 'casmi26-natural-product-knowledge-table/natural_products.parquet']
    covered = {e['pattern'] for a in A['artifacts'] for e in a['resolves']} | {f['pattern'] for f in A['forbidden']}
    covered |= {e['within'] for a in A['artifacts'] for e in a['resolves'] if e.get('within')}
    missing = [p for p in loaded if p not in covered]
    assert not missing, missing
    frozen, _ = B.decode_frozen(B.load_base(A)[0])
    code = '\n'.join(B.src(c) for c in frozen['cells'] if c['cell_type'] == 'code')
    for f in ('pc_src_mask.npy', 'pc_np.npy', 'aligned_public_priors.py', 'pc_lotus_refs.npy', 'pc_lsynonyms.npy',
              'delta_pc_mass.npy', 'growth_pc_mass.npy', 'fpnet_fold0.pt'):
        assert f in code and any(a['path'].endswith(f) for a in A['artifacts']), f
    for pre in ('delta_pc', 'growth_pc'):                     # the supplement loader asserts all ten arrays per store
        for s in ('mass', 'off', 'smiles', 'lsid', 'lpmid', 'src_mask', 'np', 'lotus_refs', 'lsynonyms', 'src_observed'):
            assert any(a['path'] == f'{pre}_{s}.npy' for a in A['artifacts']), (pre, s)


def test_presets_replace_what_they_say():
    ours_a = {a['id'].split('-')[0] for a in A['artifacts'] if a['origin'] == 'ours'}
    assert ours_a == {'#17', '#18', '#19', '#20', '#21', '#22'}
    assert all(a['status'] == 'planned' for a in A['artifacts'] if a['origin'] == 'ours')
    ours_b = {a['id'].split('-')[0] for a in Bm['artifacts'] if a['origin'] == 'ours'}
    assert ours_b == ours_a | {'#2', '#3', '#5', '#6', '#7', '#9'}          # #2 = our v4b MANIFEST.json
    for m in (A, Bm):
        assert KT not in {d['id'] for d in m['datasets']}
        assert not any(a['id'].startswith('#14') for a in m['artifacts'])
        assert any('external_delta.parquet' in f['pattern'] for f in m['forbidden'])
    assert {'dmitriigluzdov/casmi26-fold-safe-fpnet', 'sanpier/casmi-spectrum-model-v1'}.isdisjoint(M.mounted_datasets(Bm))
    pins = {a['pin']: a for a in Bm['artifacts'] if a.get('pin')}
    assert set(pins) == set(M.PIN_KEYS)


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
