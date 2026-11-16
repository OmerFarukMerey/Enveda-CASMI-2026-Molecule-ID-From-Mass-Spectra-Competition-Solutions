"""R0 manifests (r0/manifest.py, r0/manifest.r0a.json, r0/manifest.r0b.json): schema validation and coverage of the base.

Pinned without data: (1) both shipped manifests validate (non-strict) and fail strict only for planned or unhashed
entries; (2) validate() rejects unknown origins, statuses, rules and pins, missing producers, duplicate ids, unknown
datasets, anchors (`within`) that no artifact tracks, and, strict, planned artifacts/datasets and missing hashes;
(3) every file the base notebook loads appears: each glob pattern of the frozen and outer code that the chain map lists
(A.5) is the pattern of some artifact or forbidden entry; (4) r0a replaces exactly the engine-2 artifacts without
code (#17-#22), r0b additionally #3, #5, #6, #7, #9, and the knowledge table (#14) is mounted in neither; (5) the
own-engine2 variant data (r0/variant.own-engine2.json) is pinned, equals r0b's engine-2 entries, and validate() refuses
rows whose recorded nets differ from the mounted ones.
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
    assert M.problems(M.select(A), strict=True) == []                       # r0a: no planned, no interim, every hash known
    assert M.problems(M.select(Bm), strict=True) == []                      # r0b too since 2026-11-11 (#9 and its MANIFEST pinned)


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
    a21 = art(m, '#21-rank-train')
    a21['status'], a21['producer'] = 'planned', {'plan': 'x'}
    assert not M.problems(m)
    p = a21['producer']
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
    m = copy.deepcopy(Bm)
    s = M.problems(m, strict=True)
    # since 2026-11-11 nothing is planned: our engine-1 ranker and the MANIFEST.json that lists it are in casmi26-r0-engine1 v2
    assert s == [], s
    assert {art(m, i)['status'] for i in ('#9-ranker-v4b', '#2-v4b-manifest')} == {'pinned'}
    assert not has(s, '#5-fpnet-fold0: planned (strict)') and not has(s, 'dataset ilkeryasin8/casmi26-r0-engine1 is planned (strict)')
    assert not [p for p in s if any(k in p for k in ('#17', '#18', '#19', '#20', '#21', '#22'))]   # engine 2 is pinned in r0b
    for a in m['artifacts']:                                  # the two planned ones as if pinned (they anchor fe_A, fe_B, fe_D)
        if a['status'] == 'planned':
            a.update(status='pinned', producer=dict(a['producer'], script='x.py', commit='c', command='python x.py'))
    m['datasets'] = [d for d in m['datasets'] if not d['planned'] and not d.get('interim')]
    m['artifacts'] = [a for a in m['artifacts'] if a['dataset'] in {d['id'] for d in m['datasets']} | {'competitions/' + m['competition']}]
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
    arts = A['artifacts'] + A['bundle']['extra_artifacts']          # the V4G marker and simulator wheel exist only in that layout
    covered = {e['pattern'] for a in arts for e in a['resolves']} | {f['pattern'] for f in A['forbidden']}
    covered |= {e['within'] for a in arts for e in a['resolves'] if e.get('within')}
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
    assert ours_a == {'#3', '#4', '#13', '#14', '#17', '#18', '#19', '#21', '#22'}   # #13 = our NIST-free masks; #14 = our own
    #   library (switch xlib_promote); #3-s80 / #4-s80 = our 80-epoch scorer (switch scorer); #20 stays public (author-code)
    assert {a['id'] for a in M.select(A)['artifacts'] if a['id'].startswith(('#3', '#4'))} == {
        '#3-scorer-features', '#3-scorer-model', '#3-scorer-config', '#3-scorer-final-model'}   # default public: sanpier's #3
    assert all(a['status'] == 'pinned' and a['producer']['commit'] for a in A['artifacts'] if a['origin'] == 'ours')
    assert {a['id'] for a in A['artifacts'] if a['id'].startswith('#13') and a['origin'] == 'ours'} == {
        '#13-own-pc-src-mask', '#13-own-pool-popularity', '#13-own-pool-src-mask'}
    assert all(a['origin'] == 'author-code' and a['dataset'] == 'prvsiyan/casmi26-fp-models-v2' for a in A['artifacts'] if a['id'].startswith('#20'))
    ours_b = {a['id'].split('-')[0] for a in Bm['artifacts'] if a['origin'] == 'ours'}
    assert ours_b == ours_a | {'#2', '#3', '#5', '#6', '#7', '#9', '#20'}    # #2 = our v4b MANIFEST.json
    for m in (A, Bm):
        assert KT not in {d['id'] for d in m['datasets']}
        # #14: the third-party knowledge table is gone; only our own library: the compact copy and train keys with
        # xlib_promote strict|primary, the raw-peak copy with overlay (2026-11-16)
        x14 = {a['id']: a for a in m['artifacts'] if a['id'].startswith('#14')}
        assert set(x14) == {'#14-own-xlib-compact', '#14-own-xlib-train-keys', '#14-own-xlib-raw'}
        assert all(a['origin'] == 'ours' and a['dataset'] == 'ilkeryasin8/casmi26-r0-xlib' and a['status'] == 'pinned'
                   for a in x14.values())
        assert x14['#14-own-xlib-compact']['when'] == x14['#14-own-xlib-train-keys']['when'] == {'xlib_promote': ['strict', 'primary']}
        assert x14['#14-own-xlib-raw']['when'] == {'xlib_promote': ['overlay']}
        assert x14['#14-own-xlib-raw']['producer']['script'] == 'solutions/fusion-v4n/r0/xlib/raw.py'
        assert not any(a['id'].startswith('#14') for a in M.select(m)['artifacts'])     # default off: not in the build
        assert any('external_delta.parquet' in f['pattern'] for f in m['forbidden'])
    assert 'dmitriigluzdov/casmi26-fold-safe-fpnet' not in M.mounted_datasets(Bm)
    # #3: our s16 failed its acceptance, so r0b keeps the public bundle exactly as r0a pins it (s80 behind the switch)
    pub3 = lambda m: [a for a in m['artifacts'] if a['dataset'] == 'sanpier/casmi-spectrum-model-v1']
    assert pub3(Bm) == pub3(A) and len(pub3(A)) == 4
    assert 'sanpier/casmi-spectrum-model-v1' in M.mounted_datasets(M.select(Bm))
    assert 'ilkeryasin8/casmi26-r0-scorer' not in {d['id'] for d in Bm['datasets']}
    pins = {a['pin']: a for a in Bm['artifacts'] if a.get('pin')}
    assert set(pins) == set(M.PIN_KEYS)


def test_debundled_datasets_and_interim_originals():
    public_e2 = {'prvsiyan/coconut-casmi26-candidates', 'sergiomalv/casmi-chebi-lmsd-structures',
                 'franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints', 'prvsiyan/casmi26-ranker-features',
                 'megayak/casmi26-simulated-ranker-rows'}
    for m, interim_want in ((A, set()), (Bm, set())):
        ids = {d['id'] for d in m['datasets']}
        assert 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets' not in ids
        assert not public_e2 & ids                                            # our tables and rows replace them
        interim = {d['id'] for d in m['datasets'] if d.get('interim')}
        assert interim == interim_want
        assert not any(a['dataset'] in interim for a in m['artifacts'])       # interim datasets hold no manifest file
        assert M.switches(m) == {'growth_supplement': 'neutralise', 'spectral_library_bit': 'own-mask', 'xlib_promote': 'off',
                                 'scorer': 'public', 'network_rerank': 'off'}
        assert set(m['bundle']['map']) >= public_e2 | {'prvsiyan/casmi26-fp-models-v2'}
    m = copy.deepcopy(Bm)
    m['datasets'][0]['interim'] = True
    assert has(M.problems(m, strict=True), 'is interim (strict)')
    assert 'ahmedberatozer/casmi26-v4b-models' not in {d['id'] for d in Bm['datasets']}   # r0b: our engine-1 copy must win
    m = copy.deepcopy(A)
    m['switches'] = {'growth_supplement': 'drop'}
    assert has(M.problems(m), "switch growth_supplement='drop' unknown")


def test_yellow_closure_producers():
    """docs/competition/yellow-closure-2026-11-06.md section 6, written into both manifests; origin stays author-code."""
    for m in (A, Bm):
        a = {x['id']: x for x in m['artifacts']}
        assert 'casmi26-training-code: scripts/01_build_train_structs.py -> scripts/04_make_split.py' in a['#11-pool-fp-bits']['producer']['code']
        for aid, script in (('#11-pool-fp-bits', 'r0/priors/v2pool_bits.py'), ('#11-pool-train-fp-sel', 'r0/priors/v2pool_bits.py'),
                            ('#13-pop-pc-np', 'r0/priors/pop_np_lotus.py'), ('#13-pop-pc-lotus-refs', 'r0/priors/pop_np_lotus.py'),
                            ('#13-pop-pc-lsynonyms', 'r0/priors/pop_synonyms.py'), ('#13-pop-pool-popularity', 'r0/priors/pop_pool_popularity.py'),
                            ('#10-res-analog_struct', 'clean/res_build.py'), ('#10-res-frag2', 'clean/res_build.py')):
            assert a[aid]['origin'] == 'author-code' and any(script in r['script'] for r in a[aid]['also_reproduced_by']), aid
        assert 'NIST' in a['#13-pop-pc-src-mask']['evidence'] and 'no producer script' in a['#13-pop-growth-pc-mass']['producer']['code']
        assert a['#12-tier-pc-smiles']['dataset'] == 'ahmedberatozer/casmi26-pubchem-tier'
        for x in m['artifacts']:
            for r in x.get('also_reproduced_by', []):
                assert os.path.isfile(os.path.join(SOL, '..', '..', r['script'])), r['script']



VAR = M.load(os.path.join(SOL, 'r0', 'variant.own-engine2.json'))
OWN_NETS = {'#20-fp-single-s2': '1b9b59e3cd00fa718dc3819f178116e8e283287bb36ffbb08801437021bc33d0',
            '#20-fp-merged-m1': '838a80094fd1b7fb249e3f3b4afc8f1d35ef56da44e1e703e3ae76a7664643be'}


def test_own_engine2_data_is_pinned_and_shared_with_r0b():
    from r0 import variants as V
    assert VAR['applies_to'] == 'r0a' and sorted(a['id'] for a in VAR['artifacts']) == sorted(V.NETS_AND_ROWS)
    assert all(a['status'] == 'pinned' and a['origin'] == 'ours' and a['producer']['commit'] for a in VAR['artifacts'])
    assert all(not d['planned'] for d in VAR['datasets']) and set(VAR['assembled']) == {d['id'] for d in VAR['datasets']}
    assert {d['replaces'] for d in VAR['datasets']} == {'prvsiyan/casmi26-fp-models-v2', 'ilkeryasin8/casmi26-r0-engine2'}
    v = {a['id']: a for a in VAR['artifacts']}
    assert {i: v[i]['sha256'] for i in OWN_NETS} == OWN_NETS
    assert {x['name']: x['sha256'] for x in v['#21-rank-train']['inputs'] if x['name'] in OWN_NETS} == OWN_NETS
    assert all(v[i]['resolves'] == [{'pattern': 'fp_*.pt', 'rule': 'all', 'contains': '/casmi26-r0-e2nets/fp-models/'}] for i in OWN_NETS)
    b = {a['id']: a for a in Bm['artifacts']}
    assert all(b[i] == v[i] for i in V.NETS_AND_ROWS), [i for i in V.NETS_AND_ROWS if b[i] != v[i]]
    ids_b = [d['id'] for d in Bm['datasets']]
    assert 'prvsiyan/casmi26-fp-models-v2' not in ids_b and 'ilkeryasin8/casmi26-r0-engine2' not in ids_b
    assert {'ilkeryasin8/casmi26-r0-e2nets', 'ilkeryasin8/casmi26-r0-e2own'} <= set(ids_b)
    assert all(a['dataset'] == 'ilkeryasin8/casmi26-r0-e2own' for a in Bm['artifacts'] if a['id'].split('-')[0] in ('#17', '#18', '#19'))
    for m in (VAR, Bm):
        assert any(f['pattern'] == 'casmi26-fp-models-v2/fp_*.pt' for f in m['forbidden'])


def test_rows_must_name_the_mounted_nets():
    from r0 import variants as V
    m = M.select(V.own_engine2(A))
    assert M.problems(m, strict=True) == []
    art(m, '#20-fp-merged-m1')['sha256'] = '0' * 64                                # other nets than the rows were built with
    assert has(M.problems(m), 'artifact #21-rank-train: built with #20-fp-merged-m1 sha256 838a8009')
    m = M.select(V.own_engine2(A))
    next(x for x in art(m, '#21-rank-train')['inputs'] if x['name'] == '#20-fp-single-s2')['sha256'] = None
    assert M.problems(m) == [] and has(M.problems(m, strict=True), 'input #20-fp-single-s2 has no sha256 (strict)')
    for keep in (('#20-fp-single-s2', '#20-fp-merged-m1'), ('#21-rank-train', '#22-sim-rank-rows-nofp')):
        try:
            V.own_engine2(A, dict(VAR, artifacts=[a for a in VAR['artifacts'] if a['id'] in keep]))
        except ValueError as e:
            assert 'nets and the rows together' in str(e)
        else:
            raise AssertionError(f'{keep} alone was not refused')

if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
