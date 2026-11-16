"""R0 builder (r0/build_r0.py): anchored patches apply exactly, identity with no patches, FROZEN re-hash, pins, --set, metadata.

Pinned without data or network (reads the stored base notebook reference/midx/): (1) a patch applies when its anchor
occurs exactly expected_count times and fails on 0 or 2 matches, leaving nothing half-applied in the result; (2) with
an empty patch table and the guard off every code cell equals the base byte for byte and FROZEN_SHA256 is unchanged
(the payload round-trips byte for byte); (3) a frozen patch re-encodes FROZEN_B64, recomputes FROZEN_SHA256 and the
runner's own check (sha256 of the decoded bytes) passes; (4) every pin site anchors exactly once in the base, and a
pinned manifest value produces the expected replacement while a planned one produces none; (5) --set rewrites only
whitelisted config constants; (6) the guard cell is the first code cell and defines no name used by the base code;
(7) kernel-metadata.json is private, internet off, GPU and docker image as the base, datasets from the manifest.
usage: python tests/test_r0_build.py   (or pytest)
"""
import ast, base64, copy, glob, hashlib, json, os, re, sys, tempfile

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SOL)
from r0 import build_r0 as B  # noqa: E402
from r0 import manifest as M  # noqa: E402
from r0 import patches as P  # noqa: E402
from r0 import variants as V  # noqa: E402

KEEP = {'growth_supplement': 'keep', 'spectral_library_bit': 'keep'}

MAN_A = M.load(os.path.join(SOL, 'r0', 'manifest.r0a.json'))
MAN_B = M.load(os.path.join(SOL, 'r0', 'manifest.r0b.json'))
BASE_NB, BASE_META = B.load_base(MAN_A)


def code_cells(nb):
    return [B.src(c) for c in nb['cells'] if c['cell_type'] == 'code']


def frozen_of(nb):
    i = next(i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and 'FROZEN_B64 = ' in B.src(c))
    return B.decode_frozen({'cells': [None] * B.FROZEN_CELL + [nb['cells'][i]]})


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f'{fn.__name__} did not raise {exc.__name__}')


def test_patch_applies_exactly_once_and_fails_on_0_or_2():
    nb = {'cells': [{'cell_type': 'code', 'source': 'a = 1\nb = 2\n'}, {'cell_type': 'markdown', 'source': 'a = 1'},
                    {'cell_type': 'code', 'source': ['x = 1\n', 'a = 1\n']}]}
    done = B.apply({'outer': nb}, [P.Patch('outer:0', 'b = 2', 'b = 3', 1)])
    assert done[0][1] == 1 and nb['cells'][0]['source'] == 'a = 1\nb = 3\n'
    e = raises(B.PatchError, B.apply, {'outer': nb}, [P.Patch('outer:0', 'c = 9', 'c = 0', 1)])
    assert 'found 0 times' in str(e)
    two = copy.deepcopy(nb)
    e = raises(B.PatchError, B.apply, {'outer': two}, [P.Patch('outer', 'a = 1', 'a = 5', 1)])   # cells 0 and 2 (markdown ignored)
    assert 'found 2 times' in str(e) and two == nb
    B.apply({'outer': two}, [P.Patch('outer', 'a = 1', 'a = 5', 2)])
    assert two['cells'][0]['source'].startswith('a = 5') and two['cells'][2]['source'] == ['x = 1\n', 'a = 5\n']
    assert two['cells'][1]['source'] == 'a = 1'
    raises(B.PatchError, B.apply, {'outer': nb}, [P.Patch('outer:1', 'a = 1', 'a = 2', 1)])      # markdown cell is no scope
    raises(B.PatchError, B.apply, {'outer': nb}, [P.Patch('other', 'a', 'b', 1)])


def test_identity_without_patches_or_guard():
    nb, info = B.build(MAN_A, BASE_NB, BASE_META, [], guard=False)
    assert code_cells(nb) == code_cells(BASE_NB)
    _, raw = frozen_of(BASE_NB)
    assert info['frozen_sha256'] == hashlib.sha256(raw).hexdigest() == 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
    assert re.search(r"^FROZEN_SHA256 = 'd1e757c2", B.src(nb['cells'][B.FROZEN_CELL + 1]), re.M)
    assert [c.get('metadata') for c in nb['cells'][1:]] == [c.get('metadata') for c in BASE_NB['cells']]
    assert all(c['outputs'] == [] and c['execution_count'] is None for c in nb['cells'] if c['cell_type'] == 'code')
    frozen, raw2 = frozen_of(BASE_NB)
    assert B.encode_frozen(frozen) == raw2                                    # round trip is byte for byte


def test_frozen_patch_rehashes_and_runner_check_passes():
    p = P.Patch('frozen:26', 'LIB_TAU, REL_TH = 0.9, 600.0', 'LIB_TAU, REL_TH = 0.9, 601.0', 1, 'test')
    nb, info = B.build(MAN_A, BASE_NB, BASE_META, [p], guard=False)
    cell = B.src(nb['cells'][B.FROZEN_CELL + 1])
    b64 = re.search(r"^FROZEN_B64 = '([^']+)'$", cell, re.M).group(1)
    pin = re.search(r"^FROZEN_SHA256 = '([0-9a-f]{64})'$", cell, re.M).group(1)
    raw = base64.b64decode(b64)
    assert hashlib.sha256(raw).hexdigest() == pin == info['frozen_sha256'] != 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
    frozen = json.loads(raw)
    base_frozen, _ = frozen_of(BASE_NB)
    diff = [i for i, (a, b) in enumerate(zip(base_frozen['cells'], frozen['cells'])) if a != b]
    assert diff == [26] and 'REL_TH = 0.9, 601.0' in B.src(frozen['cells'][26])
    assert sum(1 for a, b in zip(code_cells(BASE_NB), code_cells(nb)) if a != b) == 1          # only cell 8 changed
    assert any(x.why == 'test' for x, _ in info['applied'])


def test_pin_sites_anchor_once_in_base():
    frozen, _ = frozen_of(BASE_NB)
    for key, (scope, tmpl, base, _) in P.PIN_SITES.items():
        part, _, idx = scope.partition(':')
        text = B.src((frozen if part == 'frozen' else BASE_NB)['cells'][int(idx)])
        assert text.count(tmpl.format(base)) == 1, key
    scope, tmpl = P.INVENTORY_SITE
    assert B.src(frozen['cells'][54]).count(tmpl.format(P.BASE_INVENTORY)) == 1


def _pinned(m, aid, **kw):
    a = next(a for a in m['artifacts'] if a['id'] == aid)
    a.update(kw)
    return a


def test_manifest_drives_pins_only_when_pinned():
    assert [p.scope for p in P.manifest_patches(MAN_A)] == ['frozen:54']          # r0a: public FP nets, no pin patch
    # r0b: our engine-2 nets #20 (frozen 32) and our engine-1 FPNets #5 / #6 / #7 (fold0 sha and v3 marker in frozen 26,
    # FP-bank glob in frozen 37) are pinned
    pb = P.manifest_patches(MAN_B)
    assert [p.scope for p in pb] == ['frozen:54', 'frozen:32', 'frozen:26', 'frozen:37', 'frozen:26']
    assert [k for p in pb[1:] for k in ('e2_fp_filter', 'fold0_sha256', 'full1_glob', 'v3_marker') if f'{k} ->' in p.why] == [
        'e2_fp_filter', 'fold0_sha256', 'full1_glob', 'v3_marker']
    m = copy.deepcopy(MAN_B)
    for aid in ('#20-fp-single-s2', '#20-fp-merged-m1'):                           # as if our nets were still planned
        _pinned(m, aid, status='planned')
    for a in m['artifacts']:                                                        # and the engine-1 FPNets too
        if a.get('pin') in ('fold0_sha256', 'full1_glob', 'v3_marker'):
            a['status'] = 'planned'
    base = P.manifest_patches(m)
    assert [p.scope for p in base] == ['frozen:54']
    assert "'dmitriigluzdov/casmi26-natural-product-knowledge-table'" not in base[0].replacement
    new = 'ab' * 32
    _pinned(m, '#5-fpnet-fold0', sha256=new, status='pinned')
    _pinned(m, '#3-scorer-final-model', sha256='cd' * 32, status='pinned')
    for x in m['artifacts']:
        if x.get('pin', '').startswith('model_pins/'):
            x['status'] = 'pinned'                    # the bundle pins apply once all four files are pinned
    for aid in ('#20-fp-single-s2', '#20-fp-merged-m1'):                           # still planned: no filter patch
        assert _pinned(m, aid)['status'] == 'planned'
    got = {p.scope: p for p in P.manifest_patches(m)}
    assert got['frozen:26'].replacement == f"'{new}'" and got['outer:8'].replacement == f'"final_model.pt": "{"cd" * 32}"'
    assert 'frozen:32' not in got
    for aid in ('#20-fp-single-s2', '#20-fp-merged-m1'):
        _pinned(m, aid, status='pinned', sha256='ef' * 32, size=1)
    got = {p.scope: p for p in P.manifest_patches(m)}
    assert got['frozen:32'].replacement == "if \\'/casmi26-r0-e2nets/fp-models/\\' in p"
    nb, info = B.build(m, BASE_NB, BASE_META, P.manifest_patches(m), guard=False)
    frozen, _ = frozen_of(nb)
    assert f"== '{new}', 'Untested fold-safe checkpoint'" in B.src(frozen['cells'][26])
    assert "if \\'/casmi26-r0-e2nets/fp-models/\\' in p" in B.src(frozen['cells'][32])
    assert f'"final_model.pt": "{"cd" * 32}"' in B.src(nb['cells'][B.FROZEN_CELL + 1])
    assert '"model.py": "2547418857386d1c' in B.src(nb['cells'][B.FROZEN_CELL + 1])             # unchanged pins stay


def test_effective_manifest_models_unapplied_pins_as_base():
    m = copy.deepcopy(MAN_B)
    for aid in ('#20-fp-single-s2', '#20-fp-merged-m1'):                           # planned: the base filter stays
        _pinned(m, aid, status='planned')
    eff = P.effective_manifest(m)
    fp = next(a for a in eff['artifacts'] if a['id'] == '#20-fp-single-s2')
    assert fp['resolves'][0]['contains'] == 'casmi26-fp-models-v2'
    mb = P.effective_manifest(M.load(os.path.join(SOL, 'r0', 'manifest.r0b.json')))
    v3 = {a['id']: a for a in mb['artifacts'] if a['id'].startswith('#6-v3-fpnet')}
    ours = 'casmi26-r0-engine1/casmi26-v3-models/fpnet_0.pt'                      # pinned: the patched marker names our folder
    assert v3['#6-v3-fpnet-0']['resolves'][0]['pattern'] == ours and v3['#6-v3-fpnet-1']['resolves'][0]['within'] == ours
    mp = M.load(os.path.join(SOL, 'r0', 'manifest.r0b.json'))
    _pinned(mp, '#6-v3-fpnet-0', status='planned')                                 # planned: the base marker stays
    v3 = {a['id']: a for a in P.effective_manifest(mp)['artifacts'] if a['id'].startswith('#6-v3-fpnet')}
    assert v3['#6-v3-fpnet-0']['resolves'][0]['pattern'] == 'casmi26-v3-models/**/ranker_0.pkl'
    assert v3['#6-v3-fpnet-1']['resolves'][0]['within'] == 'casmi26-v3-models/**/ranker_0.pkl'
    assert not M.problems(eff) and not M.problems(mb) and not M.problems(P.effective_manifest(MAN_A), strict=True)


def test_set_rewrites_whitelisted_config_only():
    cfg = B.src(BASE_NB['cells'][P.CONFIG_CELL])
    ps = P.config_patches(cfg, {'COMMIT_MODE': 'fast', 'SPEC_W': '0', 'PHYSICAL': 'False'})
    nb, _ = B.build(MAN_A, BASE_NB, BASE_META, ps, guard=False)
    new = B.src(nb['cells'][P.CONFIG_CELL + 1])
    ns = {}
    exec(compile(ast.parse(new), 'cfg', 'exec'), ns)
    assert ns['COMMIT_MODE'] == 'fast' and ns['SPEC_W'] == 0 and ns['POP_W'] == 0.10 and ns['NP_W'] == 0.02
    assert ns['PHYSICAL'] is False and ns['VARIANT'] == 'CUSTOM'
    assert new.count('\n') == cfg.count('\n')
    raises(KeyError, P.config_patches, cfg, {'CUSTOM': '1'})
    raises(KeyError, P.config_patches, cfg, {'ROOT': '/tmp'})


def test_guard_cell_first_and_name_safe():
    nb, _ = B.build(MAN_A, BASE_NB, BASE_META, P.manifest_patches(MAN_A), guard=True)
    codes = [(i, c) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']
    assert codes[0][1]['id'] == B.GUARD_CELL_ID and nb['cells'][0]['id'] == B.NOTICE_CELL_ID
    stage = next(i for i, c in codes if 'materialise_sources()' in B.src(c) and 'BUNDLE =' in B.src(c))
    assert codes[0][0] < stage
    guard = B.src(codes[0][1])
    tree = ast.parse(guard)
    defined = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    defined |= {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    used = set()
    for s in code_cells(BASE_NB):
        used |= {n.id for n in ast.walk(ast.parse(s)) if isinstance(n, ast.Name)}
        used |= {n.name for n in ast.walk(ast.parse(s)) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assert not (defined & used), defined & used
    imports = {a.name.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imports |= {n.module.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imports <= set(sys.stdlib_module_names), imports
    m = re.search(r'^GUARD_MANIFEST = json\.loads\((.+)\)$', guard, re.M)
    assert json.loads(ast.literal_eval(m.group(1))) == P.effective_manifest(MAN_A)
    assert 'strict=False' in guard and "report_path='/kaggle/working/provenance_report.json'" in guard


def test_kernel_metadata_and_cli():
    with tempfile.TemporaryDirectory() as d:
        assert B.main(['--preset', 'r0a', '--out', d, '--slug', 'ilkeryasin8/casmi26-r0-parity', '--set', 'COMMIT_MODE=smoke']) == 0
        meta = json.load(open(os.path.join(d, 'kernel-metadata.json')))
        nb = json.load(open(os.path.join(d, 'casmi26-r0-parity.ipynb')))
    assert meta['id'] == 'ilkeryasin8/casmi26-r0-parity' and meta['code_file'] == 'casmi26-r0-parity.ipynb'
    assert meta['is_private'] is True and meta['enable_internet'] is False and meta['enable_gpu'] is True
    assert meta['docker_image'] == BASE_META['docker_image'] == MAN_A['docker_image']
    assert meta['competition_sources'] == BASE_META['competition_sources']
    assert meta['dataset_sources'] == M.mounted_datasets(M.select(MAN_A))
    assert 'ilkeryasin8/casmi26-r0-xlib' not in meta['dataset_sources']          # xlib_promote off: not attached
    assert 'dmitriigluzdov/casmi26-natural-product-knowledge-table' not in meta['dataset_sources']
    assert 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets' not in meta['dataset_sources']   # de-bundled
    assert set(meta['dataset_sources']) >= {'ahmedberatozer/casmi26-v4b-models', 'ahmedberatozer/casmi26-pubchem-tier',
                                            'ilkeryasin8/casmi26-r0-engine2', 'ilkeryasin8/casmi26-r0-priors',
                                            'prvsiyan/casmi26-fp-models-v2', 'sanpier/casmi-spectrum-model-v1'}
    assert not {'prvsiyan/coconut-casmi26-candidates', 'megayak/casmi26-simulated-ranker-rows'} & set(meta['dataset_sources'])
    assert 'sanpier/catalogue-experiment-saner' not in meta['dataset_sources']
    assert nb['cells'][1]['cell_type'] == 'markdown' and len(nb['cells']) == len(BASE_NB['cells']) + 2
    with tempfile.TemporaryDirectory() as d:
        assert B.main(['--preset', 'r0a', '--out', d, '--strict']) == 0             # r0a is strict-clean
        rec = json.load(open(os.path.join(d, 'BUILD.json')))
        assert rec['strict'] is True and rec['switches'] == {'growth_supplement': 'neutralise', 'spectral_library_bit': 'own-mask',
                                                             'xlib_promote': 'off', 'scorer': 'public', 'network_rerank': 'off'}
        assert rec['assembled']['ilkeryasin8/casmi26-r0-engine2']['notes']['rows_variant'] == 'n200'
    with tempfile.TemporaryDirectory() as d:
        assert B.main(['--preset', 'r0b', '--out', d, '--strict']) == 0             # r0b is strict-clean since 2026-11-11
        assert json.load(open(os.path.join(d, 'BUILD.json')))['strict'] is True


def test_base_sha_is_checked():
    m = copy.deepcopy(MAN_A)
    m['base_notebook']['sha256'] = '0' * 64
    raises(ValueError, B.load_base, m)
    m = copy.deepcopy(MAN_A)
    m['docker_image'] = 'gcr.io/other@sha256:' + '0' * 64
    raises(ValueError, B.load_base, m)


V4G_DS = 'datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'


def _loader_lines(frozen):
    """The two loader expressions as the built code runs them: eng_runner's fp_*.pt list (inside a string literal of
    frozen cell 32) and frozen cell 37's FP-bank glob."""
    runner = next(n.value for n in ast.walk(ast.parse(B.src(frozen['cells'][32])))
                  if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith('"""Our engine'))
    fp = next(l.strip() for l in runner.splitlines() if l.strip().startswith('fp_models = sorted('))
    full = next(l.strip() for l in B.src(frozen['cells'][37]).splitlines() if l.strip().startswith('_FULL = glob.glob('))
    return fp.split('=', 1)[1].strip(), full.split('=', 1)[1].split('#')[0].strip()


def _pin_ours(m, fp=True, full=True):
    m = copy.deepcopy(m)
    for a in m['artifacts']:
        if (fp and a['id'].startswith('#20-')) or (full and a['id'] == '#7-fpnet-full1'):
            a.update(status='pinned', sha256='ab' * 32, size=1)
    return m


def test_path_pins_select_only_the_manifest_files():
    """Engine-2 fp_*.pt filter and the FP-bank glob, pinned to ours while V4G's copies stay mounted."""
    mb = M.load(os.path.join(SOL, 'r0', 'manifest.r0b.json'))
    mb['datasets'] = [dict(d, planned=False) for d in mb['datasets']]
    m = _pin_ours(mb)
    assert not [p for p in M.problems(m) if 'pin' in p], M.problems(m)
    nb, info = B.build(m, BASE_NB, BASE_META, P.manifest_patches(m), guard=False)
    assert {p.scope for p, _ in info['applied']} >= {'frozen:32', 'frozen:37'}
    fp_new, full_new = _loader_lines(frozen_of(nb)[0])
    fp_old, full_old = _loader_lines(frozen_of(BASE_NB)[0])
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, 'input')
        files = [f'{V4G_DS}/casmi26-fp-models-v2/fp_single_s2.pt', f'{V4G_DS}/casmi26-fp-models-v2/fp_merged_m1.pt',
                 f'{V4G_DS}/casmi26-fpnet-full1/fpnet_full1.pt',
                 'datasets/ilkeryasin8/casmi26-r0-e2nets/fp-models/fp_single_s2.pt',
                 'datasets/ilkeryasin8/casmi26-r0-e2nets/fp-models/fp_merged_m1.pt',
                 'datasets/ilkeryasin8/casmi26-r0-engine1/casmi26-fpnet-full1/fpnet_full1.pt']
        for f in files:
            os.makedirs(os.path.dirname(os.path.join(root, f)), exist_ok=True)
            open(os.path.join(root, f), 'w').close()
        ev = lambda expr: eval(expr.replace('/kaggle/input', root), {'glob': glob})
        assert ev(fp_old) == sorted(os.path.join(root, f) for f in files[:2])  # the base filter: V4G's copies (ours sit in fp-models/)
        assert len(ev(full_old)) == 2                                          # the base FP-bank glob: an arbitrary copy
        assert ev(fp_new) == sorted(os.path.join(root, f) for f in files[3:5])
        assert ev(full_new) == [os.path.join(root, files[5])]
        eff = P.effective_manifest(m)
        from r0 import guard_cell as G
        rep = G.guard_run(eff, input_root=root, report_path=None)
        res = {a['id']: a['resolves'] for a in rep['artifacts']}
        for aid in ('#20-fp-single-s2', '#20-fp-merged-m1', '#7-fpnet-full1'):
            assert res[aid][0]['ok'] and all('/ilkeryasin8/casmi26-r0-e' in w for w in res[aid][0]['winners']), res[aid]


def test_path_pins_must_name_their_dataset():
    m = _pin_ours(M.load(os.path.join(SOL, 'r0', 'manifest.r0b.json')))
    for a in m['artifacts']:
        if a['id'].startswith('#20-'):
            a['resolves'][0]['contains'] = 'casmi26-fp-models-v2'                 # would match V4G's copies too
        if a['id'] == '#7-fpnet-full1':
            a['resolves'][0]['pattern'] = 'casmi26-fpnet-full1/**/fpnet_full1.pt'
    bad = [p for p in M.problems(m) if 'must name its dataset' in p]
    assert len(bad) == 3 and any('#7-fpnet-full1' in p for p in bad), bad


def test_keep_external_spectra_control_is_the_base_code():
    m = M.validate(M.select(V.keep_external_spectra(V.v4g_bundle(dict(MAN_A, switches=KEEP)))))
    assert P.manifest_patches(m) == []                                       # inventory equals the base list again
    nb, info = B.build(m, BASE_NB, BASE_META, P.manifest_patches(m), guard=True)
    assert info['frozen_sha256'] == 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
    assert code_cells(nb)[1:] == code_cells(BASE_NB)                            # only the guard cell is added
    meta = B.kernel_metadata(m, BASE_META, 'ilkeryasin8', 'casmi26-r0-parity-ctl')
    assert set(meta['dataset_sources']) == set(BASE_META['dataset_sources']) - {'sanpier/catalogue-experiment-saner'}
    assert not any('external_delta' in f['pattern'] for f in m['forbidden'])
    raises(ValueError, V.keep_external_spectra, m)


NODECOY_DATASETS = ['dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets', 'dmitriigluzdov/casmi26-pubchem-popularity-prior',
                    'dmitriigluzdov/casmi26-natural-product-panel-benchmark', 'dmitriigluzdov/casmi26-fold-safe-fpnet',
                    'sanpier/casmi-spectrum-model-v1', 'metric/rdkit-2026-3-3-wheel']          # kernel casmi26-r0-parity-nodecoy


def test_v4g_bundle_keep_keep_reproduces_the_parity_build():
    m = M.validate(M.select(V.v4g_bundle(dict(MAN_A, switches=KEEP))))
    assert M.mounted_datasets(m) == NODECOY_DATASETS
    ps = P.manifest_patches(m) + P.switch_patches(m, B.src(BASE_NB['cells'][P.CONFIG_CELL]))
    assert [p.scope for p in ps] == ['frozen:54']
    nb, info = B.build(m, BASE_NB, BASE_META, ps, guard=True)
    assert info['frozen_sha256'] == 'd0bc98a115d5ed0ae83e90eb56c85a61176d5ecc3616736af8e26d211516ffd2'   # = the nodecoy kernel's
    paths = {a['id']: (a['dataset'], a['path']) for a in m['artifacts']}
    assert paths['#6-fe-A'] == ('dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets', 'casmi26-v4b-models/fe_A.pt')
    assert paths['#12-tier-pc-smiles'] == ('dmitriigluzdov/casmi26-pubchem-popularity-prior', 'casmi26-pubchem-tier/pc_smiles.npy')
    assert paths['#15-iceberg'][1] == 'casmi26-iceberg/' and '#d-v4g-attribution' in paths
    debundled = {a['id']: a for a in MAN_A['artifacts']}
    assert all(a['status'] == 'planned' and a['dataset'] == 'ilkeryasin8/casmi26-r0-engine2'
               for a in m['artifacts'] if a['id'].startswith(('#17', '#18', '#19', '#20', '#21', '#22')))   # as in the parity runs
    for a in m['artifacts']:                                                     # same files, same hashes as the de-bundled manifest
        if a['id'] in debundled and a['status'] == 'pinned' and debundled[a['id']]['origin'] != 'ours':
            assert a['sha256'] == debundled[a['id']]['sha256'], a['id']


def test_debundled_build_has_no_v4g_and_only_the_inventory_patch():
    m = M.select(dict(MAN_A, switches=KEEP))
    ps = P.manifest_patches(m) + P.switch_patches(m, B.src(BASE_NB['cells'][P.CONFIG_CELL]))
    assert [p.scope for p in ps] == ['frozen:54']
    assert 'casmi26-attributed-v4g' not in ps[0].replacement and "'ahmedberatozer/casmi26-v4b-models'" in ps[0].replacement
    assert all(a['dataset'] != P.V4G for a in MAN_A['artifacts'])
    frozen, _ = frozen_of(BASE_NB)
    uses = [i for i, c in enumerate(frozen['cells']) if c['cell_type'] == 'code' and re.search(r'\bV4G\b', B.src(c))]
    assert uses == [5, 9]                       # cell 5 defines it (None when V4G is absent), cell 9 is a display inside try
    assert 'try:' in B.src(frozen['cells'][9]) and 'V4G.iterdir()' in B.src(frozen['cells'][9])


def test_switch_sites_anchor_once_and_patch():
    frozen, _ = frozen_of(BASE_NB)
    for scope, anchor, repl, _ in P.GROWTH_SITES + [P.SRC_SITE]:
        assert B.src(frozen['cells'][int(scope.split(':')[1])]).count(anchor) == 1, anchor
    cfg = B.src(BASE_NB['cells'][P.CONFIG_CELL])
    assert P.switch_patches(dict(MAN_A, switches=KEEP), cfg) == []
    mz = M.select(dict(MAN_A, switches={'growth_supplement': 'neutralise', 'spectral_library_bit': 'zero'}))
    ps = P.switch_patches(mz, cfg)
    nb, info = B.build(mz, BASE_NB, BASE_META, P.manifest_patches(mz) + ps, guard=False)
    fz, _ = frozen_of(nb)
    c26, c34 = B.src(fz['cells'][26]), B.src(fz['cells'][34])
    assert 'growth_pc' not in c26 and 'growth_pc' not in c34
    assert "for prefix in (\\'delta_pc\\',):" in c34 and "'rows + growth',\n      0, 'rows'" in c26
    assert 'SRC_BONUS, SRC_BITS = 0, 1' in c26
    ns = {}
    exec(B.src(nb['cells'][P.CONFIG_CELL + 1]), ns)
    assert ns['SPEC_W'] == 0.0 and ns['POP_W'] == 0.10 and ns['NP_W'] == 0.02
    only_growth = P.switch_patches(M.select(dict(MAN_A, switches={'growth_supplement': 'neutralise', 'spectral_library_bit': 'keep'})), cfg)
    assert len(only_growth) == 3 and all(p.scope != 'outer:1' for p in only_growth)
    eff = P.effective_manifest(MAN_A)
    assert {a['role'] for a in eff['artifacts'] if a['path'].startswith('growth_pc_')} == {'unused'}
    assert {a.get('role') for a in P.effective_manifest(dict(MAN_A, switches=KEEP))['artifacts'] if a['path'].startswith('growth_pc_')} == {'decision'}
    raises(B.PatchError, B.build, mz, BASE_NB, BASE_META, ps + P.config_patches(cfg, {'SPEC_W': '0.01'}), guard=False)


def test_own_mask_sites_point_every_reader_at_our_copies():
    """spectral_library_bit=own-mask: mock mounts with the author's prior and our overlay, both holding the file names."""
    frozen, _ = frozen_of(BASE_NB)
    for key, scope, anchor, repl, _ in P.OWN_MASK_SITES:
        part, _, idx = scope.partition(':')
        text = B.src((frozen if part == 'frozen' else BASE_NB)['cells'][int(idx)])
        assert text.count(anchor) == 1, anchor
    # every reader of the three files in the base, found by text: these are the sites patched (pool_src_mask.npy has none)
    texts = [B.src(c) for c in frozen['cells'] if c['cell_type'] == 'code'] + code_cells(BASE_NB)
    assert sum(t.count('pc_src_mask.npy') for t in texts) == 4      # cell 26: comment, assert path + message; cell 34: worker load
    assert sum(t.count("'pool_popularity.csv'") + t.count("pool_popularity.csv'") for t in texts) >= 2
    assert not any('pool_src_mask' in t for t in texts)
    m = M.select(MAN_A)
    ps = P.switch_patches(m, B.src(BASE_NB['cells'][P.CONFIG_CELL]))
    assert {p.scope for p in ps if 'own-mask' in p.why} == {'frozen:26', 'frozen:34', 'frozen:12', 'outer:15'}
    assert not any('SRC_BONUS' in p.anchor or 'SPEC_W' in p.anchor for p in ps)  # bonus weights stay at their values
    nb, _ = B.build(m, BASE_NB, BASE_META, P.manifest_patches(m) + ps, guard=False)
    fz, _ = frozen_of(nb)
    c26, c12, c34 = B.src(fz['cells'][26]), B.src(fz['cells'][12]), B.src(fz['cells'][34])
    o15 = B.src(nb['cells'][15 + 1])
    line26 = next(l for l in c26.splitlines() if 'CASMI_SRC_MASK' in l)
    find_expr = line26.split('= ', 1)[1].split(';')[0]
    glob15 = re.search(r"hits = (sorted\(glob\.glob\(.+?recursive=True\)\))", o15).group(1)
    expr12 = re.search(r"pd\.read_csv\((sorted\(glob.+?\)\[0\]), usecols", c12).group(1)
    assert "np.load(os.environ[\\'CASMI_SRC_MASK\\'], mmap_mode=\\'r\\')" in c34
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, 'input')
        author = os.path.join(root, 'datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior')
        ours = os.path.join(root, 'datasets/ilkeryasin8/casmi26-r0-priors/casmi26-pubchem-popularity-prior')
        for base in (author, ours):
            os.makedirs(base)
            for n in ('pc_src_mask.npy', 'pool_popularity.csv'):
                open(os.path.join(base, n), 'w').close()
        open(os.path.join(author, 'pc_lsid.npy'), 'w').close()
        pop = os.path.dirname(sorted(glob.glob(f'{root}/**/casmi26-pubchem-popularity-prior/pc_lsid.npy', recursive=True), key=len)[0])
        assert pop == author                                                   # frozen cell 5 dataset_dir: the author's prior
        assert os.path.join(pop, 'pc_src_mask.npy').startswith(author)          # unpatched cell 26 / worker: the author's mask
        assert sorted(glob.glob(f'{root}/**/pool_popularity.csv', recursive=True))[0].startswith(author)   # unpatched outer 15
        find = lambda pattern: sorted(glob.glob(f'{root}/**/{pattern}', recursive=True), key=len)[0]   # frozen cell 26 find()
        assert eval(find_expr, {'find': find}) == os.path.join(ours, 'pc_src_mask.npy')
        input_root = __import__('pathlib').Path(root)
        assert eval(glob15, {'glob': glob, 'input_root': input_root}) == [os.path.join(ours, 'pool_popularity.csv')]
        assert eval(expr12.replace('/kaggle/input', root), {'glob': glob}) == os.path.join(ours, 'pool_popularity.csv')
    raises(ValueError, P.switch_patches, M.select(dict(MAN_B, artifacts=[a for a in MAN_B['artifacts'] if not a['id'].startswith('#13-own')])),
           B.src(BASE_NB['cells'][P.CONFIG_CELL]))                               # own-mask without our files is refused


def test_dry_run_of_the_strict_r0a_guard():
    from r0 import dryrun
    rep = dryrun.run('r0a')
    assert rep['ok'] and not rep['violations'] and all(not f['hits'] for f in rep['forbidden'])
    res = {a['id']: a for a in rep['artifacts']}
    for aid in ('#17-coco-coco-fp', '#18-bio-bio-fp', '#19-pubchemlite-fp', '#21-rank-train', '#22-sim-rank-rows-nofp'):
        assert res[aid]['resolved_dataset'] == 'ilkeryasin8/casmi26-r0-engine2', aid
    assert res['#13-own-pc-src-mask']['resolved_dataset'] == 'ilkeryasin8/casmi26-r0-priors'
    assert res['#20-fp-single-s2']['resolved_dataset'] == 'prvsiyan/casmi26-fp-models-v2'



def _frozen_code(nb):
    return [B.src(c) for c in frozen_of(nb)[0]['cells']]


def test_own_engine2_changes_only_the_nets_and_rows():
    """r0a --variant own-engine2: strict, and its code differs from r0a's only in the engine-2 FP folder filter (frozen
    32) and the receipt inventory (frozen 54); the datasets differ only in the two replaced slugs, at the same place."""
    before = copy.deepcopy(MAN_A)
    m = M.validate(M.select(V.own_engine2(MAN_A)), strict=True)
    assert MAN_A == before                                                       # the preset itself is untouched
    cfg = B.src(BASE_NB['cells'][P.CONFIG_CELL])
    pa = P.manifest_patches(M.select(MAN_A)) + P.switch_patches(M.select(MAN_A), cfg)
    pv = P.manifest_patches(m) + P.switch_patches(m, cfg)
    assert [p.scope for p in pv] == [p.scope for p in pa[:1]] + ['frozen:32'] + [p.scope for p in pa[1:]]
    assert pv[1].replacement == "if \\'/casmi26-r0-e2nets/fp-models/\\' in p"
    nba, _ = B.build(M.select(MAN_A), BASE_NB, BASE_META, pa, guard=False)
    nbv, _ = B.build(m, BASE_NB, BASE_META, pv, guard=False)
    fa, fv = _frozen_code(nba), _frozen_code(nbv)
    assert [i for i, (x, y) in enumerate(zip(fa, fv)) if x != y] == [32, 54]
    assert fa[32].replace("\\'casmi26-fp-models-v2\\' in p", "\\'/casmi26-r0-e2nets/fp-models/\\' in p") == fv[32]
    swap = {'prvsiyan/casmi26-fp-models-v2': 'ilkeryasin8/casmi26-r0-e2nets', 'ilkeryasin8/casmi26-r0-engine2': 'ilkeryasin8/casmi26-r0-e2own'}
    ds_a = M.mounted_datasets(M.select(MAN_A))
    assert M.mounted_datasets(m) == [swap.get(d, d) for d in ds_a]
    assert fv[54] == fa[54].replace(repr(P.inventory(M.select(MAN_A))), repr(P.inventory(m)))
    assert P.inventory(m) == [swap.get(d, d) for d in P.inventory(M.select(MAN_A))]
    outer = lambda nb: [x for x in code_cells(nb) if "FROZEN_B64 = '" not in x]
    assert outer(nba) == outer(nbv)                                              # no outer cell differs (besides FROZEN_B64)
    arts_a = {a['id']: a for a in M.select(MAN_A)['artifacts']}
    arts_v = {a['id']: a for a in m['artifacts']}
    assert list(arts_a) == list(arts_v)
    changed = sorted(i for i in arts_a if arts_a[i] != arts_v[i])
    assert changed == sorted(i for i in arts_a if i.split('-')[0] in ('#17', '#18', '#19', '#20', '#21', '#22'))
    for i in changed:
        if i.split('-')[0] in ('#17', '#18', '#19'):                            # same files, moved to the new dataset
            assert dict(arts_v[i], dataset=arts_a[i]['dataset']) == arts_a[i]
    assert arts_v['#22-sim-rank-rows-nofp']['sha256'] == arts_a['#22-sim-rank-rows-nofp']['sha256']   # no FP columns
    assert arts_v['#21-rank-train']['sha256'] != arts_a['#21-rank-train']['sha256']
    assert {a['sha256'] for i, a in arts_v.items() if i.startswith('#20')}.isdisjoint(
        {a['sha256'] for i, a in arts_a.items() if i.startswith('#20')})
    assert m['forbidden'][:len(MAN_A['forbidden'])] == MAN_A['forbidden'] and len(m['forbidden']) == len(MAN_A['forbidden']) + 1
    assert 'bundle' not in m and m['preset'] == 'r0a+own-engine2'
    raises(ValueError, V.v4g_bundle, V.own_engine2(MAN_A))                       # the V4G layout has the public nets
    raises(ValueError, V.own_engine2, V.v4g_bundle(MAN_A))
    raises(ValueError, V.own_engine2, MAN_B)                                     # r0b carries the same entries itself


def test_own_engine2_cli_and_dry_run():
    with tempfile.TemporaryDirectory() as d:
        assert B.main(['--preset', 'r0a', '--variant', 'own-engine2', '--strict', '--out', d]) == 0
        meta = json.load(open(os.path.join(d, 'kernel-metadata.json')))
        rec = json.load(open(os.path.join(d, 'BUILD.json')))
        assert os.path.isfile(os.path.join(d, 'casmi26-r0a-e2own.ipynb'))
    assert meta['id'] == 'ilkeryasin8/casmi26-r0a-e2own'                         # never the r0a kernel's slug by default
    assert 'prvsiyan/casmi26-fp-models-v2' not in meta['dataset_sources']
    assert 'ilkeryasin8/casmi26-r0-engine2' not in meta['dataset_sources']
    assert {'ilkeryasin8/casmi26-r0-e2nets', 'ilkeryasin8/casmi26-r0-e2own'} <= set(meta['dataset_sources'])
    assert rec['variants'] == ['own-engine2'] and rec['strict'] is True
    assert rec['assembled']['ilkeryasin8/casmi26-r0-e2own']['notes']['rows_variant'] == 'n200_own'
    assert 'ilkeryasin8/casmi26-r0-engine2' not in rec['assembled']
    from r0 import dryrun
    rep = dryrun.run('r0a', variants=('own-engine2',))
    assert rep['ok'] and rep['preset'] == 'r0a+own-engine2' and rep['strict'] is True
    res = {a['id']: a for a in rep['artifacts']}
    for aid in ('#17-coco-coco-fp', '#19-pubchemlite-fp', '#21-rank-train', '#22-sim-rank-rows-nofp'):
        assert res[aid]['resolved_dataset'] == 'ilkeryasin8/casmi26-r0-e2own', aid
    fp = res['#20-fp-single-s2']['resolves'][0]
    assert fp['rule'] == 'all' and len(fp['winners']) == 2 and set(fp['winner_datasets']) == {'ilkeryasin8/casmi26-r0-e2nets'}


def test_public_engine2_control():
    m = M.load(B.manifest_path('r0a'))
    v = V.public_engine2(m)
    ids = [d['id'] for d in v['datasets']]
    assert 'ilkeryasin8/casmi26-r0-engine2' not in ids and v['preset'] == 'r0a+public-engine2'
    i = [d['id'] for d in m['datasets']].index('ilkeryasin8/casmi26-r0-engine2')
    assert ids[i:i + 5] == [d['id'] for d in json.load(open(V.PUBLIC_ENGINE2))['datasets']]
    arts = {a['id']: a for a in v['artifacts']}
    assert all(arts[k]['dataset'] != 'ilkeryasin8/casmi26-r0-engine2' and arts[k]['status'] == 'pinned' and
               len(arts[k]['sha256']) == 64 for k in V.PUBLIC_E2_IDS)
    assert arts['#17-coco-coco-fp']['dataset'] == 'prvsiyan/coconut-casmi26-candidates'
    assert arts['#17-coco-coco-fp']['resolves'] == {a['id']: a for a in m['artifacts']}['#17-coco-coco-fp']['resolves']
    assert arts['#20-fp-single-s2'] == {a['id']: a for a in m['artifacts']}['#20-fp-single-s2']
    M.validate(M.select(v), strict=False)
    inv = P.inventory(M.select(v))
    assert inv[inv.index(ids[i]):inv.index(ids[i]) + 5] == ids[i:i + 5] and inv[-5:] == ids[i:i + 5]
    assert 'public-engine2' in V.CONTROLS and V.SLUG_SUFFIX['public-engine2'] == '-pube2'
    for first in ('own-engine2', 'v4g-bundle'):
        try:
            V.public_engine2(V.VARIANTS[first](m))
        except ValueError:
            pass
        else:
            raise AssertionError(f'{first} + public-engine2 must be refused')
    from r0 import dryrun
    rep = dryrun.run('r0a', variants=('public-engine2',))
    assert rep['ok'] and rep['preset'] == 'r0a+public-engine2' and not rep['violations']
    res = {a['id']: a for a in rep['artifacts']}
    for aid, ds in (('#17-coco-coco-fp', 'prvsiyan/coconut-casmi26-candidates'), ('#21-rank-train', 'prvsiyan/casmi26-ranker-features'),
                    ('#22-sim-rank-rows-nofp', 'megayak/casmi26-simulated-ranker-rows')):
        assert res[aid]['resolved_dataset'] == ds, aid


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
