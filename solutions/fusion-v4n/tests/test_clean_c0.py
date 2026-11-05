"""C0 clean run (scratch/c0/CONTRACT.md): input whitelist, blocker denylist, single atomic submission writer, CLEAN config wiring.

Pinned without data: (1) the whitelist accepts exactly the contract's inputs in both Kaggle mount layouts and nothing else;
(2) the denylist names every blocker path, and the wrapped loaders (open, pickle, numpy, torch, lightgbm) refuse them in a fresh
process; (3) submission.csv: cell 01 removes a stale file before anything else, nb/99_write.py is the only writer in every cell,
it is the last cell of every build, it validates against sample_submission.csv and raises without leaving a file; (4) the CLEAN
keys default to today's behaviour, the c0-clean preset sets the contract's values, and its build attaches exactly the whitelist
without a GPU; (5) cells 01 / 04 / 05 / 06 / 08 wire the keys (no public weight on the CLEAN path, PubChem network fold0, our
ranker gate-free, frag term through fusion_core's own group re-rank when GLACIER is absent).
usage: python tests/test_clean_c0.py   (or pytest)
"""
import ast, glob, json, os, re, subprocess, sys, tempfile, textwrap

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SOL, 'nb', 'embed'))
import clean_guard as CG  # noqa: E402
import fusion_core as FC  # noqa: E402

CONTRACT = {'ahmedberatozer/casmi26-v4b-models', 'ahmedberatozer/casmi26-v3-models', 'ahmedberatozer/casmi26-v2-pool',
            'ahmedberatozer/casmi26-pubchem-tier', 'dmitriigluzdov/casmi26-fold-safe-fpnet', 'dmitriigluzdov/casmi26-pubchem-popularity-prior',
            'metric/rdkit-2026-3-3-wheel', 'u/casmi26-clean-ranker-c0', 'u/casmi26-clean-fe-res'}
PUBLIC_LINEAGE = ['prvsiyan/casmi26-fp-models-v2', 'prvsiyan/casmi26-ranker-features', 'megayak/casmi26-simulated-ranker-rows',
                  'ahmedberatozer/casmi26-fpnet-full1', 'ahmedberatozer/casmi26-glacier', 'ahmedberatozer/casmi26-iceberg',
                  'sergiomalv/casmi-chebi-lmsd-structures', 'prvsiyan/coconut-casmi26-candidates', 'prvsiyan/chebi-lipidmaps-casmi26']


def cfg(preset=None):
    ns = {}
    exec(open(os.path.join(SOL, 'nb', '00_config.py'), encoding='utf-8').read(), ns)
    c = ns['CFG']
    if preset:
        c.update(json.load(open(os.path.join(SOL, 'configs', preset), encoding='utf-8')))
    return c


def src(name):
    return open(os.path.join(SOL, 'nb', name), encoding='utf-8').read()


def build(out, *args):
    r = subprocess.run([sys.executable, os.path.join(SOL, 'tools', 'build_notebook.py'), '--user', 'u', '--slug', 's', '--out', out] + list(args),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.load(open(os.path.join(out, 's.ipynb'), encoding='utf-8')), json.load(open(os.path.join(out, 'kernel-metadata.json')))


def mkdirs(root, rels):
    for r in rels:
        os.makedirs(os.path.join(root, r), exist_ok=True)


# ---------------------------------------------------------------------------------------------------------------- (1) whitelist
def test_whitelist_is_the_contract():
    assert set(CG.dataset_sources('u')) == CONTRACT and len(CG.dataset_sources('u')) == len(CONTRACT)


def test_whitelist_attaches_the_chosen_ranker_only():
    c1b = set(CG.dataset_sources('u', ranker='casmi26-clean-ranker-c1b'))
    assert c1b == (CONTRACT - {'u/casmi26-clean-ranker-c0'}) | {'u/casmi26-clean-ranker-c1b'}
    assert set(CG.dataset_sources('u', ranker='casmi26-clean-ranker-c0')) == CONTRACT
    with tempfile.TemporaryDirectory() as t:                    # the C0 ranker mounted in a C1b run is refused
        mkdirs(t, ['datasets/' + d for d in c1b | {'u/casmi26-clean-ranker-c0'}] + ['competitions/' + CG.COMPETITION])
        try:
            CG.check_inputs(t, whitelist=CG.whitelist(ranker='casmi26-clean-ranker-c1b')); ok = True
        except AssertionError:
            ok = False
        assert not ok
    try:
        CG.whitelist(ranker='casmi26-ours-ranker'); ok = True
    except AssertionError:
        ok = False
    assert not ok


def test_inputs_both_layouts():
    with tempfile.TemporaryDirectory() as t:                    # new layout: datasets/<owner>/<slug>, competitions/<slug>
        mkdirs(t, ['datasets/' + d for d in CG.dataset_sources('ilkeryasin8')] + ['competitions/' + CG.COMPETITION])
        assert len(CG.check_inputs(t)) == len(CONTRACT) + 1
    with tempfile.TemporaryDirectory() as t:                    # old layout: /kaggle/input/<slug>
        mkdirs(t, [d.split('/')[1] for d in CG.dataset_sources('x')] + [CG.COMPETITION])
        CG.check_inputs(t)
    for extra in PUBLIC_LINEAGE + ['someone/casmi26-v4b-models', 'models/x', 'competitions/other-comp', 'notebooks/x']:
        with tempfile.TemporaryDirectory() as t:
            mkdirs(t, ['datasets/' + d for d in CG.dataset_sources('u')] + [extra if extra.split('/')[0] in CG.MOUNT_DIRS else 'datasets/' + extra])
            try:
                CG.check_inputs(t); ok = True
            except AssertionError as e:
                ok = False; assert extra.split('/')[1] in str(e)
            assert not ok, extra
    with tempfile.TemporaryDirectory() as t:                    # flat layout, a public-lineage slug
        mkdirs(t, ['casmi26-v4b-models', 'casmi26-fpnet-full1'])
        try:
            CG.check_inputs(t); ok = True
        except AssertionError:
            ok = False
        assert not ok


# ---------------------------------------------------------------------------------------------------------------- (2) denylist
def test_denied_paths():
    bad = ['/kaggle/input/datasets/ahmedberatozer/casmi26-v4b-models/fe_A.pt', '/kaggle/input/casmi26-v4b-models/fe_B.pt', '/x/fe_D.pt',
           '/kaggle/input/casmi26-v4b-models/ranker_v4b.pkl', '/kaggle/input/casmi26-v4b-models/fpnet_0.pt', '/kaggle/input/casmi26-v3-models/fpnet_0.pt',
           '/kaggle/input/casmi26-v3-models/fpnet_1.pt', '/kaggle/input/casmi26-fpnet-full1/fpnet_full1.pt', '/kaggle/input/a/rank_train.npz',
           '/kaggle/input/casmi26-fp-models-v2/fp_single_s2.pt', '/kaggle/input/coconut-casmi26-candidates/co.npy',
           '/kaggle/input/chebi-lipidmaps-casmi26/bio_fp.npy']
    for p in bad:
        assert CG.denied(p), p
    good = ['/kaggle/input/casmi26-fold-safe-fpnet/fpnet_fold0.pt', '/kaggle/input/casmi26-v4b-models/MANIFEST.json',
            '/kaggle/input/casmi26-v4b-models/code/fe_v4/res/frag2/caps.txt', '/kaggle/input/casmi26-clean-ranker-c0/ranker_s0.txt',
            '/kaggle/input/casmi26-v2-pool/pool_fp.npy']
    for p in good:
        assert CG.denied(p) is None, p
    res = '/kaggle/input/casmi26-v4b-models/code/fe_v4/res'
    assert CG.denied(res + '/frag2/caps.txt', [res]) and CG.denied(res + '/derivation/prior_tables.pkl', [res + '/derivation'])
    assert CG.denied('/kaggle/input/casmi26-clean-fe-res/frag2/caps.txt', [res]) is None and CG.denied(res + '2/x', [res]) is None


def test_wrapped_loaders_refuse():
    code = textwrap.dedent(f'''
        import os, sys, pickle, tempfile
        sys.path.insert(0, {os.path.join(SOL, 'nb', 'embed')!r})
        import numpy as np, clean_guard as CG
        t = tempfile.mkdtemp(); ok = os.path.join(t, 'ok.npy'); np.save(ok, np.arange(3))
        bad = os.path.join(t, 'fpnet_0.pt'); open(bad, 'wb').write(b'x')
        pk = os.path.join(t, 'ranker_v4b.pkl'); pickle.dump(1, open(pk, 'wb'))
        res = os.path.join(t, 'res'); os.makedirs(res); open(os.path.join(res, 'a.txt'), 'w').write('x')
        CG.install([res])
        out = []
        def tryit(tag, f):
            try:
                f(); out.append(tag + ':ok')
            except PermissionError:
                out.append(tag + ':refused')
        tryit('np_ok', lambda: np.load(ok))
        tryit('open_bad', lambda: open(bad, 'rb'))
        tryit('np_bad', lambda: np.load(bad, allow_pickle=True))
        f = open(os.path.join(t, 'ok.npy'), 'rb')
        tryit('pickle_bad', lambda: pickle.load(type('F', (), dict(name=pk, read=f.read, readline=f.readline))()))
        tryit('res', lambda: open(os.path.join(res, 'a.txt')))
        try:
            import torch
            tryit('torch_bad', lambda: torch.load(bad))
        except ImportError:
            out.append('torch_bad:refused')
        try:
            import lightgbm as lgb
            tryit('lgb_bad', lambda: lgb.Booster(model_file=os.path.join(t, 'fe_A.pt')))
        except ImportError:
            out.append('lgb_bad:refused')
        print(' '.join(out)); print('BLOCKED', len(CG.blocked()))
    ''')
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    got = r.stdout.split('\n')[0].split()
    assert got == ['np_ok:ok', 'open_bad:refused', 'np_bad:refused', 'pickle_bad:refused', 'res:refused', 'torch_bad:refused', 'lgb_bad:refused'], r.stdout
    assert 'BLOCKED 0' not in r.stdout


# ---------------------------------------------------------------------------------------------------------------- (3) submission
def test_single_writer_in_sources():
    writers = {}
    for p in sorted(glob.glob(os.path.join(SOL, 'nb', '*.py'))):
        for ln in open(p, encoding='utf-8').read().split('\n'):
            if "(WORK, 'submission.csv')" in ln and any(w in ln for w in ('to_csv', 'copyfile', 'copy(', "'w'", 'replace(', 'rename(', 'write')):
                writers.setdefault(os.path.basename(p), []).append(ln.strip())
    writers.pop('99_write.py', None)
    assert writers == {}, f'cells that write submission.csv themselves: {writers}'
    w = src('99_write.py')
    assert w.count('clean_guard.write_submission(') == 1 and "os.path.join(WORK, 'submission.csv')" in w
    assert w.index("CFG['STRICT'] and FAILS") < w.index('write_submission(')
    assert not re.search(r'\b400\b', w) and 'samp.molecule_id' in w
    s1 = src('01_setup.py')
    i = s1.index("os.remove(os.path.join(WORK, _f))")
    assert i < s1.index('subprocess.run(') and i < s1.index('def find(') and "'submission.csv'" in s1[:i]


def test_write_submission_atomic():
    import pandas as pd
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, 'submission.csv')
        sub = pd.DataFrame(dict(molecule_id=['a', 'b'], smiles=['C;CC', 'O']))
        CG.write_submission(sub, ['b', 'a'], p, FC.validate)
        assert list(pd.read_csv(p).smiles) == ['C;CC', 'O'] and os.listdir(t) == ['submission.csv']
        for bad, ids in ((sub, ['a', 'b', 'c']), (sub.assign(smiles=[';'.join(['C'] * 26), 'O']), ['a', 'b']), (sub.assign(smiles=[';', 'O']), ['a', 'b'])):
            try:
                CG.write_submission(bad, ids, p, FC.validate); ok = True
            except AssertionError:
                ok = False
            assert not ok and os.listdir(t) == [], os.listdir(t)        # the stale file of the first write is gone too
        assert CG.remove_stale(p) is False


def run_writer(t, fails, strict, sub_ids, clean=False, blocked=()):
    import pandas as pd
    work = os.path.join(t, 'w'); os.makedirs(work, exist_ok=True)
    logs = []
    ns = dict(CFG=dict(cfg(), STRICT=strict, CLEAN=clean), FAILS=list(fails), WORK=work, os=os, fusion_core=FC, log=lambda *a: logs.append(a),
              samp=pd.DataFrame(dict(molecule_id=['m1', 'm2'])), sub=pd.DataFrame(dict(molecule_id=sub_ids, smiles=['C'] * len(sub_ids))))
    CG._STATE['blocked'][:] = list(blocked)
    err = None
    try:
        exec(compile(src('99_write.py'), '99_write', 'exec'), ns)
    except Exception as e:
        err = e
    finally:
        CG._STATE['blocked'][:] = []
    return err, os.path.exists(os.path.join(work, 'submission.csv'))


def test_writer_cell():
    with tempfile.TemporaryDirectory() as t:
        assert run_writer(t, [], True, ['m2', 'm1']) == (None, True)
    with tempfile.TemporaryDirectory() as t:
        err, f = run_writer(t, ['iceberg: x'], True, ['m1', 'm2'])
        assert isinstance(err, RuntimeError) and 'STRICT' in str(err) and not f
    with tempfile.TemporaryDirectory() as t:
        assert run_writer(t, ['iceberg: x'], False, ['m1', 'm2']) == (None, True)          # not STRICT: the fallback is logged only
    with tempfile.TemporaryDirectory() as t:
        err, f = run_writer(t, [], True, ['m1'])
        assert isinstance(err, AssertionError) and not f
    with tempfile.TemporaryDirectory() as t:
        err, f = run_writer(t, [], False, ['m1', 'm2'], clean=True, blocked=['/x/fe_A.pt'])
        assert isinstance(err, AssertionError) and not f


def test_writer_is_last_cell_of_every_build():
    with tempfile.TemporaryDirectory() as t:
        for args in ([], ['--config', os.path.join(SOL, 'configs', 'v59a-v33b-ccby.json')], ['--config', os.path.join(SOL, 'configs', 'e006-through-stage.json')],
                     ['--config', os.path.join(SOL, 'configs', 'v67a-e006-ours-base.json')], ['--config', os.path.join(SOL, 'configs', 'c0-clean.json')]):
            if args and not os.path.exists(args[1]):
                continue
            nb, _ = build(os.path.join(t, str(len(os.listdir(t)))), *args)
            ids = [c['id'] for c in nb['cells']]
            assert ids[-1] == '99-write' and ids.count('99-write') == 1, (args, ids)
            assert ids[0] == 'embed' and ids[1] == '00-config' and ids[2] == '01-setup'


# ---------------------------------------------------------------------------------------------------------------- (4) config
def test_defaults_keep_todays_behaviour():
    c = cfg()
    assert (c['CLEAN'], c['FE_FAMILIES'], c['FE_RES_DIR'], c['PC_NET'], c['OUR_RANKER_DS']) == (False, None, None, None, None)


def test_c0_preset():
    p = json.load(open(os.path.join(SOL, 'configs', 'c0-clean.json')))
    c = cfg('c0-clean.json')
    assert set(p) <= set(cfg()), set(p) - set(cfg())
    assert c['CLEAN'] is True and c['STRICT'] is True and c['FP_BANK'] == 'fold0'
    assert c['FE_FAMILIES'] == ['model_views', 'analog_struct', 'frag2'] and c['FE_RES_DIR'].split('/')[0] in CG.OURS
    assert (c['RANKER'], c['RANKER_LIB_GATE'], c['OUR_RANKER_DS']) == ('ours', None, 'casmi26-clean-ranker-c0')
    assert (c['PC_NET'], c['PC_JOIN_N'], c['PC_JOIN_MAX_LIB']) == ('fold0', 100, 0.7)
    assert (c['USE_ENG'], c['USE_ICE'], c['USE_GL']) == (False, False, False)
    v59 = json.load(open(os.path.join(SOL, 'configs', 'v59a-v33b-ccby.json')))
    same = {k: v for k, v in v59.items() if k not in ('VERSION', 'RANKER', 'RANKER_LIB_GATE')}
    assert all(c[k] == v for k, v in same.items()), {k: (c[k], v) for k, v in same.items() if c[k] != v}
    for k in ('ICE_FT', 'ENG_EXTRA_FPNET', 'E006_FUSE', 'E006_BASE', 'PC_MODELS', 'PC_JOIN_CONF', 'GEN_ANALOG', 'PC_PROMOTE', 'ADD_JOIN_MU',
              'POP_SPLIT', 'NP_MU', 'NP_JOIN_MU'):
        assert not c[k], k                                         # cell 01 refuses these under CLEAN


def test_c0_build_metadata():
    with tempfile.TemporaryDirectory() as t:
        nb, meta = build(t, '--config', os.path.join(SOL, 'configs', 'c0-clean.json'))
        assert set(meta['dataset_sources']) == CONTRACT and len(meta['dataset_sources']) == len(CONTRACT)
        assert not any(d in meta['dataset_sources'] for d in PUBLIC_LINEAGE)
        assert meta['enable_gpu'] is False and 'machine_shape' not in meta and meta['competition_sources'] == [CG.COMPETITION]
        assert meta['enable_internet'] is False and meta['is_private'] is True
        cfgcell = ''.join(nb['cells'][1]['source'])
        assert "'CLEAN': True" in cfgcell and "'casmi26-clean-ranker-c0'" in cfgcell
        assert 'clean_guard.py' in ''.join(nb['cells'][0]['source'])
        ids = [c['id'] for c in nb['cells']]
        assert 'e006imp-final' not in ids and 'e006imp-stage' not in ids
    with tempfile.TemporaryDirectory() as t:                       # default build: the GPU notebook of today
        _, meta = build(t)
        assert meta['enable_gpu'] is True and meta['machine_shape'] == 'NvidiaTeslaT4' and 'ahmedberatozer/casmi26-fpnet-full1' in meta['dataset_sources']
    with tempfile.TemporaryDirectory() as t:                       # a CLEAN build with a ranker outside the whitelist is refused
        r = subprocess.run([sys.executable, os.path.join(SOL, 'tools', 'build_notebook.py'), '--user', 'u', '--out', t, '--config',
                            os.path.join(SOL, 'configs', 'c0-clean.json'), '--set', 'OUR_RANKER_DS="casmi26-ours-ranker"'], capture_output=True, text=True)
        assert r.returncode != 0 and 'OUR_RANKER_DS' in r.stderr


# ---------------------------------------------------------------------------------------------------------------- (5) cell wiring
def clean_branch(cell, test_src):
    """Source of the body of the first `if CFG['CLEAN']:` / `if <...> CFG['CLEAN'] ...:` statement whose test matches."""
    s = src(cell)
    for node in ast.walk(ast.parse(s)):
        if isinstance(node, ast.If) and ast.unparse(node.test) == test_src:
            return '\n'.join(ast.unparse(b) for b in node.body), '\n'.join(ast.unparse(b) for b in node.orelse)
    raise AssertionError(f'{cell}: no `if {test_src}:`')


def test_cell05_clean_path():
    body, other = clean_branch('05_v1_engine.py', "CFG['CLEAN']")
    for word in ('fpnet_0', 'fpnet_full1', "MAN['ranker']", "MAN['fe_models']", 'pickle', 'lgb.Booster', 'V1FE('):
        assert word not in body, word                                # the public weights are not on the CLEAN path
        assert word in other or word in ('fpnet_full1',), word
    assert 'clean_engine.build(V4CODE, V4MOD, POOL_DIR, ' in body and "find('casmi26-fold-safe-fpnet/**/fpnet_fold0.pt')" in body
    assert 'families=FE_FAMS' in body and 'res_dir=FE_RES' in body and 'fs_pass.fs_score(OUR_RK' in body and 'raise RuntimeError' in body
    s5 = src('05_v1_engine.py')
    assert "(CFG['OUR_RANKER_DS'] or 'casmi26-ours-ranker') + '/**/features.json'" in s5
    s6 = src('06_base_lists.py')
    assert "score = clean_score(C, X, F, names, inj, SEEN_RK if _chain == 'seen' else None)" in s6 and "not in fs_pass.MODES and not CFG['CLEAN']:" in s6


def test_cell01_guards():
    body, _ = clean_branch('01_setup.py', "CFG['CLEAN']")
    assert 'clean_guard.check_inputs(' in body and 'clean_guard.install()' in body
    s1 = src('01_setup.py')
    assert s1.index('clean_guard.install()') < s1.index("find('casmi26-v4b-models/**/casmi/engine.py')")
    assert "CFG['CLEAN'] and not (rel.startswith('code/') and rel.endswith('.py'))" in s1


def test_cell04_pc_net():
    def run(over):
        ns = dict(CFG=dict(cfg(), USE_PC=False, DUMP_STAGES=False, **over), os=os, json=json, V3MOD='/v3', FAILS=[], log=lambda *a: None,
                  dump=lambda *a: None, find=lambda p: '/kaggle/input/casmi26-fold-safe-fpnet/' + p.split('/')[-1], IS_RERUN=False)
        exec(compile(src('04_pubchem.py'), '04', 'exec'), ns)
        return ns
    ns = run({})
    assert ns['PCMOD'] == '/v3' and 'CASMI_PC_MODELS_ANY' not in ns['_pc_env'] and 'CASMI_CLEAN' not in ns['_pc_env']
    ns = run(dict(PC_NET='fold0', CLEAN=True))
    assert ns['PCMOD'] == '/kaggle/input/casmi26-fold-safe-fpnet' and ns['_pc_env']['CASMI_PC_MODELS_ANY'] == '1' and ns['_pc_env']['CASMI_CLEAN'] == '1'
    pr = open(os.path.join(SOL, 'nb', 'embed', 'pc', 'pc_runner.py'), encoding='utf-8').read()
    assert pr.index('clean_guard.install()') < pr.index("glob.glob(os.path.join(V3MOD, 'fpnet_*.pt'))")


def test_local_rerank_equals_gl_fuse_arithmetic_and_carries_frag():
    import random
    rng = random.Random(3)
    for _ in range(200):                                          # rerank_multi of casmi26-glacier on dict inputs, its documented rule
        n = rng.randint(1, 12); smis = [f's{i}' for i in range(n)]; forms = [rng.choice('AB') for _ in smis]
        sc = sorted((rng.gauss(0, 1) for _ in smis), reverse=True)
        d = {s: (rng.random() if rng.random() < 0.8 else None) for s in smis}
        o = FC.LOCAL_RERANK.rerank_multi(smis, None, sc, forms, [d], [0.5], top_n=60)
        exp = list(range(n))
        for f in set(forms):
            idx = [i for i in range(n) if forms[i] == f]
            v = [d[smis[i]] for i in idx]
            if len(idx) < 2 or sum(x is not None for x in v) < 2:
                continue
            fz = [a + 0.5 * b for a, b in zip(FC._zs([sc[i] for i in idx]), FC._zs(v))]
            for slot, k in zip(idx, sorted(range(len(idx)), key=lambda k: (-fz[k], k))):
                exp[slot] = idx[k]
        assert o == exp
    # build_submission with no ICEBERG / GLACIER / engine 2: the frag term acts only with the local re-rank
    base = {'m': [['a', 'b', 'c'], ['ka', 'kb', 'kc'], 0.1, [3.0, 2.0, 1.0], ['F', 'F', 'F'], [1, 2, 3]]}
    frag = {'m': {'a': 0.0, 'b': 0.1, 'c': 5.0}}
    c = dict(cfg('c0-clean.json'), POP_MU=0.0, FRAG_LAM=2.0)
    kw = dict(score_key=lambda s: 'k' + s, formula=lambda s: 'F', log=lambda *a: None, frag_scores=frag)
    off, _ = FC.build_submission(base, {}, {}, {}, {}, c, ['m'], ['m'], ice_fuse=None, gl_fuse=None, **kw)
    on, st = FC.build_submission(base, {}, {}, {}, {}, c, ['m'], ['m'], ice_fuse=None, gl_fuse=FC.LOCAL_RERANK, **kw)
    assert off.smiles[0] == 'a;b;c' and on.smiles[0].split(';')[0] == 'c' and st['frag']['molecules'] == 1
    assert "gl_fuse = fusion_core.LOCAL_RERANK" in src('08_submit.py') and "if CFG['CLEAN'] and gl_fuse is None:" in src('08_submit.py')


def test_cell06_clean_scores_with_our_ranker_only():
    """nb/06 on the stub engine of tests/test_fs_pass.py with cell 05's CLEAN definitions of rank_score / clean_score."""
    import numpy as np
    import test_fs_pass as T
    tree = ast.parse(src('05_v1_engine.py'))
    branch = next(n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "CFG['CLEAN']")
    defs = '\n'.join(ast.unparse(n) for n in branch.body if isinstance(n, ast.FunctionDef))
    assert 'def rank_score' in defs and 'def clean_score' in defs
    for rerun in (True, False):
        c = T.load_cfg(CLEAN=True, RANKER='ours', RANKER_LIB_GATE=None, FP_BANK='fold0')
        base, fails, V, E, logs = T.run_cell(defs + '\n' + T.cell(), c, rerun=rerun)
        assert not fails and set(base) == set(T.LIB)
        assert all(b == 'PUB' for _, b, _, _ in V.calls) and len(V.calls) == len(T.LIB)        # one engine pass per molecule, no second pass
        for m, (smis, keys, lib, scs, forms, pids) in base.items():
            assert smis and all(np.diff(scs) <= 0) and len(set(keys)) == len(keys)
            assert (-2 in pids) == (m != 'm2' and (not rerun or T.LIB[m] < 0.7)), (m, pids)    # the join as configured (m2: no PubChem list)
        assert any('RANKER ours' in l for l in logs)


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
