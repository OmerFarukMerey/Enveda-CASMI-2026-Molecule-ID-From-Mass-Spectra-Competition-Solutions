"""R0 unseen-structure validation mode (build_r0.py --validation ext; r0/val_set_ext.py, r0/val_ext_install.py).

Pinned without competition data or network, on a toy source: (1) the set builder draws pubchem : other_db : none =
0.7 : 0.2 : 0.1, fills a short stratum from pubchem, drops structures whose metric key is a train key (or whose smiles
disagree on the key), keeps positive [M+H]+ / [M+NH4]+ spectra within the mass tolerance, takes at most max_spec per
molecule ([M+H]+ first), writes test.parquet with the competition's arrow schema, and is deterministic; (2) the kernel
install copies the set, links train unchanged and refuses a train that holds an answer key, an unkeyed train smiles, a
changed file and another n; (3) an ext build attaches ilkeryasin8/casmi26-r0-valext and lists it in the guard's manifest,
puts its set cell where mix puts its own, patches frozen cell 30 like mix, adds the RDKit key check to the dump cell,
gets the -ext-val slug, refuses --val-pool-purge and a set of another size, and its set cell runs in a mock kernel;
(4) mix and plain builds are byte-identical to the builds made before ext existed; (5) the guard dry run of an ext
build passes strict.
usage: python tests/test_r0_validation_ext.py   (or pytest)
"""
import ast, glob, hashlib, json, os, sys, tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SOL)
from r0 import build_r0 as B  # noqa: E402
from r0 import dryrun as DR  # noqa: E402
from r0 import val_ext_install as I  # noqa: E402
from r0 import val_set_ext as X  # noqa: E402
from r0 import validation as VAL  # noqa: E402

FAKE_HEAD = '57aae5c000000000000000000000000000000000'


def _toy_source():
    """30 pubchem, 4 other_db, 6 none structures (keys K00..K39), one structure keyed into train (KTRAIN), one whose two
    smiles disagree on the key; spectra: 3 [M+H]+, 2 [M+NH4]+, one negative, one in-source fragment, one off-mass."""
    rows, key, mass = [], {}, {}
    for j in range(42):
        ik = f'IK{j:012d}'
        smi = f'C{"C" * j}O'
        key[smi] = 'KTRAIN' if j == 40 else f'K{j:02d}'
        mass[smi] = 100.0 + j
        smis = [smi]
        if j == 41:
            key[smi + 'X'] = 'KOTHER'
            smis = [smi, smi + 'X']
        for s, (add, mode, dz) in enumerate([('[M+NH4]+', 'positive', 0), ('[M+H]+', 'positive', 0), ('[M+H]+', 'positive', 0),
                                             ('[M-H]-', 'negative', 0), ('[M+NH4]+', 'positive', 0),
                                             ('[M-H2O+H]+', 'positive', 0), ('[M+H]+', 'positive', 0.5),
                                             ('[M+H]+', 'positive', 0)]):
            pmz = mass[smi] + X.ADDUCT_MASS.get(add, 1.0) + dz
            rows.append(dict(ik14=ik, smiles=smis[s % len(smis)], adduct=add, mode=mode, precursor_mz=pmz,
                             mzs=[50.0 + s, 60.0 + j, pmz], intensities=[0.2, 1.0, 0.5 + 0.01 * s]))
    pc = {f'K{j:02d}' for j in range(30)}
    other = {f'K{j:02d}' for j in range(30, 34)} | {'IK000000000001'}
    return pd.DataFrame(rows), key, {ik: mass[f'C{"C" * int(ik[2:])}O'] for ik in (f'IK{j:012d}' for j in range(42))}, pc, other


def _mass_fn(mass_by_ik):
    return lambda smi: mass_by_ik['IK%012d' % (len(smi.rstrip('X')) - 2)]


def _train_keys_file(path, keys=('KTRAIN', 'TZZZZ')):
    pd.DataFrame({'normalized_smiles': [f'T{i}' for i in range(len(keys))], 'key': list(keys)}).to_parquet(path, index=False)
    return path


def _build_set(out, n=20, seed=0, max_spec=3, src=None):
    s, key, mass, pc, other = _toy_source()
    tk = _train_keys_file(os.path.join(tempfile.mkdtemp(), 'tk.parquet'))
    return X.build_ext_set(src if src is not None else s, out, n, seed, max_spec, key.get, _mass_fn(mass),
                           {'KTRAIN', 'TZZZZ'}, pc, other, lambda frame, groups: ['20,40,60' if i % 4 == 3 else '40'
                                                                                  for i in range(len(frame))], tk)


def test_set_builder_strata_schema_determinism():
    tmp = tempfile.mkdtemp()
    assert X.stratum_counts(300) == [210, 60, 30] and X.stratum_counts(20) == [14, 4, 2]
    r1 = _build_set(os.path.join(tmp, 'a', 'valext'))
    r2 = _build_set(os.path.join(tmp, 'b', 'valext'))
    assert r1['files'] == r2['files']
    for f in X.SHIPPED + ('VAL_SET.json',):
        a, b = (open(os.path.join(tmp, d, 'valext', f), 'rb').read() for d in 'ab')
        assert a == b, f
    d = os.path.join(tmp, 'a', 'valext')
    lab = pd.read_csv(os.path.join(d, 'val_labels.csv'), dtype=str)
    assert list(lab.columns) == X.LABEL_COLS and len(lab) == 20 and (lab.source == 'e180_ext').all()
    assert lab.molecule_id.str.match(r'^m_[0-9a-f]{6}$').all() and lab.molecule_id.is_unique
    assert r1['structures']['key_in_train'] == 1 and r1['structures']['smiles_disagree'] == 1
    assert 'KTRAIN' not in set(lab.answer_key) and 'K41' not in set(lab.answer_key)
    assert r1['eligible_strata'] == {'pubchem': 30, 'other_db': 4, 'none': 6}
    assert r1['draw']['wanted'] == {'pubchem': 14, 'other_db': 4, 'none': 2} and r1['draw']['filled_from_pubchem'] == 0
    assert lab.val_class.value_counts().to_dict() == {'pubchem': 14, 'other_db': 4, 'none': 2}
    assert all(lab.answer_key[lab.val_class == 'pubchem'].isin({f'K{j:02d}' for j in range(30)}))
    t = pq.read_table(os.path.join(d, 'ext_test.parquet'))
    assert t.schema.remove_metadata() == X.test_schema() and t.column_names == X.TEST_COLS
    te = t.to_pandas()
    assert te.groupby('molecule_id').size().max() <= 3 and te.spectrum_id.is_unique
    assert te.adduct.isin(X.ADDUCTS).all() and (te.ionization_mode == 'positive').all() and (te.instrument_type == 'timsTOF').all()
    assert te.base_peak_intensity.isna().all() and set(te.collision_energy_orig) <= set(X.CE_CLASSES)
    assert all(list(e) == [float(x) for x in o.split(',')] for e, o in zip(te.collision_energy_ev, te.collision_energy_orig))
    assert (te.collision_energy_orig_units == 'eV').all()
    # [M+H]+ first (the toy has 3 eligible [M+H]+ and 2 [M+NH4]+ per structure, one off-mass [M+H]+ left out)
    assert (te.groupby('molecule_id').adduct.apply(lambda a: list(a) == ['[M+H]+'] * 3)).all()
    assert r1['spectra'] == len(te) == 60 and not ((te.precursor_mz - 0.5 - 1.007276) % 1 < 1e-6).any()
    r5 = _build_set(os.path.join(tmp, 'f', 'valext'), max_spec=4)
    t5 = pd.read_parquet(os.path.join(tmp, 'f', 'valext', 'ext_test.parquet'))
    assert (t5.groupby('molecule_id').adduct.apply(lambda a: list(a) == ['[M+H]+'] * 3 + ['[M+NH4]+'])).all()
    assert r5['adduct_counts'] == {'[M+H]+': 60, '[M+NH4]+': 20}
    assert set(te.molecule_id) == set(lab.molecule_id) == set(pd.read_csv(os.path.join(d, 'ext_sample_submission.csv')).molecule_id)
    rec = json.load(open(os.path.join(d, 'VAL_SET.json')))
    assert rec['answer_keys_in_train'] == 0 and rec['spectra_null_collision_energy'] == 0 and rec['molecules_without_mh'] == 0
    assert rec['files']['ext_test.parquet'] == X.sha256(os.path.join(d, 'ext_test.parquet'))
    # another seed draws another set; a short stratum is filled from pubchem; too large a set fails
    r3 = _build_set(os.path.join(tmp, 'c', 'valext'), seed=1)
    assert r3['files']['val_labels.csv'] != r1['files']['val_labels.csv']
    r4 = _build_set(os.path.join(tmp, 'd', 'valext'), n=30)
    assert r4['draw']['wanted'] == {'pubchem': 21, 'other_db': 6, 'none': 3} and r4['draw']['filled_from_pubchem'] == 2
    assert r4['groups'] == {'pubchem': 23, 'other_db': 4, 'none': 3}
    try:
        _build_set(os.path.join(tmp, 'e', 'valext'), n=60)
    except ValueError as e:
        assert 'requested' in str(e)
    else:
        raise AssertionError('too large a set must fail')


def _toy_valext(root, n=20, seed=0, max_spec=3):
    """A local valext dataset folder as val_set_ext.py main() writes it (BUILD.json, dataset-metadata.json, valext/)."""
    out = os.path.join(root, 'casmi26-r0-valext')
    _build_set(os.path.join(out, 'valext'), n=n, seed=seed, max_spec=max_spec)
    files = {}
    for f in sorted(os.listdir(os.path.join(out, 'valext'))):
        p = os.path.join(out, 'valext', f)
        files[f'valext/{f}'] = dict(sha256=X.sha256(p), bytes=os.path.getsize(p))
    json.dump(dict(dataset=X.DATASET, git_commit=FAKE_HEAD, script='solutions/fusion-v4n/r0/val_set_ext.py',
                   command=['python', 'solutions/fusion-v4n/r0/val_set_ext.py', '--n', str(n)], n=n, seed=seed,
                   max_spec=max_spec, val_set_sha256=files['valext/VAL_SET.json']['sha256'], files=files),
              open(os.path.join(out, 'BUILD.json'), 'w'))
    json.dump(dict(id=X.DATASET, title='casmi26-r0-valext'), open(os.path.join(out, 'dataset-metadata.json'), 'w'))
    return out


def _toy_train(path, smiles=('T0', 'T1', 'T0')):
    pq.write_table(pa.table({'normalized_smiles': list(smiles), 'x': list(range(len(smiles)))}), path)


def test_kernel_install_and_its_refusals():
    tmp = Path(tempfile.mkdtemp())
    ext = Path(_toy_valext(str(tmp))) / 'valext'
    comp = tmp / 'comp'
    comp.mkdir()
    _toy_train(comp / 'train.parquet')
    info = I.install_ext_set(str(ext), str(comp), str(tmp / 'w' / 'val_comp'), 20, 0, 3)
    assert info['answer_keys_in_train'] == 0 and info['train_smiles'] == 2 and info['molecules'] == 20
    w = tmp / 'w' / 'val_comp'
    assert sorted(os.listdir(w)) == sorted(list(I.EXT_COPIED.values()) + ['train.parquet'])
    assert os.path.realpath(w / 'train.parquet') == os.path.realpath(comp / 'train.parquet')
    for bad, what in ((dict(n=30), 'the build says'), (dict(train=('T0', 'T9')), 'not in train_keys'),
                      (dict(keys=('KTRAIN', 'K05')), 'answer keys are train keys'), (dict(touch=True), 'sha256')):
        t2 = Path(tempfile.mkdtemp())
        e2 = Path(_toy_valext(str(t2))) / 'valext'
        c2 = t2 / 'comp'
        c2.mkdir()
        _toy_train(c2 / 'train.parquet', bad.get('train', ('T0', 'T1')))
        if 'keys' in bad:       # a train key that is an answer: ship it and re-pin the file in VAL_SET.json
            _train_keys_file(str(e2 / 'train_keys.parquet'), bad['keys'])
            rec = json.load(open(e2 / 'VAL_SET.json'))
            rec['files']['train_keys.parquet'] = X.sha256(str(e2 / 'train_keys.parquet'))
            json.dump(rec, open(e2 / 'VAL_SET.json', 'w'))
        if bad.get('touch'):
            with open(e2 / 'val_labels.csv', 'a') as f:
                f.write('\n')
        try:
            I.install_ext_set(str(e2), str(c2), str(t2 / 'w'), bad.get('n', 20), 0, 3)
        except AssertionError as e:
            assert what in str(e), (bad, str(e))
        else:
            raise AssertionError(f'install must refuse {bad}')


def _build(argv):
    out = tempfile.mkdtemp()
    B.main(argv + ['--out', out])
    nb = glob.glob(os.path.join(out, '*.ipynb'))[0]
    return out, json.load(open(nb))


def _ext_build(extdir, extra=()):
    return _build(['--preset', 'r0a', '--strict', '--validation', 'ext', '--val-n', '20', '--val-max-spec', '3',
                   '--val-ext-dir', extdir] + list(extra))


def test_ext_build_layout_metadata_and_refusals():
    extdir = _toy_valext(tempfile.mkdtemp())
    out, nb = _ext_build(extdir)
    meta = json.load(open(os.path.join(out, 'kernel-metadata.json')))
    assert meta['id'] == 'ilkeryasin8/casmi26-r0a-ext-val' and VAL.EXT_DATASET in meta['dataset_sources']
    rec = json.load(open(os.path.join(out, 'BUILD.json')))
    assert rec['validation']['mode'] == 'ext' and rec['validation']['dataset'] == VAL.EXT_DATASET
    assert rec['validation']['val_set_sha256'] == json.load(open(os.path.join(extdir, 'BUILD.json')))['val_set_sha256']
    mout, mnb = _build(['--preset', 'r0a', '--strict', '--validation', 'mix', '--val-n', '24'])
    assert VAL.EXT_DATASET not in json.load(open(os.path.join(mout, 'kernel-metadata.json')))['dataset_sources']
    assert json.load(open(os.path.join(out, 'kernel-metadata.json')))['dataset_sources'][:-1] == \
        json.load(open(os.path.join(mout, 'kernel-metadata.json')))['dataset_sources']
    ids, mids = [c.get('id') for c in nb['cells']], [c.get('id') for c in mnb['cells']]
    assert ids.index('r0-val-ext-set') == mids.index('r0-val-set') and 'r0-val-set' not in ids
    for cid in ('r0-val-t-parallax', 'r0-val-pre-midx', 'r0-val-dump'):
        assert ids.index(cid) == mids.index(cid)
    srcs = {c.get('id'): B.src(c) for c in nb['cells']}
    assert 'IS_RERUN = bool(os.getenv' in B.src(nb['cells'][ids.index('r0-val-ext-set') - 1])
    for cid in ('r0-val-ext-set', 'r0-val-dump', B.GUARD_CELL_ID):
        ast.parse(srcs[cid])
    assert 'def install_ext_set' in srcs['r0-val-ext-set'] and 'casmi26-r0-valext/valext/VAL_SET.json' in srcs['r0-val-ext-set']
    assert "val_ext_check.json" in srcs['r0-val-dump'] and "val_ext_check.json" not in B.src(mnb['cells'][-1])
    assert srcs['r0-val-dump'].index('val_ext_check.json') < srcs['r0-val-dump'].index('VAL_SUMMARY = val_dump(')
    assert 'Enveda-180 molecules whose structures are not in train' in B.src(nb['cells'][0])
    # frozen cell 30: the same switch as mix
    fz = lambda n: B.decode_frozen({'cells': [None] * B.FROZEN_CELL + [next(c for c in n['cells'] if 'FROZEN_B64 = ' in B.src(c))]})[0]
    assert B.src(fz(nb)['cells'][30]) == B.src(fz(mnb)['cells'][30])
    # the embedded guard manifest lists the dataset and pins every shipped file
    g = srcs[B.GUARD_CELL_ID]
    gm = json.loads(ast.literal_eval(g[g.index('GUARD_MANIFEST = json.loads(') + 28:g.index(')\nGUARD_REPORT')]))
    assert VAL.EXT_DATASET in [d['id'] for d in gm['datasets']]
    arts = {a['path']: a for a in gm['artifacts'] if a['dataset'] == VAL.EXT_DATASET}
    b = json.load(open(os.path.join(extdir, 'BUILD.json')))
    assert sorted(arts) == sorted(f'valext/{f}' for f in VAL.EXT_FILES)
    assert all(arts[p]['sha256'] == b['files'][p]['sha256'] and arts[p]['size'] == b['files'][p]['bytes'] for p in arts)
    for argv, what in ((['--val-pool-purge'], 'cannot be used'), (['--slug', 'ilkeryasin8/casmi26-r0a-val'], '-ext-val'),
                       (['--val-seed', '1'], 'the valext set is')):
        try:
            _ext_build(extdir, argv)
        except SystemExit as e:
            assert what in str(e), (argv, str(e))
        else:
            raise AssertionError(f'{argv} must be refused')
    try:
        _build(['--preset', 'r0a', '--validation', 'mix', '--slug', 'ilkeryasin8/casmi26-r0a-ext-val'])
    except SystemExit as e:
        assert '-ext-val' in str(e)
    else:
        raise AssertionError('a mix build must not take an -ext-val slug')
    with open(os.path.join(extdir, 'valext', 'val_labels.csv'), 'a') as f:
        f.write('\n')
    try:
        _ext_build(extdir)
    except ValueError as e:
        assert 'differs from its BUILD.json' in str(e)
    else:
        raise AssertionError('a changed local file must be refused')


def test_ext_set_cell_in_a_mock_kernel():
    tmp = Path(tempfile.mkdtemp())
    extdir = _toy_valext(str(tmp / 'src'))
    _, nb = _ext_build(extdir)
    inp = tmp / 'input'
    ds, comp, work = inp / 'datasets' / 'ilkeryasin8' / 'casmi26-r0-valext', inp / 'comp', tmp / 'working' / 'val_comp'
    ds.parent.mkdir(parents=True)
    os.symlink(extdir, ds)
    comp.mkdir()
    _toy_train(comp / 'train.parquet')
    cell = B.src(next(c for c in nb['cells'] if c.get('id') == 'r0-val-ext-set')).replace(VAL.VAL_DIR, str(work))
    ns = dict(os=os, json=json, time=__import__('time'), pd=pd, Path=Path, INPUT=inp, COMP=comp, NB_T0=0.0,
              TEST_SIGNATURE=VAL.VISIBLE_SIGNATURE, IS_RERUN=False, RUN_PIPELINE=True, SHOW=True)
    exec(compile(cell, 'val_ext_set_cell', 'exec'), ns)
    assert ns['COMP'] == work and ns['IS_RERUN'] is True and ns['SHOW'] is False and ns['RUN_PIPELINE'] is True
    lab = pd.read_csv(work / 'val_labels.csv')
    assert ns['SAMPLE_IDS'] == sorted(lab.molecule_id) and ns['VAL_INFO']['answer_keys_in_train'] == 0
    assert (work / 'train.parquet').is_symlink()
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    try:
        exec(compile(cell, 'val_ext_set_cell', 'exec'), dict(ns, COMP=comp))
    except AssertionError as e:
        assert 'never be submitted' in str(e)
    else:
        raise AssertionError('a scoring rerun must be refused')
    finally:
        del os.environ['KAGGLE_IS_COMPETITION_RERUN']
    # the dump cell's key check under a stand-in metric_key
    dump = B.src(nb['cells'][-1])
    check = dump[dump.index(VAL.EXT_DUMP_CHECK[:40]):dump.index('try:\n    VAL_SUMMARY')]
    root = tmp / 'working'
    key_of = dict(zip(lab.smiles, lab.answer_key))
    ns2 = dict(pd=pd, json=json, COMP=work, ROOT=root, metric_key=lambda s: key_of[s] if s != lab.smiles[0] else 'WRONG')
    exec(compile(check, 'ext_dump_check', 'exec'), ns2)
    got = json.load(open(root / 'val_ext_check.json'))
    assert got['answers'] == 20 and got['keys_equal'] == 19 and got['differ'] == [lab.molecule_id[0]]


MIX_SHA = {   # notebook sha256 of builds made at 57aae5c, before --validation ext existed (git_head pinned to FAKE_HEAD)
    'r0a-mix': '502cd6e882e11c9eb2de22237abde674f6ef938e4c1ab92920e24c3e115061a6',
    'r0b-s80-mix': 'a7c5940a2b9cd05a86653944e6e0dff83cda54b58b4632f7049b9f4807b694b7',
    'r0a-mix-pc': '22818cbf78e4d3430066cb1c0c9c2c676ff3530f852f55dd3fd719c7271e5dc2',
    'r0b-s80': '2a24cecf8a64119b840d23c4a12b9077bf2e0b4b6e51f4124223d5a1d8ae8611',
}


def test_mix_and_plain_builds_unchanged():
    head = B.git_head
    B.git_head = lambda: FAKE_HEAD
    try:
        for name, argv in (('r0a-mix', ['--preset', 'r0a', '--strict', '--validation', 'mix', '--val-n', '400']),
                           ('r0b-s80-mix', ['--preset', 'r0b', '--strict', '--switch', 'scorer=s80', '--validation', 'mix',
                                            '--val-n', '400', '--slug', 'ilkeryasin8/casmi26-r0b-s80-val']),
                           ('r0a-mix-pc', ['--preset', 'r0a', '--strict', '--validation', 'mix', '--val-n', '400',
                                           '--val-pool-purge']),
                           ('r0b-s80', ['--preset', 'r0b', '--strict', '--switch', 'scorer=s80', '--slug',
                                        'ilkeryasin8/casmi26-r0b-s80'])):
            out = tempfile.mkdtemp()
            B.main(argv + ['--out', out])
            nb = glob.glob(os.path.join(out, '*.ipynb'))[0]
            assert hashlib.sha256(open(nb, 'rb').read()).hexdigest() == MIX_SHA[name], name
    finally:
        B.git_head = head


def test_ext_dry_run_passes_strict():
    tmp = tempfile.mkdtemp()
    extdir = _toy_valext(tmp)
    rep = DR.run('r0a', upload=tmp, ext_dir=extdir)      # the valext files are hard-linked: their real sha256 is checked
    assert rep['ok'] and not rep['violations']
    mine = [r for r in rep['artifacts'] if r['id'].startswith('#v-valext-')]
    assert len(mine) == len(VAL.EXT_FILES) and all(r['origin'] == 'ours' for r in mine)


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
