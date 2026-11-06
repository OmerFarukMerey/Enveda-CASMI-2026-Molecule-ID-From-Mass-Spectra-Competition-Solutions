"""R0 full-size validation mode (r0/validation.py, val_set.py, val_dump.py) and the public-engine2 control variant.

Pinned without competition data or network, on a synthetic train.parquet: (1) the default r0a and r0a+own-engine2
builds are byte-identical to the notebooks pushed before the validation mode existed; (2) the validation set draws
5/8 NP panel + 3/8 enveda-180, alternates purged / kept per source, purges every row of a purged metric key (twins
included) and only the test spectra of a kept one, takes at most max_spec eligible spectra from the source library, and
is deterministic; (3) the validation build re-pins FROZEN_SHA256, patches frozen cell 30 once, inserts its four cells at
the documented places, refuses a slug without '-val', and its cells parse and define no name the base code reads later
(except the five it switches on purpose); (4) the outer set cell and the patched frozen cell 30, executed in a mock
namespace, switch COMP / IS_RERUN / SAMPLE_IDS / E004 ids to the set, and refuse a scoring rerun; (5) the dump scores
lists on the metric key, writes one archive and the summary, leaves nothing else (no submission.csv) and raises when a
required list is missing; (6) the public-engine2 control builds as casmi26-r0a-pube2-val with the public datasets
(the variant itself: tests/test_r0_build.py); (7) the two validation notebooks pushed on 2026-11-06 rebuild byte for
byte (with their build commit); (8) --val-pool-purge patches frozen 30 / 32 / 34 / 39 and outer 15 once each, and its
helpers drop emulated keys from engine-2 lists, engine-1 pool candidates and the PubChem pool exclusion, and mask them
in the runner's best_pool_fz.
usage: python tests/test_r0_validation.py   (or pytest)
"""
import ast, glob, hashlib, json, os, sys, tarfile, tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SOL)
from r0 import build_r0 as B  # noqa: E402
from r0 import manifest as M  # noqa: E402
from r0 import val_dump as D  # noqa: E402
from r0 import val_set as S  # noqa: E402
from r0 import validation as VAL  # noqa: E402
from r0 import variants as V  # noqa: E402

R0A_SHA = '61b8be4ae2988e56cd5d1ffeae21a79ed131bd6534b835e5bc03f5f22adb5db2'
R0A_E2OWN_SHA = '4b578e886a4efd30cb01e4fc756f219f6515340d9b8670dba667ac111750f4f1'
SMILES = ['CCO', 'CCCO', 'CCCCO', 'CC(C)O', 'CCOC', 'c1ccccc1O', 'c1ccccc1N', 'CC(=O)O', 'CCC(=O)O', 'CCN',
          'CCCN', 'CCCCN', 'OCCO', 'NCCO', 'CC(N)C(=O)O', 'c1ccncc1', 'C1CCCCC1O', 'CC(C)(C)O', 'COC(=O)C', 'CCOCC']


def _build(argv):
    out = tempfile.mkdtemp()
    B.main(argv + ['--out', out])
    nb = glob.glob(os.path.join(out, '*.ipynb'))[0]
    return out, nb, json.load(open(nb))


def test_default_builds_are_byte_identical():
    _, nb, _ = _build(['--preset', 'r0a', '--strict', '--slug', 'ilkeryasin8/casmi26-r0a'])
    assert hashlib.sha256(open(nb, 'rb').read()).hexdigest() == R0A_SHA
    _, nb, _ = _build(['--preset', 'r0a', '--variant', 'own-engine2', '--strict', '--slug', 'ilkeryasin8/casmi26-r0a-e2own'])
    assert hashlib.sha256(open(nb, 'rb').read()).hexdigest() == R0A_E2OWN_SHA


def _train(path, structs_path, n_np=6, n_e180=10, spec=5):
    """Synthetic train: n_np NP-panel structures (each also in enveda-180 and gnps), n_e180 enveda-180 only; one
    twin InChIKey14 sharing the metric key of NP structure 0; spectra with a mix of eligible and ineligible rows."""
    rows = []
    keys = [f'NP{i:012d}' for i in range(n_np)] + [f'EA{i:012d}' for i in range(n_e180)]
    for j, k in enumerate(keys):
        smi = SMILES[j % len(SMILES)]
        libs = ['enveda-np-examples', 'enveda-180', 'gnps'] if k.startswith('NP') else ['enveda-180']
        for lib in libs:
            for s in range(spec):
                rows.append(dict(ingest_lib=lib, normalized_smiles=smi, inchikey14=k,
                                 adduct='[M+Na]+' if s == 0 else ('[M+2H]2+' if s == 1 else '[M+H]+'),
                                 base_peak_intensity=500.0 if s == 2 else 5000.0))
    rows.append(dict(ingest_lib='massbank', normalized_smiles=SMILES[0], inchikey14='TWIN0000000000', adduct='[M+H]+',
                     base_peak_intensity=5000.0))
    rows.append(dict(ingest_lib='massbank', normalized_smiles='CCCCCCCCO', inchikey14='OTHER000000000', adduct='[M+H]+',
                     base_peak_intensity=5000.0))
    f = pd.DataFrame(rows)
    f['inchikey'] = f.inchikey14 + '-X'
    f['molecular_formula'] = 'C2H6O'
    f['ionization_mode'] = 'positive'
    f['instrument_type'] = 'timsTOF'
    f['adduct_orig'] = f.adduct
    f['precursor_mz'] = 47.05
    f['precursor_error_ppm'] = 0.1
    f['ms2_mzs'] = [[10.0, 20.0 + i % 7] for i in range(len(f))]
    f['ms2_normalized_intensities'] = [[0.5, 1.0]] * len(f)
    f['num_peaks'] = 2
    f['collision_energy_ev'] = [[20.0, 40.0]] * len(f)
    f['collision_energy_orig'] = '20,40'
    f['collision_energy_orig_units'] = 'eV'
    pq.write_table(pa.Table.from_pandas(f, preserve_index=False), path, row_group_size=17)
    st = pd.DataFrame({'inchikey14': keys + ['TWIN0000000000', 'OTHER000000000'],
                       'key': keys + [keys[0], 'OTHER000000000']})
    st.to_parquet(structs_path, index=False)
    return f


def test_val_set_draw_purge_and_determinism():
    tmp = tempfile.mkdtemp()
    tr, stp = os.path.join(tmp, 'train.parquet'), os.path.join(tmp, 'structs.parquet')
    full = _train(tr, stp)
    assert S.source_counts(400) == [250, 150] and S.source_counts(24) == [15, 9] and S.source_counts(8) == [5, 3]
    r1 = S.build_val_set(tr, stp, os.path.join(tmp, 'a'), n=8, seed=0, max_spec=2)
    r2 = S.build_val_set(tr, stp, os.path.join(tmp, 'b'), n=8, seed=0, max_spec=2)
    assert r1['test_sha256'] == r2['test_sha256'] and r1['labels_sha256'] == r2['labels_sha256']
    lab = pd.read_csv(os.path.join(tmp, 'a', 'val_labels.csv'))
    assert len(lab) == 8 and lab.molecule_id.str.match(r'^m_[0-9a-f]{6}$').all() and lab.molecule_id.is_unique
    assert (lab.source == 'np_panel').sum() == 5 and (lab.source == 'enveda180').sum() == 3
    assert lab.inchikey14[lab.source == 'np_panel'].str.startswith('NP').all()
    for s in ('np_panel', 'enveda180'):
        cls = lab[lab.source == s].val_class.value_counts().to_dict()
        assert abs(cls.get('purged', 0) - cls.get('kept', 0)) <= 1 and cls.get('purged', 0) >= cls.get('kept', 0)
    te = pd.read_parquet(os.path.join(tmp, 'a', 'test.parquet'))
    assert list(te.columns) == S.TEST_COLS and te.spectrum_id.is_unique
    assert te.groupby('molecule_id').size().max() <= 2
    assert te.adduct.isin(S.TEST_ADDUCTS).all() and (te.base_peak_intensity >= 1000).all()
    kept = pd.read_parquet(os.path.join(tmp, 'a', 'train.parquet'))
    assert list(kept.columns) == list(full.columns)
    by = lab.set_index('inchikey14')
    for k, row in by.iterrows():
        left = kept[kept.inchikey14 == k]
        if row.val_class == 'purged':
            assert left.empty
        else:      # only its test spectra left: other libraries and the source library's remaining spectra stay
            n_all = (full.inchikey14 == k).sum()
            assert len(left) == n_all - row.n_spectra and len(left) > 0
    np0 = lab[lab.inchikey14 == 'NP000000000000']
    if len(np0) and np0.val_class.iloc[0] == 'purged':
        assert not (kept.inchikey14 == 'TWIN0000000000').any()       # twin of a purged metric key is purged too
    assert (kept.inchikey14 == 'OTHER000000000').sum() == 1
    sample = pd.read_csv(os.path.join(tmp, 'a', 'sample_submission.csv'))
    assert sample.molecule_id.tolist() == sorted(lab.molecule_id) and sample.smiles.iloc[0] == ';'.join(['CCO'] * 25)
    assert r1['groups'] == {f'{s}/{c}': int(((lab.source == s) & (lab.val_class == c)).sum())
                            for s in ('np_panel', 'enveda180') for c in ('purged', 'kept')}
    r3 = S.build_val_set(tr, stp, os.path.join(tmp, 'c'), n=8, seed=1, max_spec=2)
    assert r3['labels_sha256'] != r1['labels_sha256']
    try:
        S.build_val_set(tr, stp, os.path.join(tmp, 'd'), n=40, seed=0, max_spec=2)
    except ValueError as e:
        assert 'eligible' in str(e)
    else:
        raise AssertionError('too large a set must fail')


def _top_level_names(code):
    """Names a cell binds in the notebook namespace (function bodies left out)."""
    out = set()

    def visit(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)):
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            out.add(node.id)
        if isinstance(node, ast.alias):
            out.add((node.asname or node.name).split('.')[0])
        for child in ast.iter_child_nodes(node):
            visit(child)
    visit(ast.parse(code))
    return out


def _val_build():
    return _build(['--preset', 'r0a', '--strict', '--validation', 'mix', '--val-n', '24'])


def test_validation_build_layout():
    out, path, nb = _val_build()
    meta = json.load(open(os.path.join(out, 'kernel-metadata.json')))
    assert meta['id'] == 'ilkeryasin8/casmi26-r0a-val' and meta['is_private'] and not meta['enable_internet']
    rec = json.load(open(os.path.join(out, 'BUILD.json')))
    assert rec['validation'] == dict(mode='mix', n=24, seed=0, max_spec=4)
    assert any(p['scope'] == 'frozen:30' for p in rec['patches'])
    frozen, raw = B.decode_frozen({'cells': [None] * B.FROZEN_CELL + [next(c for c in nb['cells'] if 'FROZEN_B64 = ' in B.src(c))]})
    assert hashlib.sha256(raw).hexdigest() == rec['frozen_sha256']
    c30 = B.src(frozen['cells'][30])
    assert c30.count("COMP = VAL_COMP") == 1 and c30.count('IS_RERUN = True') == 1 and "E004_PREFLIGHT['input_ids']" in c30
    assert c30.index('IS_RERUN = True') < c30.index('if not IS_RERUN:')
    ids = [c.get('id') for c in nb['cells']]
    srcs = [B.src(c) for c in nb['cells']]
    i_set, i_t, i_pre, i_dump = (ids.index(x) for x in ('r0-val-set', 'r0-val-t-parallax', 'r0-val-pre-midx', 'r0-val-dump'))
    assert 'IS_RERUN = bool(os.getenv' in srcs[i_set - 1]
    assert 'from parallax_physical import apply' in srcs[i_t + 1]
    assert '_pxm_main' in srcs[i_pre + 1]
    assert i_dump == len(nb['cells']) - 1
    assert 'VALIDATION BUILD: not a submission' in srcs[0]
    for i in (i_set, i_t, i_pre, i_dump):
        ast.parse(srcs[i])
    # names the inserted cells bind must not shadow a name the base code reads after them (except the switches)
    allowed = {'COMP', 'IS_RERUN', 'RUN_PIPELINE', 'SHOW', 'SAMPLE_IDS', 'MODE'}
    bound = set()
    for i in (i_set, i_t, i_pre):
        bound |= _top_level_names(srcs[i])
    later = set()
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'code' and i > i_set and c.get('id') not in ('r0-val-t-parallax', 'r0-val-pre-midx', 'r0-val-dump'):
            later |= {n.id for n in ast.walk(ast.parse(srcs[i])) if isinstance(n, ast.Name)}
    clash = (bound & later) - allowed - {'glob', 'json', 'os', 'time', 'hashlib', 'VAL_T', 'VAL_DIR', 'VAL_INFO', 'shutil'}
    assert not clash, clash
    for bad in (['--slug', 'ilkeryasin8/casmi26-r0a-x'], []):
        try:
            if bad:
                B.main(['--preset', 'r0a', '--validation', 'mix', '--out', tempfile.mkdtemp()] + bad)
            else:
                B.main(['--preset', 'r0a', '--out', tempfile.mkdtemp(), '--slug', 'casmi26-r0a-val'])
        except SystemExit as e:
            assert '-val' in str(e)
        else:
            raise AssertionError(f'slug check missing for {bad}')


def test_set_cell_and_frozen_switch_in_a_mock_kernel():
    _, _, nb = _val_build()
    tmp = Path(tempfile.mkdtemp())
    comp, pool, work = tmp / 'input' / 'comp', tmp / 'input' / 'pool', tmp / 'working' / 'val_comp'
    comp.mkdir(parents=True), pool.mkdir(parents=True)
    _train(str(comp / 'train.parquet'), str(pool / 'train_structs.parquet'), n_np=20, n_e180=10)
    (pool / 'pool_meta.parquet').write_bytes(b'')
    cell = B.src(next(c for c in nb['cells'] if c.get('id') == 'r0-val-set')).replace(VAL.VAL_DIR, str(work))
    ns = dict(os=os, json=json, time=__import__('time'), pd=pd, Path=Path, INPUT=tmp / 'input', COMP=comp,
              NB_T0=0.0, TEST_SIGNATURE=VAL.VISIBLE_SIGNATURE, IS_RERUN=False, RUN_PIPELINE=True, SHOW=True)
    exec(compile(cell, 'val_set_cell', 'exec'), ns)
    assert ns['COMP'] == work and ns['IS_RERUN'] is True and ns['SHOW'] is False
    lab = pd.read_csv(work / 'val_labels.csv')
    assert ns['SAMPLE_IDS'] == sorted(lab.molecule_id) and len(lab) == 24
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    try:
        exec(compile(cell, 'val_set_cell', 'exec'), dict(ns, COMP=comp))
    except AssertionError as e:
        assert 'never be submitted' in str(e)
    else:
        raise AssertionError('a scoring rerun must be refused')
    finally:
        del os.environ['KAGGLE_IS_COMPETITION_RERUN']
    frozen, _ = B.decode_frozen({'cells': [None] * B.FROZEN_CELL + [next(c for c in nb['cells'] if 'FROZEN_B64 = ' in B.src(c))]})
    c30 = B.src(frozen['cells'][30]).replace(VAL.VAL_DIR, str(work))
    pre = {'input_ids': ['m_visible'], 'runtime_input_path': str(comp)}
    fns = dict(os=os, COMP=str(comp), ICE_BUDGET=5400, E004_PREFLIGHT=pre)
    vis = pd.DataFrame({'molecule_id': ['m_x'], 'spectrum_id': ['s_1']})
    vis.to_parquet(comp / 'test.parquet')
    exec(compile(c30, 'frozen_cell_30', 'exec'), fns)
    assert fns['COMP'] == str(work) and fns['IS_RERUN'] is True and fns['ICE_BUDGET'] == 5400
    assert pre['input_ids'] == sorted(lab.molecule_id) and pre['runtime_input_path'] == str(comp)


def _fake_run(root, comp, lab):
    """Lists a finished run leaves, for the labels `lab`: the answer at rank 1 in the final list for every second
    molecule, at rank 3 for the others; engine 2 always rank 2; the PubChem channel never."""
    root.mkdir(parents=True, exist_ok=True)
    (root / 'variants').mkdir(exist_ok=True)
    (root / 'work').mkdir(exist_ok=True)
    (root / 'work' / 'big.npy').write_bytes(b'0' * 1000)
    ids = list(lab.molecule_id)
    ans = dict(zip(lab.molecule_id, lab.smiles))
    filler = ['CCCCCCCCCCO', 'CCCCCCCCCCCO', 'CCCCCCCCCCCCO']

    def row(m, r):
        L = list(filler)
        L.insert(r - 1, ans[m])
        return ';'.join(L)
    final = pd.DataFrame({'molecule_id': ids, 'smiles': [row(m, 1 if i % 2 == 0 else 3) for i, m in enumerate(ids)]})
    for name in ('submission.csv', 'submission_pre_midx.csv', 'submission_control_V2.csv', 'submission_public0466.csv',
                 'submission_baseline0465.csv', 'baseline_submission.csv', 'variants/submission_V1.csv',
                 'variants/submission_V2.csv', 'variants/submission_CUSTOM.csv'):
        final.to_csv(root / name, index=False)
    json.dump({m: {'smiles': [filler[0], ans[m]], 'keys': []} for m in ids}, open(root / 'eng_lists.json', 'w'))
    json.dump({m: {'pc': [filler[1]]} for m in ids[:-1]}, open(root / 'pc_lists.json', 'w'))
    json.dump({'prefusion': {m: [ans[m]] for m in ids}}, open(root / 'e004_candidate_inputs.json', 'w'))
    (root / 'submission_pipeline.log').write_text('engine lists 3 10s\nERROR logits m_1 ValueError()\npubchem lists 2 20s\n'
                                                  'merge stats {}\nPUBCHEM CHANNEL FAILED -> base lists only\n')
    json.dump({'ok': True, 'strict': True, 'violations': []}, open(root / 'provenance_report.json', 'w'))


def test_dump_scores_archives_and_cleans_up():
    tmp = Path(tempfile.mkdtemp())
    root, comp = tmp / 'working', tmp / 'working' / 'val_comp'
    comp.mkdir(parents=True)
    lab = pd.DataFrame({'molecule_id': ['m_000001', 'm_000002', 'm_000003', 'm_000004'], 'inchikey14': list('ABCD'),
                        'smiles': ['CCCO', 'OCCC', 'c1ccccc1O', 'CC(=O)O'], 'metric_key_pool': list('ABCD'),
                        'val_class': ['purged', 'kept', 'purged', 'kept'], 'source': ['np_panel'] * 2 + ['enveda180'] * 2,
                        'n_spectra': 1})
    lab.to_csv(comp / 'val_labels.csv', index=False)
    (comp / 'train.parquet').write_bytes(b'x' * 100)
    json.dump({'spectra': 4, 'spectra_null_collision_energy': 0}, open(comp / 'VAL_SET.json', 'w'))
    _fake_run(root, comp, lab)
    state = dict(STAGES=[('Public 0.465 pipeline', 100.0, 'ok')], NB_T0=0.0, VAL_T={'set_seconds': 1.0},
                 STAGE_MARKS={'Public 0.465 pipeline': [(32, 'START', 1.0), (32, 'DONE', 5.0), (34, 'START', 6.0)]},
                 FROZEN_STAGE={32: 'Engine 2', 34: 'PubChem channel'}, NEURAL_OK=True, MERGE_REPORT={'status': 'applied'},
                 PARALLAX_DIAGNOSTICS={'status': 'x'})
    s = D.val_dump(str(root), str(comp), state)
    assert sorted(os.listdir(root)) == [D.ARCHIVE, D.SUMMARY]
    m = s['mrr']
    assert m['final']['all']['mrr'] == round((1 + 1 / 3 + 1 + 1 / 3) / 4, 4)      # 'OCCC' is 'CCCO': same metric key
    assert m['final']['np_panel/purged']['n'] == 1 and m['engine2']['all']['mrr'] == 0.5
    assert m['pubchem']['all']['hit25'] == 0.0 and m['merge']['all']['top1'] == 1.0
    h = s['health']
    assert h['engine2_nonempty'] == 4 and h['pubchem_nonempty'] == 3
    assert h['logs']['submission_pipeline.log']['error_logits'] == 1 and h['logs']['submission_pipeline.log']['failed'] == 1
    stages = {r['stage']: r for r in s['stages']}
    assert stages['frozen 32: Engine 2']['seconds'] == 4.0 and stages['frozen 34: PubChem channel']['status'] == 'started, never done'
    with tarfile.open(root / D.ARCHIVE) as t:
        names = set(t.getnames())
    assert 'lists/final_midx.csv' in names and 'submission.csv' not in names and 'val_ranks.csv' in names
    assert 'val_set/val_labels.csv' in names and not any(n.startswith('work') or n.endswith('train.parquet') for n in names)
    ranks = pd.read_csv(tarfile.open(root / D.ARCHIVE).extractfile('val_ranks.csv'))
    assert ranks.final.tolist() == [1, 3, 1, 3] and ranks.pubchem.tolist() == [0, 0, 0, 0]
    # a run without the final list: the archive is still written, then the dump raises
    tmp2 = Path(tempfile.mkdtemp())
    root2, comp2 = tmp2 / 'working', tmp2 / 'working' / 'val_comp'
    comp2.mkdir(parents=True)
    lab.to_csv(comp2 / 'val_labels.csv', index=False)
    _fake_run(root2, comp2, lab)
    os.remove(root2 / 'submission.csv')
    try:
        D.val_dump(str(root2), str(comp2), {})
    except RuntimeError as e:
        assert 'final' in str(e) and (root2 / D.ARCHIVE).exists()
    else:
        raise AssertionError('missing final list must raise')


def test_public_engine2_validation_build():
    out, _, nb = _build(['--preset', 'r0a', '--variant', 'public-engine2', '--validation', 'mix'])
    meta = json.load(open(os.path.join(out, 'kernel-metadata.json')))
    assert meta['id'] == 'ilkeryasin8/casmi26-r0a-pube2-val' and 'ilkeryasin8/casmi26-r0-engine2' not in meta['dataset_sources']
    assert 'prvsiyan/casmi26-ranker-features' in meta['dataset_sources']



R0A_VAL_SHA = '9aeb3fbd948a318df0528730756bc630e4220b12dde8998613962256cc633937'          # pushed 2026-11-06, v1
R0A_PUBE2_VAL_SHA = 'd8128a9642d65f9877b2cfdfbf6f821cd335b7650bb792b70008c0a1726e6b58'
VAL_BUILD_COMMIT = 'c79f541c2e29341a85327e25b0439450009da257'   # git HEAD those two were built at (embedded in the dump cell)


def test_pushed_validation_notebooks_rebuild_byte_identical():
    head = B.git_head
    B.git_head = lambda: VAL_BUILD_COMMIT
    try:
        for argv, want in ((['--preset', 'r0a', '--strict', '--slug', 'ilkeryasin8/casmi26-r0a-val'], R0A_VAL_SHA),
                           (['--preset', 'r0a', '--variant', 'public-engine2', '--slug', 'ilkeryasin8/casmi26-r0a-pube2-val'],
                            R0A_PUBE2_VAL_SHA)):
            _, nb, _ = _build(argv + ['--validation', 'mix', '--val-n', '400', '--val-seed', '0'])
            assert hashlib.sha256(open(nb, 'rb').read()).hexdigest() == want, argv
    finally:
        B.git_head = head


def test_pool_purge_build_layout():
    out, _, nb = _build(['--preset', 'r0a', '--strict', '--validation', 'mix', '--val-n', '24', '--val-pool-purge'])
    rec = json.load(open(os.path.join(out, 'BUILD.json')))
    assert rec['kernel'] == 'ilkeryasin8/casmi26-r0a-pc-val' and rec['validation']['pool_purge'] is True
    scopes = [p['scope'] for p in rec['patches']]
    assert all(scopes.count(s) >= 1 for s in ('frozen:30', 'frozen:32', 'frozen:34', 'frozen:39', 'outer:15'))
    frozen, _ = B.decode_frozen({'cells': [None] * B.FROZEN_CELL + [next(c for c in nb['cells'] if 'FROZEN_B64 = ' in B.src(c))]})
    c30, c32, c34, c39 = (B.src(frozen['cells'][i]) for i in (30, 32, 34, 39))
    assert 'def r0_val_setup' in c30 and c30.index('r0_val_setup(COMP)') > c30.index('COMP = VAL_COMP')
    assert 'r0_val_drop_eng' in c32 and 'eng_lists_unfiltered.json' in c32 and 'R0_VAL_PC_PATCH' in c34 and 'r0_val_runner(RUNNER)' in c34
    assert 'r0_val_skip_pool(C.pid[i], k)' in c39
    for c in (c30, c32, c34, c39):
        ast.parse(c)
    outer15 = next(B.src(c) for c in nb['cells'] if '_pxm_main' in B.src(c))
    assert "val_emu_keys.json" in outer15
    try:
        B.main(['--preset', 'r0a', '--val-pool-purge', '--out', tempfile.mkdtemp()])
    except SystemExit as e:
        assert 'needs --validation' in str(e)
    else:
        raise AssertionError('--val-pool-purge without --validation must be refused')


def test_pool_purge_helpers():
    from r0 import val_pool_purge as PP
    tmp = Path(tempfile.mkdtemp())
    pd.DataFrame({'molecule_id': ['m_1', 'm_2', 'm_3'], 'inchikey14': ['AAAAAAAAAAAAAA', 'BBBBBBBBBBBBBB', 'CCCCCCCCCCCCCC'],
                  'smiles': ['CCCO', 'c1ccccc1O', 'CC(=O)O'], 'metric_key_pool': ['PKPKPKPKPKPKPK', 'QQQQQQQQQQQQQQ', 'RRRRRRRRRRRRRR'],
                  'val_class': ['purged', 'kept', 'purged'], 'source': 'np_panel', 'n_spectra': 1}).to_csv(tmp / 'val_labels.csv', index=False)
    st = PP.r0_val_setup(str(tmp), key_file=str(tmp / 'k.json'))
    keys = set(json.load(open(tmp / 'k.json')))
    mk = PP.r0_val_metric_key('CCCO')
    assert st['answers'] == 2 and {'AAAAAAAAAAAAAA', 'PKPKPKPKPKPKPK', 'CCCCCCCCCCCCCC', 'RRRRRRRRRRRRRR', mk} <= keys
    assert 'BBBBBBBBBBBBBB' not in keys and os.environ['R0_VAL_EMU_KEYS'] == str(tmp / 'k.json')
    v = PP.r0_val_drop_eng({'smiles': ['OCCC', 'CCCCCCO', 'CCN'], 'keys': ['X1', 'X2', 'PKPKPKPKPKPKPK']})
    assert v == {'smiles': ['CCCCCCO'], 'keys': ['X2']} and PP.R0_VAL_EMU_STATS['engine2_rows_dropped'] == 2
    assert PP.r0_val_skip_pool(5, 'PKPKPKPKPKPKPK') and not PP.r0_val_skip_pool(-1, 'PKPKPKPKPKPKPK')
    assert not PP.r0_val_skip_pool(5, 'ZZZZZZZZZZZZZZ') and PP.R0_VAL_EMU_STATS['engine1_rows_skipped'] == 1
    # the PubChem worker: pool exclusion loses the emulated keys only
    ns = {'os': os, '_W': {}}
    exec("def init_worker(*a, **k):\n    _W['pool_keys'] = {'PKPKPKPKPKPKPK', 'KEEPKEEPKEEPKE'}\n" + PP.R0_VAL_PC_PATCH, ns)
    ns['init_worker']('pc', 'bits', 'meta')
    assert ns['_W']['pool_keys'] == {'KEEPKEEPKEEPKE'}
    # the runner as shipped in the base notebook: rewritten once, compiles, masks emulated pool rows in best_pool_fz
    m = M.load(B.manifest_path('r0a'))
    frozen, _ = B.decode_frozen(B.load_base(m)[0])
    c34 = B.src(frozen['cells'][34])
    i = c34.index('RUNNER = ')
    runner = ast.literal_eval(c34[i + len('RUNNER = '):c34.index('\n', i)])
    new = PP.r0_val_runner(runner)
    compile(new, 'pc_runner', 'exec')
    assert new.count('_r0_mask[a:b]') == 1 and "isin(_r0_emu)" in new
    try:
        PP.r0_val_runner('nothing')
    except AssertionError:
        pass
    else:
        raise AssertionError('moved anchors must fail')


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
