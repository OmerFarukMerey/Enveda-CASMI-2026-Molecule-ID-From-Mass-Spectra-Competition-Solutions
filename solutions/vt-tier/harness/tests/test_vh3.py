"""Tests of the vh3 harness: H3 tier rows, the selection logic, the offline replay and the builder; none needs competition data.

The replay test builds a synthetic `vh/` folder whose kernel output is made with VT's own merge, so it checks the machinery
(exact reproduction, variant plumbing, the equality assert) and not any VT behaviour. Builder and structure tests skip when the
notebook / pipeline code are not on disk (both live outside git).
"""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HARNESS = Path(__file__).resolve().parents[1]
REPO = HARNESS.parents[2]
sys.path.insert(0, str(HARNESS))
import replay_vt as rv  # noqa: E402
import vh3_h3_tier as h3t  # noqa: E402
import vh3_select_h3 as sel  # noqa: E402
from vt_merge import merge, neural_rerank  # noqa: E402

RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 10, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}


# ---------------------------------------------------------------- H3 tier rows
def _pool():
    keys = np.array([f'K{i:02d}' for i in range(10)])
    return keys, [f'C{i}O' for i in range(10)], np.array([100.0 + i for i in range(10)])


def test_h3_tier_rows():
    key, smi, mass = _pool()
    # product rows 3 and 5 are H3 truths; row 3 has parents 0 (tf 3) and 1 (tf 4) and 2 (tf 3); row 5 only a held-out parent (7)
    prod = np.array([3, 3, 3, 5, 6])
    par = np.array([0, 1, 2, 7, 0])
    tf = np.array([3, 4, 3, 1, 2])
    held = {'K01', 'K07', 'K03', 'K05'}            # K01 held out -> its pair is dropped; K07 is the only parent of row 5
    arr, audit = h3t.build_h3_tier(key, smi, mass, prod, par, tf, {'K03', 'K05'}, held, np.arange(45, dtype=float))
    assert audit['rows'] == 1 and audit['keys_only_held_parents'] == ['K05'] and audit['keys_without_poolhit'] == []
    assert arr['npar'].tolist() == [2] and int(arr['tfmask'][0]) == 1 << 3          # parents 0 and 2, both transform 3
    assert arr['pc'].tolist() == [0] and float(arr['lp'][0]) == 3.0 and arr['parent'].tolist() == [0] and arr['pool_row'].tolist() == [3]
    assert bytes(arr['smiles']).decode() == 'C3O' and arr['off'].tolist() == [0, 3] and arr['mass'].tolist() == [103.0]


def test_h3_tier_sorted_and_written(tmp_path):
    key, smi, mass = _pool()
    mass = mass[::-1].copy()                          # row order is no longer mass order
    arr, _ = h3t.build_h3_tier(key, smi, mass, np.array([2, 8]), np.array([0, 0]), np.array([1, 2]), {'K02', 'K08'}, {'K02', 'K08'}, np.zeros(45))
    assert (np.diff(arr['mass']) >= 0).all() and arr['pool_row'].tolist() == [8, 2]
    mfile, lfile = h3t.write_h3_tier(tmp_path, arr)
    assert mfile.name == 'h3_mass.npy' and lfile.name == 'h3_lp.npy' and np.load(tmp_path / 'h3_off.npy')[-1] == len(np.load(tmp_path / 'h3_smiles.npy'))


def test_route_lp_medians():
    tf = np.array([1, 1, 1, 2, 2, 3, 6, 6], np.uint64)           # 3 = two transforms at once, 6 likewise: ignored
    lp = np.array([-4, -2, -3, -8, -6, 0, 5, 5], np.float16)
    m = h3t.route_lp_medians(tf, lp, step=1)
    assert m[0] == -3 and m[1] == -7 and m[2] == m[5] == -5          # unseen transforms get the median of the seen ones


# ---------------------------------------------------------------- selection logic
def test_drop_chain():
    parents = {'a': {'x'}, 'b': {'a'}, 'c': {'b', 'a'}, 'd': {'d2'}}
    assert sel.drop_chain({'a', 'b', 'c', 'd'}, parents) == {'a', 'd'}       # b's and c's parents are all chosen: both go; a and d keep a parent outside


def _items(n=300):
    out = []
    for i in range(n):
        out.append(dict(ik14=f'IK{i:04d}', key=f'KY{i:04d}', src=3 if i % 2 else 1, nplike=bool(i % 3), mass=300.0 + i, parents=[f'P{i}', 'HELD'], row=i))
    return out


def test_pick_half_and_deterministic():
    items = _items()
    ok = {x['ik14'] for x in items}
    a = sel.pick(items, ok, lambda x: x['mass'] < 590, {'HELD'})
    b = sel.pick(items, ok, lambda x: x['mass'] < 590, {'HELD'})
    assert [x['ik14'] for x in a] == [x['ik14'] for x in b] and len(a) == 120
    assert sum(x['src'] == 3 for x in a) == 60 and all(x['src'] == 3 or x['nplike'] for x in a) and all(x['mass'] < 590 for x in a)
    assert sel.pick(items, set(), lambda x: True, {'HELD'}) == []
    assert sel.pick(items, ok, lambda x: True, {'HELD', *[f'P{i}' for i in range(300)]}) == []     # every parent held out


def test_eligible_spectra():
    pd = pytest.importorskip('pandas')
    m = 400.0
    d = {'inchikey14': ['A', 'B', 'C', 'D', 'E'], 'instrument_type': ['timsTOF', 'timsTOF', 'IT-FT', 'timsTOF', 'timsTOF'],
         'adduct': ['[M+H]+'] * 5, 'collision_energy_ev': [[30.0]] * 3 + [[10.0], [30.0]], 'num_peaks': [10, 10, 10, 10, 10],
         'precursor_mz': [m + 1.00727645] * 3 + [m + 1.00727645, m + 1.00727645 + 0.01], 'ingest_lib': ['x', 'enveda-180', 'x', 'x', 'x']}
    assert sel.eligible_spectra(pd.DataFrame(d), ['[M+H]+'], {k: m for k in 'ABCDE'}) == {'A'}     # B enveda-180, C ion trap, D low CE, E 25 ppm off


def test_assemble():
    v2 = dict(mass={'A': 1.0}, mkey={'A': 'A'}, twin_keys=['T'], groups=[dict(name='nphard', keys=['A'])], n_train_rows=10, expect=dict(rows_removed=3))
    pk = dict(h3=dict(keys=['H'], mass={'H': 2.0}, mkey={'H': 'HK'}, meta={'H': dict(src=3, row=7)}), twin_keys=['U'], rows_removed=7, n_train_rows=10)
    s = sel.assemble(v2, pk, {7: 0.61})
    assert s['h3_meta']['H']['nbr_sim'] == 0.61 and 'nbr_sim' not in pk['h3']['meta']['H']
    assert [g['name'] for g in s['groups']] == ['nphard', 'h3'] and s['twin_keys'] == ['T', 'U'] and s['expect']['rows_removed'] == 7 and s['mkey']['H'] == 'HK'
    assert v2['groups'][0]['name'] == 'nphard' and len(v2['groups']) == 1                  # the input is not modified
    with pytest.raises(AssertionError):
        sel.assemble(v2, dict(pk, h3=dict(pk['h3'], keys=['A'])))


def test_nplike():
    pytest.importorskip('rdkit')
    assert sel.nplike('CC1CCC2(C)C(CC=C3C2CCC4(C)C3CCC4O)C1O') and not sel.nplike('c1ccccc1') and not sel.nplike('CCO')


# ---------------------------------------------------------------- replay
def make_run(tmp, n=30, seed=1, start=0):
    rng = np.random.default_rng(seed)
    tower, kern, R, ans = {}, {}, {}, []
    ids = range(start, start + n)
    strat = [f'm{i}' for i in ids if i % 4]
    for i in ids:
        mid = f'm{i}'
        L = [f'T{i}_{j}' for j in range(25)]
        fz = rng.normal(-500, 100, 50)
        mu, sd = float(fz.mean()), float(fz.std())
        lp = np.round(rng.uniform(-8, -1, 50) * 16) / 16
        prior = 0.25 * lp
        s = (fz - mu) / sd + prior
        o = np.argsort(-s, kind='stable')
        pre = dict(smiles=[f'V{i}_{j}' for j in o], keys=[f'V{i}_{j}' for j in o], fz=fz[o].tolist(), prior=prior[o].tolist(), s=s[o].tolist(),
                   pc=rng.integers(0, 2, 50)[o].tolist(), nb=[0.0] * 50)
        nz = [[float(x) for x in rng.normal(0, 1, 40)] for _ in range(2)]
        nz[0][3] = None
        d = dict(pre, n_window=1000, fz_mean=mu, fz_sd=sd, n_in_pool=0, tower_keys=list(L), tower_fz=[float(x) for x in rng.normal(-500, 100, 25)])
        d['pre'] = {k: list(pre[k]) for k in pre}
        d['nz'], d['nw'] = nz, [0.125, 0.375]
        neural_rerank(d, [np.array([np.nan if x is None else x for x in sc]) for sc in nz], d['nw'], 40)
        R[mid] = d
        tower[mid] = ';'.join(L)
        truth = L[int(rng.integers(0, 6))] if i % 3 else d['smiles'][int(rng.integers(0, 12))]
        ans.append((mid, f'IK{i}', truth, 'h3' if i % 5 == 0 else ('e180' if i % 2 else 'nphard')))
    for mid, x in tower.items():
        L = x.split(';')
        kern[mid] = ';'.join(merge(L, R[mid], RULE)) if mid in strat else x
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / 'vt_lists.json').write_text(json.dumps(R))
    (tmp / 'vt_strat.json').write_text(json.dumps(strat))
    (tmp / 'vt_settings.json').write_text(json.dumps(dict(VT_RULE=RULE, VT_CFG={'W_LP': 0.25})))
    for name, dd in (('tower.csv', tower), ('sub_k_vt.csv', kern)):
        (tmp / name).write_text('molecule_id,smiles\n' + ''.join(f'{m},{x}\n' for m, x in dd.items()))
    (tmp / 'answers.csv').write_text('molecule_id,inchikey14,smiles,group\n' + ''.join(','.join(r) + '\n' for r in ans))
    (tmp / 'vt_npx.json').write_text(json.dumps(dict(p={f'V{i}_{j}': float(rng.uniform(0.01, 0.99)) for i in range(n) for j in range(50)}, in_table={})))
    return tmp


def test_replay_reproduces_kernel_and_variants(tmp_path):
    run = rv.Run(make_run(tmp_path / 'vh'), keyfn=lambda s: s)
    v = rv.verify_v0(run)
    assert v['equal'] == v['lists'] == 30 and v['changed_by_vt'] > 0
    res = rv.run_all(run, selection=None)
    assert res['strata']['all']['V0 vs tower']['n'] == 30 and set(res['strata']) >= {'h3', 'nphard', 'e180', 'vh2_300', 'all', 'all in VT stratum'}
    # shipped settings through the variant machinery change nothing
    same = rv.run_variant(run, {})
    assert same == run.kernel
    inf = rv.run_variant(run, dict(c1=math.inf))
    for m, x in inf.items():
        assert all(p != 1 for p in rv.inserts(run, m, x)), m                        # the gate never lets VT take rank 1
    assert any(1 in rv.inserts(run, m, run.kernel[m]) for m in run.kernel)           # the synthetic run does insert at rank 1
    off = rv.run_variant(run, dict(neural_scale=0.0))
    assert off != run.kernel
    b0 = rv.run_variant(run, dict(beta=0.0, w_npx=0.0))
    assert b0 == run.kernel
    assert rv.run_variant(run, dict(w_lp=0.0)) != run.kernel
    assert res['strata']['all']['C_c1_inf']['ins_rank1'] == 0
    r = res['strata']['all']['V1_b6']
    assert r['wins'] + r['losses'] <= 30 and r['ci90'][0] <= r['ci90'][1]
    assert rv.run_all(run)['strata']['all'] == res['strata']['all']                    # deterministic bootstrap
    assert 'V2_b6_n0.25' in rv.markdown(res)
    scores = {'sub_a_pre_network.csv': {'nphard': dict(n=2, mrr=0.5, top1=1), 'h3': dict(n=1, mrr=0.0, top1=0)}, 'sub_k_vt.csv': {'nphard': dict(n=2, mrr=0.75, top1=1), 'h3': dict(n=1, mrr=0.0, top1=0)}}
    (tmp_path / 'vh' / 'scores.json').write_text(json.dumps(scores))
    md = rv.markdown(rv.run_all(rv.Run(tmp_path / 'vh', keyfn=lambda s: s)))
    assert '| a_pre_network | 0.5000 (1) (2) |' in md and '| k_vt | 0.7500 (1) (2) |' in md and 'vh2_300' in md


def test_anchor_bonus_and_two_step_are_replay_only(tmp_path):
    d = make_run(tmp_path / 'vh')
    rows = json.loads((d / 'vt_lists.json').read_text())
    mid = 'm5'
    row = rows[mid]
    marked = row['pre']['smiles'][3]
    row['anchor'] = dict(anchored=[i == 3 for i in range(50)],
                         two_step=[dict(smiles='new', key='new', fz=1e5, prior=0.0, pc=0, two_step=True)])
    (d / 'vt_lists.json').write_text(json.dumps(rows))
    (d / 'vt_anchor_report.json').write_text(json.dumps(dict(seconds=1, scored=1, baseline_scored=30,
                                                           h3={mid: dict(e=False, p1=False, p2=True)})))
    run = rv.Run(d, keyfn=lambda s: s)
    assert rv.verify_v0(run)['equal'] == 30
    baseline = rv.variant_record(run, row, {})
    boosted = rv.anchor_record(run, row, dict(w_anc=1.0))
    assert boosted['s'][boosted['smiles'].index(marked)] == baseline['s'][baseline['smiles'].index(marked)] + 1.0
    assert 'new' not in boosted['smiles']
    assert rv.run_variant(run, dict(two_step=True))[mid].split(';')[0] == 'new'
    assert rv.run_variant(run, dict(two_step=True, c1=math.inf))[mid].split(';')[0] != 'new'
    report = rv.run_all(run, anchor_base='C_c1_inf', anchor_scale=3.5)
    assert len(report['anchor']['variants']) == 7 and report['anchor']['scale'] == 3.5
    for row in report['anchor']['variants'].values():
        assert row['h3_calibrated_delta'] == row['h3']['delta'] / 3.5
    assert 'H3 reach (1 searched): e=0, p1=0, p2=1' in rv.markdown(report)


def test_reach_calibration_uses_only_h3_outside_weak_group():
    from types import SimpleNamespace
    run = SimpleNamespace(group=dict(m='h3', weak='h3', ctl='e180'), strat={'m', 'ctl'},
                          truth=dict(m='a', weak='b', ctl='c'),
                          R=dict(m={'keys': ['a']}, weak={'keys': ['b']}, ctl={'keys': ['c']}))
    reach = rv.reach_calibration(run)
    assert reach['conditional_mrr'] == 1 and reach['masked_mrr'] == 0.5 and reach['factor'] == 1 / 0.024


def test_two_step_excludes_any_raw_key_in_tier(tmp_path):
    import time
    from vt_anchor import BudgetExpired, exclude_tier_rows
    pytest.importorskip('pyarrow')
    f = tmp_path / 'vt_rawkey.npy'
    np.save(f, np.array([b'AAAAAAAAAAAAAA', b'CCCCCCCCCCCCCC'], dtype='S14'))
    keys = {b'AAAAAAAAAAAAAA', b'BBBBBBBBBBBBBB'}
    assert exclude_tier_rows(keys, f, time.monotonic() + 5) == {'BBBBBBBBBBBBBB'}
    with pytest.raises(BudgetExpired):
        exclude_tier_rows(keys, f, time.monotonic() - 1)

def test_replay_asserts_on_a_tampered_kernel_output(tmp_path):
    d = make_run(tmp_path / 'vh')
    k = (d / 'sub_k_vt.csv').read_text().splitlines()
    k[3] = k[3].replace('V', 'W', 1) if 'V' in k[3] else k[3] + ';X'
    (d / 'sub_k_vt.csv').write_text('\n'.join(k) + '\n')
    with pytest.raises(AssertionError, match='replay differs'):
        rv.verify_v0(rv.Run(d, keyfn=lambda s: s))


def test_bootstrap_deterministic_and_covers():
    x = np.array([0.5, -0.25, 0.0, 0.1, 0.3, 0.2, -0.1, 0.4])
    assert rv.boot_ci(x) == rv.boot_ci(x)
    lo, hi = rv.boot_ci(x)
    assert lo < x.mean() < hi and math.isnan(rv.boot_ci([])[0])


# ---------------------------------------------------------------- builder and stage 1 (need files outside git)
NB = REPO / 'scratch' / 'land1124' / 'vt9' / 'casmi26-sub-vt9.ipynb'


@pytest.mark.skipif(not NB.is_file(), reason='the vt9 notebook is not on disk')
def test_builder_deterministic_and_patched(tmp_path):
    outs = []
    for k in ('a', 'b'):
        subprocess.run([sys.executable, '-I', str(HARNESS / 'build_vh3.py'), '--smoke', '--out', str(tmp_path / k)], check=True, capture_output=True)
        outs.append((tmp_path / k / 'casmi26-vh3-smoke.ipynb').read_bytes())
    assert outs[0] == outs[1] and len(outs[0]) < 1_048_576
    nb = json.loads(outs[0])
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    assert sum('VH3 H3 cell' in c for c in code) == 1 and any("VH_NPX" in c for c in code)
    meta = json.loads((tmp_path / 'a' / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'ilkeryasin8/casmi26-vh3-smoke' and meta['is_private'] is True and meta['enable_internet'] is False
    r = subprocess.run([sys.executable, '-I', str(HARNESS / 'build_vh3.py'), '--h3-tier', 'poolhit', '--out', str(tmp_path / 'c')], capture_output=True)
    assert r.returncode != 0  # poolhit needs the rebuilt tier kernel
    own = ['--h3-tier', 'poolhit', '--tier-kernel', 'ilkeryasin8/casmi26-vt-merge', '--out', str(tmp_path / 'own')]
    cmd = [sys.executable, '-I', str(HARNESS / 'build_vh3.py'), *own]
    r = subprocess.run(cmd, capture_output=True)
    assert r.returncode != 0 and b'row-aligned prior' in r.stderr
    subprocess.run([*cmd, '--lp-kernel', 'ilkeryasin8/casmi26-vt-prior', '--lp-file', 'vt_lp_noH.npy'], check=True, capture_output=True)
    meta = json.loads((tmp_path / 'own' / 'kernel-metadata.json').read_text())
    assert {'ilkeryasin8/casmi26-vt-merge', 'ilkeryasin8/casmi26-vt-prior'} <= set(meta['kernel_sources'])
    assert not {'ishankarnick/casmi26-vt0', 'ishankarnick/casmi26-vtlp'} & set(meta['dataset_sources'])


def test_prior_preflight_binds_the_tier_and_holdout(tmp_path):
    from vh3_cell_preflight import vh_check_prior, vh_input_file
    tier = tmp_path / 'notebooks' / 'owner' / 'merge'
    prior = tmp_path / 'notebooks' / 'owner' / 'prior'
    tier.mkdir(parents=True)
    prior.mkdir(parents=True)
    np.save(tier / 'vt_mass.npy', np.array([100.0, 200.0]))
    manifest = tier / 'MANIFEST.json'
    manifest.write_bytes(b'{"rows": 2}')
    lp = prior / 'vt_lp_noH.npy'
    np.save(lp, np.array([1.0, 2.0], dtype=np.float16))
    report = prior / 'vt_prior_report.json'
    report.write_text(json.dumps(dict(tier_rows=2, merge_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                                      selection_sha256='test-panel')))
    assert vh_input_file(tmp_path, ('notebooks', 'owner/prior'), lp.name) == lp
    with pytest.raises(FileNotFoundError):
        vh_input_file(tmp_path, ('notebooks', 'owner/merge'), lp.name)
    vh_check_prior(tier, lp, report, 'test-panel')
    with pytest.raises(ValueError, match='different hold-out'):
        vh_check_prior(tier, lp, report, 'different-panel')
    manifest.write_bytes(b'{"rows": 2, "changed": true}')
    with pytest.raises(ValueError, match='different merge manifest'):
        vh_check_prior(tier, lp, report, 'test-panel')
    np.save(lp, np.array([1.0], dtype=np.float16))
    with pytest.raises(ValueError, match='shape'):
        vh_check_prior(tier, lp, report, 'test-panel')


@pytest.mark.parametrize('layout', ['modern', 'legacy_owner', 'legacy_slug'])
def test_vtonly_resolves_notebook_mounts(tmp_path, layout):
    from vh3_cell_preflight import vh_input_file
    names = {
        'casmi26-vh3-own': ('vh/sub_j1_h3_after.csv', 'vh/test.parquet', 'vh/answers.csv', 'vh/vt_settings.json',
                          'vh/vt_lists.json', 'vh/vt_strat.json', 'vh/sub_k_vt.csv', 'vh/h3_audit.json',
                          'vh/h3_keys.json', 'vh/h3_tier/h3_mass.npy', 'vh/h3_tier/h3_lp.npy'),
        'casmi26-vt-merge': ('vt_tfmask.npy', 'vt_mass.npy', 'vt_off.npy', 'vt_smiles.npy', 'MANIFEST.json'),
        'casmi26-vt-prior': ('vt_lp_noH.npy', 'vt_prior_report.json'),
    }
    parent = {'modern': tmp_path / 'notebooks' / 'ilkeryasin8', 'legacy_owner': tmp_path / 'ilkeryasin8',
              'legacy_slug': tmp_path}[layout]
    for slug, files in names.items():
        for file in files:
            p = parent / slug / file
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            assert vh_input_file(tmp_path, ('notebooks', f'ilkeryasin8/{slug}'), p.name) == p
    source = ('notebooks', 'ilkeryasin8/casmi26-vh3-own')
    original = vh_input_file(tmp_path, source, 'sub_j1_h3_after.csv').parent
    assert all((original / p).is_file() for p in ('h3_keys.json', 'h3_tier/h3_mass.npy', 'h3_tier/h3_lp.npy'))
    (original.parent / 'sub_j1_h3_after.csv').touch()
    with pytest.raises(ValueError, match='ambiguous'):
        vh_input_file(tmp_path, source, 'sub_j1_h3_after.csv')


DERIVE = REPO / 'data' / 'input' / 'datasets' / 'ahmedberatozer' / 'casmi26-v4b-models' / 'code'


@pytest.mark.skipif(not (DERIVE / 'casmi' / 'derive.py').is_file(), reason='the pipeline code is not on disk')
@pytest.mark.skipif(not (DERIVE / 'casmi' / 'derive.py').is_file(), reason='the pipeline code is not on disk')
def test_two_step_keeps_h3_truths_proposable(tmp_path, monkeypatch):
    """v1 defect: the H3 extension keys were re-added to the P2 pool exclusion, blocking 15 reachable two-step routes."""
    import importlib.util
    import sys
    import types
    pd = pytest.importorskip('pandas')
    inp = tmp_path / 'input'
    inp.mkdir()
    pd.DataFrame({'key': ['TRUTH', 'POOL']}).to_parquet(inp / 'pool_meta.parquet')
    np.save(inp / 'bits.npy', np.arange(3))
    tier = inp / 'tier'
    tier.mkdir()
    sys.path.insert(0, str(DERIVE))
    from casmi import derive
    names = [n for n in derive._TRANSFORMS if n != 'dehexose2']
    (tier / 'vt_tf_names.json').write_text(json.dumps(names))
    (tier / 'MANIFEST.json').write_text(json.dumps({'policy': dict(dedupe='raw_key', parent_order='stored', smiles_mode='nonisomeric',
                                                                max_products=64, mass='product')}))
    smis = [b'CO', b'CCO']
    np.save(tier / 'vt_mass.npy', np.array([31.0, 45.0]))
    np.save(tier / 'vt_off.npy', np.array([0, 2, 5], np.int64))
    np.save(tier / 'vt_smiles.npy', np.frombuffer(b''.join(smis), np.uint8))
    np.save(tier / 'vt_lp.npy', np.array([-1.0, -2.0], np.float16))
    monkeypatch.setitem(sys.modules, 'vt_core', types.SimpleNamespace(_tier=lambda *a: {'mass': np.array([31.0, 45.0]), 'lp': None}))
    import vt_anchor
    monkeypatch.setattr(vt_anchor, '_W', {})
    cfg = dict(W_LP=0.25, LP_PATH=str(tier / 'vt_lp.npy'),
               VH_ANCHOR=dict(derive=str(DERIVE / 'casmi' / 'derive.py')))
    vt_anchor.worker_init(str(tier), str(inp / 'pool_meta.parquet'), str(inp / 'bits.npy'), cfg,
                          dict(m=('TRUTH', 'RAWTRUTHXXXXXX', 46.0)), 1e18)
    assert 'TRUTH' not in vt_anchor._W['pool'] and 'POOL' in vt_anchor._W['pool']


def test_find_parents_verified_forward():
    pytest.importorskip('rdkit')
    sys.path.insert(0, str(HARNESS))
    import vh3_h3_structures as s1
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    sys.path.insert(0, str(DERIVE))
    from casmi import derive
    from rdkit.Chem.MolStandardize import rdMolStandardize
    taut = rdMolStandardize.TautomerEnumerator()
    smis = ['Oc1ccccc1', 'COc1ccccc1', 'CCCCCC', 'Oc1ccc(O)cc1']
    mols = [Chem.MolFromSmiles(s) for s in smis]
    order = np.argsort([Descriptors.ExactMolWt(m) for m in mols])
    smis = [smis[i] for i in order]
    pool = dict(apply=derive.apply_transform, taut=taut, mass=np.array(sorted(Descriptors.ExactMolWt(m) for m in mols)), smiles=smis,
                key=[s1.metric_key(Chem.MolFromSmiles(s), taut) for s in smis], formula=[rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) for s in smis])
    t = smis.index('COc1ccccc1')
    par = s1.find_parents(t, pool=pool)
    assert [p['key'] for p in par] == [pool['key'][smis.index('Oc1ccccc1')]] and 'methyl_O' in par[0]['tfs']


@pytest.mark.skipif(not NB.is_file(), reason='the vt9 notebook is not on disk')
def test_patched_vt_core_reads_the_h3_tier(tmp_path, monkeypatch):
    """The patched vt_core drops H3 keys from the pool-key exclusion and windows / scores the EXTRA tier like any tier."""
    import ast
    import base64
    import importlib.util
    pd = pytest.importorskip('pandas')
    subprocess.run([sys.executable, '-I', str(HARNESS / 'build_vh3.py'), '--smoke', '--out', str(tmp_path / 'k')], check=True, capture_output=True)
    nb = json.loads((tmp_path / 'k' / 'casmi26-vh3-smoke.ipynb').read_text())
    cell = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code' and 'VIRTUAL NATURAL-PRODUCT TIER' in ''.join(c['source'])[:200]][0]
    files = ast.literal_eval([l for l in cell.split('\n') if l.startswith('_VT_FILES = ')][0][len('_VT_FILES = '):])
    mod = tmp_path / 'mods'
    (mod / 'casmi').mkdir(parents=True)
    (mod / 'casmi' / '__init__.py').write_text('')
    (mod / 'casmi' / 'chem.py').write_text('')
    (mod / 'vt_core.py').write_bytes(base64.b64decode(files['vt_core.py']))
    runner = base64.b64decode(files['vt_runner.py']).decode()
    assert "VH_VT_FOLD0_ONLY" in runner and "d['pre']" in runner and "d['nz']" in runner
    sys.path.insert(0, str(mod))
    spec = importlib.util.spec_from_file_location('vt_core_patched', mod / 'vt_core.py')
    vc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vc)
    # a base tier with 3 rows, an H3 tier with 1 row; pool keys include the H3 truth
    base = tmp_path / 'tier'
    base.mkdir()
    smis = [b'CCO', b'CCCO', b'CCCCO']
    np.save(base / 'vt_mass.npy', np.array([100.0, 200.0, 300.0]))
    np.save(base / 'vt_off.npy', np.array([0, 3, 7, 12], np.int64))
    np.save(base / 'vt_smiles.npy', np.frombuffer(b''.join(smis), np.uint8))
    np.save(base / 'vt_lp.npy', np.array([-5.0, -4.0, -3.0], np.float16))
    key, smi, mass = _pool()
    arr, _ = h3t.build_h3_tier(key, smi, mass, np.array([3]), np.array([0]), np.array([2]), {'K03'}, {'K03'}, np.full(45, -2.0))
    mfile, lfile = h3t.write_h3_tier(tmp_path / 'h3', arr)
    np.save(tmp_path / 'bits.npy', np.arange(5))
    pd.DataFrame({'key': ['K03', 'AAA']}).to_parquet(tmp_path / 'pool_meta.parquet')
    (tmp_path / 'h3keys.json').write_text(json.dumps(['K03']))
    monkeypatch.setenv('VH_H3_KEYS', str(tmp_path / 'h3keys.json'))
    cfg = dict(W_LP=0.25, LP_PATH=str(base / 'vt_lp.npy'), EXTRA=[[str(mfile), str(lfile)]])
    vc.init_worker(str(base), str(tmp_path / 'bits.npy'), str(tmp_path / 'pool_meta.parquet'), str(mod), [0.0] * 45, cfg)
    assert vc._W['pool_keys'] == {'AAA'} and len(vc._W['tiers']) == 2
    parts, smiles = vc.window(103.0)                                            # the H3 row only (mass 103.0)
    assert smiles == ['C3O'] and parts[0][0]['lp'] is not None
    assert vc.route_prior(parts).tolist() == [0.25 * -2.0] and float(parts[0][0]['pc'][0]) == 0.0
    monkeypatch.delenv('VH_H3_KEYS')
    vc.init_worker(str(base), str(tmp_path / 'bits.npy'), str(tmp_path / 'pool_meta.parquet'), str(mod), [0.0] * 45, dict(cfg, EXTRA=[]))
    assert vc._W['pool_keys'] == {'K03', 'AAA'}                                 # without the env var nothing is excluded from the exclusion
    sys.path.remove(str(mod))


def _exec_cell(name):
    g = {'__name__': 'cell'}
    text = (HARNESS / name).read_text().replace('__SEL_JSON__', '{}').replace('__VT_FOLD0_ONLY__', 'True').replace('__H3_TIER__', 'off').replace('__LP_FILE__', 'vt_lp_e1.npy')
    exec(compile(text, name, 'exec'), g)
    return g


def test_builder_cell_builds_the_synthetic_test_with_h3_and_smoke(tmp_path):
    pd = pytest.importorskip('pandas')
    pa = pytest.importorskip('pyarrow')
    import pyarrow.parquet as pq
    g = _exec_cell('vh3_cell_builder.py')
    names = ['nphard', 'npref0', 'e180', 'h3']
    keys = {n: [f'{n.upper()}{i:02d}XXXXXXXXXXXX'[:14] for i in range(4)] for n in names}
    rows = []
    for n in names:
        for k in keys[n]:
            for j in range(3):
                rows.append(dict(inchikey14=k, adduct='[M+H]+', precursor_mz=401.00727645, instrument_type='timsTOF', ingest_lib={'npref0': 'enveda-np-examples', 'e180': 'enveda-180'}.get(n, 'gnps'),
                                 num_peaks=10, collision_energy_ev=[30.0], normalized_smiles='CCO', ms2_mzs=[100.0, 200.0], ms2_normalized_intensities=[1.0, 0.5], base_peak_intensity=10.0,
                                 ionization_mode='positive', collision_energy_orig='30', collision_energy_orig_units='eV'))
    rows += [dict(rows[0], inchikey14='KEEPKEEPKEEPKE'), dict(rows[0], inchikey14='TWINTWINTWINTW')]
    df = pd.DataFrame(rows)
    src = tmp_path / 'src'
    src.mkdir()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), src / 'train.parquet')
    cfg = dict(seed=7, n_train_rows=len(df), twin_keys=['TWINTWINTWINTW'], vis_adducts=['[M+H]+'], mass={k: 400.0 for n in names for k in keys[n]},
               expect=dict(rows_removed=len(df) - 1), smoke={'nphard': 2, 'npref0': 1, 'e180': 1, 'h3': 2},
               groups=[dict(name=n, keys=keys[n], libs={'npref0': ['enveda-np-examples'], 'e180': ['enveda-180']}.get(n), inst_re=sel.TOF_RE if n in ('nphard', 'e180', 'h3') else None,
                            ce=[20.0, 60.0] if n != 'npref0' else None, min_peaks=5 if n != 'npref0' else 0, cap=2 if n != 'npref0' else None, max_ppm=5.0 if n != 'npref0' else None) for n in names])
    audit = g['vh_build'](src, tmp_path / 'comp', tmp_path / 'out', cfg)
    assert audit['molecules'] == 6 and audit['groups'] == {'nphard': 2, 'npref0': 1, 'e180': 1, 'h3': 2} and audit['held_out_keys_left_in_train'] == 0
    left = pq.read_table(tmp_path / 'comp' / 'train.parquet', columns=['inchikey14']).column(0).to_pylist()
    assert left == ['KEEPKEEPKEEPKE']                                         # all 16 held-out structures + the twin are gone, not only the smoke subset
    ans = pd.read_csv(tmp_path / 'out' / 'answers.csv')
    assert sorted(ans.group) == ['e180', 'h3', 'h3', 'nphard', 'nphard', 'npref0']
    assert len(pq.read_table(tmp_path / 'comp' / 'test.parquet')) == audit['test_spectra']


def _run_h3_cell(tmp_path, tier, answers, lists, inputs=None):
    pytest.importorskip('rdkit')
    pytest.importorskip('pandas')
    text = (HARNESS / 'vh3_cell_h3.py').read_text().replace('# __H3_TIER_MODULE__\n', (HARNESS / 'vh3_h3_tier.py').read_text().split('\nfrom __future__ import annotations\n', 1)[1])
    out, work = tmp_path / 'vh', tmp_path / 'work'
    out.mkdir(), work.mkdir()
    (out / 'answers.csv').write_text('molecule_id,inchikey14,smiles,group\n' + ''.join(','.join(r) + '\n' for r in answers))
    (work / 'submission.csv').write_text('molecule_id,smiles\n' + ''.join(f'{m},{x}\n' for m, x in lists.items()))
    snaps = []
    root = inputs or tmp_path
    g = dict(VH_OUT=out, VH_WORK=str(work), VH_H3_TIER=tier, VH_VT_FOLD0_ONLY=True,
             VH_VT_DIR=root, VH_LP_PATH=root / 'lp.npy', vh_snap=lambda t: snaps.append((t, (work / 'submission.csv').read_text())),
             INPUT=root, __name__='cell')
    exec(compile(text, 'vh3_cell_h3.py', 'exec'), g)
    return g, out, work, snaps


def test_h3_cell_removes_truth_by_metric_key(tmp_path, monkeypatch):
    monkeypatch.delenv('VH_H3_KEYS', raising=False)
    # the truth appears as a keto and an enol SMILES (tautomers share the metric key) and under another stereo form; rank 1, 4 and absent
    answers = [('m1', 'A1', 'CC(C)=O', 'h3'), ('m2', 'A2', 'OC(C)=C', 'h3'), ('m3', 'A3', 'CCO', 'h3'), ('m4', 'A4', 'CC(C)=O', 'nphard')]
    lists = {'m1': 'CC(C)=O;CCC;CCCC', 'm2': 'CCC;CCCC;CCCCC;CC(C)=O;CCCCCC', 'm3': 'CCC;CCCC', 'm4': 'CC(C)=O;CCC'}
    g, out, work, snaps = _run_h3_cell(tmp_path, 'off', answers, lists)
    new = dict(line.split(',') for line in (work / 'submission.csv').read_text().splitlines()[1:])
    assert new == {'m1': 'CCC;CCCC', 'm2': 'CCC;CCCC;CCCCC;CCCCCC', 'm3': 'CCC;CCCC', 'm4': 'CC(C)=O;CCC'}           # only h3 lists change; m4 (nphard) keeps its truth
    assert [t for t, _ in snaps] == ['j0_h3_before', 'j1_h3_after'] and 'CC(C)=O;CCC;CCCC' in snaps[0][1] and 'CC(C)=O' not in snaps[1][1].splitlines()[1]
    keys = json.loads((out / 'h3_keys.json').read_text())
    assert len(keys) == 2                                                  # acetone (keto and enol) and ethanol
    import os
    assert os.environ['VH_H3_KEYS'] == str(out / 'h3_keys.json') and os.environ['VH_VT_FOLD0_ONLY'] == '1'
    assert json.loads((out / 'h3_audit.json').read_text())['lists_that_held_the_truth'] == 2 and 'VH_VT_CFG' not in g


def test_h3_cell_poolhit_builds_the_extra_tier(tmp_path, monkeypatch):
    pd = pytest.importorskip('pandas')
    monkeypatch.delenv('VH_H3_KEYS', raising=False)
    from rdkit import Chem
    taut = rv.tautomer_keyfn()
    smis = ['CCO', 'CCCO', 'CCCCO', 'CCCCCO']
    keys = [taut(s) for s in smis]
    inp = tmp_path / 'input'
    inp.mkdir()
    pd.DataFrame({'key': keys, 'smiles': smis, 'mass': [46.0, 60.0, 74.0, 88.0]}).to_parquet(inp / 'pool_meta.parquet')
    np.save(inp / 'vt_poolhit_prod.npy', np.array([1, 1, 3], np.int32))
    np.save(inp / 'vt_poolhit_parent.npy', np.array([0, 2, 2], np.int32))
    np.save(inp / 'vt_poolhit_tf.npy', np.array([3, 4, 3], np.uint8))
    np.save(inp / 'vt_tfmask.npy', np.array([1 << 3, 1 << 4, 1 << 3, 1 << 4], np.uint64))
    np.save(inp / 'lp.npy', np.array([-6.0, -2.0, -4.0, -2.0], np.float16))
    # H3 truths: propanol (row 1: parents 0 and 2) and pentanol (row 3: parent 2 = butanol, held out as the nphard truth)
    answers = [('m1', 'A1', 'CCCO', 'h3'), ('m2', 'A2', 'CCCCCO', 'h3'), ('m3', 'A3', 'CCCCO', 'nphard')]
    g, out, work, snaps = _run_h3_cell(tmp_path, 'poolhit', answers, {'m1': 'CCCO;CC', 'm2': 'CC', 'm3': 'CC'}, inputs=inp)
    a = json.loads((out / 'h3_audit.json').read_text())
    assert a['rows'] == 1 and a['keys_only_held_parents'] == [keys[3]] and a['npar_mean'] == 1.0          # parent 2 is held out (m3's truth), only parent 0 is kept
    assert np.load(out / 'h3_tier' / 'h3_tfmask.npy').tolist() == [1 << 3] and float(np.load(out / 'h3_tier' / 'h3_lp.npy')[0]) == -6.0     # transform 3's single-route median
    assert g['VH_VT_CFG'] == {'EXTRA': [[str(out / 'h3_tier' / 'h3_mass.npy'), str(out / 'h3_tier' / 'h3_lp.npy')]]}


def test_run_pick_end_to_end_and_kernel_builds(tmp_path):
    pd = pytest.importorskip('pandas')
    items = _items(60)
    for x in items:
        x['twins'] = [x['ik14'] + 'tw'] if x['src'] == 1 else []
    m = 400.0
    rows = [dict(inchikey14=x['ik14'], adduct='[M+H]+', precursor_mz=x['mass'] + 1.00727645, instrument_type='timsTOF', ingest_lib='gnps', num_peaks=9, collision_energy_ev=[30.0]) for x in items]
    rows.append(dict(rows[0], inchikey14='V2KEY'))
    train = pd.DataFrame(rows * 2)
    vh2 = dict(n_train_rows=len(train), vis_adducts=['[M+H]+'], mass={'V2KEY': 1.0}, mkey={'V2KEY': 'V2KEY'}, twin_keys=[])
    e2 = np.arange(250.0, 1300.0, 0.001)
    out = sel.run_pick(items, vh2, train, e2)
    assert out['stats']['chosen'] == len(out['h3']['keys']) > 20 and out['rows_removed'] == 2 * (out['stats']['chosen'] + 1) and set(out['h3']['meta']) == set(out['h3']['keys'])
    assert out['rows_removed'] == int(train.inchikey14.isin(set(out['h3']['keys']) | {'V2KEY'}).sum())
    # the kernel script builds, compiles, and carries both embedded files
    sl = tmp_path / 'sl.json'
    sl.write_text(json.dumps(dict(rows=items, stats={})))
    if NB.is_file():
        subprocess.run([sys.executable, '-I', str(HARNESS / 'build_vh3.py'), '--selection-kernel', '--shortlist', str(sl), '--out', str(tmp_path / 'sk')], check=True, capture_output=True)
        code = (tmp_path / 'sk' / 'casmi26-vh3-select.py').read_text()
        compile(code, 'k', 'exec')
        assert '__main__' not in code and 'def run_pick' in code and 'run_pick(SHORTLIST' in code and '"rows"' in code
        assert json.loads((tmp_path / 'sk' / 'kernel-metadata.json').read_text())['kernel_type'] == 'script'


def test_d_truth_window_rank_before_pool_and_shortlist():
    pytest.importorskip('rdkit')
    from types import SimpleNamespace
    from vt_diagnostic import truth_rank

    key = rv.tautomer_keyfn()
    truth = ['CC(C)=O', key('CC(C)=O')]
    smis = ['CCO'] * 52 + ['OC(C)=C', 'CC(C)=O']
    scores = np.r_[np.arange(52, 0, -1), 0., 0.]
    order = np.argsort(-scores, kind='stable')
    assert truth_rank(smis, scores, order, truth, SimpleNamespace(score_key=key)) == 53
    assert truth_rank(smis, scores, order, truth, SimpleNamespace(score_key=key), {0: key('CCO'), 52: truth[1]}) == 53
    scores[-2:] = -np.inf
    assert truth_rank(smis, scores, order, truth, SimpleNamespace(score_key=key)) is None


def test_d_reranks_only_the_requested_prefix_and_keeps_original_merge_scores():
    n = 300
    order = list(range(n))
    initial_s = [-i * 0.0001 for i in order]
    row = dict(smiles=order, keys=order, s=initial_s, fz=order, prior=[0.] * n, pc=[0] * n, nb=[0.] * n,
               nz=[[0.] * 70 + [1.] + [0.] * 228 + [2.]], nw=[0.125],
               fr=[None, -1., 1.] + [None] * 297)
    base = dict(nz=[[0.] * 40], nw=[0.125])
    d40 = rv.d_record(base, row, 40, False)
    d100 = rv.d_record(base, row, 100, False)
    d300 = rv.d_record(base, row, 300, False)
    assert d40['smiles'] == order[:50]
    assert d100['smiles'][0] == 70 and len(d100['s']) == 100
    assert d300['smiles'][0] == 299 and len(d300['s']) == 300
    fr = rv.d_record(base, row, 40, True)
    assert fr['smiles'][:3] == [2, 0, 3]
    assert fr['s'] == [initial_s[i] for i in fr['smiles']]
    assert row['smiles'] == order


def test_d_reports_all_arms_against_a_single_verified_baseline(tmp_path):
    run = rv.Run(make_run(tmp_path / 'vh'), keyfn=lambda s: s)
    wide = {}
    for m, row in run.R.items():
        wide[m] = dict(row['pre'], nz=[x + [0.] * 10 for x in row['nz']], nw=row['nw'], fr=[0.] * 50,
                       truth_window_rank=301, truth_shortlist_rank=None)
    report = dict(baseline_matched=30, baseline_seconds=1, wide_seconds=2, fr=dict(complete=True, seconds=3))
    r = rv.run_d(run, wide, report)
    assert r['verify']['equal'] == 30 and r['scale'] == 6.3192
    assert list(r['variants']) == ['D40', 'D40+FR', 'D100', 'D100+FR', 'D300', 'D300+FR']
    assert r['variants']['D40']['h3']['delta'] == r['variants']['D40']['vh2_300']['delta'] == 0
    assert not r['variants']['D40']['passes']
    assert r['rank_bins']['h3']['truth_window_rank']['301–inf'] == 6
    assert '(V0)' in rv.d_markdown(r)
    report['baseline_matched'] -= 1
    with pytest.raises(AssertionError):
        rv.run_d(run, wide, report)
    report.update(baseline_matched=28, baseline_mismatches={'m0': {}, 'm1': {}})
    # Excluded records aren't evaluated by the V0 verifier or any arm.
    run.kernel['m0'] = run.kernel['m1'] = 'not the replay'
    r = rv.run_d(run, wide, report)
    assert r['verify']['equal'] == 28
    assert all(v['h3']['n'] == 5 and v['vh2_300']['n'] == 23 for v in r['variants'].values())
    assert r['rank_bins']['h3']['truth_window_rank']['301–inf'] == 5
    assert '28/30' in rv.d_markdown(r) and 'Excluded m0, m1' in rv.d_markdown(r)
    report['baseline_matched'] -= 1
    report['baseline_mismatches']['m2'] = {}
    with pytest.raises(AssertionError, match='3 lists differ'):
        rv.run_d(run, wide, report)


def test_d_reassembles_both_halves_and_rejects_overlap(tmp_path):
    paths = []
    for part in (1, 2):
        d = make_run(tmp_path / str(part), n=210, start=(part - 1) * 210)
        paths.append(d)
        rows = json.loads((d / 'vt_lists.json').read_text())
        ref = (d / 'sub_k_vt.csv').read_text().splitlines()
        if part == 2:
            ref[1] = 'm210,different'
        (d / 'run2_vt.csv').write_text('\n'.join(ref) + '\n')
        (d / 'vt_d_wide.json').write_text(json.dumps({m: row['pre'] for m, row in rows.items()}))
        bad = {'m210': {'reason': 'parity'}} if part == 2 else {}
        (d / 'vt_d_report.json').write_text(json.dumps(dict(part=part, source='run2', baseline_matched=210 - len(bad),
            baseline_mismatches=bad,
            baseline_seconds=1, wide_seconds=10, fr=dict(complete=True, seconds=2, reason=None))))
    run, wide, report = rv.load_d(paths, keyfn=lambda s: s)
    assert len(run.kernel) == len(wide) == 420
    assert report['baseline_matched'] == 419 and set(report['baseline_mismatches']) == {'m210'}
    assert report['wide_seconds'] == 20 and report['fr']['seconds'] == 4
    with pytest.raises(AssertionError):
        rv.load_d(paths[:1], keyfn=lambda s: s)
    with pytest.raises(AssertionError):
        rv.load_d([paths[0]] * 2, keyfn=lambda s: s)


@pytest.mark.skipif(not NB.is_file(), reason='the vt9 notebook is not on disk')
def test_vtonly_builder_is_deterministic_and_uses_frozen_run2(tmp_path):
    args = [sys.executable, '-I', str(HARNESS / 'build_vtonly.py'), '--smoke', '--out', str(tmp_path)]
    subprocess.run(args, check=True, capture_output=True)
    first = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    subprocess.run(args, check=True, capture_output=True)
    assert first == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    meta = json.loads(first['kernel-metadata.json'])
    assert meta['is_private'] and not meta['enable_gpu'] and 'machine_shape' not in meta
    assert meta['kernel_sources'] == ['ilkeryasin8/casmi26-vh3-own', 'ilkeryasin8/casmi26-vt-merge', 'ilkeryasin8/casmi26-vt-prior']
    nb = json.loads(first[meta['code_file']])
    assert len(nb['cells']) == 4
    stage = ''.join(nb['cells'][-1]['source'])
    assert 'sub_j1_h3_after.csv' in stage and 'check_v0(baseline, strata, original, wide)' in stage
    assert stage.index('\nexport_wide()\n') < stage.index('\nbad = check_v0(')
    assert stage.index('\nexport_audit()\n') < stage.index('\nbad = check_v0(')
    assert stage.count('_vt_score(') == 1 and "DEVICE = 'cpu'" in stage and 'D_NEURAL_DEVICE=DEVICE' in stage
    for layout in ('modern', 'legacy'):
        root = tmp_path / layout
        ns = {'INPUT': root}
        exec(''.join(nb['cells'][1]['source']), ns)
        exec(''.join(nb['cells'][2]['source']), ns)
        def mount(owner, slug):
            return root / 'datasets' / owner / slug if layout == 'modern' else root / slug
        patterns = {
            ('assets', 'casmi26-attributed-v4g-reproduction-assets', 'casmi26-v3-models/code/casmi/engine.py'): 'casmi26-v3-models/**/casmi/engine.py',
            ('assets', 'casmi26-attributed-v4g-reproduction-assets', 'casmi26-v3-models/models/ranker_0.pkl'): 'casmi26-v3-models/**/ranker_0.pkl',
            ('assets', 'casmi26-attributed-v4g-reproduction-assets', 'pool/pool_meta.parquet'): 'pool_meta.parquet',
            ('fold', 'casmi26-fold-safe-fpnet', 'fpnet_fold0.pt'): 'fpnet_fold0.pt',
            ('bgunshui', 'casmi26-scorer-v2-model', 'weights/final_model.pt'): 'casmi26-scorer-v2-model/**/final_model.pt',
            ('ishankarnick', 'casmi-scorer-x1full', 'weights/final_model.pt'): 'casmi-scorer-x1full/**/final_model.pt',
        }
        for (owner, slug, path), pattern in patterns.items():
            p = mount(owner, slug) / path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            assert Path(ns['_vt_find'](pattern)) == p
        fr = mount('taeyangg4', 'casmi26-fr3to25-clean')
        fr.mkdir(parents=True)
        pins = {k: hashlib.sha256(k.encode()).hexdigest() for k in ('fragfeat.py', 'model.py', 'fr_model.pt')}
        for name in pins:
            (fr / name).write_text(name)
        ns['_F3_MODELS'] = (('fr_model.pt', pins.pop('fr_model.pt')),)
        ns['_F3_PIN'] = pins
        assert ns['_f3_find_assets'](root) == fr
