"""In-train external-library overlay (r0/xlib/overlay.py, switch xlib_promote=overlay): the rule's peaks, cosine, search and promotion on toy data, the cell end to end, and the build wiring.

No competition data and no network. Pinned: (1) the cosine equals a plain-Python transcription of the public fork's
greedy sqrt-intensity cosine (pairs sorted by descending (product, query index, reference index)) on random spectra with
ties; (2) query peaks keep the precursor peak and drop m/z above precursor + 0.5; references need 3 peaks; (3) the search
takes the query's ion mode only, the 10 ppm + 0.002 Da precursor window, n >= 4, and keeps the first reference with the
highest score; (4) overlay_load keeps GNPS and MassBank only by default; (5) the cell promotes a train structure, leaves a
list whose chain library match is at the gate alone and writes its report; (6) the overlay build inserts its cell after
base outer cell 15, attaches the library and only the raw artifact, and strict / primary cells carry no overlay code.
usage: python tests/test_r0_xlib_overlay.py   (or pytest)
"""
import ast
import copy
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SOL)
sys.path.insert(0, os.path.join(SOL, 'r0', 'xlib'))
import overlay as OV  # noqa: E402
import promote as PR  # noqa: E402
from r0 import build_r0 as B  # noqa: E402
from r0 import manifest as M  # noqa: E402
from r0 import patches as P  # noqa: E402
from r0 import xlib_step as XS  # noqa: E402

MAN_A = M.load(os.path.join(SOL, 'r0', 'manifest.r0a.json'))
CAFFEINE = 'Cn1cnc2c1c(=O)n(C)c(=O)n2C'
THEOBROMINE = 'Cn1cnc2c1c(=O)[nH]c(=O)n2C'


def _fork_cosine(qm, qi, rm, ri, tol=0.015):
    """The public fork's calc_cosine, transcribed (pure Python lists)."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, 'left')
    j1 = np.searchsorted(rm, qm + tol, 'right')
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j)
        s += p; n += 1
    return float(s), n


def test_cosine_equals_the_fork_transcription():
    rs = np.random.RandomState(0)
    for t in range(400):
        n1 = rs.randint(0, 40)
        qm = np.sort(rs.uniform(50, 400, n1))
        qi = rs.uniform(0, 1, n1) if t % 3 else np.ones(n1)            # every third: equal intensities (ties)
        k = len(qm) // 2
        rm = np.sort(np.concatenate([qm[:k] + rs.uniform(-0.02, 0.02, k), rs.uniform(50, 400, rs.randint(0, 20))]))
        ri = rs.uniform(0, 1, len(rm)) if t % 3 else np.ones(len(rm))
        s, n = OV.overlay_cosine(qm, OV.overlay_unit_sqrt(qi), rm, OV.overlay_unit_sqrt(ri))
        s0, n0 = _fork_cosine(qm, qi, rm, ri)
        assert n == n0 and abs(s - s0) < 1e-9, (t, s, s0, n, n0)
    m = np.array([100.0, 150.0, 200.0, 250.0])
    i = np.array([1.0, 0.5, 0.25, 0.1])
    s, n = OV.overlay_cosine(m, OV.overlay_unit_sqrt(i), m + 0.01, OV.overlay_unit_sqrt(i))
    assert n == 4 and abs(s - 1.0) < 1e-9
    assert OV.overlay_cosine(m, OV.overlay_unit_sqrt(i), m + 0.02, OV.overlay_unit_sqrt(i)) == (0.0, 0)
    assert (OV.OVERLAY_T, OV.OVERLAY_K, OV.OVERLAY_GATE, OV.OVERLAY_TOL, OV.OVERLAY_PPM, OV.OVERLAY_DA) == \
        (0.80, 4, 0.90, 0.015, 10.0, 0.002)
    assert OV.OVERLAY_SOURCES == ('gnps', 'massbank')


def test_query_peaks_and_reference_filter():
    mz, it = OV.overlay_query_peaks([300.6, 120.0, 0.0, 301.0, 80.0, 300.4], [1, 0.5, 1, 1, 0, 0.2], 300.0)
    assert mz.tolist() == [120.0, 300.4] and it.tolist() == [0.5, 0.2]        # precursor peak kept, > prec + 0.5 dropped
    lib = pd.DataFrame(dict(key=['A', 'B'], ionization_mode=['positive', 'negative'], precursor_mz=[200.0, 100.0],
                            mz=[np.array([50.0, 60.0]), np.array([90.0, 70.0, 80.0, -1.0])],
                            intensity=[np.array([1.0, 1.0]), np.array([1.0, 0.5, 0.2, 1.0])]))
    refs = OV.overlay_refs(lib)
    assert refs['row'].tolist() == [1] and refs['mode'].tolist() == [-1] and refs['mz'][0].tolist() == [70.0, 80.0, 90.0]


PEAKS = np.array([60.0, 75.0, 91.0, 105.0, 120.0, 133.0, 150.0, 163.0, 177.0, 190.0])
INT = np.array([0.2, 0.5, 1.0, 0.3, 0.8, 0.4, 0.6, 0.9, 0.25, 0.7])


def _lib():
    rows = []
    def add(key, smiles, mode, prec, mz, it, source, in_train, rid):
        rows.append(dict(key=key, smiles=smiles, adduct='[M+H]+', ionization_mode=mode, precursor_mz=prec,
                         mz=np.asarray(mz, np.float32), intensity=np.asarray(it, np.float32), source=source, sublib='x',
                         record_id=rid, licence='CC0', in_train=in_train))
    add('KA', 'S_KA', 'positive', 301.0, PEAKS, INT, 'massbank', True, 'r_a')            # exact match, a train structure
    add('KB', 'S_KB', 'positive', 301.0, PEAKS, INT, 'gnps', False, 'r_b')               # same score, later in order
    add('KN', 'S_KN', 'negative', 301.0, PEAKS, INT, 'gnps', False, 'r_n')               # other ion mode
    add('KW', 'S_KW', 'positive', 301.01, PEAKS, INT, 'gnps', False, 'r_w')              # outside the precursor window
    add('KM', 'S_KM', 'positive', 301.0, PEAKS, INT, 'msnlib', False, 'r_m')             # source left out by default
    return pd.DataFrame(rows)


def _q(mid, mode='positive', prec=301.0, peaks=PEAKS, it=INT):
    return dict(molecule_id=mid, ionization_mode=mode, precursor_mz=prec, ms2_mzs=list(peaks),
                ms2_normalized_intensities=list(it))


def test_search_mode_window_peaks_and_first_best():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'xlib_raw.parquet')
        _lib().to_parquet(p, index=False)
        lib, refs, smiles_of_key, info = OV.overlay_load(p)
        assert info['library_spectra'] == 4 and set(lib.source) == {'massbank', 'gnps'} and info['file_spectra'] == 5
        assert OV.overlay_load(p, None)[3]['library_spectra'] == 5
    q = pd.DataFrame([_q('m1'), _q('m2', mode='negative'), _q('m3', prec=301.013), _q('m4', peaks=PEAKS[:3], it=INT[:3]),
                      _q('m5', prec=301.03)])
    props = OV.overlay_search(q, refs, OV.OVERLAY_K)
    assert props['m1']['key'] == 'KA' and abs(props['m1']['score'] - 1.0) < 1e-6 and props['m1']['n'] == 10   # first of the tie
    assert props['m2']['key'] == 'KN'                                                         # ion mode
    assert props['m3']['key'] == 'KW'            # 301.013 +- (10 ppm + 2 mDa) = [301.008, 301.018]: KW (301.01) only
    assert 'm5' not in props                     # [301.025, 301.035]: nothing
    assert 'm4' not in props                                                                  # n >= 4
    # best over the molecule's spectra: a weaker first spectrum does not win
    q2 = pd.DataFrame([_q('m1', it=INT[::-1].copy()), _q('m1')])
    assert abs(OV.overlay_search(q2, refs)['m1']['score'] - 1.0) < 1e-6


def test_cell_promotes_a_train_structure_and_respects_the_gate():
    kf = PR.xlib_metric_key_fn()
    kc, kt = kf(CAFFEINE), kf(THEOBROMINE)
    with tempfile.TemporaryDirectory() as d:
        inp, comp, root = (os.path.join(d, x) for x in ('input', 'comp', 'work'))
        lib_dir = os.path.join(inp, 'datasets', 'ilkeryasin8', 'casmi26-r0-xlib', 'xlib')
        for p in (lib_dir, comp, root):
            os.makedirs(p)
        lib = _lib().iloc[[0]].assign(key=[kc], smiles=[CAFFEINE])                              # caffeine, in train
        lib.to_parquet(os.path.join(lib_dir, 'xlib_raw.parquet'), index=False)
        pd.DataFrame([_q('m1'), _q('m2'), _q('m3')]).to_parquet(os.path.join(comp, 'test.parquet'), index=False)
        ids = ['m1', 'm2', 'm3']
        lists = ['CCO;' + THEOBROMINE + ';' + CAFFEINE, 'CCO', 'CCO;' + CAFFEINE]
        pd.DataFrame(dict(molecule_id=ids, smiles=lists)).to_csv(os.path.join(root, 'submission.csv'), index=False)
        rep = OV.overlay_cell(root, comp, inp, {'m1': 0.5, 'm2': 0.89999, 'm3': 0.90}, ids, PR.xlib_promote, kf,
                              PR.XLIB_DEPTH)
        out = pd.read_csv(os.path.join(root, 'submission.csv'), dtype=str)
        assert out.smiles.tolist() == [CAFFEINE + ';CCO;' + THEOBROMINE, CAFFEINE + ';CCO', 'CCO;' + CAFFEINE]
        assert rep['promotions'] == 2 and rep['moved'] == 1 and rep['inserted'] == 1 and rep['promoted_in_train'] == 2
        js = json.load(open(os.path.join(root, 'xlib_promotions.json')))
        assert {r['molecule_id'] for r in js['records']} == {'m1', 'm2'} and js['mode'] == 'overlay'
        assert all(r['in_train'] and r['source'] == 'massbank' and r['record_id'] == 'r_a' for r in js['records'])
        assert kt != kc


def _build(m):
    m = M.validate(M.select(m))
    base_nb, base_meta = B.load_base(m)
    cfg = B.src(base_nb['cells'][P.CONFIG_CELL])
    patches = P.manifest_patches(m) + P.switch_patches(m, cfg)
    nb, _ = B.build(m, base_nb, base_meta, patches, guard=True, strict=False, inserts=tuple(XS.inserts(m)))
    return nb, B.kernel_metadata(m, base_meta, 'ilkeryasin8', 'x'), m


def test_overlay_build_wiring():
    m = dict(copy.deepcopy(MAN_A), switches={**MAN_A['switches'], XS.SWITCH: 'overlay'})
    nb, meta, ms = _build(m)
    ids = [c.get('id') for c in nb['cells']]
    i = ids.index(XS.CELL_ID)
    assert B.src(nb['cells'][i - 1]).startswith('LIB_MAX = {}')
    code = B.src(nb['cells'][i])
    ast.parse(code)
    assert "XLIB_MODE = 'overlay'" in code and 'overlay_cell(ROOT, COMP, INPUT' in code and 'def xlib_promote(' in code
    assert code.index('def xlib_promote(') < code.index('def overlay_cell(')
    assert XS.DATASET in meta['dataset_sources']
    assert {a['id'] for a in ms['artifacts'] if a['dataset'] == XS.DATASET} == {'#14-own-xlib-raw'}
    for mode in ('strict', 'primary'):
        c = XS.cell(mode)
        assert 'overlay' not in c and 'xlib_cell(ROOT, COMP, INPUT' in c


def test_dry_run_guard_with_the_overlay():
    from r0 import dryrun
    for preset in ('r0a', 'r0b'):
        rep = dryrun.run(preset, switches={XS.SWITCH: 'overlay'})
        assert rep['ok'] and not rep['violations']
        res = {a['id']: a for a in rep['artifacts']}
        assert res['#14-own-xlib-raw']['resolved_dataset'] == XS.DATASET
        assert '#14-own-xlib-compact' not in res and '#14-own-xlib-train-keys' not in res


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
