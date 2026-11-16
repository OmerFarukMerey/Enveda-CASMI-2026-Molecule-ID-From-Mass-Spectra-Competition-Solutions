"""In-test network rerank N-1c (r0/n1c.py, r0/n1c_step.py, switch network_rerank): the modified cosine against a transcription of the fork's, spectrum merging, the rerank on toy lists, the cell end to end, and the build wiring.

No competition data and no network. Pinned: (1) n1c_modified_cosine equals the fork's mcos (pairs at offset 0 and at the
precursor difference, 0.0101 Da, sorted by descending (product, i, j), greedy) on random merged spectra; (2) merging keeps
[M+H]+ / [M-H]- only, drops peaks within 1.5 Da of the precursor, bins m/z at 0.01 with the maximum and keeps 120 bins
with unit sqrt weights; (3) the rerank leaves lists without neighbours alone, keeps every candidate set, reads the
neighbours' lists as they were and moves up the candidate that resembles the neighbour's leaders; (4) the cell rewrites
submission.csv and writes its report; (5) with the switch off a build is byte-identical to one without the switch, and
with it on (alone or with the library step) the cell sits right after base cell 15, before the xlib cell.
usage: python tests/test_r0_n1c.py   (or pytest)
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
sys.path.insert(0, os.path.join(SOL, 'r0'))
import n1c as N1  # noqa: E402
from r0 import build_r0 as B  # noqa: E402
from r0 import manifest as M  # noqa: E402
from r0 import n1c_step as NS  # noqa: E402
from r0 import patches as P  # noqa: E402
from r0 import xlib_step as XS  # noqa: E402

MAN_A = M.load(os.path.join(SOL, 'r0', 'manifest.r0a.json'))


def _fork_mcos(a, b):
    """The fork's mcos, transcribed (pure Python loops)."""
    (ma, ia_, pa), (mb, ib, pb) = a, b
    sh = pa - pb
    cand = []
    for i in range(len(ma)):
        for off in (0.0, sh):
            lo, hi = np.searchsorted(mb, ma[i] - off - 0.0101), np.searchsorted(mb, ma[i] - off + 0.0101, 'right')
            for j in range(lo, hi):
                cand.append((ia_[i] * ib[j], i, j))
    cand.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for v, i, j in cand:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); s += v; n += 1
    return s, n


def _merged(rs, n, prec):
    m = np.sort(np.round(rs.uniform(50, prec - 2, n), 2))
    m = np.unique(m)
    w = rs.uniform(0, 1, len(m))
    w = w / np.linalg.norm(w)
    return (m, w, prec)


def test_modified_cosine_equals_the_fork():
    rs = np.random.RandomState(1)
    for t in range(300):
        a = _merged(rs, rs.randint(0, 40), 400.0)
        shift = [0.0, 14.01565, 0.005][t % 3]
        mb = np.unique(np.round(np.concatenate([a[0][: len(a[0]) // 2] - (shift if t % 2 else 0.0),
                                                rs.uniform(50, 390, rs.randint(0, 15))]), 2))
        wb = rs.uniform(0, 1, len(mb)) if t % 4 else np.ones(len(mb))
        wb = wb / max(np.linalg.norm(wb), 1e-12)
        b = (mb, wb, 400.0 - shift)
        s, n = N1.n1c_modified_cosine(a, b)
        s0, n0 = _fork_mcos(a, b)
        assert n == n0 and abs(s - s0) < 1e-9, (t, s, s0, n, n0)
    assert (N1.N1C_LAM, N1.N1C_TAU, N1.N1C_MIN_PAIRS, N1.N1C_TOP_BINS, N1.N1C_NEIGHBOUR_TOP) == (0.25, 0.6, 6, 120, 5)


def test_spectrum_merging():
    test = pd.DataFrame([
        dict(molecule_id='m1', adduct='[M+H]+', precursor_mz=300.0, ms2_mzs=[100.004, 100.001, 150.0, 299.0],
             ms2_normalized_intensities=[0.5, 1.0, 0.25, 1.0]),
        dict(molecule_id='m1', adduct='[M+H]+', precursor_mz=300.2, ms2_mzs=[150.0, 200.0], ms2_normalized_intensities=[2.0, 1.0]),
        dict(molecule_id='m1', adduct='[M+NH4]+', precursor_mz=317.0, ms2_mzs=[100.0], ms2_normalized_intensities=[1.0]),
        dict(molecule_id='m2', adduct='[M-H]-', precursor_mz=200.0, ms2_mzs=[199.0], ms2_normalized_intensities=[1.0])])
    sp = N1.n1c_spectra(test)
    assert set(sp) == {'m1'} and set(sp['m1']) == {'[M+H]+'}              # NH4 dropped; m2's only peak is too close
    mz, w, prec = sp['m1']['[M+H]+']
    assert prec == 300.1 and mz.tolist() == [100.0, 150.0, 200.0]          # 100.004 and 100.001 share the bin 100.00
    raw = np.array([1.0, 1.0, 0.5])                                        # per-spectrum base-peak scaling, max per bin
    assert np.allclose(w, np.sqrt(raw) / np.linalg.norm(np.sqrt(raw)))


def test_rerank_on_toy_lists():
    fps = {'A': 1, 'B': 2, 'C': 3, 'X': 3, 'Y': 1}
    sim = lambda a, b: 1.0 if a == b else 0.0
    lists = {'m1': ['A', 'B', 'C'], 'm2': ['X', 'Y'], 'm3': ['A', 'C']}
    edges = {'m1': [('m2', 1.0)], 'm2': [('m1', 1.0)]}
    new, changed, top1 = N1.n1c_rerank(lists, edges, lam=2.0, fp_fn=fps.get, sim_fn=sim)
    assert new['m3'] == ['A', 'C']                                          # no neighbour
    assert sorted(new['m1']) == sorted(lists['m1']) and sorted(new['m2']) == sorted(lists['m2'])
    assert new['m1'][0] == 'C'          # C matches m2's leader X (weight 2/3) and moves up at a large LAM
    assert lists == {'m1': ['A', 'B', 'C'], 'm2': ['X', 'Y'], 'm3': ['A', 'C']}          # input untouched
    small, _, t1 = N1.n1c_rerank(lists, edges, lam=0.01, fp_fn=fps.get, sim_fn=sim)
    assert small['m1'] == ['A', 'B', 'C'] and t1 == 0                        # a small LAM keeps the order
    assert changed >= 1 and top1 >= 1


def test_cell_end_to_end():
    rs = np.random.RandomState(0)
    peaks = np.sort(rs.uniform(60, 280, 30))
    it = rs.uniform(0.05, 1, 30)
    smi = {'m1': ['CCO', 'c1ccccc1O', 'CCN'], 'm2': ['c1ccccc1N', 'CCC'], 'm3': ['CO']}
    with tempfile.TemporaryDirectory() as d:
        test = pd.DataFrame([dict(molecule_id=m, adduct='[M+H]+', precursor_mz=300.0, ms2_mzs=list(peaks),
                                  ms2_normalized_intensities=list(it)) for m in ('m1', 'm2')] +
                            [dict(molecule_id='m3', adduct='[M+H]+', precursor_mz=120.0, ms2_mzs=[60.0, 70.0],
                                  ms2_normalized_intensities=[1.0, 0.5])])
        test.to_parquet(os.path.join(d, 'test.parquet'), index=False)
        pd.DataFrame(dict(molecule_id=list(smi), smiles=[';'.join(v) for v in smi.values()])).to_csv(
            os.path.join(d, 'submission.csv'), index=False)
        rep = N1.n1c_cell(d, d, list(smi), lam=5.0)
        out = pd.read_csv(os.path.join(d, 'submission.csv'), dtype=str)
        assert rep['with_neighbours'] == 2 and rep['edges'] == 1 and rep['status'] == 'applied'
        got = dict(zip(out.molecule_id, out.smiles))
        assert got['m3'] == 'CO' and sorted(got['m1'].split(';')) == sorted(smi['m1'])
        assert got['m1'].split(';')[0] == 'c1ccccc1O'       # the phenol resembles m2's aniline leader
        assert json.load(open(os.path.join(d, 'n1c_report.json')))['lam'] == 5.0


def _build(m):
    m = M.validate(M.select(m))
    base_nb, base_meta = B.load_base(m)
    cfg = B.src(base_nb['cells'][P.CONFIG_CELL])
    patches = P.manifest_patches(m) + P.switch_patches(m, cfg)
    nb, _ = B.build(m, base_nb, base_meta, patches, guard=True, strict=False,
                    inserts=tuple(XS.inserts(m) + NS.inserts(m)))
    return nb


def test_build_wiring():
    nb_none = _build(MAN_A)
    nb_off = _build(dict(copy.deepcopy(MAN_A), switches={**MAN_A['switches'], NS.SWITCH: 'off'}))
    assert json.dumps(nb_none, sort_keys=True) == json.dumps(nb_off, sort_keys=True)
    assert not any(c.get('id') == NS.CELL_ID for c in nb_off['cells'])
    for mode, lam in NS.LAMS.items():
        nb = _build(dict(copy.deepcopy(MAN_A), switches={**MAN_A['switches'], NS.SWITCH: mode, XS.SWITCH: 'overlay'}))
        ids = [c.get('id') for c in nb['cells']]
        i, j = ids.index(NS.CELL_ID), ids.index(XS.CELL_ID)
        assert j == i + 1 and B.src(nb['cells'][i - 1]).startswith('LIB_MAX = {}')
        code = B.src(nb['cells'][i])
        ast.parse(code)
        assert f'n1c_cell(ROOT, COMP, SAMPLE_IDS, {lam!r})' in code
    m = copy.deepcopy(MAN_A)
    m['switches'][NS.SWITCH] = 'n1c-050'
    assert any('network_rerank' in p for p in M.problems(m))


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
