"""Behavioural tests of tools/build_neighbors.py: same-formula, eligible, Tanimoto-ordered neighbor tables."""
import json
from fractions import Fraction

import build_neighbors
import numpy as np
import pandas as pd
from isoranker.constants import FP_BYTES

# (ikey, formula, Morgan bits); pool sorted by formula. Row 4 is no training positive, row 5 an H_B/VAL structure,
# row 7 no training positive: rows 4, 5, 7 are not eligible.
POOL = [
    ('A0', 'C1', set(range(10))),
    ('A1', 'C1', {*range(5), *range(20, 25)}),
    ('A2', 'C1', {*range(5), *range(20, 25)}),      # identical to A1: ties with A1 everywhere
    ('A3', 'C1', {*range(8), 30}),
    ('A4', 'C1', set(range(10))),                   # identical to A0 but not eligible
    ('A5', 'C1', set(range(10))),
    ('A6', 'C1', {*range(5, 10), 40}),
    ('B0', 'C2', {1, 2}),
    ('B1', 'C2', {1, 2}),                           # only partner B0 is not eligible
    ('C0', 'C3', {7}),                              # alone in its formula
    ('D0', 'C4', {100, 2047}),
    ('D1', 'C4', set()),                            # empty fingerprint: Tanimoto 0
]
INELIGIBLE = {4, 5, 7}


def make_data(root):
    """pool/, split.json, rows.parquet (ikey) and train_rows.npy for build_neighbors."""
    rng = np.random.default_rng(0)
    (root / 'pool').mkdir(parents=True)
    pd.DataFrame({'ikey': [k for k, _, _ in POOL], 'formula': [f for _, f, _ in POOL]}).to_parquet(
        root / 'pool' / 'pool.parquet')
    fp = rng.integers(0, 256, (len(POOL), FP_BYTES), dtype=np.uint8)   # bits past the Morgan block are noise
    bits = np.zeros((len(POOL), 2048), dtype=np.uint8)
    for i, (_, _, on) in enumerate(POOL):
        bits[i, sorted(on)] = 1
    fp[:, :256] = np.packbits(bits, axis=1)
    np.save(root / 'pool' / 'fp.npy', fp)
    (root / 'split.json').write_text(json.dumps({'seed': 0, 'H_B': [], 'H_A': [], 'VAL': [],
                                                 'neg_exclude_ikeys': ['A5']}))
    positives = [k for i, (k, _, _) in enumerate(POOL) if i not in (4, 7)]
    pd.DataFrame({'ikey': positives + ['A4', None]}).to_parquet(root / 'rows.parquet')   # the A4 row is not trained on
    np.save(root / 'train_rows.npy', np.array([*range(len(positives)), len(positives) + 1], dtype=np.int64))


def reference(m):
    """Brute-force expected table with exact Tanimoto fractions."""
    table = np.full((len(POOL), m), -1, dtype=np.int32)
    for r, (_, fr, a) in enumerate(POOL):
        if r in INELIGIBLE:
            continue
        others = [j for j, (_, fj, _) in enumerate(POOL) if j != r and fj == fr and j not in INELIGIBLE]

        def tanimoto(j, a=a):
            b = POOL[j][2]
            union = len(a | b)
            return Fraction(len(a & b), union) if union else Fraction(0)

        ranked = sorted(others, key=lambda j: (-tanimoto(j), j))[:m]
        table[r, :len(ranked)] = ranked
    return table


def test_table_matches_brute_force_and_rules(tmp_path):
    make_data(tmp_path)
    manifest = build_neighbors.build(str(tmp_path), m=3)
    table = np.load(tmp_path / 'pool' / 'neighbors.npy')
    assert table.dtype == np.int32 and table.shape == (len(POOL), 3)
    assert np.array_equal(table, reference(3))
    assert table[0].tolist() == [3, 6, 1]          # 8/11, 5/11, then the A1/A2 tie at 1/3: lower row first
    assert table[3].tolist() == [0, 1, 2]          # A1 and A2 tie at 5/14
    assert table[1, 0] == 2 and table[2, 0] == 1   # identical fingerprints rank first
    assert (table[sorted(INELIGIBLE)] == -1).all()
    assert (table[8] == -1).all() and (table[9] == -1).all()   # partner not eligible / alone in the formula
    assert table[10].tolist() == [11, -1, -1] and table[11].tolist() == [10, -1, -1]
    formulas = [f for _, f, _ in POOL]
    for r, row in enumerate(table):
        assert r not in row and all(formulas[j] == formulas[r] and j not in INELIGIBLE for j in row if j >= 0)
    assert manifest['eligible_rows'] == len(POOL) - len(INELIGIBLE) and manifest['groups'] == 4
    assert manifest['rows_with_neighbor'] == 7 and manifest['m'] == 3
    assert manifest['similarity']['rank_1']['rows'] == 7 and 'rank_32' not in manifest['similarity']
    sha = manifest['sha256']['neighbors.npy']
    on_disk = json.loads((tmp_path / 'pool' / 'neighbors.manifest.json').read_text())
    assert on_disk['sha256']['neighbors.npy'] == sha
    assert build_neighbors.build(str(tmp_path), m=3)['sha256']['neighbors.npy'] == sha
