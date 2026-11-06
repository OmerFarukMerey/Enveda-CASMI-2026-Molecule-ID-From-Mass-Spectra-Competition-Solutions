"""Structural self-checks of engine-2 row files (design 5.3 step 6); used by the driver (fail the build) and by equiv.py (report).

Each check returns (name, passed, detail). `regime_pairs` maps every (group, regime-0) block to its regime-1 block:
rank_train.npz pairs (G, M=0) with (G, M=1); sim_rank_rows_nofp.npz pairs G=2k (S=0) with G=2k+1 (S=1).
"""
import numpy as np

FP_COLS = tuple(range(15, 21)) + tuple(range(25, 31))
LIB_COLS_31 = (0,)                    # library similarity of the candidate itself
LIB_COLS_51 = (0, 31, 34, 37)         # + lib_mean, adduct-shifted library similarity, log1p(library count)


def blocks(G, R):
    """{(group id, regime): row indices}, rows in file order."""
    key = G.astype(np.int64) * 2 + R.astype(np.int64)
    order = np.argsort(key, kind='mergesort')
    u, start = np.unique(key[order], return_index=True)
    ends = list(start[1:]) + [len(order)]
    return {(int(k) // 2, int(k) % 2): order[s:e] for k, s, e in zip(u, start, ends)}


def regime_pairs(kind, G, R):
    b = blocks(G, R)
    if kind == 'rank_train':
        return [(b[(g, 0)], b.get((g, 1))) for g, r in b if r == 0]
    pairs = []
    for (g, r), idx in b.items():
        if r == 0:
            pairs.append((idx, b.get((g + 1, 1))))
    return pairs


def check_rows(kind, z, fp_expected=None):
    """List of (name, ok, detail) for one row file (dict-like with X, Y and M or S, G)."""
    X, Y, G = np.asarray(z['X']), np.asarray(z['Y']).astype(bool), np.asarray(z['G'])
    R = np.asarray(z['M'] if kind == 'rank_train' else z['S']).astype(np.int64)
    width = 31 if kind == 'rank_train' else 51
    out = [('width', X.shape[1] == width, f'{X.shape[1]} columns (expected {width})'),
           ('finite', bool(np.isfinite(X).all()), f'{int((~np.isfinite(X)).sum())} non-finite values')]
    b = blocks(G, R)
    npos = np.array([int(Y[i].sum()) for i in b.values()])
    out.append(('one_positive', bool((npos == 1).all()), f'{len(b)} blocks; positives per block min {npos.min()} max {npos.max()}'))
    pairs = regime_pairs(kind, G, R)
    missing = sum(p is None for _, p in pairs)
    same_size = [p is not None and len(a) == len(p) for a, p in pairs]
    out.append(('regime_pairs', missing == 0 and all(same_size), f'{len(pairs)} pairs, {missing} without a class-2 block, '
                f'{len(pairs) - sum(same_size)} with different sizes'))
    ident, neg_same, c2_truth, n_neg_diff = 0, 0, 0, 0
    lib_cols = LIB_COLS_31 if kind == 'rank_train' else LIB_COLS_51
    for a, p in pairs:
        if p is None or len(a) != len(p):
            continue
        # candidate identity across regimes: label vector, log(n candidates) and the regime-free fragment score agree
        if np.array_equal(Y[a], Y[p]) and np.array_equal(X[a, 14], X[p, 14]) and np.array_equal(X[a, 21], X[p, 21]):
            ident += 1
        neg = ~Y[a]
        xa, xp = X[a][neg][:, lib_cols], X[p][neg][:, lib_cols]
        # tolerance: the frozen lib_mean is M.mean(0) over a matrix whose width changes with the hidden columns,
        # so float32 summation order can move the last bit
        d = np.any(np.abs(xa - xp) > 1e-6 * (1.0 + np.abs(xa)), axis=1)
        n_neg_diff += int(d.sum())
        neg_same += int(not d.any())
        if np.all(X[p][Y[p]][:, 0] == 0):
            c2_truth += 1
    n = sum(p is not None and len(a) == len(p) for a, p in pairs)
    out.append(('candidates_identical', ident == n, f'{ident}/{n} pairs with equal labels, col14 and col21'))
    out.append(('class2_truth_lib_zero', c2_truth == n, f'{c2_truth}/{n} class-2 blocks with truth library similarity 0'))
    out.append(('negatives_lib_identical', neg_same == n, f'{neg_same}/{n} pairs; {n_neg_diff} negative rows differ in cols {lib_cols}'))
    fp = X[:, FP_COLS]
    if kind == 'sim':
        out.append(('fp_zero', bool((fp == 0).all()), f'{int((fp != 0).sum())} non-zero FP values'))
    else:
        nz = [bool(np.any(fp[i] != 0)) for i in b.values()]
        want = True if fp_expected is None else fp_expected
        out.append(('fp_nonzero', all(nz) == want, f'{sum(nz)}/{len(nz)} blocks with non-zero FP columns'))
    return out


def failures(results, allow=()):
    """Failed checks, except those named in `allow` (expected by construction, e.g. negatives_lib_identical when
    class-1 hides the whole query library)."""
    return [f'{n}: {d}' for n, ok, d in results if not ok and n not in allow]
