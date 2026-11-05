"""Neutral (zero-row) PubChem supplement store for the popularity prior, plus a check of the supplements' constant columns.

The frozen MIDX pipeline (cell 26) asserts that `delta_pc_mass.npy`, `growth_pc_mass.npy`, `delta_pc_lsynonyms.npy`,
`growth_pc_lsynonyms.npy` exist; the PubChem-channel loader (V17_PATCH, `init_worker` of the store union) then loads
ten arrays per supplement prefix, asserts row alignment, `off[0] == 0`, `off[-1] == len(buf)` and sorted masses, and
searches each store by mass. The growth supplement (`growth_pc_*`, PubChem 2026-10-19) has no published producer and its
PubChem snapshot is no longer served, so it cannot be rebuilt. A store with zero rows passes every one of those checks
and contributes no candidate: that is the neutralisation this script writes.

`--check DIR` also verifies the documented constants of the published supplements: `*_src_mask` and `*_src_observed`
are all zero ("not measured", GROWTH_README.md), so those columns need no producer beyond `np.zeros`.

usage: python r0/priors/pop_supplements.py --out DIR [--prefix growth_pc] [--check POP_DIR]
"""
import argparse, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _build  # noqa: E402

# suffix -> dtype, as in the published growth_pc_* files (GROWTH_MANIFEST.json)
COLUMNS = dict(mass=np.float64, smiles=np.uint8, lsid=np.float16, lpmid=np.float16, src_mask=np.uint16, np=np.uint8,
               lotus_refs=np.uint32, lsynonyms=np.float16, src_observed=np.uint8, cid=np.int32)
LOADED = ('mass', 'off', 'smiles', 'lsid', 'lpmid', 'src_mask', 'np', 'lotus_refs', 'lsynonyms', 'src_observed')


def empty_store(out, prefix):
    """Write <out>/<prefix>_<suffix>.npy with zero rows (off = [0]); returns {name: path}."""
    paths = {}
    for suffix, dt in COLUMNS.items():
        p = os.path.join(out, f'{prefix}_{suffix}.npy'); np.save(p, np.zeros(0, dt)); paths[f'{prefix}_{suffix}'] = p
    p = os.path.join(out, f'{prefix}_off.npy'); np.save(p, np.zeros(1, np.int64)); paths[f'{prefix}_off'] = p
    p = os.path.join(out, f'{prefix}_ik14.npy'); np.save(p, np.zeros(0, 'S14')); paths[f'{prefix}_ik14'] = p
    return paths


def load_like_pipeline(pop_dir, prefix):
    """Re-statement of the frozen loader's checks for one supplement prefix; returns the row count or raises."""
    store = {}
    for suffix in LOADED:
        path = os.path.join(pop_dir, f'{prefix}_{suffix}.npy')
        assert os.path.isfile(path), 'Missing aligned supplementary prior: ' + path
        store[suffix] = np.load(path, mmap_mode='r')
    n = len(store['mass'])
    assert store['off'].shape == (n + 1,) and store['smiles'].ndim == 1
    assert int(store['off'][0]) == 0 and int(store['off'][-1]) == len(store['smiles'])
    assert np.all(store['mass'][1:] >= store['mass'][:-1]), prefix + ' masses are not sorted'
    for suffix in ('lsid', 'lpmid', 'src_mask', 'np', 'lotus_refs', 'lsynonyms', 'src_observed'):
        assert store[suffix].shape == (n,), (prefix, suffix, 'row alignment')
    a = int(np.searchsorted(store['mass'], 300.0 - 0.003, 'left')); b = int(np.searchsorted(store['mass'], 300.0 + 0.003, 'right'))
    assert 0 <= a <= b <= n
    return n


def check_constants(pop_dir):
    res = {}
    for prefix in ('delta_pc', 'growth_pc'):
        for suffix in ('src_mask', 'src_observed'):
            p = os.path.join(pop_dir, f'{prefix}_{suffix}.npy')
            if os.path.exists(p):
                a = np.load(p, allow_pickle=False)
                res[f'{prefix}_{suffix}'] = dict(rows=int(len(a)), dtype=str(a.dtype), nonzero=int((a != 0).sum()),
                                                 equals_np_zeros=bool(np.array_equal(a, np.zeros(len(a), a.dtype))))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--prefix', default='growth_pc')
    ap.add_argument('--check', default=None)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    paths = empty_store(a.out, a.prefix)
    result = dict(rows_loaded_like_pipeline=load_like_pipeline(a.out, a.prefix))
    inputs = {}
    if a.check:
        result['published_constant_columns'] = check_constants(a.check)
        for k in result['published_constant_columns']:
            inputs[k] = os.path.join(a.check, k + '.npy')
    _build.write_build(a.out, __file__, vars(a), inputs, paths, result, t0)
    print(result, flush=True)


if __name__ == '__main__':
    main()
