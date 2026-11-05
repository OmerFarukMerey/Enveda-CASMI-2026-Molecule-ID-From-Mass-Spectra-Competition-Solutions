"""Rebuild fp_bits.npy and train_fp_sel.npy of ahmedberatozer/casmi26-v2-pool from train_structs.parquet and compare.

The rule is the author's published one (ahmedberatozer/casmi26-training-code, MIT): `scripts/01_build_train_structs.py`
writes the raw 16,551-bit fingerprint of every training structure (`casmi/chem.py` `raw_fingerprint`, layout
`FP_BLOCKS`), `scripts/04_make_split.py` l.46-48 keeps the bits whose frequency over a 200,000-structure sample
(`casmi/structs.py` `select_bits`: `default_rng(0).choice(n, 200000, replace=False)`) lies in [0.005, 0.995], and
`scripts/09_predict.py` `build_train_fp_packed` packs the kept bits of every training row. This file re-implements
those three steps (no code of the package is imported) so the result can be checked without the author's tree.

usage: python r0/priors/v2pool_bits.py --pool DIR [--out DIR] [--workers 8] [--chunk 5000] [--raw_cache FILE]
  DIR = a copy of casmi26-v2-pool (train_structs.parquet, fp_bits.npy, train_fp_sel.npy). Writes <out>/fp_bits.npy,
  <out>/train_fp_sel.npy, <out>/BUILD.json (inputs, outputs, sha256, comparison with the reference files).
RDKit must be 2026.03.3.
"""
import argparse, os, sys, time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _build  # noqa: E402

RDKIT_PIN = '2026.03.3'
FP_BLOCKS = [('ecfp4', 4096), ('ecfp6', 4096), ('fcfp4', 2048), ('rdk6', 2048), ('ap', 2048), ('tt', 2048), ('maccs', 167)]
FP_RAW = sum(n for _, n in FP_BLOCKS)          # 16,551
LO, HI, SAMPLE, SEED = 0.005, 0.995, 200000, 0
_G = {}


def _gens():
    if not _G:
        import rdkit
        from rdkit import Chem, RDLogger
        from rdkit.Chem import MACCSkeys, rdFingerprintGenerator as G
        assert rdkit.__version__ == RDKIT_PIN, f'RDKit {rdkit.__version__}, need {RDKIT_PIN}'
        RDLogger.DisableLog('rdApp.*')
        _G.update(Chem=Chem, MACCS=MACCSkeys,
                  gens=[G.GetMorganGenerator(radius=2, fpSize=4096), G.GetMorganGenerator(radius=3, fpSize=4096),
                        G.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=G.GetMorganFeatureAtomInvGen()),
                        G.GetRDKitFPGenerator(fpSize=2048, maxPath=6), G.GetAtomPairGenerator(fpSize=2048),
                        G.GetTopologicalTorsionGenerator(fpSize=2048)])
    return _G


def raw_fp(smiles):
    """Packed raw fingerprint (uint8, ceil(16551/8) bytes) of a SMILES as given (no standardisation), or None."""
    g = _gens()
    mol = g['Chem'].MolFromSmiles(smiles)
    if mol is None:
        return None
    v = np.concatenate([x.GetFingerprintAsNumPy(mol).astype(np.uint8) for x in g['gens']]
                       + [np.array(list(g['MACCS'].GenMACCSKeys(mol)), np.uint8)])
    assert len(v) == FP_RAW
    return np.packbits(v)


def _chunk(smiles):
    out = np.zeros((len(smiles), (FP_RAW + 7) // 8), np.uint8); bad = []
    for i, s in enumerate(smiles):
        r = raw_fp(s)
        if r is None:
            bad.append(i)
        else:
            out[i] = r
    return out, bad


def select_bits(raw_packed, lo=LO, hi=HI, sample=SAMPLE, seed=SEED):
    """Indices (int32) of bits whose frequency over a seeded sample of rows lies in [lo, hi]."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(raw_packed), size=min(sample, len(raw_packed)), replace=False)
    freq = np.zeros(FP_RAW, np.float64)
    for s in range(0, len(idx), 20000):
        freq += np.unpackbits(raw_packed[idx[s:s + 20000]], axis=1)[:, :FP_RAW].sum(0)
    freq /= len(idx)
    return np.where((freq >= lo) & (freq <= hi))[0].astype(np.int32), freq


def pack_selected(raw_packed, bits):
    out = np.zeros((len(raw_packed), (len(bits) + 7) // 8), np.uint8)
    for s in range(0, len(raw_packed), 50000):
        out[s:s + 50000] = np.packbits(np.unpackbits(raw_packed[s:s + 50000], axis=1)[:, :FP_RAW][:, bits], axis=1)
    return out


def raw_matrix(smiles, workers, chunk):
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    if workers <= 1:
        res = [_chunk(p) for p in parts]
    else:
        with Pool(workers) as pool:
            res = pool.map(_chunk, parts)
    bad = [k * chunk + i for k, (_, b) in enumerate(res) for i in b]
    return np.concatenate([r for r, _ in res]), bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--chunk', type=int, default=5000)
    ap.add_argument('--raw_cache', default=None, help='optional .npy to store / reuse the raw packed matrix')
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    import pandas as pd
    st_p = os.path.join(a.pool, 'train_structs.parquet')
    st = pd.read_parquet(st_p, columns=['smiles', 'sid'])
    assert (st.sid.values == np.arange(len(st))).all(), 'train_structs rows are not in sid order'
    if a.raw_cache and os.path.exists(a.raw_cache):
        raw = np.load(a.raw_cache, allow_pickle=False); bad = []
    else:
        raw, bad = raw_matrix(st.smiles.tolist(), a.workers, a.chunk)
        if a.raw_cache:
            np.save(a.raw_cache, raw)
    bits, freq = select_bits(raw)
    sel = pack_selected(raw, bits)
    o_bits, o_sel = os.path.join(a.out, 'fp_bits.npy'), os.path.join(a.out, 'train_fp_sel.npy')
    np.save(o_bits, bits); np.save(o_sel, sel)
    res = dict(n_structs=len(st), parse_failures=len(bad), n_bits=int(len(bits)))
    rb_p, rs_p = os.path.join(a.pool, 'fp_bits.npy'), os.path.join(a.pool, 'train_fp_sel.npy')
    inputs = dict(train_structs=st_p)
    if os.path.exists(rb_p):
        rb = np.load(rb_p, allow_pickle=False); inputs['ref_fp_bits'] = rb_p
        res['fp_bits'] = dict(ref=int(len(rb)), shared=int(len(np.intersect1d(rb, bits))),
                              only_ref=int(len(np.setdiff1d(rb, bits))), only_new=int(len(np.setdiff1d(bits, rb))),
                              equal_arrays=bool(rb.dtype == bits.dtype and np.array_equal(rb, bits)),
                              byte_identical=_build.sha256(rb_p) == _build.sha256(o_bits))
        if os.path.exists(rs_p):
            rs = np.load(rs_p, mmap_mode='r', allow_pickle=False); inputs['ref_train_fp_sel'] = rs_p
            same_shape = rs.shape == sel.shape
            rows_eq = int(sum(int((np.asarray(rs[s:s + 50000]) == sel[s:s + 50000]).all(1).sum())
                              for s in range(0, len(sel), 50000))) if same_shape else 0
            ref_on_ref_bits = pack_selected(raw, rb.astype(np.int64))
            rows_eq_refbits = int((np.asarray(rs) == ref_on_ref_bits).all(1).sum()) if rs.shape == ref_on_ref_bits.shape else 0
            res['train_fp_sel'] = dict(ref_shape=list(rs.shape), new_shape=list(sel.shape), identical_rows=rows_eq,
                                       identical_rows_on_ref_bits=rows_eq_refbits,
                                       byte_identical=_build.sha256(rs_p) == _build.sha256(o_sel))
    _build.write_build(a.out, __file__, vars(a), inputs, dict(fp_bits=o_bits, train_fp_sel=o_sel), res, t0)
    print(res, flush=True)


if __name__ == '__main__':
    main()
