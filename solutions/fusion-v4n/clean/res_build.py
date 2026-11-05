"""Regenerate the fe_v4 `res/analog_struct` and `res/frag2` lookup tables from the v2-pool structure tables with the upstream MIT functions.

The upstream dataset `ahmedberatozer/casmi26-v4b-models` ships `code/fe_v4/res/{analog_struct,frag2}/*` without its
builders (`res_analog_struct.py`, `res_frag2.py` are unpublished). Every value in those tables is a deterministic
function of one SMILES / formula string, and the same functions run on the fly for generated candidates, so we loop
them (imported from the upstream code, never copied) over the pool / train structure tables:

  analog_struct/{pool,train}_hash.npy   int64 (n, 8)    graph_all(smiles)[0]          (fams/analog_struct.py)
  analog_struct/{pool,train}_num.npy    int16 (n, 8)    graph_all(smiles)[1]
  analog_struct/{pool,train}_fvec.npy   int16 (n, 10)   formula_vec(formula)
  analog_struct/{pool,train}_{el,core}smi_{buf,off}.npy  uint8 buf / int64 off (n+1)  pack_strings(graph_strings(smiles))
  frag2/pool_cap.npy                    uint8 (n, 22)   fragcaps.caps_of_smiles(smiles)
  frag2/pool_f1_{mass,off}.npy          float32 / int64 (n+1)  depth-1 fragment masses (frag.mol_graph +
                                                        frag2.frag_masses_fast(w, bonds, 1, 200000), float32; the
                                                        frag2._gen_frags rule incl. its no-bond / parse-failure cases)
  frag2/caps.txt                        '\\n'.join(fragcaps.CAPS) (no trailing newline; frag2.prepare asserts it)

Row order: pool = rows of `pool_meta.parquet` (== pid), train = rows of `train_structs.parquet` (== sid; asserted).
Pool uses columns smiles / formula, train uses smiles / formula.

usage:
  python res_build.py build  --v4code DIR --pool DIR --out DIR [--workers 4] [--chunk 2000]
  python res_build.py sample --v4code DIR --pool DIR --ref DIR --out JSON [--n-head 2000 --n-rand 2000 --n-train 1000]
      (regenerate a deterministic row sample and compare it with an existing res dir, exact equality per table)
Workers: multiprocessing.Pool.imap over fixed chunks (results reassembled in chunk order -> output independent of
worker count). RDKit must be 2026.03.3.
"""
import argparse, json, os, sys, time

import numpy as np

RDKIT_PIN = '2026.03.3'
AS_FILES = ['hash', 'num', 'fvec', 'elsmi_buf', 'elsmi_off', 'coresmi_buf', 'coresmi_off']
F2_FILES = ['pool_cap.npy', 'pool_f1_mass.npy', 'pool_f1_off.npy', 'caps.txt']
_M = {}


def setup(v4code):
    """Put the upstream code on sys.path (as fe_v4/v1engine.py does) and import the builder functions once."""
    if _M:
        return _M
    fe = os.path.join(v4code, 'fe_v4')
    for p in (v4code, fe):
        if p not in sys.path:
            sys.path.insert(0, p)
    import importlib
    _M['as'] = importlib.import_module('fams.analog_struct')
    _M['f2'] = importlib.import_module('fams.frag2')
    _M['caps'] = importlib.import_module('fragcaps')
    _M['frag'] = importlib.import_module('casmi.frag')
    return _M


def f1_masses(smiles):
    """Depth-1 fragment masses (float32) == frag2._gen_frags(smiles)[1] without the depth-2 pass and the cache."""
    f2, frag = _M['f2'], _M['frag']
    g = frag.mol_graph(smiles) if isinstance(smiles, str) else None
    if g is None:
        return np.zeros(0, np.float32)
    w, bonds = g
    if len(bonds) == 0:
        return np.array([w.sum()]).astype(np.float32)
    return f2.frag_masses_fast(w, bonds, 1, 200000).astype(np.float32)


def struct_record(smiles, formula, with_frag2):
    """All table values of one structure (dict); analog_struct part always, frag2 part for pool rows."""
    A = _M['as']
    hs, nums, _, el, core = A.graph_all(smiles)       # graph_record == [:2], graph_strings == [3:5]
    r = dict(hash=hs, num=nums, fvec=A.formula_vec(formula), el=el, core=core)
    if with_frag2:
        r['cap'] = _M['caps'].caps_of_smiles(smiles)
        r['f1'] = f1_masses(smiles)
    return r


def _init(v4code):
    setup(v4code)
    try:
        os.nice(5)
    except Exception:
        pass


def _chunk(args):
    smiles, formulas, with_frag2 = args
    return [struct_record(s, f, with_frag2) for s, f in zip(smiles, formulas)]


def compute(v4code, smiles, formulas, with_frag2, workers=1, chunk=2000, log=print):
    """-> dict of arrays in table layout for the given rows (order preserved)."""
    setup(v4code)
    n = len(smiles)
    jobs = [(list(smiles[i:i + chunk]), list(formulas[i:i + chunk]), with_frag2) for i in range(0, n, chunk)]
    recs = []
    t0 = time.time()
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(workers, initializer=_init, initargs=(v4code,)) as pool:
            for k, rs in enumerate(pool.imap(_chunk, jobs)):
                recs.extend(rs)
                if k % 20 == 0:
                    log(f'  {len(recs):,}/{n:,} rows {time.time() - t0:.0f}s')
    else:
        for rs in map(_chunk, jobs):
            recs.extend(rs)
    A = _M['as']
    out = {}
    out['hash'] = np.stack([r['hash'] for r in recs]).astype(np.int64) if n else np.zeros((0, A.HASH_W), np.int64)
    out['num'] = np.stack([r['num'] for r in recs]).astype(np.int16) if n else np.zeros((0, len(A.NUM_FIELDS)), np.int16)
    out['fvec'] = np.stack([r['fvec'] for r in recs]).astype(np.int16) if n else np.zeros((0, len(A._EL)), np.int16)
    out['elsmi_buf'], out['elsmi_off'] = A.pack_strings([r['el'] for r in recs])
    out['coresmi_buf'], out['coresmi_off'] = A.pack_strings([r['core'] for r in recs])
    if with_frag2:
        C = _M['caps'].CAPS
        out['cap'] = np.stack([r['cap'] for r in recs]).astype(np.uint8) if n else np.zeros((0, len(C)), np.uint8)
        off = np.zeros(n + 1, np.int64); off[1:] = np.cumsum([len(r['f1']) for r in recs])
        out['f1_off'] = off
        out['f1_mass'] = np.concatenate([r['f1'] for r in recs]).astype(np.float32) if n else np.zeros(0, np.float32)
    log(f'  computed {n:,} rows in {time.time() - t0:.1f}s ({workers} workers)')
    return out


def load_tables(pool_dir):
    import pandas as pd
    pm = pd.read_parquet(os.path.join(pool_dir, 'pool_meta.parquet'), columns=['smiles', 'formula', 'pid'])
    assert (pm.pid.values == np.arange(len(pm))).all(), 'pool_meta rows must be in pid order'
    ts = pd.read_parquet(os.path.join(pool_dir, 'train_structs.parquet'), columns=['smiles', 'formula', 'sid'])
    assert (ts.sid.values == np.arange(len(ts))).all(), 'train_structs rows must be in sid order'
    return pm, ts


def write_tables(out_dir, which, t):
    """Write one side ('pool' / 'train') in the upstream file layout."""
    a = os.path.join(out_dir, 'analog_struct'); os.makedirs(a, exist_ok=True)
    for k in AS_FILES:
        np.save(os.path.join(a, f'{which}_{k}.npy'), t[k])
    if which == 'pool':
        f = os.path.join(out_dir, 'frag2'); os.makedirs(f, exist_ok=True)
        np.save(os.path.join(f, 'pool_cap.npy'), t['cap'])
        np.save(os.path.join(f, 'pool_f1_mass.npy'), t['f1_mass'])
        np.save(os.path.join(f, 'pool_f1_off.npy'), t['f1_off'])
        with open(os.path.join(f, 'caps.txt'), 'w') as fh:
            fh.write('\n'.join(_M['caps'].CAPS))


def _rows_of(buf, off, idx):
    return [bytes(buf[off[i]:off[i + 1]]) for i in idx]


def compare(ref_dir, which, idx, t):
    """Exact comparison of computed rows `idx` (t in table layout for exactly those rows) with ref_dir tables ->
    {table: n_mismatched_rows} plus up to 5 example row indices per table."""
    a = os.path.join(ref_dir, 'analog_struct')
    res, ex = {}, {}
    for k in ('hash', 'num', 'fvec'):
        R = np.load(os.path.join(a, f'{which}_{k}.npy'), mmap_mode='r')
        assert R.dtype == t[k].dtype and R.shape[1:] == t[k].shape[1:], (k, R.dtype, t[k].dtype)
        bad = np.flatnonzero((np.asarray(R[idx]) != t[k]).any(1))
        res[k] = int(len(bad)); ex[k] = [int(idx[b]) for b in bad[:5]]
    for k in ('elsmi', 'coresmi'):
        rb = np.load(os.path.join(a, f'{which}_{k}_buf.npy'), mmap_mode='r'); ro = np.load(os.path.join(a, f'{which}_{k}_off.npy'), mmap_mode='r')
        mine = _rows_of(t[f'{k}_buf'], t[f'{k}_off'], range(len(idx)))
        bad = [j for j, s in enumerate(_rows_of(rb, ro, idx)) if s != mine[j]]
        res[k] = len(bad); ex[k] = [int(idx[b]) for b in bad[:5]]
    if which == 'pool':
        f = os.path.join(ref_dir, 'frag2')
        R = np.load(os.path.join(f, 'pool_cap.npy'), mmap_mode='r')
        bad = np.flatnonzero((np.asarray(R[idx]) != t['cap']).any(1))
        res['cap'] = int(len(bad)); ex['cap'] = [int(idx[b]) for b in bad[:5]]
        rm = np.load(os.path.join(f, 'pool_f1_mass.npy'), mmap_mode='r'); ro = np.load(os.path.join(f, 'pool_f1_off.npy'), mmap_mode='r')
        assert rm.dtype == t['f1_mass'].dtype
        bad = []
        for j, i in enumerate(idx):
            r = np.asarray(rm[ro[i]:ro[i + 1]]); m = t['f1_mass'][t['f1_off'][j]:t['f1_off'][j + 1]]
            if r.shape != m.shape or r.tobytes() != m.tobytes():
                bad.append(j)
        res['f1'] = len(bad); ex['f1'] = [int(idx[b]) for b in bad[:5]]
        with open(os.path.join(f, 'caps.txt')) as fh:
            res['caps_txt'] = int(fh.read() != '\n'.join(_M['caps'].CAPS))
    return res, ex


def sample_idx(n, n_head, n_rand, seed=0):
    rng = np.random.default_rng(seed)
    head = np.arange(min(n_head, n))
    rest = np.arange(len(head), n)
    rnd = np.sort(rng.choice(rest, min(n_rand, len(rest)), replace=False)) if len(rest) else rest
    return np.concatenate([head, rnd]).astype(np.int64)


def check_rdkit():
    import rdkit
    assert rdkit.__version__ == RDKIT_PIN, f'RDKit {rdkit.__version__} != {RDKIT_PIN}'


def run_sample(v4code, pool_dir, ref_dir, n_head=2000, n_rand=2000, n_train=1000, workers=1, log=print):
    """Parity check on a deterministic sample; returns a JSON-able report."""
    check_rdkit(); setup(v4code)
    pm, ts = load_tables(pool_dir)
    rep = dict(rdkit=RDKIT_PIN, n_pool=len(pm), n_train=len(ts))
    for which, df, nh, nr, f2 in (('pool', pm, n_head, n_rand, True), ('train', ts, n_train // 2, n_train - n_train // 2, False)):
        idx = sample_idx(len(df), nh, nr, seed=1 if which == 'train' else 0)
        t0 = time.time()
        t = compute(v4code, df.smiles.values[idx], df.formula.values[idx], f2, workers=workers, log=log)
        dt = time.time() - t0
        mism, ex = compare(ref_dir, which, idx, t)
        rep[which] = dict(rows=int(len(idx)), seconds=round(dt, 2), ms_per_row=round(1000 * dt / max(len(idx), 1), 3),
                          mismatched_rows=mism, examples=ex)
        log(which, rep[which])
    return rep


def run_build(v4code, pool_dir, out_dir, workers=4, chunk=2000, log=print):
    check_rdkit(); setup(v4code)
    pm, ts = load_tables(pool_dir)
    for which, df, f2 in (('train', ts, False), ('pool', pm, True)):
        t0 = time.time()
        log(f'{which}: {len(df):,} rows')
        t = compute(v4code, df.smiles.values, df.formula.values, f2, workers=workers, chunk=chunk, log=log)
        write_tables(out_dir, which, t)
        log(f'{which}: written in {time.time() - t0:.0f}s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['build', 'sample'])
    ap.add_argument('--v4code', required=True, help='dir containing casmi/ and fe_v4/')
    ap.add_argument('--pool', required=True, help='dir with pool_meta.parquet, train_structs.parquet')
    ap.add_argument('--out', required=True, help='build: output res dir; sample: report JSON path')
    ap.add_argument('--ref', help='sample: reference res dir (with analog_struct/, frag2/)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--chunk', type=int, default=2000)
    ap.add_argument('--n-head', type=int, default=2000)
    ap.add_argument('--n-rand', type=int, default=2000)
    ap.add_argument('--n-train', type=int, default=1000)
    a = ap.parse_args()
    if a.step == 'build':
        run_build(a.v4code, a.pool, a.out, a.workers, a.chunk)
    else:
        rep = run_sample(a.v4code, a.pool, a.ref, a.n_head, a.n_rand, a.n_train, workers=a.workers)
        with open(a.out, 'w') as fh:
            json.dump(rep, fh, indent=1)


if __name__ == '__main__':
    main()
