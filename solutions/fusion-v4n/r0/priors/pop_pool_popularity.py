"""Rebuild the six columns of pool_popularity.csv that the MIDX outer layer reads, from the pool arrays, and compare.

MIDX `_load_pop_prior` reads `inchikey14, pop, src_spectral_library, np_coconut, np_lotus, src_natural_product` of the
first `**/pool_popularity.csv` (sorted glob) and uses `pop` (POP_W), `src_spectral_library` (SPEC_W, only for molecules
whose library match reaches LIB_HIT_GATE) and `np_coconut | np_lotus | src_natural_product` (NP_W). In the published
CSV these columns come from three steps: `scripts/make_preview.py` (pool_row order, inchikey14 = pool key, pop =
round(lsid + lpmid, 3) on the float16 values, np_* = bits of pool_np), `scripts/build_sources.py previews` (src_<group>
= bit of pool_src_mask, appended), and the 2026-10-20 LOTUS refresh (np_* rewritten from the refreshed pool_np; no
script, reproduced by pop_np_lotus.py). This script applies those rules to the arrays and checks every value.

usage: python r0/priors/pop_pool_popularity.py --pop DIR --pool_meta FILE --out DIR [--ref CSV] [--np FILE]
  --pop  directory with pool_lsid.npy, pool_lpmid.npy, pool_np.npy, pool_src_mask.npy (--np overrides pool_np, e.g.
         with the pop_np_lotus.py output). Writes <out>/pool_popularity.csv (the six columns) and <out>/BUILD.json.
"""
import argparse, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _build  # noqa: E402

COLS = ['inchikey14', 'pop', 'src_spectral_library', 'np_coconut', 'np_lotus', 'src_natural_product']
GROUP_BITS = dict(src_spectral_library=1, src_natural_product=4)          # build_sources.py GROUPS
NP_BITS = dict(np_coconut=1, np_lotus=2)                                  # make_preview.py columns()


def columns(keys, lsid, lpmid, np_bits, src_mask):
    import pandas as pd
    ls = np.asarray(lsid, np.float32).astype(np.float64); lp = np.asarray(lpmid, np.float32).astype(np.float64)
    d = {'inchikey14': np.asarray(keys), 'pop': np.round(ls + lp, 3)}
    nb = np.asarray(np_bits, np.uint8); sm = np.asarray(src_mask)
    d['src_spectral_library'] = ((sm & GROUP_BITS['src_spectral_library']) > 0).astype(np.uint8)
    d['np_coconut'] = ((nb & NP_BITS['np_coconut']) > 0).astype(np.uint8)
    d['np_lotus'] = ((nb & NP_BITS['np_lotus']) > 0).astype(np.uint8)
    d['src_natural_product'] = ((sm & GROUP_BITS['src_natural_product']) > 0).astype(np.uint8)
    return pd.DataFrame(d)[COLS]


def compare(df, ref_csv):
    import pandas as pd
    r = pd.read_csv(ref_csv, usecols=COLS + ['pool_row'], keep_default_na=False)
    out = dict(ref_rows=len(r), new_rows=len(df), pool_row_is_range=bool((r.pool_row.to_numpy() == np.arange(len(r))).all()))
    if len(r) == len(df):
        for c in COLS:
            a, b = r[c].to_numpy(), df[c].to_numpy()
            eq = (a.astype(str) == b.astype(str)) if c == 'inchikey14' else (a.astype(np.float64) == b.astype(np.float64))
            out[c] = dict(equal_rows=int(eq.sum()), all_equal=bool(eq.all()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pop', required=True); ap.add_argument('--pool_meta', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--ref', default=None); ap.add_argument('--np', default=None)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    import pandas as pd
    L = lambda n: np.load(os.path.join(a.pop, n), allow_pickle=False)
    inputs = {n: os.path.join(a.pop, n + '.npy') for n in ('pool_lsid', 'pool_lpmid', 'pool_src_mask')}
    inputs['pool_np'] = a.np or os.path.join(a.pop, 'pool_np.npy'); inputs['pool_meta'] = a.pool_meta
    keys = pd.read_parquet(a.pool_meta, columns=['key']).key.to_numpy(str)
    df = columns(keys, L('pool_lsid.npy'), L('pool_lpmid.npy'), np.load(inputs['pool_np'], allow_pickle=False),
                 L('pool_src_mask.npy'))
    p = os.path.join(a.out, 'pool_popularity.csv'); df.to_csv(p, index=False)
    result = dict(rows=len(df))
    ref = a.ref or os.path.join(a.pop, 'pool_popularity.csv')
    if os.path.exists(ref):
        result['compare'] = compare(df, ref); inputs['ref_pool_popularity'] = ref
    _build.write_build(a.out, __file__, vars(a), inputs, dict(pool_popularity=p), result, t0)
    print(result, flush=True)


if __name__ == '__main__':
    main()
