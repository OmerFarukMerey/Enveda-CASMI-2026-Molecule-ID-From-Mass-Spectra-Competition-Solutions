"""Rebuild the natural-product bits (`*_np.npy`) and LOTUS reference counts (`*_lotus_refs.npy`) of the popularity prior.

dmitriigluzdov/casmi26-pubchem-popularity-prior ships these arrays for the PubChem tier (`pc_`), the candidate pool
(`pool_`) and the two supplements (`delta_pc_`, `growth_pc_`), refreshed on 2026-10-20 to LOTUS 2026-04-13
(`LOTUS_REFRESH.json`, `MANIFEST_LOTUS2026.json`) without a published script. The rule recovered here:
  inputs   natural_products.parquet of dmitriigluzdov/casmi26-natural-product-knowledge-table (its `build_np.py`, from
           LOTUS 260413_frozen_metadata.csv.gz, Zenodo 19360665, and NPAtlas v2024_09), the v2 pool `pool_meta.parquet`,
           and the prior's own row keys (`pc_ik14.npy`, `pc_cid.npy`, `delta_pc_ik14.npy`, `growth_pc_ik14.npy`).
  sets     COCONUT = RDKit standard InChIKey14 of the pool SMILES with src >= 2 (`build_annot.py` `_np_sets`);
           LOTUS = knowledge-table ik14 with in_lotus; NPAtlas = ik14 with in_npatlas.
  bits     1 COCONUT, 2 LOTUS, 4 NPAtlas, tested on the row's raw ik14 (tier and supplements; tier rows with cid 0 get 0);
           pool rows: standard key (all three sets) | stored scorer key (LOTUS, NPAtlas) | src >= 2 (`build_annot.py` pool()).
  refs     n_references (distinct LOTUS DOIs) of the knowledge-table row whose ik14 equals the row key (pool: stored key),
           uint16 for tier and pool, uint32 for the supplements; 0 when absent.

  raw mode (--lotus, --npatlas) rebuilds the four knowledge-table columns used here (ik14, in_lotus, in_npatlas,
           n_references) from the two releases by build_np.py's rule, so the knowledge table is not needed as an input;
           with --knowledge as well, the raw columns are compared with the published table.

usage: python r0/priors/pop_np_lotus.py --pop DIR --pool_meta FILE --out DIR (--knowledge FILE | --lotus F --npatlas F
                                        [--knowledge FILE]) [--workers 8] [--ref DIR]
  --pop  directory with pc_ik14.npy, pc_cid.npy, delta_pc_ik14.npy, growth_pc_ik14.npy (and, for the comparison, the
         published *_np.npy / *_lotus_refs.npy; override with --ref). Writes the eight arrays and <out>/BUILD.json.
RDKit must be 2026.03.3.
"""
import argparse, os, sys, time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _build  # noqa: E402

RDKIT_PIN = '2026.03.3'
PREFIXES = ('pc', 'pool', 'delta_pc', 'growth_pc')
REF_DTYPE = dict(pc=np.uint16, pool=np.uint16, delta_pc=np.uint32, growth_pc=np.uint32)


def h14(keys):
    """64-bit numeric key of an array of 14-character InChIKey blocks (bytes or str); '' maps to 0's hash."""
    arr = np.ascontiguousarray(np.asarray(keys, 'S14')).view(np.uint8).reshape(-1, 14)
    hi = arr[:, :8].copy().view(np.uint64).ravel()
    lo = np.zeros((len(arr), 8), np.uint8); lo[:, :6] = arr[:, 8:]
    return hi * np.uint64(0x9E3779B97F4A7C15) + lo.view(np.uint64).ravel()


def _std_keys(smiles):
    import rdkit
    from rdkit import Chem, RDLogger
    assert rdkit.__version__ == RDKIT_PIN, f'RDKit {rdkit.__version__}, need {RDKIT_PIN}'
    RDLogger.DisableLog('rdApp.*')
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out.append(Chem.MolToInchiKey(m)[:14] if m is not None else '')
    return out


def std_keys(smiles, workers, chunk=5000):
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    if workers <= 1:
        return [k for p in parts for k in _std_keys(p)]
    with Pool(workers) as pool:
        return [k for r in pool.map(_std_keys, parts) for k in r]


def member(keys_h, set_h):
    return np.isin(keys_h, set_h)


def np_bits(keys_h, sets):
    bits = np.zeros(len(keys_h), np.uint8)
    for bit, s in sets.items():
        bits |= member(keys_h, s).astype(np.uint8) * np.uint8(bit)
    return bits


def ref_lookup(keys_h, kt_h, kt_refs, dtype):
    o = np.argsort(kt_h, kind='stable'); H = kt_h[o]; R = kt_refs[o]
    j = np.minimum(np.searchsorted(H, keys_h), len(H) - 1); ok = H[j] == keys_h
    out = np.where(ok, R[j], 0)
    assert out.max(initial=0) <= np.iinfo(dtype).max
    return out.astype(dtype)


KT_COLS = ['ik14', 'in_lotus', 'in_npatlas', 'n_references']


def knowledge_from_raw(lotus_csv_gz, npatlas_tsv):
    """The four knowledge-table columns this prior needs, from the raw releases, by the rule of the knowledge table's
    build_np.py (l.69-95): LOTUS rows with a structure_inchikey grouped by its first 14 characters, n_references =
    distinct reference_doi; NPAtlas rows with a compound_inchikey likewise; outer union on ik14, sorted by ik14."""
    import pandas as pd
    L = pd.read_csv(lotus_csv_gz, usecols=['structure_inchikey', 'reference_doi'], low_memory=False)
    L = L.dropna(subset=['structure_inchikey']); L['ik14'] = L.structure_inchikey.str.slice(0, 14)
    lot = L.groupby('ik14', sort=True).reference_doi.nunique().rename('n_references')
    N = pd.read_csv(npatlas_tsv, sep='\t', usecols=['compound_inchikey']).dropna()
    npa = pd.Index(N.compound_inchikey.str.slice(0, 14).unique()).sort_values()
    idx = lot.index.union(npa)
    T = pd.DataFrame({'ik14': idx.to_numpy(str), 'in_lotus': idx.isin(lot.index), 'in_npatlas': idx.isin(npa),
                      'n_references': lot.reindex(idx).to_numpy()})
    T['n_references'] = T.n_references.astype('Int32')
    return T


def compare_knowledge(T_raw, knowledge):
    """Row-set and value agreement of the raw-built columns with a published natural_products.parquet."""
    import pandas as pd
    K = pd.read_parquet(knowledge, columns=KT_COLS).set_index('ik14').sort_index()
    R = T_raw.set_index('ik14').sort_index()
    same_keys = bool(K.index.equals(R.index))
    out = dict(published_rows=len(K), raw_rows=len(R), same_key_set=same_keys)
    if same_keys:
        for c in ('in_lotus', 'in_npatlas'):
            out[f'{c}_equal'] = bool((K[c].to_numpy(bool) == R[c].to_numpy(bool)).all())
        out['n_references_equal'] = bool((K.n_references.fillna(-1).to_numpy(np.int64)
                                          == R.n_references.fillna(-1).to_numpy(np.int64)).all())
    return out


def build(knowledge, pool_meta, keys, workers, T=None):
    """keys: {prefix: (ik14 S14 array, cid array or None)} for pc / delta_pc / growth_pc. Returns {name: array}, stats.
    T: the knowledge columns (KT_COLS) already in memory (raw mode); else read from `knowledge`."""
    import pandas as pd
    if T is None:
        T = pd.read_parquet(knowledge, columns=KT_COLS)
    assert T.ik14.is_unique
    kt_h = h14(T.ik14.to_numpy(str)); refs = T.n_references.fillna(0).to_numpy(np.int64)
    pm = pd.read_parquet(pool_meta, columns=['key', 'smiles', 'src'])
    src = pm.src.to_numpy()
    std = std_keys(pm.smiles.tolist(), workers)
    std_h = h14(np.array(std, 'S14')); stored_h = h14(pm.key.to_numpy(str))
    std_ok = np.array([k != '' for k in std])
    coco = np.unique(std_h[(src >= 2) & std_ok])
    lotus = np.unique(kt_h[T.in_lotus.to_numpy(bool)]); npa = np.unique(kt_h[T.in_npatlas.to_numpy(bool)])
    sets = {1: coco, 2: lotus, 4: npa}
    out = {}
    b = np_bits(np.where(std_ok, std_h, np.uint64(0)), sets) & np.where(std_ok, 0xFF, 0).astype(np.uint8)
    out['pool_np'] = b | np_bits(stored_h, {2: lotus, 4: npa}) | (src >= 2).astype(np.uint8)
    out['pool_lotus_refs'] = ref_lookup(stored_h, kt_h, refs, REF_DTYPE['pool'])
    for prefix, (ik, cid) in keys.items():
        kh = h14(ik); valid = np.asarray(ik) != b''
        if cid is not None:
            valid &= np.asarray(cid) > 0
        bits = np_bits(kh, sets); bits[~valid] = 0
        r = ref_lookup(kh, kt_h, refs, REF_DTYPE[prefix]); r[~valid] = 0
        out[f'{prefix}_np'] = bits; out[f'{prefix}_lotus_refs'] = r
    stats = dict(knowledge_rows=len(T), coconut_keys=int(len(coco)), lotus_keys=int(len(lotus)), npatlas_keys=int(len(npa)),
                 pool_rows=len(pm), pool_std_parse_failures=int((~std_ok).sum()))
    return out, stats


def compare(new, ref_path):
    if not os.path.exists(ref_path):
        return None
    r = np.load(ref_path, mmap_mode='r', allow_pickle=False)
    d = dict(ref_dtype=str(r.dtype), new_dtype=str(new.dtype), ref_shape=list(r.shape), new_shape=list(new.shape))
    if r.shape == new.shape:
        neq = int(sum(int((np.asarray(r[s:s + 10_000_000]) != new[s:s + 10_000_000]).sum())
                      for s in range(0, len(new), 10_000_000)))
        d.update(differing_rows=neq, equal_values=neq == 0)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pop', required=True); ap.add_argument('--knowledge', default=None)
    ap.add_argument('--lotus', default=None, help='LOTUS 260413_frozen_metadata.csv.gz (raw mode, with --npatlas)')
    ap.add_argument('--npatlas', default=None, help='NPAtlas_download.tsv v2024_09 (raw mode)')
    ap.add_argument('--pool_meta', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--ref', default=None); ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); ref = a.ref or a.pop
    assert a.knowledge or (a.lotus and a.npatlas), 'give --knowledge, or --lotus and --npatlas'
    keys, inputs = {}, dict(pool_meta=a.pool_meta)
    T, kres = None, None
    if a.lotus and a.npatlas:
        T = knowledge_from_raw(a.lotus, a.npatlas); inputs.update(lotus=a.lotus, npatlas=a.npatlas)
        if a.knowledge:
            kres = compare_knowledge(T, a.knowledge)
    if a.knowledge:
        inputs['knowledge'] = a.knowledge
    for prefix in ('pc', 'delta_pc', 'growth_pc'):
        ip = os.path.join(a.pop, f'{prefix}_ik14.npy'); inputs[f'{prefix}_ik14'] = ip
        cp = os.path.join(a.pop, f'{prefix}_cid.npy') if prefix == 'pc' else None
        if cp:
            inputs['pc_cid'] = cp
        keys[prefix] = (np.load(ip, allow_pickle=False), np.load(cp, mmap_mode='r', allow_pickle=False) if cp else None)
    out, stats = build(a.knowledge, a.pool_meta, keys, a.workers, T=T)
    outputs, result = {}, dict(stats=stats, compare={}, mode='raw' if T is not None else 'knowledge-table')
    if kres is not None:
        result['knowledge_table_vs_raw'] = kres; print('knowledge table vs raw', kres, flush=True)
    for name, arr in out.items():
        p = os.path.join(a.out, name + '.npy'); np.save(p, arr); outputs[name] = p
        rp = os.path.join(ref, name + '.npy'); c = compare(arr, rp)
        if c is not None:
            c['byte_identical'] = _build.sha256(rp) == _build.sha256(p); result['compare'][name] = c
            inputs['ref_' + name] = rp
    _build.write_build(a.out, __file__, vars(a), inputs, outputs, result, t0)
    for k, v in result['compare'].items():
        print(k, v, flush=True)


if __name__ == '__main__':
    main()
