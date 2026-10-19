"""Ranker rows: C0 (fold-0 hold-out molecules, class-1 / class-2 / answer-removed views) and the C1a seen chain (--mode seen).

Recipe (reconstruction of the fold-safe ranker of reviews/fsranker-2026-10-06.md, rankbank-2026-10-06.md recipe `j`,
ranker-2026-10-02.md section 3, fsranker2 / fsranker3, train/joint/bench_build.py views c1 / c2J / dropJ):

* molecules: structures of folds `hold` and `np` of dmitriigluzdov/casmi26-fold-safe-fpnet/split.parquet (never seen by
  fpnet_fold0.pt), one structure per metric key, seeded draw of --n_mol (fold `np` first: enveda-np-examples, the test's
  instrument);
* query (== scratch/ranker/sample_holdout.py as documented, with the test's spectra-per-molecule profile of
  reviews/lowobs-2026-10-09.md): one query library per molecule (a library with timsTOF rows first, else a seeded random
  library), the ten test adducts, base peak >= 1000 counts or unknown, |precursor error| <= 10 ppm, k = min(available,
  Geometric(1 / 3.75), 16) spectra (mean about 3.7, median 3, 1..16 as the data page states), raw peaks of train.parquet;
* views (library masked by METRIC key with E.run(exclude=...), as the engine's own simulation interface):
    c1    class-1-like: only the query library's spectra of the answer key are hidden (structure has spectra elsewhere;
          molecules whose key has spectra in the query library only get no c1 list);
    c2    class-2-like: every spectrum of the answer key is hidden; the answer is a pool row without spectrum;
    drop  answer removed: c2 mask and the answer's pool row dropped (drop_pid); the answer can only come back as a
          joined PubChem row or a generated row;
* PubChem join exactly as nb/04 + nb/06 run it in C0 (PC_NET 'fold0', PC_JOIN_N 100, PC_JOIN_MAX_LIB 0.7, order 'first'):
  the deep list of probe_core2 (PC_N1 5000, 10 ppm, keys outside the pool) with the fold-0 network's logits, joined
  when pc_join.library_max of the view is below 0.7; in the drop view the answer's key is not a pool key any more, so it
  may be listed (one probe pass with depth K+1 gives both lists exactly);
* features: the OurRanker matrix of fs_pass.fs_score (order_free_join ranks, x__ / family / e__ / j__), stored for the
  whole universe (all 94 engine features); fit_ranker.py picks the model's columns. Label: candidate key == the answer's
  metric key (casmi.chem.score_key of the answer SMILES, RDKit 2026.03.3; C.key is the same function for every row).

    python clean/ranker_rows.py --data <root> --out <dir> --n_mol 4000 --shard 0 --n_shards 2 --workers 4
Outputs per shard: rows_s<i>.parquet (one row per candidate), lists_s<i>.parquet (one row per list), meta_s<i>.json.
Parity with inference: tests/test_ranker_rows.py (feature_matrix == the matrix OurRanker.score builds through
fs_pass.fs_score on a synthetic molecule).

--mode seen (scratch/c0/CONTRACT_C1A.md, seen chain): rows of the ranker that scores lists with lib_max >= SEEN_GATE in the
notebook (CFG SEEN_NET / SEEN_RANKER_DS), i.e. the test's class-1 molecules, whose structure has public spectra and so was
seen by the all-data FPNet:
* --fp_ckpt = the all-data net (fpnet_own_all.pt): engine bank and the three model_views slots, as cell 05 swaps it in;
* molecules: train structures of every fold (split.parquet only labels them; structures outside it are fold `train`), one
  per metric key, whose key has spectra in >= 2 libraries: the c1 view hides the query library's spectra of the key and
  must leave spectra of it elsewhere (a key with >= 2 spectra in ONE library has none left under that mask, so it has no
  class-1 view and is not drawn); seeded draw of --n_mol, fold `np` first as in C0, the query as in C0;
* views: c1 only (--views c1);
* PubChem join unchanged: probed and joined when the view's library_max is below 0.7, with --pc_ckpt (fpnet_fold0.pt = the
  notebook's PC_NET 'fold0' list of cell 04, not the all-data net). In the notebook the join gate is the same bank-free
  library_max as the seen gate, so with SEEN_GATE >= PC_JOIN_MAX_LIB a list served by the seen chain is never joined; c1 lists
  below 0.7 still get rows (with j__ features), they are what the seen ranker would see if SEEN_GATE were lowered below
  0.7, and fit_ranker reports them as regime c1J apart from c1N (the served regime). Usually most c1 lists are >= 0.7.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_ADDUCTS = ('[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-')
VIEWS = ('c1', 'c2', 'drop')
MODES = ('c0', 'seen')
JOIN_N, JOIN_MAX_LIB, JOIN_PPM = 100, 0.7, 30e-6        # v59a / C0: PC_JOIN_N, PC_JOIN_MAX_LIB; nb/06's mass guard
PC_K, PC_N1, PC_PPM, PC_MAX_SPEC = 100, 5000, 10.0, 16  # nb/04: CASMI_PC_K = max(25, PC_JOIN_N), PC_N1, PC_PPM; pc_runner spectra[:16]
EFEATS = ['fg_size', 'fg_share', 'fz_fg_gap', 'fz_fg_z', 'fz_fg_rank', 'fz_fg_margin', 'lib_fg_max', 'n_lib_hit', 'n_lib_hit_fg', 'lib_margin']
SPEC_MEAN, SPEC_MAX = 3.75, 16                          # k ~ Geometric(1 / 3.75) on 1, 2, ... capped at 16: median 3
MIN_BPI, MAX_PPM_ERR = 1000.0, 10.0


# ------------------------------------------------------------------------------------------------ features (pure)
def universe(names_x: Sequence[str], names_f: Sequence[str]) -> List[str]:
    """Every column a ranker can be fitted on, in a fixed order: x__ (all engine features), families, e__, j__."""
    import ranker_infer
    return ['x__' + n for n in names_x] + list(names_f) + ['e__' + n for n in EFEATS] + ['j__' + n for n in ranker_infer.JFEATS]


def feature_matrix(formulas, X, F, names_x, names_f, inj=None, pcrank=None, columns: Optional[Sequence[str]] = None) -> np.ndarray:
    """One list's features exactly as fs_pass.fs_score hands them to the boosters: rank features order-free with joined rows
    last among ties (pc_join.order_free_join), then OurRanker.matrix in the order of `columns` (default: universe)."""
    import pc_join
    import ranker_infer
    names_x = list(names_x); names_f = list(names_f)
    cols = list(columns) if columns is not None else universe(names_x, names_f)
    Xo = pc_join.order_free_join(X, names_x, inj)
    return ranker_infer.OurRanker(cols, []).matrix(formulas, X, F, names_x, names_f, inj=inj, pcrank=pcrank, Xo=Xo)


def join_arrays(n: int, injected: Sequence[dict]):
    """inj / pcrank of one list from pc_join.injected_info (joined rows are the last rows), as nb/06 builds them."""
    inj = np.zeros(n, bool); pcr = np.full(n, -1, np.int64)
    if injected:
        inj[n - len(injected):] = True; pcr[n - len(injected):] = [d['pc_rank'] for d in injected]
    return inj, pcr


def split_pc(smiles: Sequence[str], fz: Sequence[float], keys: Sequence[str], answer_key: str, k: int = PC_K):
    """The probe's list with the answer's key allowed (depth k + 1) -> (standard list, answer-removed list), each a dict
    pc / pc_fz / pc_keys of depth <= k: the standard list is the same walk with the answer's key skipped as a pool key."""
    drop = dict(pc=list(smiles[:k]), pc_fz=list(fz[:k]), pc_keys=list(keys[:k]))
    keep = [i for i, kk in enumerate(keys) if kk != answer_key][:k]
    std = dict(pc=[smiles[i] for i in keep], pc_fz=[fz[i] for i in keep], pc_keys=[keys[i] for i in keep])
    return std, drop


def query_spectra(sub) -> List[dict]:
    """== nb/06_base_lists.py: one dict per spectrum row of a test-format frame."""
    spectra = []
    for r in sub.itertuples():
        ce = r.collision_energy_ev
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                            mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                            prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                            ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
    return spectra


# ------------------------------------------------------------------------------------------------ sampling
def n_spectra(rng) -> int:
    return int(min(SPEC_MAX, rng.geometric(1.0 / SPEC_MEAN)))


def sample(split_path: str, structs_path: str, spec_meta, train_lib: np.ndarray, train_instr: np.ndarray, n_mol: int, seed: int,
           folds: Sequence[str] = ('np', 'hold'), mode: str = 'c0', seen_folds: Optional[Sequence[str]] = None):
    """Molecules and query rows (train.parquet row indices == Library spectrum indices). Deterministic in (seed, inputs).
    spec_meta: the Library's spec_meta (sid, adduct, base_peak_intensity, precursor_error_ppm, nm, lib);
    train_lib / train_instr: ingest_lib / instrument_type per train row (strings).
    mode 'seen': every train structure (`folds` is not used: fold `np` first, then `hold` and the structures outside the
    split, labelled `train`, in one seeded draw) whose key has spectra in >= 2 libraries; molecule ids s_<sid>.
    seen_folds (seen mode only) keeps the structures of these folds ('train' = outside the split = seen by fpnet_fold0)."""
    import pandas as pd
    assert mode in MODES, mode
    sp = pd.read_parquet(split_path)
    st = pd.read_parquet(structs_path, columns=['sid', 'key', 'smiles', 'formula'])
    if mode == 'seen':
        sp = st.merge(sp[['sid', 'fold']], on='sid', how='left').assign(fold=lambda d: d.fold.fillna('train'))
        if seen_folds:
            sp = sp[sp.fold.isin(list(seen_folds))]
        folds = ('np', 'rest')
    else:
        sp = sp[sp.fold.isin(folds)].merge(st, on='sid', suffixes=('_split', ''))
    ok = (spec_meta.adduct.isin(TEST_ADDUCTS).values
          & ~(spec_meta.base_peak_intensity.values < MIN_BPI)
          & ~(np.abs(spec_meta.precursor_error_ppm.values) > MAX_PPM_ERR)
          & np.isfinite(spec_meta.nm.values) & (spec_meta.sid.values >= 0))
    sid_all = spec_meta.sid.values
    elig = np.flatnonzero(ok)
    by_sid: Dict[int, np.ndarray] = {}
    order = np.argsort(sid_all[elig], kind='mergesort'); es = elig[order]; ss = sid_all[es]
    cut = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1], True])
    for a, b in zip(cut[:-1], cut[1:]):
        by_sid[int(ss[a])] = es[a:b]
    has = sid_all >= 0
    kl = pd.DataFrame(dict(key=st.set_index('sid').key.reindex(sid_all[has]).values, lib=spec_meta.lib.values[has].astype(int)))
    libs_of_key = kl.drop_duplicates().groupby('key').lib.agg(set).to_dict()
    if mode == 'seen':
        sp = sp[[len(libs_of_key.get(k, ())) >= 2 for k in sp.key]]
    grp = sp.fold.where(sp.fold == 'np', 'rest') if mode == 'seen' else sp.fold
    sp = sp[sp.sid.isin(list(by_sid))].assign(_g=grp, _f=lambda d: d._g.map({f: i for i, f in enumerate(folds)}))
    sp = sp.sort_values(['_f', 'sid']).drop_duplicates('key', keep='first')
    rng0 = np.random.default_rng(seed)
    parts = []
    for f in folds:
        s = sp[sp._g == f]
        parts.append(s.iloc[rng0.permutation(len(s))])
    sp = pd.concat(parts).head(n_mol).reset_index(drop=True)
    prefix = 's_' if mode == 'seen' else 'f0_'
    out = []
    for r in sp.itertuples():
        rng = np.random.default_rng([seed, int(r.sid)])
        rows = by_sid[int(r.sid)]
        libs = sorted(set(train_lib[rows]))
        tims = sorted({l for l, ins in zip(train_lib[rows], train_instr[rows]) if 'timstof' in str(ins).lower()})
        qlib = tims[rng.integers(len(tims))] if tims else libs[rng.integers(len(libs))]
        cand = rows[train_lib[rows] == qlib]
        k = min(len(cand), n_spectra(rng))
        q = np.sort(rng.choice(cand, size=k, replace=False))
        lib_ix = int(spec_meta.lib.values[q[0]])
        out.append(dict(mol=f'{prefix}{int(r.sid)}', sid=int(r.sid), fold=r.fold, key=r.key, smiles=r.smiles, formula=r.formula, query_lib=qlib,
                        query_lib_ix=lib_ix, rows=q.tolist(), c1_ok=bool(libs_of_key.get(r.key, set()) - {lib_ix})))
    return pd.DataFrame(out)


def read_rows(train_parquet: str, rows: np.ndarray):
    """Test-format columns of the given train.parquet rows (in the order of `rows`)."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    cols = ['ms2_mzs', 'ms2_normalized_intensities', 'base_peak_intensity', 'adduct', 'ionization_mode', 'instrument_type',
            'precursor_mz', 'collision_energy_orig', 'collision_energy_ev', 'collision_energy_orig_units']
    pf = pq.ParquetFile(train_parquet)
    want = np.sort(np.unique(np.asarray(rows, np.int64)))
    tabs, base = [], 0
    for rg in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        a, b = np.searchsorted(want, [base, base + n])
        if b > a:
            t = pf.read_row_group(rg, columns=cols)
            tabs.append(t.take(pa.array(want[a:b] - base)).to_pandas().assign(_row=want[a:b]))
        base += n
    df = pd.concat(tabs, ignore_index=True).set_index('_row')
    return df.loc[np.asarray(rows, np.int64)].reset_index()


# ------------------------------------------------------------------------------------------------ engine side
class Worker:
    """Per-process state (one per spawned worker): engine objects, key masks; probe_core2 keeps its own tier state.
    PCB: the bank of the PubChem probe (E.bank in C0; fpnet_fold0 = PC_NET 'fold0' in seen mode, --pc_ckpt)."""
    E = V = L = P = PCB = None
    spec_code = None; key_code: Dict[str, int] = {}

    @classmethod
    def setup_masks(cls, L):
        import pandas as pd
        sk = np.where(L.sid >= 0, L.struct_key[np.maximum(L.sid, 0)], None)
        codes, uniq = pd.factorize(pd.Series(sk, dtype=object))
        cls.spec_code = codes.astype(np.int32); cls.key_code = {k: i for i, k in enumerate(uniq)}

    @classmethod
    def mask(cls, key: str, lib: Optional[int] = None) -> np.ndarray:
        c = cls.key_code.get(key, -2)
        m = cls.spec_code == c
        if lib is not None:
            m &= cls.L.lib == lib
        return m


def pc_lists(spectra, target: float, answer_key: str):
    """(standard, answer-removed) PubChem lists of one molecule: probe_core2 with the PubChem bank (fpnet_fold0: the engine bank
    in C0, --pc_ckpt in seen mode) as nb/04's pc_runner runs it, one walk at depth K + 1 with the answer's key allowed."""
    import probe_core2 as pc
    z = pc.molecule_logits(Worker.PCB, spectra[:PC_MAX_SPEC])
    if z is None:
        return dict(pc=[], pc_fz=[], pc_keys=[]), dict(pc=[], pc_fz=[], pc_keys=[])
    pk = pc._W['pool_keys']; had = answer_key in pk
    pk.discard(answer_key); K0 = pc.K; pc.K = PC_K + 1
    try:
        _, smis, fzs, keys, _d = pc.probe_one(('m', float(target), z))
    finally:
        pc.K = K0
        if had:
            pk.add(answer_key)
    return split_pc(smis, fzs, keys, answer_key)


def run_view(spectra, target: float, pcl: dict, exclude: np.ndarray, drop_pid: int, lib0: float):
    """One engine pass as nb/06 makes it in C0: joined rows when the view's library_max (lib0, pc_join.library_max) is below
    0.7, the first 100 of the PubChem list, V.run."""
    import pc_join
    from casmi import chem, frag as fragmod
    E, V, P = Worker.E, Worker.V, Worker.P
    recs = []
    if pcl.get('pc') and lib0 < JOIN_MAX_LIB:
        ix = pc_join.select_injection(pcl, JOIN_N)
        recs = pc_join.build_records([pcl['pc'][i] for i in ix], [pcl['pc_keys'][i] for i in ix], chem, fragmod, P.bits,
                                     fz=[pcl['pc_fz'][i] for i in ix])
        recs = [r for r in recs if abs(r['mass'] - target) <= target * JOIN_PPM]
    pc_join.set_injection(E, recs)
    try:
        C, X, F, names, info = V.run(spectra, target, exclude=exclude, drop_pid=drop_pid)
        inj, pcr = join_arrays(len(C.pid), pc_join.injected_info(E))
    finally:
        pc_join.set_injection(E, [])
    return C, X, F, names, info, inj, pcr, lib0


def molecule(task):
    """All views of one molecule -> (list records, row blocks). Never raises: an error becomes a list record with `error`."""
    from casmi.engine import FEATURES
    m, sub = task
    t0 = time.time(); lists, blocks = [], []
    try:
        spectra = query_spectra(sub)
        from casmi import chem
        nm = chem.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.values)
        target = float(np.median(nm[np.isfinite(nm)]))
        pid = Worker.P.key2pid.get(m['key'], -1)
        views = [v for v in m['views'] if v != 'drop' or pid >= 0]      # drop: the answer must be a pool row to be removed
        import pc_join
        setup = {}
        for view in views:
            ex = Worker.mask(m['key'], m['query_lib_ix']) if view == 'c1' else Worker.mask(m['key'])
            dp = int(pid) if view == 'drop' else -1
            setup[view] = (ex, dp, pc_join.library_max(Worker.E, spectra, target, exclude=ex, drop_pid=dp))
        t_pc = time.time(); std = drop = dict(pc=[], pc_fz=[], pc_keys=[])
        if any(s[2] < JOIN_MAX_LIB for s in setup.values()):         # the probe only where a view joins
            std, drop = pc_lists(spectra, target, m['key'])
        t_pc = time.time() - t_pc
        for view in views:
            t1 = time.time()
            ex, dp, lib0 = setup[view]
            pcl = drop if view == 'drop' else std
            C, X, F, names, info, inj, pcr, lib0 = run_view(spectra, target, pcl, ex, dp, lib0)
            n = len(C.pid)
            rec = dict(list_id=f"{m['mol']}|{view}", mol=m['mol'], view=view, n_cand=n, n_inj=int(inj.sum()), lib_max=float(info.get('lib_max', 0.0)),
                       lib_gate=float(lib0), joined=bool(inj.any()), n_pc=len(pcl.get('pc') or []), has_answer=False, answer_inj=False,
                       answer_in_pc=m['key'] in (pcl.get('pc_keys') or []), pc_secs=t_pc, secs=0.0, error='')
            if n:
                y = np.array([k == m['key'] for k in C.key], bool)
                M = feature_matrix(C.formula, X, F, list(FEATURES), list(names), inj, pcr)
                rec.update(has_answer=bool(y.any()), answer_inj=bool((y & inj).any()))
                blocks.append(dict(list_id=rec['list_id'], names=universe(list(FEATURES), list(names)), M=M, y=y, inj=inj,
                                   pid=np.where(inj, -2, np.asarray(C.pid, np.int64)), key=list(C.key)))
            rec['secs'] = time.time() - t1
            lists.append(rec)
    except Exception as e:                                   # one molecule never stops a shard; counted in meta
        lists.append(dict(list_id=f"{m['mol']}|error", mol=m['mol'], view='error', error=repr(e)[:300]))
    for r in lists:
        r['mol_secs'] = time.time() - t0
    return m['mol'], lists, blocks


def init_worker(cfg: dict):
    """Everything one process needs: the clean engine (bank and views = fp_ckpt), the join installed as nb/05 installs it,
    key masks, the PubChem probe on the tier with the engine bank or, given cfg['pc_ckpt'] (seen mode), its own bank of that
    checkpoint. Each worker builds its own engine (spawned, not forked: torch / numba state is not inherited)."""
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ.setdefault(k, str(cfg['threads']))
    for p in (cfg['embed'], os.path.join(cfg['embed'], 'pc')):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ['CASMI_PC_N1'] = str(PC_N1); os.environ['CASMI_PC_PPM'] = str(PC_PPM); os.environ['CASMI_PC_K'] = str(PC_K)
    import torch
    torch.set_num_threads(cfg['threads'])
    import clean_guard
    import clean_engine
    import pc_join
    clean_guard.install(cfg['deny'])
    E, V, L, P = clean_engine.build(cfg['v4code'], os.path.dirname(cfg['v4code']), cfg['pool_dir'], cfg['work'], cfg['comp'], cfg['fp_ckpt'],
                                    res_dir=cfg['res_dir'], device='cpu')
    pc_join.install(E, V, 'first')                                  # == nb/05 with PC_JOIN_N > 0 (PC_JOIN_ORDER 'first')
    Worker.E, Worker.V, Worker.L, Worker.P = E, V, L, P
    if cfg.get('pc_ckpt'):
        from casmi import fpnet
        Worker.PCB = fpnet.ModelBank([cfg['pc_ckpt']], device='cpu')
    else:
        Worker.PCB = E.bank
    Worker.setup_masks(L)
    import probe_core2 as pc
    pc.init_worker(cfg['pc_dir'], os.path.join(cfg['work'], 'fp_bits.npy'), os.path.join(cfg['work'], 'pool_meta.parquet'), None)
    return E._clean


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_shard(out: str, shard: int, lists: List[dict], blocks: List[dict], meta: dict):
    import pandas as pd
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(lists).to_parquet(os.path.join(out, f'lists_s{shard:03d}.parquet'), index=False)
    if blocks:
        names = blocks[0]['names']
        assert all(b['names'] == names for b in blocks), 'family feature names differ between lists'
        M = np.concatenate([b['M'] for b in blocks]).astype(np.float32)
        df = pd.DataFrame(M, columns=names)
        df.insert(0, 'list_id', np.concatenate([[b['list_id']] * len(b['y']) for b in blocks]))
        df.insert(1, 'label', np.concatenate([b['y'] for b in blocks]).astype(np.int8))
        df.insert(2, 'inj', np.concatenate([b['inj'] for b in blocks]))
        df.insert(3, 'pid', np.concatenate([b['pid'] for b in blocks]))
        df.insert(4, 'key', np.concatenate([b['key'] for b in blocks]).astype(object))
        df.to_parquet(os.path.join(out, f'rows_s{shard:03d}.parquet'), index=False)
    json.dump(meta, open(os.path.join(out, f'meta_s{shard:03d}.json'), 'w'), indent=1, default=str)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--v4code', required=True); ap.add_argument('--pool_dir', required=True); ap.add_argument('--work', required=True)
    ap.add_argument('--train', required=True, help='train.parquet')
    ap.add_argument('--fp_ckpt', required=True, help='engine bank + model_views (C0: fpnet_fold0.pt; seen: the all-data net)')
    ap.add_argument('--mode', default='c0', choices=MODES, help="c0 = fold-0 hold-out rows; seen = class-1 rows of every fold for the seen chain")
    ap.add_argument('--pc_ckpt', default=None, help='network of the PubChem probe; None = the engine bank (C0). Seen mode: fpnet_fold0.pt')
    ap.add_argument('--split', required=True, help='split.parquet of casmi26-fold-safe-fpnet'); ap.add_argument('--res_dir', default=None)
    ap.add_argument('--pc_dir', required=True, help='PubChem tier folder (pc_mass / pc_off / pc_smiles .npy)')
    ap.add_argument('--embed', default=os.path.join(SOL, 'nb', 'embed'), help='folder of clean_engine, clean_guard, pc_join, ranker_infer, pc/')
    ap.add_argument('--out', required=True); ap.add_argument('--n_mol', type=int, default=4000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--n_shards', type=int, default=1)
    ap.add_argument('--views', default=None, help=f"comma-separated subset of {','.join(VIEWS)}; None = all (C0) / c1 (seen)")
    ap.add_argument('--folds', default='np,hold')
    ap.add_argument('--seen_folds', default=None, help="seen mode: keep only structures of these folds ('train' = seen by fpnet_fold0)")
    ap.add_argument('--workers', type=int, default=1); ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0, help='first N molecules of the shard only (smoke)')
    ap.add_argument('--max_hours', type=float, default=10.0, help='no new molecule after this wall time; outputs are written')
    ap.add_argument('--targets', default=None, help='write the shard molecules\' target masses to this file and stop (local tier stand-in)')
    a = ap.parse_args(argv)
    T0 = time.time()
    for p in (a.embed, os.path.join(a.embed, 'pc'), a.v4code):
        if p not in sys.path:
            sys.path.insert(0, p)
    import pandas as pd
    import pyarrow.parquet as pq
    import clean_guard
    import clean_engine
    deny = [os.path.join(a.v4code, 'fe_v4', 'res')] if a.res_dir else []
    clean_guard.install(deny)
    clean_engine.link_pool(a.pool_dir, a.work)
    if not os.path.exists(os.path.join(a.work, 'spec_meta.parquet')):   # once, before the workers (== nb/05)
        from casmi.build import build_spec_cache
        build_spec_cache(a.train, a.work)
    from casmi import chem
    tl = pq.read_table(a.train, columns=['ingest_lib', 'instrument_type']).to_pandas()
    spec_meta = pd.read_parquet(os.path.join(a.work, 'spec_meta.parquet')); n_lib = len(spec_meta)
    S = sample(a.split, os.path.join(a.work, 'train_structs.parquet'), spec_meta, tl.ingest_lib.values.astype(object),
               tl.instrument_type.values.astype(object), a.n_mol, a.seed, tuple(a.folds.split(',')), mode=a.mode,
               seen_folds=tuple(a.seen_folds.split(',')) if a.seen_folds else None)
    del tl, spec_meta
    S['key_check'] = [chem.score_key(s) for s in S.smiles]
    n_keybad = int((S.key_check != S.key).sum())
    S = S[S.key_check == S.key].reset_index(drop=True)            # label key == the metric's key of the answer SMILES
    mine = S.iloc[a.shard::a.n_shards].reset_index(drop=True)
    if a.limit:
        mine = mine.head(a.limit)
    views = [v for v in (a.views or ('c1' if a.mode == 'seen' else ','.join(VIEWS))).split(',') if v]
    assert set(views) <= set(VIEWS), views
    assert a.mode != 'seen' or views == ['c1'], f'seen mode builds class-1 lists only, got {views}'
    Q = read_rows(a.train, np.concatenate([np.asarray(r, np.int64) for r in mine.rows]) if len(mine) else np.zeros(0, np.int64))
    tasks, pos = [], 0
    for m in mine.to_dict('records'):
        k = len(m['rows']); sub = Q.iloc[pos:pos + k]; pos += k
        m['views'] = [v for v in views if v != 'c1' or m['c1_ok']]
        tasks.append((m, sub))
    print(f'shard {a.shard}/{a.n_shards}: {len(mine)} of {len(S)} molecules, views {views}, sample {time.time()-T0:.0f}s', flush=True)
    if a.targets:
        with open(a.targets, 'w') as fh:
            for _, sub in tasks:
                nm = chem.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.values)
                fh.write(f'{float(np.median(nm[np.isfinite(nm)])):.6f}\n')
        return None
    cfg = dict(v4code=a.v4code, pool_dir=a.pool_dir, work=a.work, comp=os.path.dirname(a.train), fp_ckpt=a.fp_ckpt, res_dir=a.res_dir,
               embed=a.embed, pc_dir=a.pc_dir, threads=a.threads, deny=deny, pc_ckpt=a.pc_ckpt)
    lists, blocks, done, t_run, restarts = [], [], set(), time.time(), 0
    deadline = T0 + a.max_hours * 3600

    def consume(res):
        mol, l, b = res; lists.extend(l); blocks.extend(b); done.add(mol)
        if len(done) % 25 == 0 or len(done) == len(tasks):
            el = time.time() - t_run
            print(f'  {len(done)}/{len(tasks)} molecules, {sum(len(x["y"]) for x in blocks)} rows, {el/len(done):.1f}s/mol wall, '
                  f'{(time.time()-T0)/3600:.2f} h', flush=True)
    if a.workers <= 1:
        init_worker(cfg)
        for t in tasks:
            if time.time() > deadline:
                break
            consume(molecule(t))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from concurrent.futures.process import BrokenProcessPool
        todo = list(tasks)
        while todo and time.time() < deadline:
            with ProcessPoolExecutor(a.workers, mp_context=mp.get_context('spawn'), initializer=init_worker, initargs=(cfg,),
                                     max_tasks_per_child=200) as ex:
                futs = [ex.submit(molecule, t) for t in todo]
                try:
                    for f in as_completed(futs):
                        consume(f.result())
                        if time.time() > deadline:
                            ex.shutdown(wait=False, cancel_futures=True); break
                except BrokenProcessPool as e:                     # a worker died: the molecules not done get another pool
                    restarts += 1
                    print(f'  worker pool broken ({e!r}); restart {restarts}', flush=True)
            todo = [t for t in todo if t[0]['mol'] not in done]
            if restarts > 3:
                print(f'  giving up after {restarts} broken pools: {len(todo)} molecules not done', flush=True)
                break
    n_done = len(done)
    lists_df = pd.DataFrame(lists)
    res_used = {f: os.path.join(a.res_dir, f) if a.res_dir else os.path.join(a.v4code, 'fe_v4', 'res', f) for f in clean_engine.RES_FAMILIES}
    meta = dict(shard=a.shard, n_shards=a.n_shards, n_mol_total=len(S), n_mol_shard=len(mine), n_done=n_done, views=views, seed=a.seed,
                mode=a.mode, folds=a.folds, args=vars(a), key_mismatch_split=n_keybad, restarts=restarts,
                engine=dict(families=list(clean_engine.FAMILIES_C0), res=res_used, fp_ckpt=os.path.abspath(a.fp_ckpt), n_spectra=n_lib,
                            pc_ckpt=os.path.abspath(a.pc_ckpt or a.fp_ckpt)),
                sha256=dict(fp_ckpt=sha256(a.fp_ckpt), split=sha256(a.split), **({'pc_ckpt': sha256(a.pc_ckpt)} if a.pc_ckpt else {})),
                join=dict(N=JOIN_N, max_lib=JOIN_MAX_LIB, K=PC_K, N1=PC_N1, ppm=PC_PPM),
                errors=int((lists_df.get('error', pd.Series(dtype=str)).fillna('') != '').sum()) if len(lists_df) else 0,
                blocked=clean_guard.blocked(), secs=time.time() - T0, molecules=mine[['mol', 'sid', 'fold', 'key', 'smiles', 'formula',
                'query_lib', 'c1_ok']].assign(n_spec=[len(r) for r in mine.rows]).to_dict('records'))
    write_shard(a.out, a.shard, lists, blocks, meta)
    print(f'done: {n_done} molecules, {len(lists)} lists, errors {meta["errors"]}, {time.time()-T0:.0f}s', flush=True)
    return meta


if __name__ == '__main__':
    main()
