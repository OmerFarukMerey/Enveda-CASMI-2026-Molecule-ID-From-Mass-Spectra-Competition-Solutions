"""Score isomer panels with GLACIER: predicted spectrum per (candidate, query spectrum), entropy similarity, means.

Usage: python -m fmadapt.score --ckpt PATH --run DIR [--panels-dir DIR] [--panel np_b ...] [--swap] [--device cuda]
                               [--batch-size 32] [--workers 2] [--feat-cache 256] [--chunk-size 10000]
                               [--limit-queries N]
--ckpt is a Lightning checkpoint (official best.ckpt, our last.ckpt / best.ckpt) or the official GLACIER_checkpoint.zip.
Writes per panel <run>/<panel>.scores.parquet (query_id, cand_ikey, score float32 NaN if no covered spectrum, n_spec
int16) and <panel>.spec_scores.parquet (query_id, spec, cand_ikey, sim float32: one row per candidate x covered
spectrum); with --swap the same pair for the spectrum-swap control (<panel>.swap.*). Predictions are cached in
<run>/predictions/part-*.parquet keyed by (smiles, msp_adduct, ce, instrument), one part per finished chunk, so a
rerun on the same run directory only predicts what is missing; <run>/manifest.json records the checkpoint sha256 and
per-panel counts. One run directory belongs to one checkpoint.

Prediction runs in chunks of --chunk-size entries (rounded down to a multiple of --batch-size) taken from the entries
sorted exactly like ms-pred's GraphormerFeatDataset, so batches are the same as in one unchunked pass. A chunk that
fails (e.g. a DataLoader worker killed by host OOM, CUDA OOM) is retried once with workers=0 and batch size 8; every
chunk logs a FMADAPT_SCORE_CHUNK line.

A query spectrum is covered when msp_adduct is set and ce is finite. Candidate score = mean entropy similarity over
the query's covered spectra (spectra whose prediction failed are skipped; n_spec counts the used ones). Swap control:
each query's candidates are scored against the spectra of another query of the same ion mode (derangement, seed 0).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
import zipfile

import numpy as np
import pandas as pd

from fmadapt.constants import GLACIER_ZIP_SHA256, SIM_TOL_DA, SIM_TOL_PPM

PRED_TOP_K = 100          # peaks kept per predicted spectrum after merging equal m/z
RAW_TOP_K = 400           # rows taken from the model (top intensity) before post-processing
MATCH_EPS = 1e-9          # absolute slack on the m/z tolerance (float rounding at exactly 0.01 Da)
FEAT_CACHE = 256          # featurised molecules kept per DataLoader worker (big graphs: ~10 MB each)
CHUNK_SIZE = 10_000      # prediction entries per DataLoader / cache part
RETRY_BATCH_SIZE = 8     # batch size of the single workers=0 retry of a failed chunk
KEY = ('smiles', 'msp_adduct', 'ce', 'instrument')


# ---------------------------------------------------------------------------------------------------- spectra math

def postprocess_prediction(mz, it, top_k: int = PRED_TOP_K):
    """Drop non-positive / non-finite peaks, merge equal m/z by max intensity, keep the top_k most intense, sort by
    m/z, scale to max 1. Returns (mz float64, it float32)."""
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    keep = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[keep], it[keep]
    if not len(mz):
        return np.empty(0, np.float64), np.empty(0, np.float32)
    uniq, inv = np.unique(mz, return_inverse=True)
    merged = np.zeros(len(uniq), np.float64)
    np.maximum.at(merged, inv, it)
    if len(uniq) > top_k:
        top = np.argsort(-merged, kind='stable')[:top_k]
        top.sort()
        uniq, merged = uniq[top], merged[top]
    return uniq, (merged / merged.max()).astype(np.float32)


def weighted_probabilities(it):
    """Li et al. 2021 entropy weighting: p = it / sum; if spectral entropy S < 3, p <- p^(0.25 + 0.25 S), renormed."""
    p = np.asarray(it, dtype=np.float64)
    p = p / p.sum()
    s = float(-(p * np.log(p)).sum())
    if s < 3.0:
        p = p ** (0.25 + 0.25 * s)
        p = p / p.sum()
    return p


def match_peaks(mz_a, mz_b, tol_da: float = SIM_TOL_DA, tol_ppm: float = SIM_TOL_PPM, wa=None, wb=None):
    """One-to-one peak matching: pairs with |dm| <= max(tol_da, tol_ppm * max(mz) * 1e-6), assigned greedily by
    descending wa*wb (default 1), then ascending |dm|. Returns (index_a, index_b) arrays."""
    mz_a = np.asarray(mz_a, dtype=np.float64)
    mz_b = np.asarray(mz_b, dtype=np.float64)
    if not len(mz_a) or not len(mz_b):
        return np.empty(0, np.int64), np.empty(0, np.int64)
    d = np.abs(mz_a[:, None] - mz_b[None, :])
    tol = np.maximum(tol_da, tol_ppm * 1e-6 * np.maximum(mz_a[:, None], mz_b[None, :]))
    ia, ib = np.nonzero(d <= tol + MATCH_EPS)
    if not len(ia):
        return ia, ib
    wa = np.ones(len(mz_a)) if wa is None else np.asarray(wa, dtype=np.float64)
    wb = np.ones(len(mz_b)) if wb is None else np.asarray(wb, dtype=np.float64)
    order = np.lexsort((d[ia, ib], -(wa[ia] * wb[ib])))
    used_a, used_b = set(), set()
    out_a, out_b = [], []
    for k in order:
        i, j = int(ia[k]), int(ib[k])
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out_a.append(i)
        out_b.append(j)
    return np.asarray(out_a, np.int64), np.asarray(out_b, np.int64)


def entropy_similarity(mz_a, it_a, mz_b, it_b, tol_da: float = SIM_TOL_DA, tol_ppm: float = SIM_TOL_PPM) -> float:
    """Weighted spectral entropy similarity (Li et al. 2021) in [0, 1]; 0 when either spectrum has no positive peak.

    With weighted probabilities a, b (each summing to 1) and matched pairs (i, j):
    sim = sum_ij [(a_i + b_j) log2(a_i + b_j) - a_i log2 a_i - b_j log2 b_j] / 2 = 1 - (2 S_AB - S_A - S_B) / ln 4.
    """
    mz_a, it_a = np.asarray(mz_a, np.float64), np.asarray(it_a, np.float64)
    mz_b, it_b = np.asarray(mz_b, np.float64), np.asarray(it_b, np.float64)
    ka, kb = it_a > 0, it_b > 0
    mz_a, it_a, mz_b, it_b = mz_a[ka], it_a[ka], mz_b[kb], it_b[kb]
    if not len(mz_a) or not len(mz_b):
        return 0.0
    pa, pb = weighted_probabilities(it_a), weighted_probabilities(it_b)
    ia, ib = match_peaks(mz_a, mz_b, tol_da, tol_ppm, pa, pb)
    if not len(ia):
        return 0.0
    a, b = pa[ia], pb[ib]
    ab = a + b
    sim = float((ab * np.log2(ab) - a * np.log2(a) - b * np.log2(b)).sum() / 2.0)
    return min(1.0, max(0.0, sim))


# ---------------------------------------------------------------------------------------------------- panel logic

def _ce_key(ce) -> float:
    return float(np.float32(ce))


def covered_spectra(queries: pd.DataFrame) -> pd.DataFrame:
    """Query spectra usable for scoring: msp_adduct set and finite ce (ce normalised to float32-representable)."""
    ce = pd.to_numeric(queries['ce'], errors='coerce').astype(np.float64)
    keep = queries['msp_adduct'].notna().to_numpy() & np.isfinite(ce.to_numpy())
    out = queries.loc[keep].copy()
    out['ce'] = [_ce_key(c) for c in out['ce']]
    return out


def query_modes(queries: pd.DataFrame):
    """Ion mode per query_id as a Series, defined as in isoranker.panels: positive (1) when at least half of the
    query's spectra are positive-mode, else negative (0)."""
    n_pos = (queries['mode'] == 1).groupby(queries['query_id'], sort=True).sum()
    n_all = queries.groupby('query_id', sort=True).size()
    return (2 * n_pos >= n_all).astype(np.int8)


def swap_donors(queries: pd.DataFrame, seed: int = 0) -> dict:
    """{query_id: donor query_id}: a derangement within each ion mode. Per mode (ascending), members sorted by
    query_id are shuffled with one rng(seed) and each takes the next one's spectra in that cycle. Queries alone in their
    mode get no donor."""
    modes = query_modes(queries)
    rng = np.random.default_rng(seed)
    donors = {}
    for mode in sorted(modes.unique().tolist()):
        members = sorted(modes.index[modes == mode].tolist())
        if len(members) < 2:
            continue
        perm = [members[i] for i in rng.permutation(len(members))]
        for i, q in enumerate(perm):
            donors[q] = perm[(i + 1) % len(perm)]
    return donors


def scoring_plan(queries: pd.DataFrame, cands: pd.DataFrame, donors: dict | None = None) -> pd.DataFrame:
    """One row per (candidate, covered spectrum used for it): query_id, cand_ikey, smiles, spec, msp_adduct, ce,
    instrument. donors maps query_id -> query whose spectra are used (identity when None; queries missing from a
    given map get no rows)."""
    spectra = covered_spectra(queries)[['query_id', 'spec', 'msp_adduct', 'ce', 'instrument']]
    c = cands[['query_id', 'cand_ikey', 'smiles']].copy()
    if donors is None:
        c['donor'] = c['query_id']
    else:
        c['donor'] = c['query_id'].map(donors)
        c = c[c['donor'].notna()]
    c['donor'] = c['donor'].astype(spectra['query_id'].dtype)
    plan = c.merge(spectra.rename(columns={'query_id': 'donor'}), on='donor', how='inner')
    return plan.drop(columns='donor').reset_index(drop=True)


def needed_keys(plan: pd.DataFrame) -> pd.DataFrame:
    """Unique (smiles, msp_adduct, ce, instrument) prediction keys of a scoring plan."""
    return plan[list(KEY)].drop_duplicates().reset_index(drop=True)


def spectrum_similarities(plan: pd.DataFrame, queries: pd.DataFrame, preds: dict) -> np.ndarray:
    """Similarity per plan row; NaN where the prediction is missing (failed). preds: key tuple -> (mz, it) or None."""
    peaks = {r.spec: (np.asarray(r.mz, np.float64), np.asarray(r.it, np.float64))
             for r in queries[['spec', 'mz', 'it']].itertuples(index=False)}
    out = np.full(len(plan), np.nan, np.float32)
    for k, r in enumerate(plan[['spec', *KEY]].itertuples(index=False, name=None)):
        pred = preds.get(r[1:])
        if pred is None:
            continue
        q_mz, q_it = peaks[r[0]]
        out[k] = entropy_similarity(pred[0], pred[1], q_mz, q_it)
    return out


def aggregate_scores(cands: pd.DataFrame, plan: pd.DataFrame, sims) -> pd.DataFrame:
    """Candidate scores in candidate-table order: mean of non-NaN sims per (query_id, cand_ikey); NaN and n_spec 0
    when there is none."""
    s = plan[['query_id', 'cand_ikey']].copy()
    s['sim'] = np.asarray(sims, np.float64)
    agg = s.groupby(['query_id', 'cand_ikey'], sort=False)['sim'].agg(['mean', 'count']).reset_index()
    out = cands[['query_id', 'cand_ikey']].merge(agg, on=['query_id', 'cand_ikey'], how='left')
    return pd.DataFrame({'query_id': out['query_id'].to_numpy(), 'cand_ikey': out['cand_ikey'].to_numpy(),
                         'score': out['mean'].to_numpy(np.float32),
                         'n_spec': out['count'].fillna(0).to_numpy(np.int16)})


def score_panel(queries: pd.DataFrame, cands: pd.DataFrame, preds: dict, donors: dict | None = None):
    """(scores frame, spec_scores frame) for one panel; donors as in scoring_plan."""
    if cands.duplicated(['query_id', 'cand_ikey']).any():
        raise ValueError('candidates must be unique per (query_id, cand_ikey)')
    plan = scoring_plan(queries, cands, donors)
    sims = spectrum_similarities(plan, queries, preds)
    spec_scores = pd.DataFrame({'query_id': plan['query_id'].to_numpy(), 'spec': plan['spec'].to_numpy(),
                                'cand_ikey': plan['cand_ikey'].to_numpy(), 'sim': sims})
    return aggregate_scores(cands, plan, sims), spec_scores


# ---------------------------------------------------------------------------------------------------- prediction

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_model(ckpt: str):
    """JointModel from a Lightning checkpoint (hyper_parameters + state_dict, loaded strict) or the official zip
    (its best.ckpt); eval mode, on CPU (predict_keys moves it after forking its loader workers)."""
    import torch
    from ms_pred.glacier.joint_model import JointModel  # ty: ignore[unresolved-import]

    if ckpt.endswith('.zip'):
        with zipfile.ZipFile(ckpt) as zf, tempfile.TemporaryDirectory() as tmp:
            member = next(n for n in zf.namelist() if n.endswith('best.ckpt'))
            state = torch.load(zf.extract(member, tmp), map_location='cpu', weights_only=False)
    else:
        state = torch.load(ckpt, map_location='cpu', weights_only=False)
    if 'hyper_parameters' not in state or 'state_dict' not in state:
        raise ValueError(f'{ckpt}: expected a Lightning checkpoint with hyper_parameters and state_dict')
    model = JointModel(**dict(state['hyper_parameters']))
    model.load_state_dict(state['state_dict'], strict=True)
    model.eval()
    model.freeze()
    return model


def model_entries(keys: pd.DataFrame):
    """ms-pred prediction entries for prediction keys via predict_smis_joint.prepare_entry (canonical SMILES, valid
    atoms, <= 100 heavy atoms). Returns (entries, lookup {(group, ce): key tuple}); entry names are pred_<group> where
    a group is one (smiles, msp_adduct, instrument) with all its collision energies."""
    import ms_pred.glacier.predict_smis_joint as psj  # ty: ignore[unresolved-import]

    groups = {}
    for smi, adduct, ce, instr in keys[list(KEY)].itertuples(index=False, name=None):
        groups.setdefault((smi, adduct, instr), set()).add(float(ce))
    entries, lookup = [], {}
    for g, ((smi, adduct, instr), ce_set) in enumerate(sorted(groups.items())):
        ces = sorted(ce_set)
        row = {'smiles': smi, 'ionization': adduct, 'spec': str(g), 'instrument': instr,
               'collision_energies': repr(ces)}
        for e in psj.prepare_entry(row):
            entries.append(e)
            lookup[(f'pred_{g}', float(e[2]))] = (smi, adduct, _ce_key(e[2]), instr)
    return entries, lookup


def sort_entries(entries, n_atoms=None):
    """Entries in GraphormerFeatDataset's batching order: stable sort by (heavy-atom count, canonical SMILES)."""
    if n_atoms is None:
        from rdkit import Chem

        def n_atoms(smi):
            mol = Chem.MolFromSmiles(smi)
            return mol.GetNumAtoms() if mol is not None else 0
    counts = {}
    for e in entries:
        if e[0] not in counts:
            counts[e[0]] = n_atoms(e[0])
    return sorted(entries, key=lambda e: (counts[e[0]], e[0]))


def chunk_bounds(n: int, chunk_size: int, batch_size: int) -> list[tuple[int, int]]:
    """[start, stop) slices covering n entries; every chunk but the last holds a multiple of batch_size entries, so
    batch boundaries match one unchunked pass."""
    size = max(batch_size, chunk_size - chunk_size % batch_size)
    return [(a, min(n, a + size)) for a in range(0, n, size)]


def run_chunks(entries, predict_chunk, chunk_size: int, batch_size: int, workers: int, on_chunk, tag: str = '',
               log=print) -> None:
    """Call predict_chunk(entries_slice, batch_size, workers) -> {key: prediction} per chunk and hand each result to
    on_chunk. A chunk raising RuntimeError is retried once with RETRY_BATCH_SIZE and workers=0; a second failure
    propagates (earlier chunks are already handed over)."""
    bounds = chunk_bounds(len(entries), chunk_size, batch_size)
    for i, (a, b) in enumerate(bounds):
        t0, retried = time.time(), False
        try:
            res = predict_chunk(entries[a:b], batch_size, workers)
        except RuntimeError as e:
            log(f'chunk {i + 1}/{len(bounds)} failed ({type(e).__name__}: {str(e)[:200]}); retrying with workers=0 '
                f'batch_size={RETRY_BATCH_SIZE}')
            retried = True
            res = predict_chunk(entries[a:b], RETRY_BATCH_SIZE, 0)
        on_chunk(res)
        dt = time.time() - t0
        log(f'FMADAPT_SCORE_CHUNK {tag} chunk={i + 1}/{len(bounds)} entries={b - a} done={b}/{len(entries)} '
            f'seconds={dt:.0f} rate={(b - a) / max(dt, 1e-9):.1f}/s retried={retried}')


def predict_keys(model, keys: pd.DataFrame, device: str, on_chunk, batch_size: int = 32, workers: int = 0,
                 feat_cache: int = FEAT_CACHE, chunk_size: int = CHUNK_SIZE, tag: str = '') -> None:
    """Predict the given keys chunk by chunk, handing {key tuple: (mz float64, it float32) | None} dicts to on_chunk
    (first the keys ms-pred cannot featurise, as None). Uses ms-pred's GraphormerFeatDataset / collate_predict and
    predict_inten_frag_batch_sparse (m/z already shifted by the adduct)."""
    import ms_pred.glacier.predict_smis_joint as psj  # ty: ignore[unresolved-import]
    import torch
    from ms_pred.glacier.dataset import TreeProcessor  # ty: ignore[unresolved-import]
    from torch.utils.data import DataLoader

    entries, lookup = model_entries(keys)
    entries = sort_entries(entries)
    covered = set(lookup.values())
    dropped = {tuple(k): None for k in keys[list(KEY)].itertuples(index=False, name=None) if tuple(k) not in covered}
    if dropped:
        on_chunk(dropped)
    if not entries:
        return
    tree_processor = TreeProcessor(pe_embed_k=model.pe_embed_k, root_encode='graphormer',
                                   embed_elem_group=model.embed_elem_group,
                                   multi_hop_max_dist=model.multi_hop_max_dist)

    def predict_chunk(chunk, bs, n_workers):
        dataset = psj.GraphormerFeatDataset(chunk, tree_processor=tree_processor, sort_for_batching=True,
                                            feat_cache_size=feat_cache)
        if n_workers > 0:  # fork: workers inherit the imported stack; they stay CPU-only
            loader = DataLoader(dataset, batch_size=bs, shuffle=False, num_workers=n_workers,
                                collate_fn=psj.collate_predict, multiprocessing_context='fork', prefetch_factor=2,
                                persistent_workers=False, pin_memory=False)
        else:
            loader = DataLoader(dataset, batch_size=bs, shuffle=False, collate_fn=psj.collate_predict)
        it = iter(loader)  # fork the CPU workers before this process first touches CUDA
        model.to(device)
        out = {}
        try:
            with torch.inference_mode():
                for batch in it:
                    batch = psj._batch_to_device(batch, device)
                    res = model.predict_inten_frag_batch_sparse(batch, RAW_TOP_K)
                    for i, (name, ce) in enumerate(zip(batch['pred_names'], batch['ces'])):
                        c = int(res['counts'][i])
                        out[lookup[(name, float(ce))]] = postprocess_prediction(res['masses'][i, :c],
                                                                                res['intens'][i, :c])
        finally:
            del it, loader
            if device.startswith('cuda'):
                torch.cuda.empty_cache()
        return out

    run_chunks(entries, predict_chunk, chunk_size, batch_size, workers, on_chunk, tag)


CACHE_COLUMNS = ['smiles', 'msp_adduct', 'ce', 'instrument', 'ok', 'mz', 'it']


def load_cache(folder: str) -> dict:
    """Prediction cache {key: (mz, it) | None} from <folder>/part-*.parquet (missing folder -> empty)."""
    cache = {}
    for path in sorted(glob.glob(os.path.join(folder, 'part-*.parquet'))):
        df = pd.read_parquet(path)
        cache.update({(smi, adduct, float(ce), instr): (np.asarray(mz, np.float64), np.asarray(it, np.float32))
                      if ok else None
                      for smi, adduct, ce, instr, ok, mz, it in df[CACHE_COLUMNS].itertuples(index=False, name=None)})
    return cache


def save_cache_part(folder: str, preds: dict) -> str:
    """Write preds as the next <folder>/part-NNNNN.parquet (atomic rename); return its path."""
    os.makedirs(folder, exist_ok=True)
    n = len(glob.glob(os.path.join(folder, 'part-*.parquet')))
    rows = [{'smiles': k[0], 'msp_adduct': k[1], 'ce': k[2], 'instrument': k[3], 'ok': v is not None,
             'mz': (v[0] if v is not None else np.empty(0)).tolist(),
             'it': (v[1] if v is not None else np.empty(0)).tolist()} for k, v in preds.items()]
    path = os.path.join(folder, f'part-{n:05d}.parquet')
    pd.DataFrame(rows, columns=CACHE_COLUMNS).to_parquet(path + '.tmp', index=False)
    os.replace(path + '.tmp', path)
    return path


# ---------------------------------------------------------------------------------------------------- CLI

def load_panel(panels_dir: str, panel: str, limit_queries: int | None = None):
    queries = pd.read_parquet(os.path.join(panels_dir, f'{panel}.queries.parquet'))
    cands = pd.read_parquet(os.path.join(panels_dir, f'{panel}.candidates.parquet'))
    if limit_queries:
        keep = sorted(queries['query_id'].unique().tolist())[:limit_queries]
        queries = queries[queries['query_id'].isin(keep)].reset_index(drop=True)
        cands = cands[cands['query_id'].isin(keep)].reset_index(drop=True)
    cands = cands.sort_values(['query_id', 'order'], kind='stable').reset_index(drop=True)
    return queries, cands


def isoranker_evaluate():
    """The isoranker.evaluate module, adding the sibling solutions/isomer-ranker checkout to sys.path when isoranker is
    not importable yet (on Kaggle it sits next to fmadapt under src/)."""
    if importlib.util.find_spec('isoranker') is None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                        'isomer-ranker'))
    return importlib.import_module('isoranker.evaluate')


def quick_mrr(cands: pd.DataFrame, scores: pd.DataFrame, covered_qids) -> tuple[float, float, int]:
    """(MRR@25, random-expected MRR@25, n) over covered queries; for the log only (Gate 1 lives in fmadapt.gate)."""
    evaluate = isoranker_evaluate()
    expected_rr, random_rr = evaluate.expected_rr, evaluate.random_rr

    s = cands[['query_id', 'cand_ikey', 'is_truth']].merge(scores, on=['query_id', 'cand_ikey'], how='left')
    rr, rnd = [], []
    for qid, part in s.groupby('query_id', sort=True):
        if qid not in covered_qids:
            continue
        truth = np.flatnonzero(part['is_truth'].to_numpy())
        if len(truth) != 1:
            continue
        rr.append(expected_rr(part['score'].astype(np.float64).tolist(), int(truth[0])))
        rnd.append(random_rr(len(part)))
    return (float(np.mean(rr)) if rr else math.nan), (float(np.mean(rnd)) if rnd else math.nan), len(rr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--panels-dir')
    ap.add_argument('--panel', action='append', default=[])
    ap.add_argument('--swap', action='store_true')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--feat-cache', type=int, default=FEAT_CACHE, help='featurisation cache entries per worker')
    ap.add_argument('--chunk-size', type=int, default=CHUNK_SIZE)
    ap.add_argument('--limit-queries', type=int)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    if args.panels_dir is None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
        import paths
        args.panels_dir = paths.PANELS
    panels = args.panel or ['np_b', 'holdout_b', 'xinst_a']
    os.makedirs(args.run, exist_ok=True)
    t_start = time.time()
    ckpt_sha = sha256_file(args.ckpt)
    if args.ckpt.endswith('.zip') and ckpt_sha != GLACIER_ZIP_SHA256:
        raise SystemExit(f'{args.ckpt}: sha256 {ckpt_sha} is not the official GLACIER zip {GLACIER_ZIP_SHA256}')
    man_path = os.path.join(args.run, 'manifest.json')
    manifest = {}
    if os.path.exists(man_path):
        with open(man_path) as f:
            manifest = json.load(f)
        if manifest.get('ckpt_sha256') not in (None, ckpt_sha):
            raise SystemExit(f'{args.run} belongs to checkpoint {manifest["ckpt_sha256"]}, not {ckpt_sha}')
    manifest.update({'ckpt': os.path.abspath(args.ckpt), 'ckpt_sha256': ckpt_sha, 'panels_dir': args.panels_dir,
                     'tol_da': SIM_TOL_DA, 'tol_ppm': SIM_TOL_PPM, 'pred_top_k': PRED_TOP_K, 'swap_seed': args.seed})
    manifest.setdefault('panels', {})
    cache_dir = os.path.join(args.run, 'predictions')
    cache = load_cache(cache_dir)
    model = None

    def store(preds):
        cache.update(preds)
        save_cache_part(cache_dir, preds)

    for panel in panels:
        t0 = time.time()
        queries, cands = load_panel(args.panels_dir, panel, args.limit_queries)
        variants = [('', None)] + ([('swap.', swap_donors(queries, args.seed))] if args.swap else [])
        plans = {v: scoring_plan(queries, cands, d) for v, d in variants}
        keys = pd.concat([needed_keys(p) for p in plans.values()]).drop_duplicates()
        missing = keys[[k not in cache for k in keys.itertuples(index=False, name=None)]]
        if len(missing):
            print(f'{panel}: predicting {len(missing)} of {len(keys)} keys on {args.device}', flush=True)
            if model is None:
                model = load_model(args.ckpt)
            predict_keys(model, missing, args.device, store, args.batch_size, args.workers, args.feat_cache,
                         args.chunk_size, tag=f'panel={panel}')
        covered_q = set(covered_spectra(queries)['query_id'].tolist())
        info = {'queries': int(queries['query_id'].nunique()), 'spectra': len(queries),
                'covered_spectra': len(covered_spectra(queries)), 'covered_queries': len(covered_q),
                'candidates': len(cands), 'keys': len(keys),
                'failed_keys': int(sum(cache.get(k) is None for k in keys.itertuples(index=False, name=None)))}
        for variant, donors in variants:
            scores, spec_scores = score_panel(queries, cands, cache, donors)
            scores.to_parquet(os.path.join(args.run, f'{panel}.{variant}scores.parquet'), index=False)
            spec_scores.to_parquet(os.path.join(args.run, f'{panel}.{variant}spec_scores.parquet'), index=False)
            mrr, rnd, n = quick_mrr(cands, scores, covered_q)
            tag = variant.rstrip('.') or 'main'
            info[f'mrr25_{tag}'] = mrr
            info['random_mrr25'] = rnd
            if donors is not None:
                info['swap_without_donor'] = len(covered_q - set(donors))
            print(f'FMADAPT_SCORE panel={panel} variant={tag} n={n} mrr25={mrr:.4f} random={rnd:.4f} '
                  f'ckpt={ckpt_sha[:12]}', flush=True)
        info['seconds'] = round(time.time() - t0, 1)
        manifest['panels'][panel] = info
        with open(man_path, 'w') as f:
            json.dump(manifest, f, indent=2)
    manifest['seconds_total'] = round(time.time() - t_start, 1)
    with open(man_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    return 0


if __name__ == '__main__':
    sys.exit(main())
