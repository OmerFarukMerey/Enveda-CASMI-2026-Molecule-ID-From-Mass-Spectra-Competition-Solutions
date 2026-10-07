"""Training data for the isomer ranker: spectrum-set instances with same-formula hard negatives, batching, panel items
(plus the spectrum-swap control) and spectra.

A spectrum is the tuple (mz float32, it float16, precursor_mz, adduct_idx, mode, instr, ce, ce_n) with `ce` NaN when the
collision energy is unknown. No RDKit import: fingerprints are read precomputed from pool/fp.npy and unpacked in torch.
"""
import hashlib
import os
from collections import Counter
from typing import cast

import numpy as np
import pandas as pd
import torch

from . import panels, rowinfo, spectra, splits
from .constants import ADDUCT_INDEX, FP_BITS, MAX_PEAKS, SEED

ROW_COLUMNS = ['row_index', 'group', 'ikey', 'ingest_lib', 'adduct_idx', 'mode', 'instr', 'ce', 'ce_n', 'precursor_mz']
NEG_SOURCES = ('positives', 'all')
NEG_STRATEGIES = ('uniform', 'similar')
_SHIFTS = torch.arange(7, -1, -1, dtype=torch.uint8)


def unpack_bits(packed):
    """float32 (..., FP_BITS) 0/1 tensor from big-endian packed uint8 (..., FP_BYTES) fingerprints (numpy or torch)."""
    if not torch.is_tensor(packed):
        packed = torch.from_numpy(np.ascontiguousarray(packed, dtype=np.uint8))
    bits = (packed.unsqueeze(-1) >> _SHIFTS.to(packed.device)) & 1
    return bits.flatten(-2)[..., :FP_BITS].float()


def _row_spectra(idx, cols, store):
    return [(*store.get(int(i)), float(cols['precursor_mz'][i]), int(cols['adduct_idx'][i]), int(cols['mode'][i]),
             int(cols['instr'][i]), float(cols['ce'][i]), int(cols['ce_n'][i])) for i in idx]


def spectra_from_rows(row_indices, rows_df, store):
    """Spectrum tuples of train rows (rows_df row i must be row_index i) read from a PeakStore."""
    cols = {c: rows_df[c].to_numpy() for c in ('precursor_mz', 'adduct_idx', 'mode', 'instr', 'ce', 'ce_n')}
    return _row_spectra(row_indices, cols, store)


def spectra_from_raw(records):
    """Spectrum tuples from raw records (test-parquet style dicts); records with an adduct outside TEST_ADDUCTS are skipped."""
    out = []
    for r in records:
        adduct = ADDUCT_INDEX.get(r['adduct'])
        if adduct is None:
            continue
        mz, it = spectra.preprocess(r['mz'], r['it'], r['precursor_mz'])
        ce, ce_n = rowinfo.mean_ce(r.get('collision_energy_ev'))
        instr = rowinfo.instrument_family(r.get('instrument_type'), r.get('ingest_lib') or '')
        out.append((mz, it, float(r['precursor_mz']), adduct, 1 if r['ionization_mode'] == 'positive' else 0,
                    instr, ce, ce_n))
    return out


def spectra_tensors(spectra_lists):
    """Pad a list (one per molecule) of spectrum-tuple lists to [B, S, P] tensors with peak_mask/spec_mask."""
    b = len(spectra_lists)
    s = max(1, max(len(x) for x in spectra_lists))
    p = max(1, min(MAX_PEAKS, max((len(sp[0]) for x in spectra_lists for sp in x), default=1)))
    mz = np.zeros((b, s, p), np.float32)
    it = np.zeros((b, s, p), np.float32)
    peak_mask = np.zeros((b, s, p), bool)
    spec_mask = np.zeros((b, s), bool)
    scalars = np.zeros((5, b, s), np.float64)  # precursor, adduct, mode, instr, ce
    ce_missing = np.zeros((b, s), np.float32)
    for i, x in enumerate(spectra_lists):
        for j, (smz, sit, prec, adduct, mode, instr, ce, _) in enumerate(x):
            n = min(len(smz), p)
            mz[i, j, :n] = smz[:n]
            it[i, j, :n] = sit[:n]
            peak_mask[i, j, :n] = True
            spec_mask[i, j] = True
            missing = not np.isfinite(ce)
            scalars[:, i, j] = (prec, adduct, mode, instr, 0.0 if missing else ce)
            ce_missing[i, j] = float(missing)
    return {
        'mz': torch.from_numpy(mz), 'it': torch.from_numpy(it), 'peak_mask': torch.from_numpy(peak_mask),
        'spec_mask': torch.from_numpy(spec_mask), 'precursor': torch.from_numpy(scalars[0].astype(np.float32)),
        'adduct': torch.from_numpy(scalars[1].astype(np.int64)), 'mode': torch.from_numpy(scalars[2].astype(np.int64)),
        'instr': torch.from_numpy(scalars[3].astype(np.int64)), 'ce': torch.from_numpy(scalars[4].astype(np.float32)),
        'ce_missing': torch.from_numpy(ce_missing),
    }


def collate(samples, pool_fp_packed):
    """Batch TrainData samples: padded spectra tensors, pos_fp [B, FP_BITS], neg_fp [B, k_neg, FP_BITS], hard and
    similar [B, k_neg] bool, pos_coconut [B] bool (diagnostics only, never a model input), pos_ikey list."""
    batch = spectra_tensors([s['spectra'] for s in samples])
    pos = np.array([s['pos_row'] for s in samples], dtype=np.int64)
    neg = np.stack([s['neg_rows'] for s in samples])
    batch['pos_fp'] = unpack_bits(pool_fp_packed[pos])
    batch['neg_fp'] = unpack_bits(pool_fp_packed[neg.ravel()].reshape(*neg.shape, -1))
    batch['hard'] = torch.from_numpy(np.stack([s['hard'] for s in samples]))
    batch['similar'] = torch.from_numpy(np.stack([s['similar'] for s in samples]))
    batch['pos_coconut'] = torch.tensor([s['pos_coconut'] for s in samples], dtype=torch.bool)
    batch['pos_ikey'] = [s['pos_ikey'] for s in samples]
    return batch


def panel_items(out_dir, name, limit=None, max_spectra=16):
    """(queries, candidates in (query order, order) order, [(spectra, cand_fp_packed)], truth index) of a panel."""
    queries, cands = panels.load_panel(out_dir, name)
    if limit is not None:
        queries = queries.head(limit)
    qpos = cands['query_id'].map(dict(zip(queries['query_id'], range(len(queries)))))
    cands = cands.assign(_q=qpos)[qpos.notna()].sort_values(['_q', 'order'], kind='stable')
    cands = cands.drop(columns='_q').reset_index(drop=True)
    rows = pd.read_parquet(os.path.join(out_dir, 'rows.parquet'), columns=ROW_COLUMNS)
    store = spectra.PeakStore(os.path.join(out_dir, 'peaks'))
    fp = np.load(os.path.join(out_dir, 'pool', 'fp.npy'), mmap_mode='r')
    by_query = cands.groupby('query_id', sort=False).indices
    items, truths = [], []
    for q, row_indices in zip(queries['query_id'], queries['row_indices']):
        c = cands.iloc[by_query[q]]
        items.append((spectra_from_rows(list(row_indices)[:max_spectra], rows, store),
                      np.asarray(fp[c['pool_row'].to_numpy()])))
        truths.append(int(np.argmax(c['is_truth'].to_numpy())))
    return queries, cands, items, truths


def swap_items(queries, items, panel):
    """Spectrum-swap control items: query i's candidates scored with its panels.swap_partners partner's spectra."""
    partner = panels.swap_partners(queries['query_id'].tolist(), queries['mode'].to_numpy(), panel)
    return [(items[p][0], items[i][1]) for i, p in enumerate(partner)]


def _hash_rank(group, lib, instr):
    return int.from_bytes(hashlib.sha256(f'{SEED}:I:{group}:{lib}:{instr}'.encode()).digest()[:8], 'big')


class TrainData(torch.utils.data.Dataset):
    """Training instances = training rows grouped by (group, ingest_lib, instr), with positives and negatives in the pool.

    neg_source 'positives' (default) restricts negatives to pool rows whose ikey is a training positive, so every
    candidate seen in training is a training-positive structure and "seen vs unseen" carries no label; 'all' draws from
    every negative-eligible pool row.

    neg_strategy 'uniform' (default) draws same-formula negatives uniformly; 'similar' first draws
    round(k_neg * similar_frac) of them from the positive's pool/neighbors.npy list (tools/build_neighbors.py: the most
    Morgan-similar same-formula eligible rows), then fills uniformly as 'uniform' does.

    instance_weights() gives np_weight to instances whose positive is a COCONUT structure (pool `coconut`), 1 to the
    rest. The coconut flag is used only as a sampling weight (and logged), never as a model input.
    """

    def __init__(self, out_dir, max_spectra=8, k_neg=31, seed=SEED, limit_instances=None, neg_source='positives',
                 neg_strategy='uniform', similar_frac=0.5, np_weight=1.0):
        if neg_source not in NEG_SOURCES:
            raise ValueError(f'neg_source must be one of {NEG_SOURCES}, got {neg_source!r}')
        if neg_strategy not in NEG_STRATEGIES:
            raise ValueError(f'neg_strategy must be one of {NEG_STRATEGIES}, got {neg_strategy!r}')
        if not 0.0 <= similar_frac <= 1.0:
            raise ValueError(f'similar_frac must be in [0, 1], got {similar_frac}')
        if not np_weight > 0:
            raise ValueError(f'np_weight must be > 0, got {np_weight}')
        self.out_dir = out_dir
        self.max_spectra, self.k_neg, self.seed, self.epoch = max_spectra, k_neg, seed, 0
        self.neg_source, self.neg_strategy, self.np_weight = neg_source, neg_strategy, float(np_weight)
        self.n_similar = round(k_neg * similar_frac) if neg_strategy == 'similar' else 0
        rows = pd.read_parquet(os.path.join(out_dir, 'rows.parquet'), columns=ROW_COLUMNS)
        if not np.array_equal(rows['row_index'].to_numpy(), np.arange(len(rows))):
            raise ValueError('rows.parquet row_index must be 0..N-1 in order')
        self.cols = {c: rows[c].to_numpy() for c in ROW_COLUMNS[1:]}
        train_rows = np.load(os.path.join(out_dir, 'train_rows.npy'))
        pool = pd.read_parquet(os.path.join(out_dir, 'pool', 'pool.parquet'),
                               columns=['ikey', 'formula', 'exact_mass', 'coconut'])
        split = splits.load_split(os.path.join(out_dir, 'split.json'))
        self._open()
        if len(self.fp) != len(pool):
            raise ValueError(f'fp.npy has {len(self.fp)} rows, pool.parquet {len(pool)}')
        if self.neighbors is not None and (self.neighbors.ndim != 2 or len(self.neighbors) != len(pool)):
            raise ValueError(f'neighbors.npy shape {self.neighbors.shape} does not match {len(pool)} pool rows')

        pool_ikeys = pool['ikey'].to_numpy(dtype=object)
        row_of = {k: i for i, k in enumerate(pool_ikeys)}
        formulas = pool['formula'].to_numpy(dtype=object)
        if len(formulas) > 1 and not (formulas[:-1] <= formulas[1:]).all():
            raise ValueError('pool.parquet must be sorted by formula')
        _, self.formula_code, counts = np.unique(formulas, return_inverse=True, return_counts=True)
        self.formula_end = np.cumsum(counts)
        self.formula_start = self.formula_end - counts
        self.eligible = splits.negative_mask(pool, split)
        if neg_source == 'positives':
            positives = panels.training_positive_ikeys(out_dir)
            self.eligible &= np.fromiter((k in positives for k in pool_ikeys), dtype=bool, count=len(pool_ikeys))
        self.n_eligible = int(self.eligible.sum())

        group, ikey = self.cols['group'], self.cols['ikey']
        group_rows = {}
        for g, k in zip(group.tolist(), ikey.tolist()):
            if isinstance(k, str) and k in row_of:
                group_rows.setdefault(g, set()).add(row_of[k])
        self.group_exclude = {g: np.array(sorted(r), dtype=np.int64) for g, r in group_rows.items()}

        sub = pd.DataFrame({'group': group[train_rows], 'lib': self.cols['ingest_lib'][train_rows],
                            'instr': self.cols['instr'][train_rows]})
        grouped = sub.groupby(['group', 'lib', 'instr']).indices
        instances = sorted((((int(g), str(lib), int(ins)), np.sort(train_rows[idx]))
                            for (g, lib, ins), idx in cast(dict[tuple[int, str, int], np.ndarray], grouped).items()),
                           key=lambda x: x[0])

        self.instances, self.counts = [], Counter(instances_total=len(instances))
        for key, idx in instances:
            c = Counter(k for k in ikey[idx].tolist() if isinstance(k, str))
            if not c:
                self.counts['dropped_no_ikey'] += 1
                continue
            pos_ikey = max(sorted(c), key=c.__getitem__)  # most frequent; ties -> smallest key (first maximum)
            if pos_ikey not in row_of:
                self.counts['dropped_not_in_pool'] += 1
                continue
            self.instances.append((key, idx, pos_ikey, row_of[pos_ikey]))
        if limit_instances is not None and limit_instances < len(self.instances):
            ranked = sorted(range(len(self.instances)), key=lambda i: _hash_rank(*self.instances[i][0]))
            self.instances = [self.instances[i] for i in sorted(ranked[:limit_instances])]
        self.counts['instances'] = len(self.instances)
        coconut = pool['coconut'].to_numpy(dtype=bool)
        self.pos_coconut = np.array([coconut[x[3]] for x in self.instances], dtype=bool)
        self.counts['rows'] = int(sum(len(x[1]) for x in self.instances))
        self.counts = dict(self.counts)
        for c in ('group', 'ikey', 'ingest_lib'):
            del self.cols[c]  # only the spectrum columns are needed per item; keeps worker pickles small
        largest_group = max((len(v) for v in self.group_exclude.values()), default=0)
        if self.instances and self.n_eligible < k_neg + largest_group + 1:
            raise ValueError(f'only {self.n_eligible} negative-eligible pool rows for k_neg={k_neg}')

    def _open(self):
        self.store = spectra.PeakStore(os.path.join(self.out_dir, 'peaks'))
        self.fp = np.load(os.path.join(self.out_dir, 'pool', 'fp.npy'), mmap_mode='r')
        self.neighbors = None
        if self.neg_strategy == 'similar':
            path = os.path.join(self.out_dir, 'pool', 'neighbors.npy')
            if not os.path.exists(path):
                raise FileNotFoundError(f"neg_strategy='similar' needs {path}; run tools/build_neighbors.py first")
            self.neighbors = np.load(path, mmap_mode='r')

    def __getstate__(self):
        state = self.__dict__.copy()
        del state['store'], state['fp'], state['neighbors']
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open()

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.instances)

    def instance_weights(self):
        """float64 per instance: np_weight if its positive is a COCONUT pool structure, else 1.0."""
        return np.where(self.pos_coconut, self.np_weight, 1.0)

    def negatives(self, rng, pos_row, group):
        """(neg pool rows int64[k_neg], hard bool[k_neg], similar bool[k_neg]).

        Order: neighbor-list draws ('similar' only), uniform same-formula draws, random eligible fill. hard = same
        formula; similar = drawn from the neighbor list."""
        exclude = np.append(self.group_exclude.get(group, np.empty(0, np.int64)), pos_row)
        k = self.k_neg
        near = np.empty(0, np.int64)
        if self.n_similar and self.neighbors is not None:   # neighbors is loaded whenever n_similar > 0
            listed = np.asarray(self.neighbors[pos_row], dtype=np.int64)
            listed = listed[listed >= 0]
            listed = listed[self.eligible[listed] & ~np.isin(listed, exclude)]
            if len(listed):
                near = rng.choice(listed, size=min(self.n_similar, len(listed)), replace=False)
        code = self.formula_code[pos_row]
        same = np.arange(self.formula_start[code], self.formula_end[code])
        same = same[self.eligible[same] & ~np.isin(same, exclude) & ~np.isin(same, near)]
        n_same = min(k - len(near), len(same))
        chosen = rng.choice(same, size=n_same, replace=False) if len(same) else np.empty(0, np.int64)
        chosen = np.concatenate([near, chosen]).astype(np.int64)
        need = k - len(chosen)
        fill = np.empty(0, np.int64)
        taken = np.concatenate([exclude, chosen])
        while need > len(fill):
            draw = rng.integers(0, len(self.eligible), size=4 * (need - len(fill)) + 8)
            draw = draw[self.eligible[draw] & ~np.isin(draw, taken)]
            draw = draw[np.sort(np.unique(draw, return_index=True)[1])]
            draw = draw[~np.isin(draw, fill)]
            fill = np.concatenate([fill, draw])
        rows = np.concatenate([chosen, fill[:need]]).astype(np.int64)
        hard = np.zeros(k, bool)
        hard[:len(chosen)] = True
        similar = np.zeros(k, bool)
        similar[:len(near)] = True
        return rows, hard, similar

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, self.epoch, index])
        (group, _, _), idx, pos_ikey, pos_row = self.instances[index]
        s = int(rng.integers(1, min(self.max_spectra, len(idx)) + 1))
        pick = np.sort(rng.choice(idx, size=s, replace=False))
        neg, hard, similar = self.negatives(rng, pos_row, group)
        return {'spectra': _row_spectra(pick, self.cols, self.store), 'pos_row': pos_row, 'neg_rows': neg,
                'hard': hard, 'similar': similar, 'pos_coconut': bool(self.pos_coconut[index]), 'pos_ikey': pos_ikey}

    def collate(self, samples):
        """collate() against this dataset's pool fingerprints (picklable for DataLoader workers)."""
        return collate(samples, self.fp)
