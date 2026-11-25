"""Summarize row-aligned prior outputs and compare exact shared SMILES with the published prior."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def _top_cut(histogram, n_top):
    bins = np.flatnonzero(histogram).astype(np.uint16)
    values = bins.view(np.float16).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Prior contains non-finite output logits')
    order = np.argsort(values, stable=True)[::-1]
    scores = values[order]
    cumulative = np.cumsum(histogram[bins[order]])
    i = cumulative.searchsorted(n_top)
    # Treat +0 and -0 as one score. Tied rows are ordered by original tier row index.
    cut = scores[i]
    n_above = histogram[bins[values > cut]].sum()
    return float(cut), int(n_top - n_above)


def tier_statistics(tier, logits, transforms, batch):
    n = len(tier)
    n_top = (n + 99) // 100
    bins = np.zeros((len(logits), 65536), dtype=np.int64)
    sums = np.zeros((len(logits), 2), dtype=np.float64)
    pc_n = np.zeros(2, dtype=np.int64)
    for lo in range(0, n, batch):
        hi = min(lo + batch, n)
        pc = tier.arrays['pc'][lo:hi]
        if np.any(pc > 1):
            raise ValueError('Nonbinary PubChem annotation')
        in_pc = pc == 1
        pc_n += [len(pc) - in_pc.sum(), in_pc.sum()]
        for i, scores in enumerate(logits):
            values = scores[lo:hi]
            bins[i] += np.bincount(values.view(np.uint16), minlength=65536)
            sums[i] += [values[~in_pc].sum(dtype=np.float64), values[in_pc].sum(dtype=np.float64)]
    cuts, ties = map(list, zip(*(_top_cut(histogram, n_top) for histogram in bins), strict=True))
    base = np.zeros(len(transforms), dtype=np.int64)
    enriched = np.zeros((len(logits), len(transforms)), dtype=np.int64)
    picked = [0] * len(logits)
    for lo in range(0, n, batch):
        hi = min(lo + batch, n)
        masks = tier.arrays['tfmask'][lo:hi]
        top_masks = []
        for i, scores in enumerate(logits):
            values = scores[lo:hi]
            top = values > cuts[i]
            if ties[i]:
                tied = np.flatnonzero(values == cuts[i])[:ties[i]]
                top[tied] = True
                ties[i] -= len(tied)
            top_masks.append(masks[top])
            picked[i] += len(top_masks[-1])
        for bit in range(len(transforms)):
            flag = np.uint64(1 << bit)
            base[bit] += np.count_nonzero(masks & flag)
            for i, masks_in_top in enumerate(top_masks):
                enriched[i, bit] += np.count_nonzero(masks_in_top & flag)
    if picked != [n_top] * len(logits) or any(ties):
        raise AssertionError(f'Top-1% row count mismatch: {picked}, expected {n_top}')
    return [
        {'mean_logit_by_pc': {str(pc): float(sums[i, pc] / count) if count else None
                             for pc, count in enumerate(pc_n)},
         'pc_rows': {str(pc): int(count) for pc, count in enumerate(pc_n)},
         'top_1pct_rows': n_top, 'top_1pct_cutoff': cuts[i],
         'top_1pct_by_transform': {
             name: {'tier_rows': int(total), 'top_rows': int(top),
                    'enrichment': float((top / n_top) / (total / n)) if total else None}
             for name, total, top in zip(transforms, base, enriched[i], strict=True)
         }}
        for i in range(len(logits))
    ]


def match_sample(own, reference, rows, tolerance):
    """Match one-to-one by exact packed SMILES bytes within the product mass window."""
    mass = own.mass[rows]
    lo = reference.mass.searchsorted(mass - tolerance)
    hi = reference.mass.searchsorted(mass + tolerance, side='right')
    lengths = own.offset[rows + 1] - own.offset[rows]
    pairs = []
    for row, a, b, length in zip(rows, lo, hi, lengths, strict=True):
        if a == b:
            continue
        window = reference.offset[a:b + 1]
        candidates = a + np.flatnonzero((window[1:] - window[:-1]) == length)
        if not len(candidates):
            continue
        smiles = own.smiles(row)
        found = [r for r in candidates if reference.smiles(r) == smiles]
        if len(found) > 1:
            raise ValueError(f'Ambiguous reference match for tier row {row}: {found}')
        if found:
            pairs.append((row, found[0]))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def reference_statistics(own, reference, reference_logits, logits, rng, sample_size, tolerance):
    rows = np.sort(rng.choice(len(own), size=min(sample_size, len(own)), replace=False))
    pairs = match_sample(own, reference, rows, tolerance)
    if reference_logits.shape != (len(reference),) or reference_logits.dtype != np.float16:
        raise ValueError('Reference prior is not a row-aligned float16 array')
    ours, refs = pairs.T
    ref_values = reference_logits[refs].astype(np.float64)
    if len(pairs) < 2 or not np.isfinite(ref_values).all():
        raise ValueError(f'Need finite reference logits on a nontrivial matched sample, got {len(pairs)} matches')
    correlations = [float(spearmanr(scores[ours].astype(np.float64), ref_values).statistic) for scores in logits]
    if not np.isfinite(correlations).all():
        raise ValueError('Spearman correlation is undefined on the matched sample')
    return {'sample_rows': len(rows), 'matched_rows': len(pairs), 'mass_tolerance_da': tolerance,
            'spearman_full': correlations[0], 'spearman_noH': correlations[1]}
