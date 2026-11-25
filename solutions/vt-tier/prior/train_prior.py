"""Train full and panel-excluded route priors and score every row of a merged virtual tier."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from paths import MODELS, OWN, POOL, REFERENCE, SOLUTION, dataset_file  # noqa: E402
from shards import cpu_count  # noqa: E402
from tier import Tier, require_rdkit, sha256, write_json  # noqa: E402

from prior_features import feature_names, pack_smiles, parent_features, product_features, route_features, take_products
from prior_holdout import holdout
from prior_report import reference_statistics, tier_statistics

REFERENCE_PRIOR = 'ishankarnick/casmi26-vtlp'
OUTPUTS = ('full', 'noH')


def parent_folds(keys, n_folds, rng):
    """Assign equal pool metric keys to one fold, independently of their physical order."""
    unique, inverse = np.unique(keys, return_inverse=True)
    assignments = np.arange(len(unique), dtype=np.int32) % n_folds
    rng.shuffle(assignments)
    return assignments[inverse]


def pool_hits(tier, n_pool, n_transforms, manifest):
    product, parent, transform = [np.load(tier.mass_file.with_name(f'vt_poolhit_{k}.npy'), mmap_mode='r',
                                         allow_pickle=False) for k in ('prod', 'parent', 'tf')]
    if (not len(product) or any(x.shape != (manifest['poolhit_rows'],) for x in (product, parent, transform))
            or product.min() < 0 or product.max() >= n_pool or parent.min() < 0 or parent.max() >= n_pool
            or transform.min() < 0 or transform.max() >= n_transforms or np.any(product[1:] < product[:-1])):
        raise ValueError('Invalid pool-hit side arrays')
    return product, parent, transform


def positive_groups(products, bits):
    """Build multiplicities and union masks from eligible routes in this fold partition only."""
    start = np.r_[0, np.flatnonzero(products[1:] != products[:-1]) + 1]
    count = np.diff(start, append=len(products))
    union = np.bitwise_or.reduceat(np.left_shift(np.uint64(1), bits.astype(np.uint64)), start)
    return np.repeat(union, count), np.repeat(np.minimum(count, 65535), count)


def _positive_features(hits, keep, parents, pool_products, n_transforms):
    prod, parent, tf = (column[keep] for column in hits)
    mask, npar = positive_groups(prod, tf)
    return route_features(mask, npar, parents[parent], pool_products[prod], n_transforms)


def _negative_features(tier, rows, product, parents, n_transforms):
    columns = tier.arrays
    return route_features(columns['tfmask'][rows], columns['npar'][rows], parents[columns['parent'][rows]],
                          product, n_transforms)


def _labels(n_pos, n_neg):
    y = np.zeros(n_pos + n_neg, dtype=np.uint8)
    y[:n_pos] = 1
    return y


def fit_prior(args, name, names, n_transforms, hits, parents, pool_products, neg, positive_folds, negative_folds,
              keep_positive, keep_negative, log_negative_fraction):
    models = []
    fold_report = []
    held_y, held_scores = [], []
    for fold in range(args.folds):
        pv = positive_folds == fold
        nv = negative_folds == fold
        pt, nt = keep_positive & ~pv, keep_negative & ~nv
        pv, nv = keep_positive & pv, keep_negative & nv
        counts = {'train_positive_routes': int(pt.sum()), 'train_negative_sample_rows': int(nt.sum()),
                  'validation_positive_routes': int(pv.sum()), 'validation_negative_sample_rows': int(nv.sum())}
        if not all(counts.values()):
            raise ValueError(f'Empty class for {name} fold {fold}: {counts}')
        x_train = np.concatenate((_positive_features(hits, pt, parents, pool_products, n_transforms), neg[nt]))
        train = lgb.Dataset(x_train, label=_labels(counts['train_positive_routes'], counts['train_negative_sample_rows']),
                            feature_name=names, categorical_feature=['parent_src'])
        model = lgb.train({'objective': 'binary', 'learning_rate': 0.06, 'num_leaves': 31, 'max_depth': 8,
                           'min_data_in_leaf': 40, 'num_threads': args.workers, 'seed': args.seed,
                           'deterministic': True, 'force_col_wise': True, 'verbosity': -1}, train,
                          num_boost_round=args.rounds)
        del train, x_train
        positive_scores = model.predict(_positive_features(hits, pv, parents, pool_products, n_transforms),
                                        raw_score=True, num_threads=args.workers)
        negative_scores = model.predict(neg[nv], raw_score=True, num_threads=args.workers)
        score = np.concatenate((positive_scores, negative_scores)) + log_negative_fraction
        y = _labels(len(positive_scores), len(negative_scores))
        auc = float(roc_auc_score(y, score))
        print(f'{name} fold {fold}: AUC {auc:.6f}, {counts}', flush=True)
        fold_report.append({'fold': fold, 'auc': auc, **counts})
        held_y.append(y)
        held_scores.append(score)
        models.append(model)
    auc = float(roc_auc_score(np.concatenate(held_y), np.concatenate(held_scores)))
    return models, {'held_out_fold_auc': auc, 'folds': fold_report}


def score_tier(args, tier, output, models, parent, pool_folds, n_transforms, log_negative_fraction):
    spectra = [np.lib.format.open_memmap(output / f'vt_lp_{name}.npy', mode='w+', dtype=np.float16, shape=(len(tier),))
               for name in OUTPUTS]
    for start in range(0, len(tier), args.batch):
        end = min(start + args.batch, len(tier))
        rows = slice(start, end)
        offset = tier.offset[start:end + 1]
        raw = tier.raw[offset[0]:offset[-1]]
        prod = product_features(raw, offset - offset[0])
        features = _negative_features(tier, rows, prod, parent, n_transforms)
        folds = pool_folds[tier.arrays['parent'][rows]]
        for fold in range(args.folds):
            same = folds == fold
            if np.any(same):
                x = features[same]
                for out, model_set in zip(spectra, models, strict=True):
                    out[rows][same] = model_set[fold].predict(x, raw_score=True, num_threads=args.workers) + log_negative_fraction
        if start % (32 * args.batch) == 0 or end == len(tier):
            print(f'Scored {end:,}/{len(tier):,} tier rows', flush=True)
    for out in spectra:
        out.flush()
    logits = [np.load(output / f'vt_lp_{name}.npy', mmap_mode='r', allow_pickle=False) for name in OUTPUTS]
    assert all(x.shape == tier.mass.shape and x.dtype == np.float16 for x in logits)
    return logits


def run(args):
    started = time.monotonic()
    require_rdkit()
    own_mass = dataset_file(OWN, 'vt_mass.npy', args.input)
    manifest_path = own_mass.with_name('MANIFEST.json')
    manifest = json.loads(manifest_path.read_text())
    tier = Tier(own_mass, ('parent', 'npar', 'tfmask', 'pc'))
    if len(tier) != manifest['rows'] or not len(tier):
        raise ValueError('Tier row count differs from merge manifest, or tier is empty')
    transforms = tier.names()
    n_transforms = len(transforms)
    if not 0 < n_transforms <= 64 or len(set(transforms)) != n_transforms:
        raise ValueError('Invalid transform names')
    pool_file = dataset_file(POOL, 'pool_meta.parquet', args.input)
    derive = dataset_file(MODELS, 'derive.py', args.input)
    if sha256(pool_file) != manifest['pool_sha256'] or sha256(derive) != manifest['derive_sha256']:
        raise ValueError('Pool/transform inputs differ from the merge manifest')
    pool = pq.read_table(pool_file, columns=['key', 'smiles', 'src', 'np_likeness', 'mass', 'n_heavy', 'formula'])
    if len(pool) != manifest['pool_size'] or tier.arrays['parent'].min() < 0 or tier.arrays['parent'].max() >= len(pool):
        raise ValueError('Invalid pool size or parent row index')
    names = feature_names(transforms)
    parent = parent_features(pool)
    hits = pool_hits(tier, len(pool), n_transforms, manifest)
    prows, product_index = np.unique(hits[0], return_inverse=True)
    pool_products = product_features(*pack_smiles([s.encode('ascii') for s in pool['smiles'].take(prows).to_pylist()]))
    # Route products no longer need to index the whole pool after descriptors are extracted.
    fit_hits = (product_index, hits[1], hits[2])
    fold_rng, sample_rng, match_rng = map(np.random.default_rng, np.random.SeedSequence(args.seed).spawn(3))
    pool_folds = parent_folds(pool['key'].to_pylist(), args.folds, fold_rng)
    negatives = np.sort(sample_rng.choice(len(tier), size=min(args.negative_sample, len(tier)), replace=False))
    product = np.empty((len(negatives), pool_products.shape[1]), np.float32)
    for start in range(0, len(negatives), args.batch):
        block = slice(start, start + args.batch)
        product[block] = take_products(tier, negatives[block])
    neg = _negative_features(tier, negatives, product, parent, n_transforms)
    print(f'{len(hits[0]):,} positive routes and {len(negatives):,} sampled negative tier rows', flush=True)
    selection = json.loads(args.selection.read_text())
    held, excluded_neg, holdout_report = holdout(pool, tier, negatives, product, manifest, derive, selection, args.workers)
    del product
    held_positive_parent, held_positive_product = held[hits[1]], held[hits[0]]
    excluded_pos = held_positive_parent | held_positive_product
    holdout_report.update(removed_positive_parent=int(held_positive_parent.sum()),
                          removed_positive_product=int(held_positive_product.sum()),
                          removed_positive_routes=int(excluded_pos.sum()),
                          removed_sampled_negative_rows=int(excluded_neg.sum()))
    print(f'Panel exclusions: {holdout_report}', flush=True)
    # Case-control correction: the sampling fraction is the same for all eligible negatives, including noH.
    log_negative_fraction = math.log(len(negatives) / len(tier))
    models, versions = [], {}
    for name, keep_pos, keep_neg in (('full', np.ones_like(excluded_pos), np.ones_like(excluded_neg)),
                                     ('noH', ~excluded_pos, ~excluded_neg)):
        fitted, evaluation = fit_prior(args, name, names, n_transforms, fit_hits, parent, pool_products, neg,
                                       pool_folds[hits[1]], pool_folds[tier.arrays['parent'][negatives]],
                                       keep_pos, keep_neg, log_negative_fraction)
        models.append(fitted)
        versions[name] = evaluation
    del neg
    args.out.mkdir(parents=True, exist_ok=True)
    logits = score_tier(args, tier, args.out, models, parent, pool_folds, n_transforms, log_negative_fraction)
    for name, stats in zip(OUTPUTS, tier_statistics(tier, logits, transforms, args.batch), strict=True):
        versions[name].update(stats)
    reference = Tier(dataset_file(REFERENCE, 'vt_mass.npy', args.input))
    ref_logits = np.load(dataset_file(REFERENCE_PRIOR, 'vt_lp_e1.npy', args.input), mmap_mode='r', allow_pickle=False)
    reference_report = reference_statistics(tier, reference, ref_logits, logits, match_rng, args.match_sample, 5e-6)
    report = {'tier_rows': len(tier), 'merge_manifest_sha256': sha256(manifest_path),
              'selection_sha256': sha256(args.selection), 'seed': args.seed, 'lightgbm_version': lgb.__version__,
              'fold_count': args.folds, 'rounds': args.rounds, 'workers': args.workers, 'features': names,
              'positive_routes': len(hits[0]), 'negative_sample_rows': len(negatives),
              'log_negative_sampling_fraction': log_negative_fraction,
              'holdout': holdout_report, 'reference': reference_report, 'priors': versions,
              'runtime_seconds': time.monotonic() - started}
    write_json(args.out / 'vt_prior_report.json', report)
    print(f'Finished in {report["runtime_seconds"]:.1f}s: {reference_report}', flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--selection', type=Path, default=SOLUTION / 'harness/vh3_selection.json')
    p.add_argument('--workers', type=int, default=min(8, cpu_count()))
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--rounds', type=int, default=220)
    p.add_argument('--batch', type=int, default=65536)
    p.add_argument('--negative-sample', type=int, default=1500000)
    p.add_argument('--match-sample', type=int, default=100000)
    p.add_argument('--seed', type=int, default=20261125)
    args = p.parse_args()
    if min(args.workers, args.rounds, args.batch, args.negative_sample) < 1 or min(args.folds, args.match_sample) < 2:
        p.error('workers, rounds, batch and negative sample must be positive; folds and match sample must be at least two')
    run(args)


if __name__ == '__main__':
    main()
