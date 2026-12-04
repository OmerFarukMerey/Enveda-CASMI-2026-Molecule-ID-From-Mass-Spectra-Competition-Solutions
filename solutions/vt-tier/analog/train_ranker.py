"""Train our analog ranker on train_rows.parquet with the published model's exact LightGBM parameters and 19 features.

Usage: python train_ranker.py [--out NAME] [--rows TAG]   ->   scratch/analog/<NAME>.txt (default own_ranker)
"""
from __future__ import annotations

import argparse

import lightgbm as lgb
import pandas as pd

import common as C

FEATS = C.ac.FEATS + C.ac.FP_FEATS
PARAMS = dict(objective='lambdarank', metric='map', learning_rate=0.05, num_leaves=31, min_data_in_leaf=20,
              min_sum_hessian_in_leaf=0.001, bagging_fraction=0.8, bagging_freq=1, bagging_seed=3, feature_fraction=0.8,
              feature_fraction_seed=2, seed=0, lambdarank_truncation_level=25, verbose=-1)
ROUNDS = 300


def frame(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    rows['path_code'] = pd.Categorical(rows.path_code, categories=C.ac.PATH_CODES)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='own_ranker')
    ap.add_argument('--rows', default='', help='train_rows<TAG>.parquet suffix')
    a = ap.parse_args()
    rows = pd.read_parquet(C.REPO / f'scratch/analog/train_rows{a.rows}.parquet')
    keep = rows.groupby('qid').label.transform('max') > 0
    rows = frame(rows[keep]).sort_values('qid', kind='stable')
    groups = rows.groupby('qid', sort=False).size().to_numpy()
    ds = lgb.Dataset(rows[FEATS], rows.label, group=groups, categorical_feature=['path_code'])
    model = lgb.train(PARAMS, ds, num_boost_round=ROUNDS)
    path = C.REPO / f'scratch/analog/{a.out}.txt'
    model.save_model(str(path))
    print(f'{path}: {len(rows):,} rows, {len(groups):,} queries with a positive, {ROUNDS} trees')


if __name__ == '__main__':
    main()
