"""WS5 gate 1: query-grouped 5-fold CV of the analog ranker, WS1-sized training set vs the full hold pool.

Both arms are scored on the same held-out queries of `train_rows<TAG>.parquet`; the small arm trains only on the
training-fold queries that were also WS1 queries (`train_rows.parquet`). Pre-registration: ../EXPERIMENTS.md, "WS5".
Usage: python cv_ranker.py [--rows _full]   ->   scratch/analog/cv_ranker.json
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

import common as C
from train_ranker import FEATS, PARAMS, ROUNDS, frame

FOLDS, NEED_TOP1 = 5, 0.010


def fit(rows: pd.DataFrame):
    rows = rows.sort_values('qid', kind='stable')
    groups = rows.groupby('qid', sort=False).size().to_numpy()
    ds = lgb.Dataset(rows[FEATS], rows.label, group=groups, categorical_feature=['path_code'])
    return lgb.train(PARAMS, ds, num_boost_round=ROUNDS)


def metrics(model, rows: pd.DataFrame) -> dict:
    rows = rows.assign(s=model.predict(rows[FEATS]))
    rows['rank'] = rows.groupby('qid').s.rank(ascending=False, method='first')
    r = rows[rows.label == 1].groupby('qid')['rank'].min()
    return dict(top1=float((r == 1).mean()), mrr25=float(np.where(r <= 25, 1 / r, 0).mean()), n=len(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', default='_full')
    a = ap.parse_args()
    rows = pd.read_parquet(C.REPO / f'scratch/analog/train_rows{a.rows}.parquet')
    rows = frame(rows[rows.groupby('qid').label.transform('max') > 0])
    ws1 = set(pd.read_parquet(C.REPO / 'scratch/analog/train_rows.parquet', columns=['qid']).qid)
    qids = np.array(sorted(rows.qid.unique()))
    fold = dict(zip(qids, np.random.default_rng(0).permutation(len(qids)) % FOLDS))
    rows['fold'] = rows.qid.map(fold)
    out = []
    for k in range(FOLDS):
        tr, te = rows[rows.fold != k], rows[rows.fold == k]
        small, full = fit(tr[tr.qid.isin(ws1)]), fit(tr)
        out.append(dict(fold=k, small=metrics(small, te), full=metrics(full, te),
                        n_train_small=int(tr[tr.qid.isin(ws1)].qid.nunique()), n_train_full=int(tr.qid.nunique())))
        print(json.dumps(out[-1]), flush=True)
    agg = {arm: {m: round(float(np.mean([o[arm][m] for o in out])), 4) for m in ('top1', 'mrr25')}
           for arm in ('small', 'full')}
    d = agg['full']['top1'] - agg['small']['top1']
    rep = dict(queries_with_positive=len(qids), ws1_queries_with_positive=len(ws1 & set(qids)), folds=out, mean=agg,
               top1_gain=round(d, 4), gate_pass=d >= NEED_TOP1)
    print(json.dumps(dict(mean=agg, top1_gain=rep['top1_gain'], gate_pass=rep['gate_pass'])))
    (C.REPO / 'scratch/analog/cv_ranker.json').write_text(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()
