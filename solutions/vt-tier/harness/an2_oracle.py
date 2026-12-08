"""Plan step 2 gate: how many more true structures does the analog channel hold in its top 5 than at its top 1?

Pre-registration: ../EXPERIMENTS.md, "2026-12-07: plan on the 0.531 line" (step 2). Panel = the 250 enveda-np-examples
structures, each queried with its own train spectra against the analog library minus every panel structure (as B1). Features
as V66AG's deployed channel (`query_features`, fpnet_fold0 logits in both FP slots as in WS1), ranked by the published
`analog_ranker3.txt` (what the 0.531 notebook runs) and by our ranker for reference. AN2 eligibility mirrors the deployed
cell: no direct library match (direct < 0.80). Gate: truths in the top 5 but not at top 1 >= 3, from >= 3 answer scaffolds.
Usage: python an2_oracle.py [--workers 6]   ->   scratch/an2/an2_oracle.json, scratch/an2/ranks.parquet
"""
import argparse
import gc
import json
import multiprocessing as mp
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'analog'))
import common as C  # noqa: E402
from extlib_conflict import to_k14  # noqa: E402
from train_rows import BITS, COLS, fp_logits  # noqa: E402

VH = C.REPO / 'scratch/vt-tier/own/vh'
OUT = C.REPO / 'scratch/an2'
FEATS = C.ac.FEATS + C.ac.FP_FEATS
DIRECT_TAU, TOPK, NEED, NEED_SCAF = 0.80, 5, 3, 3
_LIB = None


def work(job):
    key, smi, q = job
    try:
        dm, f = C.query_features(_LIB, q)
    except Exception as exc:  # noqa: BLE001 - one query must not stop the panel
        return key, smi, None, repr(exc)[:80]
    return key, smi, (dm, f), ''


def ranks(f: pd.DataFrame, model, truth: str) -> int:
    """1-based rank of the truth among distinct candidates by the model (0 = not among them)."""
    g = f.copy()
    g['path_code'] = pd.Categorical(g.path_code, categories=C.ac.PATH_CODES)
    g['pred'] = model.predict(g[FEATS])
    g = g.sort_values('pred', ascending=False).drop_duplicates('ik14')
    keys = [to_k14(s) for s in g.smiles.head(50)]
    return keys.index(truth) + 1 if truth in keys else 0


def main():
    global _LIB
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    spec = pq.read_table(C.TRAIN, columns=COLS + ['normalized_smiles'],
                         filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    drop = set(pd.read_csv(VH / 'answers.csv').inchikey14) | set(spec.inchikey14)
    _LIB = C.without(C.load_library(), drop)
    logits = fp_logits(spec.assign(molecule_id=spec.inchikey14), 'np_queries')
    jobs = [(k, g.normalized_smiles.iloc[0], C.qspecs_of(g)) for k, g in spec.groupby('inchikey14')]
    bits = np.load(BITS)
    models = {'pub': lgb.Booster(model_file=str(C.HERE / 'analog_ranker3.txt')),
              'own': lgb.Booster(model_file=str(C.REPO / 'scratch/analog/own_ranker.txt'))}
    del spec
    gc.collect()
    gc.freeze()
    rows = []
    with mp.get_context('fork').Pool(a.workers) as pool:
        for n, (key, smi, res, err) in enumerate(pool.imap_unordered(work, jobs, chunksize=2)):
            r = dict(mol=key, err=err, direct=None, n_cands=0)
            if res is not None:
                dm, f = res
                r['direct'] = float(dm)
                if f is not None and len(f):
                    z = logits.get(key)
                    f = C.ac.add_fp_features(f, z[0] if z else None, z[1] if z else None, bits)
                    truth = to_k14(smi)
                    r['n_cands'] = int(f.ik14.nunique())
                    for name, m in models.items():
                        r[f'rank_{name}'] = ranks(f, m, truth)
            try:
                r['scaffold'] = MurckoScaffoldSmiles(smiles=smi)
            except Exception:  # noqa: BLE001
                r['scaffold'] = smi
            rows.append(r)
            if n % 25 == 0:
                print(f'  {n}/{len(jobs)}', flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / 'ranks.parquet')
    el = df[(df.n_cands > 0) & (df.direct.fillna(1.0) < DIRECT_TAU)]
    rep = dict(molecules=len(df), with_candidates=int((df.n_cands > 0).sum()), an2_eligible=len(el))
    for name in ('pub', 'own'):
        rk = el[f'rank_{name}'].fillna(0)
        extra = el[(rk > 1) & (rk <= TOPK)]
        rep[name] = dict(top1=int((rk == 1).sum()), top5=int(((rk >= 1) & (rk <= TOPK)).sum()),
                         top50=int((rk >= 1).sum()), extra_top5=len(extra), extra_scaffolds=int(extra.scaffold.nunique()))
    p = rep['pub']
    rep['gate'] = dict(PASS=p['extra_top5'] >= NEED and p['extra_scaffolds'] >= NEED_SCAF)
    print(json.dumps(rep, indent=2))
    (OUT / 'an2_oracle.json').write_text(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()
