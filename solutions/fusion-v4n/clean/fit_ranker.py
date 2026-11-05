"""Fit the C0 ranker (LightGBM lambdarank) on ranker_rows.py output: scaffold-grouped CV by regime, k seeds, OurRanker export.

Recipe of the fold-safe ranker (reviews/rankbank-2026-10-06.md section 2 and recipe `j`, fsranker-2026-10-06.md section 4):
the public ranker's hyper-parameters (learning rate 0.03, 63 leaves, min_data_in_leaf 40, feature / bagging fraction
0.7 / 0.8, lambda_l2 1, lambdarank truncation 30, 500 rounds), one group per list, lists whose answer is a candidate,
five folds grouped by the generic Murcko scaffold of the answer (acyclic answers by formula), every list of a molecule in
one fold. Features (`--features`): x__ = the 94 engine features without the eight constant xs_* and the identifiers
target_mass / mass_ppm / fp_bits / fr_n (82, == ranker_infer's packaged model), every family feature of the rows, the
10 e__ confidence and the 5 j__ join features.

    python clean/fit_ranker.py --rows <rows dir>[,<dir>...] --out <model dir> --seeds 4 --cv_seeds 2 --threads 4
Writes <out>/features.json, ranker_s<seed>.txt (the format of nb/embed/ranker_infer.OurRanker.load), cv.json, meta.json
and TRAINING.md (exact command, input hashes, split, seeds, CV MRR@25 by regime). Tests: tests/test_fit_ranker.py.
The same fit serves the C1a seen-chain ranker (rows of ranker_rows.py --mode seen, class-1 lists only) and the C1b ranker
(C0 rows + seen-mode class-1 rows built with fpnet_fold0): the shards' meta `mode`s only pick the TRAINING.md description.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META_COLS = ['list_id', 'label', 'inj', 'pid', 'key']
IDENTIFIERS = ('target_mass', 'mass_ppm', 'fp_bits', 'fr_n')
PARAMS = dict(objective='lambdarank', metric='None', learning_rate=0.03, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, lambdarank_truncation_level=30, label_gain=[0, 1], verbose=-1)
ROUNDS = 500
K_MRR = 25


# ------------------------------------------------------------------------------------------------ pure helpers
def model_features(columns: Sequence[str], join: bool = True) -> List[str]:
    """The model's columns from the rows' universe, in universe order."""
    out = []
    for c in columns:
        if c in META_COLS:
            continue
        if c.startswith('x__'):
            n = c[3:]
            if n.startswith('xs_') or n in IDENTIFIERS:
                continue
        elif c.startswith('j__') and not join:
            continue
        out.append(c)
    return out


def scaffold_label(smiles: str, formula: Optional[str] = None) -> str:
    """Generic Murcko scaffold (canonical SMILES); acyclic structures (empty scaffold) by formula."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return 'f:' + str(formula)
    try:
        s = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m)))
    except Exception:
        s = ''
    return ('s:' + s) if s else ('f:' + str(formula))


def grouped_folds(labels: Sequence[str], n_fold: int = 5, seed: int = 0) -> np.ndarray:
    """Fold id per item; equal labels share a fold (labels shuffled by seed, then dealt round-robin)."""
    u, inv = np.unique(np.asarray(labels, dtype=object).astype(str), return_inverse=True)
    perm = np.random.default_rng(seed).permutation(len(u))
    f = np.empty(len(u), np.int64); f[perm] = np.arange(len(u)) % n_fold
    return f[inv]


def list_rr(score: np.ndarray, y: np.ndarray, key: Sequence[str], k: int = K_MRR) -> float:
    """Reciprocal rank of the answer in one key-deduplicated list (a key's best score); tied keys share the middle slot."""
    if not y.any():
        return 0.0
    best: Dict[str, float] = {}
    for s, kk in zip(score, key):
        if kk not in best or s > best[kk]:
            best[kk] = float(s)
    t = max(float(s) for s, yy in zip(score, y) if yy)
    akey = {kk for kk, yy in zip(key, y) if yy}
    v = np.array([s for kk, s in best.items() if kk not in akey])
    r = 1.0 + float((v > t).sum()) + float((v == t).sum()) / 2.0
    r = np.floor(r + 0.5)
    return 1.0 / r if r <= k else 0.0


def bounds(list_ids: np.ndarray) -> np.ndarray:
    """Start offsets of contiguous list blocks (+ end)."""
    ch = np.flatnonzero(np.r_[True, list_ids[1:] != list_ids[:-1]])
    return np.r_[ch, len(list_ids)]


def train(X: np.ndarray, y: np.ndarray, sizes: np.ndarray, names: Sequence[str], seed: int, threads: int, rounds: int = ROUNDS,
          params: Optional[dict] = None):
    import lightgbm as lgb
    p = dict(PARAMS, **(params or {}), seed=seed, bagging_seed=seed, feature_fraction_seed=seed, data_random_seed=seed, num_threads=threads)
    ds = lgb.Dataset(X, label=y, group=sizes, feature_name=list(names), free_raw_data=False)
    return lgb.train(p, ds, num_boost_round=rounds)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def regime(view: str, joined: bool) -> str:
    return f'{view}{"J" if joined else "N"}'


# ------------------------------------------------------------------------------------------------ data
def load(dirs: Sequence[str]):
    """-> (rows frame, lists frame, molecules frame, files, row modes) over every shard of every rows folder. Row mode: the
    shards' meta `mode` (ranker_rows --mode; shards written before the option are 'c0')."""
    import pandas as pd
    rows, lists, mols, files, modes = [], [], [], [], set()
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, '**', 'rows_s*.parquet'), recursive=True)):
            s = os.path.basename(f)[len('rows_s'):-len('.parquet')]
            lf = os.path.join(os.path.dirname(f), f'lists_s{s}.parquet'); mf = os.path.join(os.path.dirname(f), f'meta_s{s}.json')
            rows.append(pd.read_parquet(f)); lists.append(pd.read_parquet(lf))
            meta = json.load(open(mf)); mols.append(pd.DataFrame(meta['molecules'])); modes.add(meta.get('mode', 'c0'))
            files += [f, lf, mf]
    assert rows, f'no rows_s*.parquet under {dirs}'
    mode = '+'.join(sorted(modes))
    assert mode in ('c0', 'seen', 'c0+seen'), f'unknown row modes: {mode}'
    R = pd.concat(rows, ignore_index=True); Ls = pd.concat(lists, ignore_index=True); M = pd.concat(mols, ignore_index=True)
    names0 = [c for c in rows[0].columns]
    assert all(list(r.columns) == names0 for r in rows), 'rows of different shards have different columns'
    Ls = Ls[Ls.view != 'error'].reset_index(drop=True)
    return R, Ls, M.drop_duplicates('mol').reset_index(drop=True), files, mode


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rows', required=True, help='comma-separated folders with rows_s*/lists_s*/meta_s* files (searched recursively)')
    ap.add_argument('--out', required=True); ap.add_argument('--seeds', type=int, default=4); ap.add_argument('--cv_seeds', type=int, default=2)
    ap.add_argument('--folds', type=int, default=5); ap.add_argument('--fold_seed', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=ROUNDS); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--no_join_features', action='store_true'); ap.add_argument('--no_cv', action='store_true')
    ap.add_argument('--embed', default=os.path.join(SOL, 'nb', 'embed'))
    a = ap.parse_args(argv)
    T0 = time.time()
    if a.embed not in sys.path:
        sys.path.insert(0, a.embed)
    import lightgbm as lgb
    import pandas as pd
    dirs = [d for d in a.rows.split(',') if d]
    R, Ls, M, files, mode = load(dirs)
    feats = model_features(list(R.columns), join=not a.no_join_features)
    lid = R.list_id.values.astype(object)
    b = bounds(lid)
    blk = pd.DataFrame(dict(list_id=lid[b[:-1]], start=b[:-1], end=b[1:]))
    assert blk.list_id.is_unique, 'rows of one list are not contiguous'
    blk = blk.merge(Ls[['list_id', 'mol', 'view', 'joined', 'has_answer']], on='list_id', how='left', validate='one_to_one')
    assert blk.mol.notna().all(), 'rows without a list record'
    smi = M.set_index('mol')
    blk['scaffold'] = [scaffold_label(smi.smiles.get(m), smi.formula.get(m)) for m in blk.mol]
    mol_scaf = blk.drop_duplicates('mol').set_index('mol').scaffold
    mol_fold = pd.Series(grouped_folds(mol_scaf.values, a.folds, a.fold_seed), index=mol_scaf.index)
    blk['fold'] = mol_fold.reindex(blk.mol).values
    blk['regime'] = [regime(v, bool(j)) for v, j in zip(blk.view, blk.joined)]
    X = np.ascontiguousarray(R[feats].to_numpy(np.float32)); y = R.label.values.astype(np.int32)
    keys = R.key.values.astype(object); inj = R.inj.values.astype(bool)
    tr_ok = blk.has_answer.values.astype(bool)
    print(f'{len(blk)} lists ({int(tr_ok.sum())} with the answer), {len(R)} rows, {len(feats)} features, {M.mol.nunique()} molecules, '
          f'{mol_scaf.nunique()} scaffold groups, load {time.time()-T0:.0f}s', flush=True)

    def take(idx):
        r = np.concatenate([np.arange(blk.start[i], blk.end[i]) for i in idx])
        return r, (blk.end.values[idx] - blk.start.values[idx])

    cv = {}
    if not a.no_cv:
        oof = np.zeros(len(R))
        for f in range(a.folds):
            tr = np.flatnonzero((blk.fold.values != f) & tr_ok); te = np.flatnonzero(blk.fold.values == f)
            if not len(tr) or not len(te):
                continue
            rtr, sz = take(tr); rte, _ = take(te)
            p = np.zeros(len(rte))
            for s in range(a.cv_seeds):
                p += train(X[rtr], y[rtr], sz, feats, 100 + s, a.threads, a.rounds).predict(X[rte], num_threads=a.threads) / a.cv_seeds
            oof[rte] = p
            print(f'  fold {f}: {len(tr)} train lists, {len(te)} held-out lists, {time.time()-T0:.0f}s', flush=True)
        fz = R['x__fz'].values.astype(np.float64)
        rr = np.array([list_rr(oof[s:e], y[s:e].astype(bool), keys[s:e]) for s, e in zip(blk.start, blk.end)])
        rr_fz = np.array([list_rr(fz[s:e], y[s:e].astype(bool), keys[s:e]) for s, e in zip(blk.start, blk.end)])
        top_inj = np.array([bool(inj[s:e][np.argmax(oof[s:e])]) for s, e in zip(blk.start, blk.end)])
        blk['rr'] = rr; blk['rr_fz'] = rr_fz; blk['top_inj'] = top_inj
        def summ(d):
            n = len(d); se = float(d.rr.std(ddof=1) / np.sqrt(n)) if n > 1 else float('nan')
            pool_ans = d[d.has_answer & (d.view != 'drop')]
            return dict(lists=n, with_answer=int(d.has_answer.sum()), mrr=float(d.rr.mean()), se=se, top1=float((d.rr == 1).mean()),
                        mrr_fz=float(d.rr_fz.mean()), exposed=int(pool_ans.top_inj.sum()))
        cv = {'all': summ(blk)}
        for g, d in blk.groupby('regime'):
            cv[g] = summ(d)
        for g, d in blk.groupby('view'):
            cv[g] = summ(d)
        cv['answer_listed'] = {g: summ(d[d.has_answer]) for g, d in blk.groupby('regime')}
        print(json.dumps({k: v for k, v in cv.items() if k != 'answer_listed'}, indent=1), flush=True)

    os.makedirs(a.out, exist_ok=True)
    for f in glob.glob(os.path.join(a.out, 'ranker_s*.txt')):
        os.remove(f)
    rtr, sz = take(np.flatnonzero(tr_ok))
    fitted = []
    for s in range(a.seeds):
        bst = train(X[rtr], y[rtr], sz, feats, s, a.threads, a.rounds)
        bst.save_model(os.path.join(a.out, f'ranker_s{s}.txt')); fitted.append(bst)
        print(f'  seed {s} fitted, {time.time()-T0:.0f}s', flush=True)
    json.dump(feats, open(os.path.join(a.out, 'features.json'), 'w'))
    import ranker_infer
    RK = ranker_infer.OurRanker.load(a.out)
    s0, e0 = int(blk.start[0]), int(blk.end[0])
    mem = np.mean([bb.predict(X[s0:e0]) for bb in fitted], axis=0)
    disk = np.mean([bb.predict(X[s0:e0]) for bb in RK.boosters], axis=0)
    assert RK.features == feats and len(RK.boosters) == a.seeds and np.allclose(mem, disk, atol=1e-9), 'exported model does not reload'
    counts = {g: int(n) for g, n in blk.regime.value_counts().sort_index().items()}
    meta = dict(command=' '.join([os.path.basename(sys.executable)] + sys.argv), args=vars(a), params=dict(PARAMS, rounds=a.rounds), rows_mode=mode,
                seeds=list(range(a.seeds)), cv_seeds=[100 + s for s in range(a.cv_seeds)], n_features=len(feats), n_lists=len(blk),
                n_train_lists=int(tr_ok.sum()), n_rows=int(len(R)), n_train_rows=int(len(rtr)), n_molecules=int(M.mol.nunique()),
                n_scaffolds=int(mol_scaf.nunique()), folds=a.folds, fold_seed=a.fold_seed, lists_by_regime=counts,
                folds_by_molecule=mol_fold.value_counts().sort_index().to_dict(), cv=cv,
                inputs={os.path.relpath(f, os.path.commonpath([os.path.abspath(d) for d in dirs])): sha256(f) for f in files},
                lightgbm=lgb.__version__, python=platform.python_version(), secs=time.time() - T0)
    json.dump(cv, open(os.path.join(a.out, 'cv.json'), 'w'), indent=1)
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1, default=str)
    write_training_md(a.out, meta, feats)
    print(f'exported {a.out}: {len(feats)} features, {a.seeds} boosters, {time.time()-T0:.0f}s', flush=True)
    return meta


def write_training_md(out: str, meta: dict, feats: Sequence[str]):
    HEAD = {
        'c0': ['# TRAINING: C0 ranker (casmi26-clean-ranker-c0)', '',
               'LightGBM lambdarank fitted by `solutions/fusion-v4n/clean/fit_ranker.py` on rows of `clean/ranker_rows.py` (engine of',
               '`nb/embed/clean_engine.py`: fpnet_fold0.pt in the engine bank and the three model_views slots, families',
               'model_views / analog_struct / frag2, our res tables). Molecules: structures of folds `hold` / `np` of',
               '`dmitriigluzdov/casmi26-fold-safe-fpnet/split.parquet`, unseen by fpnet_fold0. No public ranker, no fe_A/B/D.'],
        'seen': ['# TRAINING: C1a seen-chain ranker (casmi26-clean-ranker-seen)', '',
                 'LightGBM lambdarank fitted by `solutions/fusion-v4n/clean/fit_ranker.py` on rows of `clean/ranker_rows.py --mode seen`',
                 '(engine of `nb/embed/clean_engine.py` with the all-data FPNet fpnet_own_all.pt of `clean/train_fpnet.py` in the engine',
                 'bank and the three model_views slots, families model_views / analog_struct / frag2, our res tables; PubChem probe with',
                 'fpnet_fold0.pt as the notebook\'s PC_NET). Molecules: train structures of every fold whose key has spectra in >= 2',
                 'libraries, class-1 view only (the query library\'s spectra of the answer hidden, the other libraries kept): the',
                 'structure is seen by the network exactly as a hidden class-1 molecule is. Serves lists with lib_max >= SEEN_GATE',
                 '(regime c1N; c1J = lists below 0.7 that were joined). No public ranker, no fe_A/B/D.'],
        'c0+seen': ['# TRAINING: C1b ranker (casmi26-clean-ranker-c1b)', '',
                    'LightGBM lambdarank fitted by `solutions/fusion-v4n/clean/fit_ranker.py` on the C0 rows of `clean/ranker_rows.py`',
                    '(structures of folds `hold` / `np` of `dmitriigluzdov/casmi26-fold-safe-fpnet/split.parquet`, unseen by fpnet_fold0;',
                    'views c1 / c2 / drop) plus class-1 rows of `clean/ranker_rows.py --mode seen --seen_folds train` (train structures',
                    'outside the split, seen by fpnet_fold0, with spectra in >= 2 libraries). Every row is built with fpnet_fold0.pt in the',
                    'engine bank and the three model_views slots of `nb/embed/clean_engine.py` (families model_views / analog_struct /',
                    'frag2, our res tables), so seen and unseen answers meet one network, as class-1 and class-2 test molecules do.',
                    'One chain, every lib_max. No public ranker, no fe_A/B/D.'],
    }[meta.get('rows_mode', 'c0')]
    L = HEAD + ['', '## Command', '', '```', meta['command'], '```', '',
                '## Inputs (sha256)', '', '| file | sha256 |', '|---|---|']
    L += [f'| `{k}` | `{v}` |' for k, v in sorted(meta['inputs'].items())]
    L += ['', '## Data and split', '',
          f"{meta['n_molecules']} molecules, {meta['n_lists']} lists ({meta['n_train_lists']} with the answer among the candidates, used "
          f"for fitting), {meta['n_rows']} candidate rows ({meta['n_train_rows']} fitted). Lists by regime (view + J joined / N not "
          f"joined): {meta['lists_by_regime']}.",
          f"CV: {meta['folds']} folds grouped by the generic Murcko scaffold of the answer (acyclic: formula), fold seed "
          f"{meta['fold_seed']}, {meta['n_scaffolds']} groups; molecules per fold {meta['folds_by_molecule']}. CV seeds "
          f"{meta['cv_seeds']} (predictions averaged); the exported boosters use every list with the answer, seeds {meta['seeds']}.", '',
          '## Parameters', '', '```', json.dumps(meta['params']), '```', '',
          f"{meta['n_features']} features (`features.json`).", '']
    if meta['cv']:
        L += ['## Out-of-fold MRR@25 by regime', '',
              '`c1` class-1-like (query library hidden), `c2` class-2-like (every spectrum of the answer hidden), `drop` answer',
              'removed from the pool (can return as a joined or generated row); `J` = PubChem rows joined (library_max < 0.7), `N` =',
              'not joined. MRR over all lists of the group (a list without the answer counts 0); `fz` = the fingerprint score',
              'alone; exposed = lists whose answer is a pool row and whose top row is a joined row.', '',
              '| group | lists | with answer | MRR | ± SE | top-1 | MRR f.z alone | exposed |', '|---|---|---|---|---|---|---|---|']
        for g, d in meta['cv'].items():
            if g == 'answer_listed':
                continue
            L.append(f"| {g} | {d['lists']} | {d['with_answer']} | {d['mrr']:.4f} | {d['se']:.4f} | {d['top1']:.4f} | {d['mrr_fz']:.4f} | {d['exposed']} |")
        L.append('')
    L += [f"LightGBM {meta['lightgbm']}, Python {meta['python']}, {meta['secs']:.0f} s.", '']
    open(os.path.join(out, 'TRAINING.md'), 'w').write('\n'.join(L))


if __name__ == '__main__':
    main()
