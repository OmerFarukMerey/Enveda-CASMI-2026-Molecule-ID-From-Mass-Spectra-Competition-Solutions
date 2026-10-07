"""Gate 1 (pre-registered 2026-10-05 in IlkerOS fm-adapt-plan.md, "Kapı 1"): fine-tuned vs official GLACIER.

Per query: tie-aware expected RR@25 of the truth from the candidate scores (NaN scores rank last), isoranker.evaluate.
Queries without a covered spectrum (msp_adduct set and finite ce) are excluded and counted. All three must hold:
  c1  np_b positive mode: paired bootstrap (10,000) of RR(ft) - RR(base), 95 % CI lower bound > 0.
  c2  np_b negative mode: paired bootstrap of RR(ft) - random-expected RR, 95 % CI lower bound > 0.
  c3  holdout_b positive mode: mean RR(ft) - RR(base) >= -1 standard error (no forgetting).
Report only: full np_b, base negative vs random, np_b slices by adduct and CE (per query, only the spectra of that
slice, from <panel>.spec_scores.parquet), xinst_a, spectrum-swap control vs random (shortcut flag when the fine-tuned
swap MRR is significantly above random).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from fmadapt.score import covered_spectra, isoranker_evaluate, query_modes

evaluate = isoranker_evaluate()
expected_rr, paired_bootstrap = evaluate.expected_rr, evaluate.paired_bootstrap
random_rr, to_markdown = evaluate.random_rr, evaluate.to_markdown

N_BOOT = 10_000
SEED = 2026
POSITIVE, NEGATIVE = 1, 0


def per_query_rr(queries: pd.DataFrame, cands: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """One row per query: query_id, mode, n_candidates, covered (has a covered spectrum), rr (expected RR@25, NaN when
    not covered), rr_random. Candidates are ranked in `order` order; exactly one is_truth per query."""
    s = cands[['query_id', 'order', 'cand_ikey', 'is_truth']].merge(
        scores[['query_id', 'cand_ikey', 'score']], on=['query_id', 'cand_ikey'], how='left', validate='one_to_one')
    s = s.sort_values(['query_id', 'order'], kind='stable')
    covered = set(covered_spectra(queries)['query_id'].tolist())
    modes = query_modes(queries)
    recs = []
    for qid, part in s.groupby('query_id', sort=True):
        truth = np.flatnonzero(part['is_truth'].to_numpy(bool))
        if len(truth) != 1:
            raise ValueError(f'query {qid}: expected exactly one truth candidate, found {len(truth)}')
        is_cov = qid in covered
        rr = expected_rr(part['score'].astype(np.float64).tolist(), int(truth[0])) if is_cov else math.nan
        recs.append({'query_id': qid, 'mode': int(modes[qid]), 'n_candidates': len(part), 'covered': is_cov,
                     'rr': rr, 'rr_random': random_rr(len(part))})
    return pd.DataFrame(recs)


def paired(base: pd.DataFrame, ft: pd.DataFrame, mode=None, ref: str = 'rr'):
    """(ft rr, base `ref` column) over queries covered in both per-query frames, optionally of one ion mode; ref='rr'
    pairs with the base model, ref='rr_random' with the random-expected RR."""
    m = ft.merge(base, on='query_id', suffixes=('_ft', '_base'))
    m = m[m['covered_ft'] & m['covered_base']]
    if mode is not None:
        m = m[m['mode_ft'] == mode]
    return m['rr_ft'].to_numpy(np.float64), m[f'{ref}_base'].to_numpy(np.float64)


def bootstrap_row(a, b, label, n_boot=N_BOOT, seed=SEED) -> dict:
    """paired_bootstrap(a, b) as a flat dict with a row label (a = candidate, b = reference)."""
    res = paired_bootstrap(a, b, n_boot, seed)
    return {'row': label, **res}


def ft_vs_base(base, ft, label, n_boot=N_BOOT, seed=SEED, mode=None) -> dict:
    """bootstrap_row of fine-tuned vs base RR over queries covered in both (optionally one ion mode)."""
    a, b = paired(base, ft, mode)
    return bootstrap_row(a, b, label, n_boot, seed)


def condition_c1(base_np, ft_np, n_boot=N_BOOT, seed=SEED) -> dict:
    a, b = paired(base_np, ft_np, POSITIVE)
    r = bootstrap_row(a, b, 'c1 np_b pos: ft - base', n_boot, seed)
    r['pass'] = bool(r['n'] > 0 and r['lo'] > 0)
    r['rule'] = 'CI95 lower > 0'
    return r


def condition_c2(base_np, ft_np, n_boot=N_BOOT, seed=SEED) -> dict:
    a, b = paired(base_np, ft_np, NEGATIVE, ref='rr_random')
    r = bootstrap_row(a, b, 'c2 np_b neg: ft - random', n_boot, seed)
    r['pass'] = bool(r['n'] > 0 and r['lo'] > 0)
    r['rule'] = 'CI95 lower > 0'
    return r


def condition_c3(base_hb, ft_hb, n_boot=N_BOOT, seed=SEED) -> dict:
    a, b = paired(base_hb, ft_hb, POSITIVE)
    r = bootstrap_row(a, b, 'c3 holdout_b pos: ft - base', n_boot, seed)
    r['pass'] = bool(r['n'] > 0 and r['delta'] >= -r['se'])
    r['rule'] = 'delta >= -1 SE'
    return r


def vs_random(per_q: pd.DataFrame, label, mode=None, n_boot=N_BOOT, seed=SEED) -> dict:
    """Bootstrap of RR - random-expected RR over covered queries (optionally one mode)."""
    p = per_q[per_q['covered']]
    if mode is not None:
        p = p[p['mode'] == mode]
    return bootstrap_row(p['rr'].to_numpy(np.float64), p['rr_random'].to_numpy(np.float64), label, n_boot, seed)


def slice_scores(cands: pd.DataFrame, spec_scores: pd.DataFrame, specs) -> pd.DataFrame:
    """Candidate scores using only the given spectra: mean sim per (query_id, cand_ikey), NaN when none."""
    sub = spec_scores[spec_scores['spec'].isin(set(specs))]
    agg = sub.groupby(['query_id', 'cand_ikey'], sort=False)['sim'].mean().rename('score').reset_index()
    return cands[['query_id', 'cand_ikey']].merge(agg, on=['query_id', 'cand_ikey'], how='left')


def slice_rows(queries, cands, base_spec, ft_spec, column, n_boot=N_BOOT, seed=SEED) -> list[dict]:
    """ft - base per value of a query-spectrum column (mode, adduct or ce): each query restricted to its covered spectra
    with that value (queries without one are left out of the slice)."""
    cov = covered_spectra(queries)
    rows = []
    for value, part in cov.groupby(column, sort=True):
        q = queries[queries['query_id'].isin(set(part['query_id']))]
        q = q[q['spec'].isin(set(part['spec']))]
        c = cands[cands['query_id'].isin(set(part['query_id']))]
        b = per_query_rr(q, c, slice_scores(c, base_spec, part['spec']))
        f = per_query_rr(q, c, slice_scores(c, ft_spec, part['spec']))
        row = ft_vs_base(b, f, f'np_b {column}={value}: ft - base', n_boot, seed)
        row['mrr_random'] = float(b['rr_random'].mean()) if len(b) else math.nan
        rows.append(row)
    return rows


def evaluate_gate(panels: dict, base: dict, ft: dict, base_swap=None, ft_swap=None, base_spec=None, ft_spec=None,
                  n_boot=N_BOOT, seed=SEED) -> dict:
    """Gate 1 verdict.

    panels: {name: (queries, cands)} with np_b and holdout_b (xinst_a optional); base / ft: {name: scores frame};
    base_swap / ft_swap: {name: swap scores} (np_b used); base_spec / ft_spec: {name: spec_scores} (np_b slices).
    Returns {'pass', 'failed', 'conditions', 'report', 'excluded'}.
    """
    pq = {}
    for name, (queries, cands) in panels.items():
        if name in base and name in ft:
            pq[name] = (per_query_rr(queries, cands, base[name]), per_query_rr(queries, cands, ft[name]))
    for need in ('np_b', 'holdout_b'):
        if need not in pq:
            raise ValueError(f'Gate 1 needs base and fine-tuned scores for {need}')
    (b_np, f_np), (b_hb, f_hb) = pq['np_b'], pq['holdout_b']
    conditions = [condition_c1(b_np, f_np, n_boot, seed), condition_c2(b_np, f_np, n_boot, seed),
                  condition_c3(b_hb, f_hb, n_boot, seed)]
    report = [ft_vs_base(b_np, f_np, 'np_b all: ft - base', n_boot, seed),
              vs_random(f_np, 'np_b all: ft - random', None, n_boot, seed),
              vs_random(b_np, 'np_b all: base - random', None, n_boot, seed),
              vs_random(b_np, 'np_b neg: base - random', NEGATIVE, n_boot, seed)]
    if 'xinst_a' in pq:
        b_x, f_x = pq['xinst_a']
        report.append(ft_vs_base(b_x, f_x, 'xinst_a all: ft - base', n_boot, seed))
        report.append(vs_random(f_x, 'xinst_a all: ft - random', None, n_boot, seed))
    shortcut = None
    queries_np, cands_np = panels['np_b']
    for tag, swaps in (('ft', ft_swap), ('base', base_swap)):
        if swaps and 'np_b' in swaps:
            row = vs_random(per_query_rr(queries_np, cands_np, swaps['np_b']), f'np_b swap {tag}: swap - random',
                            None, n_boot, seed)
            report.append(row)
            if tag == 'ft':
                shortcut = bool(row['n'] > 0 and row['lo'] > 0)
    if base_spec and ft_spec and 'np_b' in base_spec and 'np_b' in ft_spec:
        for column in ('mode', 'adduct', 'ce'):
            report += slice_rows(queries_np, cands_np, base_spec['np_b'], ft_spec['np_b'], column, n_boot, seed)
    excluded = {name: int((~f['covered']).sum()) for name, (_, f) in pq.items()}
    failed = [c['row'].split()[0] for c in conditions if not c['pass']]
    return {'pass': not failed, 'failed': failed, 'conditions': conditions, 'report': report,
            'shortcut_flag': shortcut, 'excluded_uncovered_queries': excluded, 'n_boot': n_boot, 'seed': seed}


TABLE_COLUMNS = ('row', 'n', 'mean_a', 'mean_b', 'delta', 'se', 'lo', 'hi', 'wins', 'losses', 'ties')


def to_text(result: dict) -> str:
    """Markdown: conditions table (with rule and pass), report table, exclusions, shortcut flag, verdict line."""
    cond = pd.DataFrame(result['conditions'])[[*TABLE_COLUMNS, 'rule', 'pass']]
    rep = pd.DataFrame(result['report'])
    rep = rep[[c for c in TABLE_COLUMNS if c in rep.columns]]
    verdict = 'PASS' if result['pass'] else f'FAIL ({", ".join(result["failed"])})'
    lines = ['## Gate 1 conditions (mean_a = candidate, mean_b = reference; MRR@25)', '', to_markdown(cond),
             '## Report only', '', to_markdown(rep),
             f'Excluded queries without a covered spectrum: {result["excluded_uncovered_queries"]}', '',
             f'Swap-control shortcut flag (ft swap MRR > random, CI95 lower > 0): {result["shortcut_flag"]}', '',
             f'GATE1: {verdict}', '']
    return '\n'.join(lines)
