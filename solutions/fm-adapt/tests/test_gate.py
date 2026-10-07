"""fmadapt.gate on synthetic score tables: per-query RR, every Gate 1 condition passing and failing, report rows."""
import math

import numpy as np
import pandas as pd
import pytest
from fmadapt import gate

N_CAND = 6
N_BOOT = 400


def _panel(n_pos, n_neg, uncovered=()):
    """Queries 0..n-1 (first n_pos positive), one [M+H]+/[M-H]- spectrum each at CE 20 or 40; truth is order 0."""
    rows, cands = [], []
    for qid in range(n_pos + n_neg):
        pos = qid < n_pos
        rows.append({'query_id': qid, 'spec': f'r{qid}', 'mode': int(pos), 'adduct': '[M+H]+' if pos else '[M-H]-',
                     'msp_adduct': None if qid in uncovered else ('[M+H]+' if pos else '[M-H]-'),
                     'ce': np.float32(20 if qid % 2 else 40), 'instrument': 'QTOF'})
        cands += [{'query_id': qid, 'order': o, 'cand_ikey': f'K{qid}_{o}', 'is_truth': o == 0} for o in range(N_CAND)]
    return pd.DataFrame(rows), pd.DataFrame(cands)


def _scores(cands, truth_rank, modes=None, rng_seed=0):
    """Scores putting the truth at `truth_rank` (0 = best) for every query (or per mode via a dict)."""
    rng = np.random.default_rng(rng_seed)
    out = []
    for qid, part in cands.groupby('query_id'):
        r = truth_rank if modes is None else truth_rank[modes[qid]]
        if r == 'random':
            r = int(rng.integers(0, N_CAND))
        vals = np.linspace(1.0, 0.1, N_CAND)
        others = [v for i, v in enumerate(vals) if i != r]
        s = [vals[r]] + others
        out += [{'query_id': qid, 'cand_ikey': k, 'score': np.float32(v)} for k, v in zip(part['cand_ikey'], s)]
    return pd.DataFrame(out)


def _modes(q):
    return dict(zip(q['query_id'], q['mode']))


def _setup(ft_np, base_np, ft_hb, base_hb):
    np_q, np_c = _panel(30, 12)
    hb_q, hb_c = _panel(40, 0)
    m_np, m_hb = _modes(np_q), _modes(hb_q)
    panels = {'np_b': (np_q, np_c), 'holdout_b': (hb_q, hb_c)}
    base = {'np_b': _scores(np_c, base_np, m_np, 1), 'holdout_b': _scores(hb_c, base_hb, m_hb, 2)}
    ft = {'np_b': _scores(np_c, ft_np, m_np, 3), 'holdout_b': _scores(hb_c, ft_hb, m_hb, 4)}
    return panels, base, ft


def test_per_query_rr_ties_nan_and_coverage():
    q, c = _panel(3, 0, uncovered={2})
    s = pd.DataFrame({'query_id': c['query_id'], 'cand_ikey': c['cand_ikey'], 'score': 0.5})
    s.loc[(s['query_id'] == 1) & (c['order'] == 0), 'score'] = np.nan       # truth unscored -> ranks last
    s.loc[(s['query_id'] == 0) & (c['order'] > 2), 'score'] = 0.1          # truth tied with 2 others at the top
    r = gate.per_query_rr(q, c, s).set_index('query_id')
    assert r.loc[0, 'rr'] == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)
    assert r.loc[1, 'rr'] == pytest.approx(1 / N_CAND)
    assert not r.loc[2, 'covered'] and math.isnan(r.loc[2, 'rr'])
    assert r.loc[0, 'rr_random'] == pytest.approx(sum(1 / k for k in range(1, N_CAND + 1)) / N_CAND)


def test_gate_passes_when_all_conditions_hold():
    panels, base, ft = _setup({1: 0, 0: 0}, {1: 'random', 0: 'random'}, {1: 0}, {1: 0})
    res = gate.evaluate_gate(panels, base, ft, n_boot=N_BOOT)
    assert res['pass'] and res['failed'] == []
    assert [c['pass'] for c in res['conditions']] == [True, True, True]
    assert 'GATE1: PASS' in gate.to_text(res)


def test_c1_fails_without_positive_gain():
    panels, base, ft = _setup({1: 0, 0: 0}, {1: 0, 0: 'random'}, {1: 0}, {1: 0})
    res = gate.evaluate_gate(panels, base, ft, n_boot=N_BOOT)
    assert res['failed'] == ['c1']
    assert res['conditions'][0]['delta'] == 0.0
    assert 'GATE1: FAIL (c1)' in gate.to_text(res)


def test_c2_fails_when_negative_mode_is_not_above_random():
    panels, base, ft = _setup({1: 0, 0: N_CAND - 1}, {1: 'random', 0: 'random'}, {1: 0}, {1: 0})
    res = gate.evaluate_gate(panels, base, ft, n_boot=N_BOOT)
    assert res['failed'] == ['c2']
    assert res['conditions'][1]['n'] == 12


def test_c3_fails_on_forgetting_and_tolerates_noise_within_one_se():
    panels, base, ft = _setup({1: 0, 0: 0}, {1: 'random', 0: 'random'}, {1: 3}, {1: 0})
    res = gate.evaluate_gate(panels, base, ft, n_boot=N_BOOT)
    assert res['failed'] == ['c3']
    # mixed small gains and losses with a slightly negative mean stay within one standard error
    d = np.zeros(40)
    d[0], d[1] = 0.5, -0.6
    frame = pd.DataFrame({'query_id': np.arange(40), 'mode': 1, 'covered': True, 'rr_random': 0.3})
    c3 = gate.condition_c3(frame.assign(rr=0.5), frame.assign(rr=0.5 + d), n_boot=N_BOOT)
    assert c3['delta'] == pytest.approx(-0.0025) and c3['delta'] >= -c3['se'] and c3['pass']


def test_uncovered_queries_are_excluded_and_counted():
    panels, base, ft = _setup({1: 0, 0: 0}, {1: 'random', 0: 'random'}, {1: 0}, {1: 0})
    q, c = panels['np_b']
    q = q.copy()
    q.loc[q['query_id'].isin([0, 1, 40]), 'msp_adduct'] = None
    panels['np_b'] = (q, c)
    res = gate.evaluate_gate(panels, base, ft, n_boot=N_BOOT)
    assert res['excluded_uncovered_queries']['np_b'] == 3
    assert res['conditions'][0]['n'] == 28 and res['conditions'][1]['n'] == 11


def test_report_rows_swap_flag_and_slices():
    panels, base, ft = _setup({1: 0, 0: 0}, {1: 'random', 0: 'random'}, {1: 0}, {1: 0})
    np_q, np_c = panels['np_b']
    m = _modes(np_q)
    swap_random = {'np_b': _scores(np_c, {1: 'random', 0: 'random'}, m, 9)}
    swap_perfect = {'np_b': _scores(np_c, {1: 0, 0: 0}, m, 9)}
    spec = {}
    for name, s in (('base', base['np_b']), ('ft', ft['np_b'])):
        spec[name] = {'np_b': s.merge(np_c[['query_id', 'cand_ikey']]).assign(
            spec=lambda d: 'r' + d['query_id'].astype(str)).rename(columns={'score': 'sim'})}
    res = gate.evaluate_gate(panels, base, ft, base_swap=swap_random, ft_swap=swap_random,
                             base_spec=spec['base'], ft_spec=spec['ft'], n_boot=N_BOOT)
    labels = [r['row'] for r in res['report']]
    assert 'np_b swap ft: swap - random' in labels and 'np_b swap base: swap - random' in labels
    assert {'np_b adduct=[M+H]+: ft - base', 'np_b adduct=[M-H]-: ft - base', 'np_b ce=20.0: ft - base',
            'np_b ce=40.0: ft - base'} <= set(labels)
    rows = {r['row']: r for r in res['report']}
    assert rows['np_b adduct=[M-H]-: ft - base']['n'] == 12
    # one spectrum per query: the [M+H]+ slice is exactly the positive-mode comparison of condition c1
    assert rows['np_b adduct=[M+H]+: ft - base']['delta'] == pytest.approx(res['conditions'][0]['delta'])
    assert rows['np_b adduct=[M+H]+: ft - base']['n'] == 30
    assert res['shortcut_flag'] is False
    res = gate.evaluate_gate(panels, base, ft, ft_swap=swap_perfect, n_boot=N_BOOT)
    assert res['shortcut_flag'] is True and res['pass']          # report only: the flag does not change the verdict


def test_missing_required_panel_raises():
    panels, base, ft = _setup({1: 0, 0: 0}, {1: 'random', 0: 'random'}, {1: 0}, {1: 0})
    del ft['holdout_b']
    with pytest.raises(ValueError):
        gate.evaluate_gate(panels, base, ft, n_boot=N_BOOT)
