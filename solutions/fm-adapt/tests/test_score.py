"""fmadapt.score on synthetic spectra and panels: entropy similarity, prediction post-processing, aggregation, swap."""
import math

import numpy as np
import pandas as pd
import pytest
from fmadapt import score


def _entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def test_identical_spectra_score_one_and_disjoint_zero():
    mz = np.array([50.0, 81.07, 120.5, 300.2])
    it = np.array([1.0, 0.3, 0.05, 0.6])
    assert score.entropy_similarity(mz, it, mz, it) == pytest.approx(1.0)
    assert score.entropy_similarity(mz, it, mz + 5.0, it) == 0.0
    assert score.entropy_similarity(mz, it, np.empty(0), np.empty(0)) == 0.0
    assert score.entropy_similarity(mz, np.zeros(4), mz, it) == 0.0


@pytest.mark.parametrize('base, other, matched', [
    (100.0, 100.01, True),        # exactly 0.01 Da (absolute floor)
    (100.0, 100.0102, False),
    (1000.0, 1000.0199, True),    # 20 ppm of 1000 = 0.02 Da beats the 0.01 Da floor
    (1000.0, 1000.0211, False),
])
def test_tolerance_edge(base, other, matched):
    sim = score.entropy_similarity([base], [1.0], [other], [1.0])
    assert sim == (pytest.approx(1.0) if matched else 0.0)


def test_similarity_is_symmetric_and_equals_entropy_form():
    rng = np.random.default_rng(3)
    for _ in range(20):
        mz_a = np.sort(rng.uniform(50, 500, 12))
        mz_b = np.concatenate([mz_a[:6] + rng.uniform(-0.004, 0.004, 6), rng.uniform(50, 500, 5)])
        it_a, it_b = rng.uniform(0.01, 1, len(mz_a)), rng.uniform(0.01, 1, len(mz_b))
        s_ab = score.entropy_similarity(mz_a, it_a, mz_b, it_b)
        assert s_ab == pytest.approx(score.entropy_similarity(mz_b, it_b, mz_a, it_a))
        # 1 - (2 S_mix - S_A - S_B) / ln 4 with the mixed spectrum built from the same matching
        pa, pb = score.weighted_probabilities(it_a), score.weighted_probabilities(it_b)
        ia, ib = score.match_peaks(mz_a, mz_b, wa=pa, wb=pb)
        mix = np.concatenate([pa[ia] + pb[ib], np.delete(pa, ia), np.delete(pb, ib)]) / 2
        expected = 1 - (2 * _entropy(mix) - _entropy(pa) - _entropy(pb)) / math.log(4)
        assert s_ab == pytest.approx(expected, abs=1e-9)
        assert 0.0 < s_ab < 1.0


def test_low_entropy_spectrum_is_weighted():
    p = score.weighted_probabilities([1.0, 0.01])
    raw = np.array([1.0, 0.01]) / 1.01
    s = _entropy(raw)
    w = raw ** (0.25 + 0.25 * s)
    assert p == pytest.approx(w / w.sum())
    flat = np.ones(30)                      # entropy ln 30 > 3: unweighted
    assert score.weighted_probabilities(flat) == pytest.approx(flat / 30)


def test_postprocess_prediction():
    mz = [300.0, 100.0, 100.0, 200.0, 50.0, 400.0, np.nan]
    it = [0.5, 0.2, 0.8, 0.0, -1.0, 0.1, 1.0]
    out_mz, out_it = score.postprocess_prediction(mz, it, top_k=2)
    assert out_mz.tolist() == [100.0, 300.0]          # merged 100 (max 0.8) and 300 kept; m/z sorted
    assert out_it.tolist() == pytest.approx([1.0, 0.625])
    full_mz, full_it = score.postprocess_prediction(mz, it)
    assert full_mz.tolist() == [100.0, 300.0, 400.0]
    assert full_it.max() == pytest.approx(1.0)
    e_mz, e_it = score.postprocess_prediction([10.0], [0.0])
    assert len(e_mz) == 0 and len(e_it) == 0


def _panel():
    """Three positive queries (q2 has no covered spectrum), two negative ones; two candidates each."""
    spectra = [
        # query_id, spec, mode, adduct, msp_adduct, ce, mz, it
        (1, 'r10', 1, '[M+H]+', '[M+H]+', 40.0, [100.0, 150.0], [1.0, 0.5]),
        (1, 'r11', 1, '[M+Na]+', '[M+Na]+', 20.0, [120.0], [1.0]),
        (1, 'r12', 1, '[M+H]+', '[M+H]+', np.nan, [100.0], [1.0]),            # no CE: not covered
        (2, 'r20', 1, '[M+2H]2+', None, 40.0, [90.0], [1.0]),                 # unmapped adduct: not covered
        (3, 'r30', 1, '[M+H]+', '[M+H]+', 60.0, [200.0], [1.0]),
        (4, 'r40', 0, '[M-H]-', '[M-H]-', 40.0, [80.0], [1.0]),
        (5, 'r50', 0, '[M-H]-', '[M-H]-', 20.0, [70.0], [1.0]),
    ]
    q = pd.DataFrame(spectra, columns=['query_id', 'spec', 'mode', 'adduct', 'msp_adduct', 'ce', 'mz', 'it'])
    q['instrument'] = 'QTOF'
    q['ce'] = q['ce'].astype(np.float32)
    c = pd.DataFrame([(qid, o, f'K{qid}{o}', f'S{qid}{o}', o == 0) for qid in (1, 2, 3, 4, 5) for o in (0, 1)],
                     columns=['query_id', 'order', 'cand_ikey', 'smiles', 'is_truth'])
    return q, c


def test_scoring_plan_uses_only_covered_spectra():
    q, c = _panel()
    plan = score.scoring_plan(q, c)
    assert sorted(set(plan['spec'])) == ['r10', 'r11', 'r30', 'r40', 'r50']
    assert len(plan) == 2 * 5                          # 2 candidates x covered spectra
    keys = score.needed_keys(plan)
    assert ('S10', '[M+Na]+', 20.0, 'QTOF') in set(keys.itertuples(index=False, name=None))


def test_score_panel_aggregates_mean_and_counts():
    q, c = _panel()
    good = (np.array([100.0, 150.0]), np.array([1.0, 0.5], np.float32))
    preds = {('S10', '[M+H]+', 40.0, 'QTOF'): good,                       # sim 1 on r10
             ('S10', '[M+Na]+', 20.0, 'QTOF'): (np.array([500.0]), np.array([1.0], np.float32)),   # sim 0 on r11
             ('S11', '[M+H]+', 40.0, 'QTOF'): good,
             ('S11', '[M+Na]+', 20.0, 'QTOF'): None,                      # failed prediction: skipped
             ('S30', '[M+H]+', 60.0, 'QTOF'): (np.array([200.0]), np.array([1.0], np.float32))}
    scores, spec = score.score_panel(q, c, preds)
    s = scores.set_index('cand_ikey')
    assert s.loc['K10', 'score'] == pytest.approx(0.5) and s.loc['K10', 'n_spec'] == 2
    assert s.loc['K11', 'score'] == pytest.approx(1.0) and s.loc['K11', 'n_spec'] == 1
    assert math.isnan(s.loc['K20', 'score']) and s.loc['K20', 'n_spec'] == 0     # query without covered spectrum
    assert s.loc['K30', 'score'] == pytest.approx(1.0)
    assert math.isnan(s.loc['K31', 'score'])                                    # key absent from preds
    assert list(scores.columns) == ['query_id', 'cand_ikey', 'score', 'n_spec']
    assert scores['score'].dtype == np.float32 and scores['n_spec'].dtype == np.int16
    assert list(scores['cand_ikey']) == list(c['cand_ikey'])
    assert set(spec.columns) == {'query_id', 'spec', 'cand_ikey', 'sim'}
    dup = pd.concat([c, c.iloc[:1]])
    with pytest.raises(ValueError):
        score.score_panel(q, dup, preds)


def test_swap_donors_are_a_same_mode_derangement():
    rows = [(qid, f'r{qid}', int(qid % 3 == 0)) for qid in range(1, 40)]
    q = pd.DataFrame(rows, columns=['query_id', 'spec', 'mode'])
    donors = score.swap_donors(q, seed=0)
    modes = dict(zip(q['query_id'], q['mode']))
    assert set(donors) == set(q['query_id'])
    assert all(d != k for k, d in donors.items())
    assert all(modes[d] == modes[k] for k, d in donors.items())
    assert sorted(donors.values()) == sorted(donors)                 # a permutation: every query donates once
    assert donors == score.swap_donors(q, seed=0)
    assert donors != score.swap_donors(q, seed=1)


def test_swap_lone_mode_query_has_no_donor_and_swap_scores_use_donor_spectra():
    q, c = _panel()
    q = q[q['query_id'] != 5]
    c = c[c['query_id'] != 5]
    donors = score.swap_donors(q, seed=0)
    assert 4 not in donors                                          # only negative query left
    plan = score.scoring_plan(q, c, donors)
    for qid, part in plan.groupby('query_id'):
        assert set(part['spec']) == set(q.loc[q['query_id'] == donors[qid], 'spec']) & set(plan['spec'])
    scores, _ = score.score_panel(q, c, {}, donors)
    assert scores.loc[scores['query_id'] == 4, 'n_spec'].eq(0).all()


def _entries(n):
    """Synthetic prediction entries (smiles, name, ce, adduct, instrument, ikey) with repeated SMILES."""
    return [(f'S{(7 * i) % 23}', f'pred_{i}', float(20 + i % 3), '[M+H]+', 'QTOF', '') for i in range(n)]


def _n_atoms(smi):
    return int(smi[1:]) % 5


@pytest.mark.parametrize('n, chunk, batch', [(0, 10, 4), (1, 10, 4), (37, 10, 4), (40, 8, 8), (37, 3, 4)])
def test_chunk_bounds_cover_entries_in_batch_multiples(n, chunk, batch):
    bounds = score.chunk_bounds(n, chunk, batch)
    starts = [0] + [b for _, b in bounds[:-1]]
    assert [a for a, _ in bounds] == starts[:len(bounds)]            # contiguous from 0
    assert sum(b - a for a, b in bounds) == n
    assert all((b - a) % batch == 0 for a, b in bounds[:-1])


def test_chunked_batches_equal_one_pass():
    """Chunks of the globally sorted entries, each re-sorted like GraphormerFeatDataset, give the same batches."""
    batch = 4
    ordered = score.sort_entries(_entries(53), _n_atoms)
    one_pass = [ordered[i:i + batch] for i in range(0, len(ordered), batch)]
    chunked = []
    for a, b in score.chunk_bounds(len(ordered), 10, batch):
        part = score.sort_entries(ordered[a:b], _n_atoms)
        chunked += [part[i:i + batch] for i in range(0, len(part), batch)]
    assert chunked == one_pass


def test_run_chunks_retries_a_failed_chunk_once_with_safe_settings():
    calls, got, logs = [], {}, []

    def predict(chunk, bs, workers):
        calls.append((chunk[0][1], bs, workers))
        if chunk[0][1] == 'pred_10' and workers > 0:
            raise RuntimeError('DataLoader worker (pid 1) is killed by signal: Killed.')
        return {e[1]: e[2] for e in chunk}

    score.run_chunks(_entries(25), predict, 10, 5, 2, got.update, tag='panel=x', log=logs.append)
    assert calls == [('pred_0', 5, 2), ('pred_10', 5, 2), ('pred_10', score.RETRY_BATCH_SIZE, 0), ('pred_20', 5, 2)]
    assert len(got) == 25
    chunk_lines = [line for line in logs if line.startswith('FMADAPT_SCORE_CHUNK')]
    assert len(chunk_lines) == 3 and 'retried=True' in chunk_lines[1] and 'panel=x' in chunk_lines[0]


def test_failed_chunk_keeps_earlier_parts_and_rerun_resumes(tmp_path):
    folder = str(tmp_path / 'predictions')
    keys = [(f'S{i}', '[M+H]+', 20.0, 'QTOF') for i in range(12)]
    pred = (np.array([100.0, 150.0]), np.array([1.0, 0.5], np.float32))

    def store(preds):
        score.save_cache_part(folder, preds)

    def broken(chunk, bs, workers):
        if chunk[0][0] == 'S8':
            raise RuntimeError('CUDA out of memory')
        return {k: pred for k in chunk}

    with pytest.raises(RuntimeError):
        score.run_chunks(keys, broken, 4, 4, 2, store, log=lambda _: None)
    cache = score.load_cache(folder)
    assert set(cache) == set(keys[:8])
    assert cache[keys[0]][0].tolist() == [100.0, 150.0] and cache[keys[0]][1].dtype == np.float32
    missing = [k for k in keys if k not in cache]
    seen = []
    score.run_chunks(missing, lambda c, bs, w: seen.extend(c) or {k: None for k in c}, 4, 4, 2, store,
                     log=lambda _: None)
    assert seen == keys[8:]
    cache = score.load_cache(folder)
    assert set(cache) == set(keys) and cache[keys[9]] is None
    assert score.load_cache(str(tmp_path / 'absent')) == {}
