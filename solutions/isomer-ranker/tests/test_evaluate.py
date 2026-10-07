"""Behavioural tests for isoranker.evaluate (tie-aware ranks, bootstrap, summaries)."""

import math

import compare_runs
import numpy as np
import pandas as pd
import pytest
from isoranker.evaluate import (
    expected_rr,
    expected_top1,
    paired_bootstrap,
    query_metrics,
    random_rr,
    rank_distribution,
    summarise,
    to_markdown,
)


def test_truth_tied_with_three_at_top():
    scores = [0.9, 0.9, 0.9, 0.9, 0.1]
    assert expected_rr(scores, 2) == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)
    assert expected_top1(scores, 2) == pytest.approx(0.25)


def test_truth_strictly_best():
    assert expected_rr([0.1, 0.99, 0.5], 1) == 1.0
    assert expected_top1([0.1, 0.99, 0.5], 1) == 1.0


def test_unscored_truth_ranks_after_scored():
    scores = [0.2, None, float("nan"), 0.5, None]
    assert rank_distribution(scores, 1) == (2, 2)
    assert expected_rr(scores, 1) == pytest.approx((1 / 3 + 1 / 4 + 1 / 5) / 3)
    assert expected_top1(scores, 1) == 0.0


def test_scored_truth_beats_unscored():
    assert rank_distribution([None, 0.0, float("nan")], 1) == (0, 0)


def test_cutoff_at_rank_26():
    scores = [1.0 + i for i in range(25)] + [0.5]
    assert expected_rr(scores, 25) == 0.0


def test_ties_spanning_cutoff():
    # 23 better, truth tied with 3 others -> ranks 24..27, only 24 and 25 count.
    scores = [10.0 + i for i in range(23)] + [1.0] * 4
    assert expected_rr(scores, 23) == pytest.approx((1 / 24 + 1 / 25) / 4)


@pytest.mark.parametrize("n", [1, 5, 40])
def test_random_rr_matches_all_equal(n):
    assert random_rr(n) == pytest.approx(expected_rr([0.3] * n, 0))


def test_random_rr_empty():
    assert random_rr(0) == 0.0


def test_bootstrap_deterministic_and_bracketing():
    rng = np.random.default_rng(0)
    b = rng.random(200)
    a = b + 0.2 + rng.normal(0, 0.05, 200)
    r1 = paired_bootstrap(a, b, n_boot=2000, seed=7)
    r2 = paired_bootstrap(a, b, n_boot=2000, seed=7)
    assert r1 == r2
    assert 0 < r1["lo"] <= r1["delta"] <= r1["hi"]
    assert r1["n"] == 200 and r1["se"] > 0


def test_bootstrap_counts_and_single_query():
    r = paired_bootstrap([1.0, 0.5, 0.2, 0.3], [0.5, 0.5, 0.4, 0.3], n_boot=100)
    assert (r["wins"], r["losses"], r["ties"]) == (1, 1, 2)
    assert paired_bootstrap([1.0], [0.0], n_boot=10)["se"] == 0.0


def test_bootstrap_length_mismatch():
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 2.0], [1.0])


def test_summarise_and_markdown():
    df = pd.DataFrame({
        "rr_base": [0.5, 0.2, 1.0, 0.0, 0.25],
        "rr_new": [1.0, 0.5, 1.0, 0.1, 0.25],
        "split": ["x", "y", "x", "y", "z"],
    })
    s = summarise(df, ["base", "new"], by=["split"], baseline="base", n_boot=200)
    assert s.iloc[0]["split"] == "ALL"
    assert s.iloc[0]["n"] == 5 and s.iloc[1:]["n"].sum() == 5
    assert s.iloc[0]["mrr_new"] == pytest.approx(df["rr_new"].mean())
    assert {"d_new", "lo_new", "hi_new"} <= set(s.columns)
    assert not {"d_base", "lo_base", "hi_base"} & set(s.columns)
    md = to_markdown(s)
    lines = md.strip().splitlines()
    assert lines[0].startswith("| split") and set(lines[1]) <= set("|-")
    assert len(lines) == 2 + len(s)
    assert "| ALL | 5 | 0.3900 | 0.5700 |" in lines[2]  # mrr_base = 1.95/5, mrr_new = 2.85/5


def test_summarise_without_baseline_has_no_deltas():
    df = pd.DataFrame({"rr_a": [1.0, 0.0]})
    s = summarise(df, ["a"])
    assert list(s.columns) == ["n", "mrr_a"] and len(s) == 1
    assert not math.isnan(s.iloc[0]["mrr_a"])


def test_query_metrics_matched_swap_and_label_free():
    # truth (index 1): not a training positive, in train; decoys: two train_pos, one COCONUT-only, one in_train only
    scores = [0.9, 0.5, 0.8, 0.1, 0.6]
    swap = [0.2, 0.1, 0.3, 0.0, 0.4]
    in_train = [True, True, True, False, True]
    train_pos = [True, False, True, False, False]
    m = query_metrics(scores, swap, 1, in_train, train_pos)
    assert m["rr"] == pytest.approx(1 / 4)
    assert m["n_matched"] == 2 and m["rr_matched"] == pytest.approx(1 / 2)  # vs 0.1 and 0.6 only
    assert m["rr_swap"] == pytest.approx(1 / 4) and m["gain"] == pytest.approx(0.0)
    assert m["rr_lab_in_train"] == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)
    assert m["rr_lab_train_pos"] == pytest.approx((1 / 3 + 1 / 4 + 1 / 5) / 3)
    assert m["rr_lab_not_train_pos"] == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)


def test_query_metrics_matched_nan_without_same_status_decoys():
    m = query_metrics([0.1, 0.9], [0.5, 0.5], 0, [True, False], [False, True])
    assert m["n_matched"] == 0 and math.isnan(m["rr_matched"])
    assert m["rr"] == 0.5 and m["rr_swap"] == 0.75 and m["gain"] == pytest.approx(-0.25)


def _write_metrics(run, panel, rows):
    (run / "scores").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["query_id", "rr", "rr_matched", "gain"]).to_parquet(
        run / "scores" / f"{panel}.metrics.parquet")


def test_compare_runs_metrics(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    for panel in ("np_b", "holdout_b"):
        _write_metrics(a, panel, [(f"{panel}:1", 0.5, 0.5, 0.1), (f"{panel}:2", 1.0, np.nan, 0.2),
                                  (f"{panel}:3", 0.2, 0.2, 0.0)])
        _write_metrics(b, panel, [(f"{panel}:1", 1.0, 1.0, 0.4), (f"{panel}:2", 1.0, np.nan, 0.3)])
    df, md = compare_runs.compare([str(a), str(b)], ["a", "b"], ["np_b", "holdout_b"])
    assert len(df) == 4  # :3 is scored by run a only
    assert md.count("# metric:") == 3 and "np_b+holdout_b" in md
    assert compare_runs.main(["--runs", str(a), str(b), "--names", "a,b", "--panels", "np_b,holdout_b",
                              "--metric", "matched"]) == 0
    out = capsys.readouterr().out
    assert out.count("# metric:") == 1 and "| np_b | 1 | 0.5000 | 1.0000 | 0.5000 |" in out
    _, md = compare_runs.compare([str(a), str(b)], ["a", "b"], ["np_b"], ("gain",))
    assert "| np_b | 2 | 0.1500 | 0.3500 | 0.2000 |" in md and "np_b+holdout_b" not in md
