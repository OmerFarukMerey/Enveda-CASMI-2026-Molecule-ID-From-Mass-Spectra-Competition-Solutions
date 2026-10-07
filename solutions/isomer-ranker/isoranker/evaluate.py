"""Evaluation helpers: tie-aware expected reciprocal rank, shortcut-control panel metrics, paired bootstrap, summaries."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd


def _value(score) -> float:
    """Score as float; None and NaN become NaN (unscored)."""
    return math.nan if score is None else float(score)


def rank_distribution(scores: Sequence[float | None], truth_index: int) -> tuple[int, int]:
    """Return (n_better, n_tied_others) for the truth; unscored candidates rank after scored ones."""
    values = [_value(s) for s in scores]
    flags = [not math.isnan(v) for v in values]
    if flags[truth_index]:
        t = values[truth_index]
        better = sum(1 for v, f in zip(values, flags) if f and v > t)
        tied = sum(1 for i, (v, f) in enumerate(zip(values, flags)) if f and i != truth_index and v == t)
        return better, tied
    better = sum(flags)
    tied = sum(1 for i, f in enumerate(flags) if not f and i != truth_index)
    return better, tied


def expected_rr(scores: Sequence[float | None], truth_index: int, max_rank: int = 25) -> float:
    """Mean reciprocal rank of the truth with its rank uniform over its tie block (0 beyond max_rank)."""
    better, tied = rank_distribution(scores, truth_index)
    ranks = range(better + 1, better + tied + 2)
    return sum(1.0 / r for r in ranks if r <= max_rank) / (tied + 1)


def expected_top1(scores: Sequence[float | None], truth_index: int) -> float:
    """Probability that the truth is ranked first under the uniform tie model."""
    better, tied = rank_distribution(scores, truth_index)
    return 1.0 / (tied + 1) if better == 0 else 0.0


def random_rr(n_candidates: int, max_rank: int = 25) -> float:
    """Expected reciprocal rank of a uniformly random ordering of n candidates."""
    if n_candidates <= 0:
        return 0.0
    return sum(1.0 / r for r in range(1, min(n_candidates, max_rank) + 1)) / n_candidates


METRIC_COLUMNS = ("rr", "top1", "rr_matched", "n_matched", "rr_swap", "gain", "rr_lab_in_train", "rr_lab_train_pos",
                  "rr_lab_not_train_pos")


def query_metrics(scores, swap_scores, truth_index: int, in_train, train_pos) -> dict:
    """Per-query metrics with membership and spectrum-swap controls.

    rr/top1: full candidate list. rr_matched: truth plus only the wrong candidates whose train_pos equals the truth's
    (NaN when there are none; n_matched counts them). rr_swap: truth RR when the query's candidates are scored with a
    different query's spectra; gain = rr - rr_swap. rr_lab_*: label-free references that score candidates by
    in_train, train_pos and not train_pos alone.
    """
    scores = np.asarray(scores, dtype=np.float64)
    in_train = np.asarray(in_train, dtype=bool)
    train_pos = np.asarray(train_pos, dtype=bool)
    keep = train_pos == train_pos[truth_index]
    n_matched = int(keep.sum()) - 1
    rr = expected_rr(scores.tolist(), truth_index)
    rr_swap = expected_rr(np.asarray(swap_scores, dtype=np.float64).tolist(), truth_index)
    return {
        "rr": rr,
        "top1": expected_top1(scores.tolist(), truth_index),
        "rr_matched": expected_rr(scores[keep].tolist(), int(keep[:truth_index].sum())) if n_matched else math.nan,
        "n_matched": n_matched,
        "rr_swap": rr_swap,
        "gain": rr - rr_swap,
        "rr_lab_in_train": expected_rr(in_train.astype(np.float64).tolist(), truth_index),
        "rr_lab_train_pos": expected_rr(train_pos.astype(np.float64).tolist(), truth_index),
        "rr_lab_not_train_pos": expected_rr((~train_pos).astype(np.float64).tolist(), truth_index),
    }


def panel_metrics(queries: pd.DataFrame, cands: pd.DataFrame, scores, swap_scores, truths) -> pd.DataFrame:
    """query_metrics per query (cands in (query order, order) order, one score array per query) plus query_id, mode
    and n_candidates."""
    bounds = np.cumsum([0] + [len(s) for s in scores])
    in_train = cands["in_train"].to_numpy(dtype=bool)
    train_pos = cands["train_pos"].to_numpy(dtype=bool)
    recs = [query_metrics(s, w, t, in_train[a:b], train_pos[a:b])
            for s, w, t, a, b in zip(scores, swap_scores, truths, bounds[:-1], bounds[1:])]
    out = pd.DataFrame(recs, columns=list(METRIC_COLUMNS))
    out.insert(0, "query_id", queries["query_id"].to_numpy())
    out["mode"] = queries["mode"].to_numpy()
    out["n_candidates"] = np.diff(bounds)
    return out


def paired_bootstrap(a, b, n_boot: int = 10000, seed: int = 2026) -> dict:
    """Paired bootstrap of mean(a - b) over queries: delta, se, 95% interval, wins/losses/ties."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"paired_bootstrap needs equal-length 1-D inputs, got {a.shape} and {b.shape}")
    n = len(a)
    d = a - b
    if n == 0:
        return {"n": 0, "mean_a": float("nan"), "mean_b": float("nan"), "delta": float("nan"),
                "se": 0.0, "lo": float("nan"), "hi": float("nan"), "wins": 0, "losses": 0, "ties": 0}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    chunk = max(1, 2_000_000 // n)
    for start in range(0, n_boot, chunk):
        stop = min(n_boot, start + chunk)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta": float(d.mean()),
        "se": float(d.std(ddof=1) / math.sqrt(n)) if n >= 2 else 0.0,
        "lo": float(lo),
        "hi": float(hi),
        "wins": int((d > 1e-12).sum()),
        "losses": int((d < -1e-12).sum()),
        "ties": int((np.abs(d) <= 1e-12).sum()),
    }


def _summary_row(part: pd.DataFrame, models, baseline, n_boot, seed) -> dict:
    row = {"n": len(part)}
    for m in models:
        row[f"mrr_{m}"] = float(part[f"rr_{m}"].mean()) if len(part) else float("nan")
    if baseline is not None:
        for m in models:
            if m == baseline:
                continue
            res = paired_bootstrap(part[f"rr_{m}"].to_numpy(), part[f"rr_{baseline}"].to_numpy(), n_boot, seed)
            row[f"d_{m}"], row[f"lo_{m}"], row[f"hi_{m}"] = res["delta"], res["lo"], res["hi"]
    return row


def summarise(df: pd.DataFrame, models, by=(), baseline=None, n_boot: int = 10000, seed: int = 2026) -> pd.DataFrame:
    """One row per slice of `by` (preceded by an 'ALL' row): n, mrr_<model>, and deltas vs baseline."""
    models = list(models)
    by = list(by)
    if baseline is not None and baseline not in models:
        raise ValueError(f"baseline {baseline!r} not in models {models}")
    rows = [{**{c: "ALL" for c in by}, **_summary_row(df, models, baseline, n_boot, seed)}]
    if by:
        for key, part in df.groupby(by, sort=True, dropna=False):
            key = key if isinstance(key, tuple) else (key,)
            rows.append({**dict(zip(by, key)), **_summary_row(part, models, baseline, n_boot, seed)})
    return pd.DataFrame(rows)


def _fmt(value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return "nan" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def to_markdown(summary: pd.DataFrame) -> str:
    """Render a summary frame as a plain markdown table (floats to 4 decimals)."""
    cols = [str(c) for c in summary.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for rec in summary.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v) for v in rec) + " |")
    return "\n".join(lines) + "\n"
