"""Compare fragmentation channels on the reranking proxy panels, paired on the same candidate lists.

Channels are parquets keyed by (query_row, 1-based position) with a `frag_score` column (-1 = unparseable), e.g. ours
(tools/evaluate_reranking.py) and fusion-v4n's re-scorer (tools/score_teammate_frag.py). `--combine A,B` writes two
combination channels next to the output: `rankavg` (mean of per-query percentile ranks) and `zmean` (mean of
per-query z-scores, shifted per query to be non-negative, which leaves the order unchanged).

Reported per panel (np, holdout_gnps, holdout_riken, holdout) over all manifest-selected queries (no candidates = 0):
first-stage order and frag-only reranking (ties keep the first-stage order); MRR@25, top-1 and recall@25 by candidate
key vs the query's identity aliases after key dedup, as in tools/evaluate_fusion.py. Then, per channel,
tools/evaluate_fusion.py's own tune/test selection (unchanged; optionally with the analog channel and library hits),
with per-query reciprocal ranks on its test split. Paired differences against `--reference` carry a percentile
bootstrap and a normal-approximation 95% CI.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.paths import DATA
from tools.build_validation import check_manifest
from tools.evaluate_fusion import Weights, _reciprocal, _split, fused_order, load, load_library
from tools.evaluate_fusion import run as run_fusion
from tools.evaluate_reranking import _panel_entries, _under_data

PANELS = ("np", "holdout_gnps", "holdout_riken", "holdout")


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks, ties get their average rank."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return (ends - (counts - 1) / 2.0)[inverse]


def combine(first: np.ndarray, second: np.ndarray, method: str) -> np.ndarray:
    """Per-query combination of two score vectors; any unparseable (< 0) candidate stays -1."""
    valid = (first >= 0) & (second >= 0)
    out = np.full(len(first), -1.0)
    count = int(valid.sum())
    if count == 0:
        return out
    parts = []
    for scores in (first[valid], second[valid]):
        if method == "rankavg":
            parts.append((_average_ranks(scores) - 1) / (count - 1) if count > 1 else np.ones(1))
        else:
            spread = float(scores.std())
            parts.append((scores - scores.mean()) / spread if spread > 0 else np.zeros(count))
    mixed = (parts[0] + parts[1]) / 2
    out[valid] = mixed - mixed.min() if method == "zmean" else mixed
    return out


def write_combinations(first: Path, second: Path, directory: Path, stem: str) -> dict[str, Path]:
    a = pq.read_table(first).to_pandas().sort_values(["query_row", "position"], ignore_index=True)
    b = pq.read_table(second).to_pandas().sort_values(["query_row", "position"], ignore_index=True)
    if not (a["query_row"].equals(b["query_row"]) and a["position"].equals(b["position"])):
        raise ValueError(f"{first} and {second} do not share (query_row, position) keys")
    bounds = np.flatnonzero(np.diff(a["query_row"].to_numpy())) + 1
    starts, ends = np.r_[0, bounds], np.r_[bounds, len(a)]
    x, y = a["frag_score"].to_numpy(float), b["frag_score"].to_numpy(float)
    paths: dict[str, Path] = {}
    for method in ("rankavg", "zmean"):
        scores = np.concatenate([combine(x[s:e], y[s:e], method) for s, e in zip(starts, ends)])
        path = directory / f"{stem}_{method}.parquet"
        pq.write_table(pa.table({
            "panel": pa.array(a["panel"], type=pa.string()),
            "query_row": pa.array(a["query_row"], type=pa.int64()),
            "position": pa.array(a["position"], type=pa.int32()),
            "frag_score": pa.array(scores, type=pa.float64()),
        }), path)
        paths[method] = path
    return paths


def metrics(values: np.ndarray) -> dict[str, float | int]:
    return {"count": int(len(values)), "mrr_at_25": float(values.mean()) if len(values) else 0.0,
            "top1": float((values == 1.0).mean()) if len(values) else 0.0,
            "recall_at_25": float((values > 0).mean()) if len(values) else 0.0}


def paired(delta: np.ndarray, rng: np.random.Generator, draws: int) -> dict[str, float | int | list[float]]:
    n = len(delta)
    if n < 2:
        return {"n": n}
    means = delta[rng.integers(0, n, size=(draws, n))].mean(axis=1)
    se = float(delta.std(ddof=1) / np.sqrt(n))
    mean = float(delta.mean())
    return {"n": n, "mean": mean, "se": se, "ci95_normal": [mean - 1.96 * se, mean + 1.96 * se],
            "ci95_bootstrap": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "better": int((delta > 0).sum()), "worse": int((delta < 0).sum())}


def per_query(data: dict, split: dict, which: str, weights: Weights,
              library: dict | None, threshold: float = 0.7) -> dict[int, tuple[str, float]]:
    """evaluate_fusion.evaluate_split, per query: row -> (subset, reciprocal rank)."""
    out: dict[int, tuple[str, float]] = {}
    for row, (part, subset, aliases) in split.items():
        if part != which:
            continue
        values = data.get(row)
        pool_keys = [values["keys"][i] for i in fused_order(values, weights)] if values else []
        hits = (library or {}).get(row, [])
        strong = [key for cosine, key in hits if cosine >= threshold]
        weak = [key for cosine, key in hits if cosine < threshold]
        out[row] = (subset, _reciprocal([*strong, *pool_keys, *weak], aliases))
    return out


def run(candidates: Path, channels: dict[str, Path], output: Path, reference: str = "ours",
        combine_pair: tuple[str, str] | None = None, analog: Path | None = None, library_path: Path | None = None,
        manifest_path: Path = DATA / "analysis/validation.json", holdout_sample: int = 1000,
        draws: int = 10_000, seed: int = 0, fixed: tuple[float, float] = (4.0, 0.25)) -> dict:
    _under_data(output)
    if reference not in channels:
        raise ValueError(f"reference {reference!r} is not a channel")
    output.parent.mkdir(parents=True, exist_ok=True)
    channels = dict(channels)
    if combine_pair:
        made = write_combinations(channels[combine_pair[0]], channels[combine_pair[1]], output.parent,
                                  f"{output.stem}_{combine_pair[0]}+{combine_pair[1]}")
        channels.update({f"{combine_pair[0]}+{combine_pair[1]}_{method}": path for method, path in made.items()})
    manifest = json.loads(manifest_path.read_text())
    check_manifest(manifest)
    entries = _panel_entries(manifest, holdout_sample)
    subset_of = {row: panel if panel == "np" else f"holdout_{query['source']}"
                 for row, (panel, query, _) in entries.items()}
    rows_by_panel = {panel: [row for row in sorted(entries) if subset_of[row] == panel] for panel in PANELS[:3]}
    rows_by_panel["holdout"] = rows_by_panel["holdout_gnps"] + rows_by_panel["holdout_riken"]
    rng = np.random.default_rng(seed)

    # Frag-only reranking: one load with every channel (keys only; each channel is read into its own column).
    reciprocal: dict[str, dict[int, float]] = {}
    for name, path in {"first_stage_only": None, **channels}.items():
        data = load(candidates, [] if path is None else [path])
        weights: Weights = (0.0, 1e6, 0.0) if path is None else (0.0, 0.0, 0.0)
        reciprocal[name] = {
            row: _reciprocal([data[row]["keys"][i] for i in fused_order(data[row], weights)], frozenset(entries[row][2]))
            if row in data else 0.0 for row in entries
        }
    reranking = {panel: {name: metrics(np.array([rr[row] for row in rows_by_panel[panel]]))
                         for name, rr in reciprocal.items()} for panel in PANELS}
    reranking_paired = {
        name: {panel: paired(np.array([reciprocal[name][row] - reciprocal[reference][row]
                                       for row in rows_by_panel[panel]]), rng, draws) for panel in PANELS}
        for name in reciprocal if name != reference
    }

    # Fusion with evaluate_fusion's own grid and split.
    variants = {"frag_prior": ([], None)}
    if analog is not None:
        variants["frag_analog_prior_library" if library_path else "frag_analog_prior"] = ([analog], library_path)
    library = load_library(library_path) if library_path else None
    fusion: dict[str, dict] = {}
    fusion_paired: dict[str, dict] = {}
    for variant, (extra, lib_path) in variants.items():
        per_channel: dict[str, dict[int, tuple[str, float]]] = {}
        fusion[variant] = {}
        for name, path in channels.items():
            summary = run_fusion(candidates, [path, *extra], manifest_path,
                                 output.parent / f"{output.stem}_fusion_{variant}_{name}.json", lib_path)
            chosen = summary["selected"]
            weights = (chosen["w_analog"], chosen["w_prior"], chosen["w_fp"])
            data = load(candidates, [path, *extra])
            split = {row: value for row, value in _split(manifest).items() if row in data}
            per_channel[name] = per_query(data, split, "test", weights, library if lib_path else None)
            by_subset: dict[str, list[float]] = defaultdict(list)
            for subset, value in per_channel[name].values():
                by_subset[subset].append(value)
            fusion[variant][name] = {
                "weights": {"w_analog": weights[0], "w_prior": weights[1]},
                "tune_mean": float(np.mean(list(chosen["tune"].values()))),
                "test": {subset: metrics(np.array(values)) for subset, values in sorted(by_subset.items())},
                "test_first_stage_only": summary["test"]["first_stage_only"],
            }
        fusion_paired[variant] = {}
        for name, values in per_channel.items():
            if name == reference:
                continue
            fusion_paired[variant][name] = {}
            for subset in sorted({s for s, _ in values.values()}):
                rows = [row for row, (s, _) in values.items() if s == subset]
                delta = np.array([values[row][1] - per_channel[reference][row][1] for row in rows])
                fusion_paired[variant][name][f"test_{subset}"] = paired(delta, rng, draws)

    # Channel swap at fixed weights (default: the shipped Stage D weights), no selection, so tune and test both count.
    swap: dict[str, dict] = {}
    swap_paired: dict[str, dict] = {}
    if analog is not None:
        weights = (fixed[0], fixed[1], 0.0)
        per_channel = {}
        for name, path in channels.items():
            data = load(candidates, [path, analog])
            split = {row: value for row, value in _split(manifest).items() if row in data}
            per_channel[name] = {**per_query(data, split, "tune", weights, library),
                                 **per_query(data, split, "test", weights, library)}
        for name, values in per_channel.items():
            subsets = sorted({s for s, _ in values.values()})
            swap[name] = {s: metrics(np.array([v for t, v in values.values() if t == s])) for s in subsets}
            if name != reference:
                swap_paired[name] = {s: paired(np.array([values[row][1] - per_channel[reference][row][1]
                                                          for row, (t, _) in values.items() if t == s]), rng, draws)
                                     for s in subsets}

    timing = {}
    for name, path in channels.items():
        meta = path.with_suffix(".json")
        if meta.exists():
            info = json.loads(meta.read_text())
            timing[name] = {key: info.get(key) for key in (
                "worker_ms_per_candidate", "wall_candidates_per_second", "scoring_wall_seconds", "workers",
                "candidates", "unparseable", "numba", "module_sha256", "config")}
    result = {
        "candidates": str(candidates), "channels": {name: str(path) for name, path in channels.items()},
        "reference": reference, "analog": None if analog is None else str(analog),
        "library": None if library_path is None else str(library_path),
        "reranking": reranking, "reranking_paired_vs_reference": reranking_paired,
        "fusion": fusion, "fusion_paired_vs_reference": fusion_paired,
        "fixed_weights": {"w_analog": fixed[0], "w_prior": fixed[1], "library": library is not None},
        "fixed_weight_swap": swap, "fixed_weight_swap_paired_vs_reference": swap_paired, "timing": timing,
        "bootstrap": {"draws": draws, "seed": seed},
        "matching": "candidate key vs manifest identity aliases, top 25 after key dedup",
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _named(value: str) -> tuple[str, Path]:
    name, _, path = value.partition("=")
    if not name or not path:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--channel", type=_named, action="append", required=True, help="NAME=PATH frag channel")
    parser.add_argument("--reference", default="ours")
    parser.add_argument("--combine", default=None, help="A,B: write rank-average and z-mean channels of A and B")
    parser.add_argument("--analog", type=Path, default=None)
    parser.add_argument("--library", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=DATA / "analysis/validation.json")
    parser.add_argument("--holdout-sample", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fixed-weights", type=float, nargs=2, default=(4.0, 0.25), metavar=("W_ANALOG", "W_PRIOR"),
                        help="channel-swap comparison at these weights (default: shipped Stage D weights)")
    args = parser.parse_args()
    pair: tuple[str, str] | None = None
    if args.combine:
        names = args.combine.split(",")
        if len(names) != 2:
            parser.error("--combine takes exactly two channel names")
        pair = (names[0], names[1])
    result = run(args.candidates, dict(args.channel), args.output, args.reference, pair,
                 args.analog, args.library, args.manifest, args.holdout_sample, args.draws, args.seed,
                 (args.fixed_weights[0], args.fixed_weights[1]))
    print(json.dumps({
        "reranking_mrr": {panel: {name: round(m["mrr_at_25"], 4) for name, m in values.items()}
                          for panel, values in result["reranking"].items()},
        "fusion_test_mrr": {variant: {name: {s: round(m["mrr_at_25"], 4) for s, m in v["test"].items()}
                                      for name, v in values.items()} for variant, values in result["fusion"].items()},
    }, sort_keys=True))


if __name__ == "__main__":
    main()
