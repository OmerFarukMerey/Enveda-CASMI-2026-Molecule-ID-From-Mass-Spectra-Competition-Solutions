"""Choose fusion weights for candidate channels on a tuning split; report the held-out split.

Inputs are the reranking harness's candidate cache (panel, query_row, position, smiles, key; position is the
1-based first-stage order) and per-candidate channel scores keyed by (query_row, position): fragmentation
(`frag_score`) and analog propagation (`analog_score`). Fused score = frag + w_analog * analog + w_prior * prior,
where prior = 1 - log1p(index) / log1p(candidate count) with 0-based index encodes the first-stage order.
Unparseable candidates (score -1) rank last.

Splits (fixed before looking at results): tune = holdout RIKEN queries + np queries with even
sha256(seed:row); test = holdout GNPS queries + the other np queries. The grid is searched on tune by mean MRR over
its two parts; test metrics are reported for the selected weights and for single channels. Matching uses
candidate keys against the query's manifest identity aliases (the official metric's keys are among them);
the selected configuration should then be confirmed with the official metric.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.paths import DATA

ANALOG_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
PRIOR_WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
FP_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)  # on the per-query standardized fp_score
MAX_RANK = 25


def _split(manifest: dict) -> dict[int, tuple[str, str, frozenset[str]]]:
    """query row -> (split, subset, aliases)."""
    seed = manifest["seed"]
    result: dict[int, tuple[str, str, frozenset[str]]] = {}
    for pair in manifest["class1_single_spectrum"]:
        row = pair["query"]["row_index"]
        even = hashlib.sha256(f"{seed}:{row}".encode()).digest()[0] % 2 == 0
        result[row] = ("tune" if even else "test", "np", frozenset(pair["identity_aliases"]))
    for entry in manifest["structure_holdout"]:
        row = entry["query"]["row_index"]
        source = entry["query"]["source"]
        result[row] = ("tune" if source == "riken" else "test", f"holdout_{source}", frozenset(entry["identity_aliases"]))
    return result


def _reciprocal(sequence: list[str], aliases: frozenset[str]) -> float:
    """Reciprocal rank of the first alias key within the first MAX_RANK distinct keys."""
    seen: set[str] = set()
    rank = 0
    for key in sequence:
        if key in seen:
            continue
        seen.add(key)
        rank += 1
        if rank > MAX_RANK:
            return 0.0
        if key in aliases:
            return 1.0 / rank
    return 0.0


def load_library(path: Path) -> dict[int, list[tuple[float, str]]]:
    """query row -> [(cosine, official key)] sorted best first (ties by key)."""
    table = pq.read_table(path, columns=["query_row", "key", "cosine"]).to_pydict()
    hits: dict[int, list[tuple[float, str]]] = defaultdict(list)
    for row, key, cosine in zip(table["query_row"], table["key"], table["cosine"]):
        hits[row].append((cosine, key))
    return {row: sorted(items, key=lambda item: (-item[0], item[1])) for row, items in hits.items()}


def load(candidates: Path, channels: list[Path]) -> dict[int, dict[str, np.ndarray | list[str]]]:
    table = pq.read_table(candidates, columns=["query_row", "position", "key"]).to_pydict()
    grouped: dict[int, dict[int, str]] = defaultdict(dict)
    for row, position, key in zip(table["query_row"], table["position"], table["key"]):
        grouped[row][position] = key
    data: dict[int, dict[str, np.ndarray | list[str]]] = {}
    for row, by_position in grouped.items():
        count = len(by_position)
        if sorted(by_position) != list(range(1, count + 1)):
            raise ValueError(f"Candidate positions for row {row} are not 1..{count}")
        data[row] = {"keys": [by_position[p] for p in range(1, count + 1)]}
    for path in channels:
        scores = pq.read_table(path).to_pydict()
        name = next(column for column in scores if column.endswith("_score"))
        per_row: dict[int, dict[int, float]] = defaultdict(dict)
        for row, position, value in zip(scores["query_row"], scores["position"], scores[name]):
            per_row[row][position] = value
        for row, values in data.items():
            found = per_row.get(row, {})
            count = len(values["keys"])
            values[name] = np.array([found.get(p, 0.0) for p in range(1, count + 1)], dtype=float)
    return data


Weights = tuple[float, float, float]  # (w_analog, w_prior, w_fp)


def fused_order(values: dict, weights: Weights) -> np.ndarray:
    w_analog, w_prior, w_fp = weights
    count = len(values["keys"])
    position = np.arange(count)
    prior = 1.0 - np.log1p(position) / np.log1p(max(count, 1))
    frag = values.get("frag_score", np.zeros(count))
    analog = values.get("analog_score", np.zeros(count))
    score = frag + w_analog * analog + w_prior * prior
    if w_fp and "fp_score" in values:
        fp = values["fp_score"]
        spread = float(fp.std())
        score = score + w_fp * ((fp - fp.mean()) / spread if spread > 0 else 0.0)
    score = np.where((frag < 0) | (analog < 0), -np.inf, score)
    return np.lexsort((position, -score))


def evaluate_split(
    data: dict, split: dict, which: str, weights: Weights,
    library: dict[int, list[tuple[float, str]]] | None = None, threshold: float = 0.7,
) -> dict[str, float]:
    """Mean reciprocal rank per subset. With `library`, the submission pipeline's order is simulated:
    library keys with cosine >= threshold, then fused pool candidates, then weaker library keys."""
    sums: dict[str, list[float]] = defaultdict(list)
    for row, (part, subset, aliases) in split.items():
        if part != which:
            continue
        values = data.get(row)
        pool_keys = [values["keys"][i] for i in fused_order(values, weights)] if values else []
        hits = (library or {}).get(row, [])
        strong = [key for cosine, key in hits if cosine >= threshold]
        weak = [key for cosine, key in hits if cosine < threshold]
        sums[subset if subset == "np" else "holdout"].append(_reciprocal([*strong, *pool_keys, *weak], aliases))
    return {name: float(np.mean(values)) for name, values in sums.items() if values}


def run(candidates: Path, channels: list[Path], manifest_path: Path, output: Path,
        library_path: Path | None = None) -> dict:
    if "data" not in output.resolve().parts:
        raise ValueError("Output must be placed under data/")
    manifest = json.loads(manifest_path.read_text())
    data = load(candidates, channels)
    library = load_library(library_path) if library_path else None
    split = {row: value for row, value in _split(manifest).items() if row in data}
    has_analog = any("analog_score" in values for values in data.values())
    has_fp = any("fp_score" in values for values in data.values())
    grid: list[dict] = []
    scored: list[tuple[float, Weights]] = []
    for weights in product(ANALOG_WEIGHTS if has_analog else (0.0,), PRIOR_WEIGHTS, FP_WEIGHTS if has_fp else (0.0,)):
        tune = evaluate_split(data, split, "tune", weights, library)
        mean = float(np.mean(list(tune.values())))
        grid.append({"w_analog": weights[0], "w_prior": weights[1], "w_fp": weights[2], "tune": tune, "tune_mean": mean})
        scored.append((mean, weights))
    # Ties prefer smaller weights (simpler model).
    best = max(scored, key=lambda item: (item[0], -sum(item[1])))[1]
    references: dict[str, Weights] = {
        "first_stage_only": (0.0, 1e6, 0.0),
        "frag_only": (0.0, 0.0, 0.0),
        **({"analog_only": (1e6, 0.0, 0.0)} if has_analog else {}),
        **({"fp_only": (0.0, 0.0, 1e6)} if has_fp else {}),
        "selected": best,
    }
    summary = {
        "selected": {"w_analog": best[0], "w_prior": best[1], "w_fp": best[2],
                     "tune": evaluate_split(data, split, "tune", best, library)},
        "test": {name: evaluate_split(data, split, "test", weights, library) for name, weights in references.items()},
        "tune": {name: evaluate_split(data, split, "tune", weights, library) for name, weights in references.items()},
        "split_counts": {part: sum(value[0] == part for value in split.values()) for part in ("tune", "test")},
        "grid": grid,
        "library_channel": bool(library),
        "matching": "candidate key vs manifest identity aliases, top 25 after key dedup",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--channel", type=Path, action="append", required=True)
    parser.add_argument("--manifest", type=Path, default=DATA / "analysis/validation.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=None, help="library hits parquet (tools/dump_library_hits.py)")
    args = parser.parse_args()
    summary = run(args.candidates, args.channel, args.manifest, args.output, args.library)
    print(json.dumps({key: summary[key] for key in ("selected", "test", "tune", "split_counts")}, sort_keys=True))


if __name__ == "__main__":
    main()
