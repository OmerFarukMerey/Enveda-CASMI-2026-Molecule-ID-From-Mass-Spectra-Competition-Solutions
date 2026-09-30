<!-- index: research-pipeline for agents: where to change what, leak rules, checks before handing back -->
# AGENTS.md: solutions/research-pipeline

Repo-wide rules: [../../AGENTS.md](../../AGENTS.md). Manifest: [solution.json](solution.json).

## Mental model
`src/` holds importable components (no competition paths); `tools/` holds CLIs that read the repo-root `data/`
through `tools/paths.py`; `kaggle/` packages `src/` + `tools/predict.py` as a private dataset and runs it offline.

| Goal | Edit |
|---|---|
| Ranking channels / fusion weights | `src/pipeline.py` (`Settings`), weights chosen with `tools/evaluate_fusion.py` on the tune split |
| Library search | `src/library_search.py`, `src/spectral_search.py` |
| Fragmentation / analog / fingerprint channels | `src/fragmentation.py`, `src/analogs.py`, `src/fpnet.py` + `src/fingerprints.py` |
| Proxies | `tools/build_validation.py` (class-1, holdout), `tools/evaluate_xinst.py` (cross-instrument) |

## Invariants
- Leak rules: a proxy answer must never be in the library, analog index, pool training side or model training set used
  to score it. Use `class1_library_filter` / `xinst_filter`; train proxy models with `train_fpnet.py --rule proxy`.
- Judge a change on all three proxies; the class-1 and holdout proxies alone did not predict the Stage D LB gain.
- Official key = RDKit 2026.03.3 tautomer-canonical InChIKey14 (`src/metric.py`).
- Outputs of evaluators go under `data/` (enforced).

## Check before you hand back
```bash
uv run python -m pytest -q
uv run ty check src tools tests kaggle
```
