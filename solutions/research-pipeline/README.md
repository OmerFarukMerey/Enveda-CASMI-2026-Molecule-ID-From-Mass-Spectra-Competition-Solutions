<!-- index: research-pipeline: from-scratch pipeline with leak-aware proxies, stages A–E, results and how to run -->
# research-pipeline: from-scratch pipeline with leak-aware validation

Owner: İlker · Status: Stage D submitted (public LB **0.260**); Stage E (fingerprint model) measured locally, not submitted.

Built without public-notebook code: every component is our own and is judged on validation proxies drawn from
`train.parquet` with the answers removed from every library, index and training set it touches. Only public
data with permissive terms is used (PubChem, COCONUT CC0, the competition data).

## Stages

| Stage | What | Report |
|---|---|---|
| A | Data audit, official-key identity groups, fixed proxies (class-1 cross-source, structure holdout) | [docs/STAGE_A_REPORT.md](docs/STAGE_A_REPORT.md) |
| B | Adduct/precursor-gated spectral library search | [docs/STAGE_B_REPORT.md](docs/STAGE_B_REPORT.md) |
| C | Frozen PubChem 2026-09-27 / COCONUT catalog, coverage | [docs/STAGE_C_REPORT.md](docs/STAGE_C_REPORT.md) |
| F | Offline Kaggle notebook (library + catalog), submissions 0.193 and 0.163 | [docs/STAGE_F_REPORT.md](docs/STAGE_F_REPORT.md) |
| D | Train ∪ COCONUT pool reranked by MetFrag-lite + analog propagation → **0.260** | [docs/STAGE_D_REPORT.md](docs/STAGE_D_REPORT.md) |
| E | Spectrum → fingerprint model (FPNet-lite, f·z channel) | measured locally, see [EXPERIMENTS.md](EXPERIMENTS.md) |

Research strategy and decision gates: [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md).

## Validation proxies (the main reusable asset)

| Proxy | Queries | Library rule | Measures |
|---|---:|---|---|
| class-1 | 250 enveda-np-examples | query source removed, other sources kept | library search when the structure has public spectra |
| structure holdout | 5,200 GNPS/RIKEN | every alias of the structure removed everywhere | unseen structures (answers reach the pool only via COCONUT) |
| cross-instrument (`xinst`) | 2,213 enveda-180 timsTOF | Enveda rows of the structure removed, other instruments kept | structures whose only library spectra come from other instruments |

The cross-instrument proxy was the only one that predicted the Stage D leaderboard jump (+0.095 vs +0.097 LB).
Any model trained on all of `train.parquet` (e.g. public FPNets, rankers, pools) is leaked on these proxies.

## Run

From this folder (`uv` manages the Python 3.12 env; data lives in the repo-root `data/`, override with `$CASMI_DATA`):

```bash
uv sync --group dev
uv run python -m pytest -q
uv run ty check src tools tests kaggle
uv run python tools/build_validation.py            # proxies -> data/analysis/validation.json
uv run python tools/build_pool.py                  # training ∪ COCONUT pool (RDKit, ~30 min)
uv run python tools/build_pool_fingerprints.py     # pool fingerprints for the f·z channel
uv run python tools/evaluate_pipeline.py           # class-1 + structure holdout, submitted pipeline
uv run python tools/evaluate_xinst.py              # cross-instrument proxy
uv run python tools/predict.py                     # submission.csv for the visible test
uv run --with numba python tools/score_teammate_frag.py --candidates <cache> --output <out> --cfg default   # fusion-v4n MetFrag-parsimony on our panels
uv run python tools/compare_frag_scorers.py ...     # paired comparison of frag channels (see EXPERIMENTS.md #6)
uv run python tools/build_bio_table.py             # ChEBI+LMSD candidate table (drop-in for prvsiyan/chebi-lipidmaps-casmi26)
uv run python kaggle/package_code.py               # code dataset for the Kaggle notebook (kaggle/submission/)
```

Competition files are read from `data/input/competitions/<slug>/` (team layout) or `data/raw/`.

## Data provenance
- Competition data (CC BY-NC 4.0, competition use only).
- PubChem FTP snapshot 2026-09-27 (NCBI places no restrictions on use); COCONUT September 2026 (CC0).
- ChEBI release 255 (CC BY 4.0, "ChEBI data is from https://www.ebi.ac.uk/chebi - the version of ChEBI is 255") and LIPID MAPS LMSD 2026-09-30 (CC BY 4.0): source of `tools/build_bio_table.py`, a prize-eligible rebuild of the CC-BY-NC-SA Kaggle table.
- RDKit 2026.3.3 wheel for offline installation.
- No public-notebook code or model weights; ideas from public notebooks and discussions are cited in the reports.
