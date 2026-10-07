<!-- index: isomer-ranker (closed) for agents: module ownership, data contracts under data/isoranker/ (reused by fm-adapt), leak invariants, checks -->
# AGENTS.md: solutions/isomer-ranker

Repo-wide rules: [../../AGENTS.md](../../AGENTS.md). Manifest: [solution.json](solution.json). Plan and gates: IlkerOS
`🏰 300-Projects/Enveda-CASMI-2026/isomer-ranker-plan.md`.

**Status: closed.** No new training or fusion work here. The fusion integration (the `cl` score channel, its offline
scorer, the G3 gate script and the Kaggle model packager) is not on `main`, because main's fusion-v4n has no `CL_LAM`
channel. It is kept at tag `archive/solutions-isomer-ranker-2026-10-07`. Results: [README.md](README.md),
[EXPERIMENTS.md](EXPERIMENTS.md). `solutions/fm-adapt` imports `isoranker` (evaluate, identity, spectra, constants,
panels) and reads the `data/isoranker/` contracts below, so keep both stable.

## Mental model
A self-trained contrastive ranker: a set of a molecule's MS/MS spectra and a candidate structure are embedded, and the
cosine score orders same-formula isomers. It is trained from `train.parquet` (+ the train ∪ COCONUT pool as negatives)
with fixed structure holdouts and evaluated on isomer panels.

## Layout
```
isoranker/            importable package (no I/O side effects at import)
  constants.py        adducts, instrument families, cleaning and peak thresholds, fingerprint layout   [main loop]
  identity.py         ikey / describe / describe_many: the metric key                                  [main loop]
  spectra.py          peak preprocessing + PeakStore (CSR)                                             [lane L2]
  molfeat.py          fingerprint(smiles) / fingerprints_many / unpack                                 [lane L3]
  evaluate.py         expected_rr, random_rr, paired_bootstrap, summarise                              [lane L4]
  splits.py panels.py holdouts and isomer panels                                                       [lane L5]
tools/                CLIs; paths via tools/paths.py; every builder writes <out>/manifest.json
tests/                pytest, synthetic data only (never competition data)
```

## Data contracts (`data/isoranker/`, git-ignored; `$ISORANKER_OUT` overrides)
Identity: `ikey = identity.ikey(smiles)`. Never compute keys another way. `group` = union-find over the supplied
`inchikey14` and `ikey`, ids dense from 0 in order of each group's smallest member string.

- `structures.parquet` (one row per supplied `inchikey14`): `inchikey14` str, `smiles` str (first `normalized_smiles` in
  parquet order), `ikey` str|null, `group` int32, `formula` str|null, `exact_mass` float64, `n_rows` int32, `libs` str
  (sorted `ingest_lib` names joined by `,`).
- `rows.parquet` (one row per train row, parquet order, `row_index` 0..N-1): `row_index` int64, `group` int32, `ikey` str,
  `ingest_lib` str, `adduct` str, `adduct_idx` int8 (index in `TEST_ADDUCTS`, -1 otherwise), `mode` int8 (1 positive,
  0 negative), `instr` int8 (`INSTR_*`; `TIMSTOF_LIBS` force 0), `ce` float32 (mean of `collision_energy_ev`, NaN if
  null), `ce_n` int8 (list length, 0 if null), `precursor_mz` float64, `precursor_error_ppm` float32 (NaN if null),
  `drop_reason` str (`''`, `bad_smiles`, `adduct`, `ppm`, `conflict_dup`; first matching in that order), `keep` bool
  (`drop_reason == ''`). `conflict_dup` = byte-identical (`ms2_mzs`, `ms2_normalized_intensities`) arrays seen with more
  than one `group`; every such row is dropped.
- `peaks/`: `offsets.npy` int64 (N+1), `mz.npy` float32, `it.npy` float16; row i = `[offsets[i], offsets[i+1])`, all N
  train rows in parquet order (empty allowed). Preprocessing = `spectra.preprocess` (drop m/z > precursor + 1.5 Da;
  relative intensity to the max of what remains; drop rel < 0.002; keep the 128 most intense, ties to lower m/z; sort by
  m/z; store rel, max 1).
- `pool/`: `pool.parquet` columns `ikey` str (unique), `smiles` str, `formula` str, `exact_mass` float64, `in_train` bool,
  `coconut` bool, `src_row` int64 (row in the source pool); sorted by (`formula`, `ikey`). `fp.npy` uint8 (n, 533), same
  row order, = `molfeat.fingerprint(smiles)`.
- `pool/neighbors.npy` int32 (n_pool, M=32) from `tools/build_neighbors.py [--m]`: for each negative-eligible row
  (`splits.negative_mask` ∧ ikey a training positive = `TrainData(neg_source='positives')` eligibility) the M other
  eligible rows of its formula by Tanimoto on Morgan r2 bits (fp bits [0, 2048)) descending, ties by row index
  ascending, padded -1; non-eligible rows all -1. `pool/neighbors.manifest.json`: inputs sha256, `m`, `eligible_rows`,
  `groups`, `rows_with_neighbor`, `mean_neighbors`, `similarity.rank_{1,8,32}` {rows, mean, p50}, seconds, sha256.
  Optional: needed only by `--neg-strategy similar`; `package_data.py` ships both files when present.
- `split.json` and `panels/*.parquet`: defined by lane L5 (see the plan). `<panel>.candidates.parquet` also carries
  `in_train` bool (= `pool.in_train`) and `train_pos` bool (`cand_ikey` ∈ `panels.training_positive_ikeys(out)` =
  distinct non-null `rows.ikey` over `train_rows.npy`); `build_panels.py` therefore also needs `train_rows.npy`.

## Membership-shortcut controls
Panel truths are in-train structures never used as training positives, while wrong candidates are mostly COCONUT-only
structures or training positives, so "seen/unseen" cues can score well on panels and flip sign at deployment.
- `train.py --neg-source positives|all` (default `positives`): negatives (hard, random fill, in-batch) only from pool rows
  whose ikey is a training positive (`TrainData(neg_source=...)`); `all` = every negative-eligible row. summary.json
  records `neg_source`, `negative_pool` and `mean_hard_fraction`.
- `train.py --neg-strategy uniform|similar` (default `uniform`) `--similar-frac 0.5`: `similar` draws
  round(k_neg · similar-frac) negatives without replacement from the positive's `neighbors.npy` list (minus -1, its
  group's rows, itself and non-eligible rows), then uniform same-formula draws, then random eligible fill; `hard` still
  means same formula. metrics.jsonl logs `train_similar_fraction`; summary.json `mean_similar_fraction`.
- `train.py --np-weight W` (default 1): W ≠ 1 samples instances with replacement (`WeightedRandomSampler`, generator
  seeded from seed and epoch) with weight W for instances whose positive has pool `coconut` True
  (`TrainData.instance_weights`). The coconut flag is a sampling weight only, never a model input. summary.json records
  `coconut_fraction_instances` (base rate) and `coconut_fraction_drawn`; config.json and summary.json carry
  `neg_strategy`, `similar_frac`, `np_weight`.
- Spectrum swap (`panels.swap_partners`, `dataset.swap_items`): queries sorted by `query_id`; within each `mode` group of
  size n ≥ 2, query i takes the spectra of (i + k) mod n, k = 1 + h('S', panel, mode) % (n − 1); singleton groups pair
  among themselves or, alone, with the query at hash rank h('S', panel, 'single'). Needs ≥ 2 queries.
- Per-query metrics (`evaluate.query_metrics` / `panel_metrics`): `rr`, `top1`, `rr_matched` (truth vs only the wrong
  candidates with the truth's `train_pos`; NaN when none, `n_matched` = their count), `rr_swap`, `gain = rr − rr_swap`,
  and model-free references `rr_lab_in_train`, `rr_lab_train_pos`, `rr_lab_not_train_pos` (candidate scored by that flag).
- `train.py --select gain|mrr` (default `gain`): best.pt and patience follow `val_gain` or `val_mrr`; metrics.jsonl logs
  `val_mrr`, `val_top1`, `val_mrr_matched`, `val_mrr_swap`, `val_gain`; summary.json has `select` and `best_val_*`.
- `score_panels.py` writes `<run>/scores/<panel>.parquet`, `<panel>.swap.parquet`, `<panel>.metrics.parquet` (query_id,
  the metrics above, mode, n_candidates); `compare_runs.py --metric full|matched|gain` (default: all three) bootstraps
  those per panel and pooled np_b+holdout_b, dropping per metric the queries where any run is NaN.

Every builder: streams `train.parquet` by row group (16 GB RAM machine), writes a manifest (`structures.manifest.json`,
`peaks/manifest.json`, `pool/manifest.json`, `split.manifest.json`, `panels/manifest.json`) with inputs, counts,
seconds and the sha256 of each output, and is deterministic (same inputs → byte-identical outputs). `rows.ikey` is null
for rows whose structure does not parse (`drop_reason == 'bad_smiles'`).

## Invariants (do not break)
- No row of an H_B group is used for training, and no H_B structure (by `ikey`) is used as a negative.
- H_A groups lose only their `TIMSTOF_LIBS` rows from training.
- Panels: candidates are deduplicated by `ikey`, the truth appears exactly once, and candidate selection never looks at
  any model score.
- Train and test spectra go through the same `spectra.preprocess`; molecules through the same `molfeat.fingerprint`.
- No NIST or NIST-derived artefact; nothing tuned on the visible `test.parquet`.

## Checks before handing back
```bash
.venv/bin/python -m pytest solutions/isomer-ranker/tests -q
.venv/bin/ty check solutions/isomer-ranker --extra-search-path solutions/isomer-ranker --extra-search-path solutions/isomer-ranker/tools
python tools/gen_index.py                   # after adding or removing files
```
