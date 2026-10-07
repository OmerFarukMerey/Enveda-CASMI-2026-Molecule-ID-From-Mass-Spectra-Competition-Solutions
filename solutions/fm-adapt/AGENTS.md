<!-- index: fm-adapt for agents: module ownership, data contracts under data/fm-adapt/, Gate 1, checks -->
# AGENTS.md: solutions/fm-adapt

Repo-wide rules: [../../AGENTS.md](../../AGENTS.md). Manifest: [solution.json](solution.json). Plan and pre-registered
Gate 1: IlkerOS `🏰 300-Projects/Enveda-CASMI-2026/fm-adapt-plan.md`.

Status: Gate 1 passed; public LB 0.414 on top of fusion-v4n v24a (0.437), not adopted. Results:
[README.md](README.md#results), runs: [EXPERIMENTS.md](EXPERIMENTS.md).

## Mental model
GLACIER (coleygroup/ms-pred, MIT, pinned commit `708148c2a8eb`) predicts an MS/MS spectrum for a candidate molecule.
We continue training the official MassSpecGym checkpoint on competition spectra (timsTOF, natural products, negative
mode, the 10 test adducts), then rank same-formula candidates by similarity between predicted and observed spectra.
Baseline and fine-tuned weights are scored by the same code on the isoranker isomer panels.

## Hard rules
- No NIST or NIST-derived artefact. Train rows matching GNPS-NIST14-MATCHES are excluded from every export.
- Do not use or copy code from `data/input/datasets/casmi26-glacier/` (third-party package, licence "other").
  Reading it to understand behaviour is allowed; our implementation is our own.
- H_B groups (`split.json`) never enter `labels.tsv`. Panel truths never enter training.
- Never read the visible `test.parquet`. Tests use synthetic data only.
- `fmadapt/constants.py` is the single source for adduct / instrument mapping, ms-pred pin, similarity tolerances.

## Layout
```
fmadapt/            importable package (no I/O side effects at import)
  constants.py      adduct + instrument maps, ms-pred pin, checkpoint sha, similarity tolerances   [main loop]
  nistmatch.py      GNPS-NIST14-MATCHES row matching                                            [lane A]
  export.py         ms-pred dataset + panel export                                              [lane A]
  score.py          GLACIER prediction, entropy similarity, panel scoring, swap control         [lane C]
  gate.py           Gate 1 evaluation (uses isoranker.evaluate)                                 [lane C]
patches/            ms-pred patch applied on top of the pin                                     [lane C]
tools/              CLIs; paths via tools/paths.py; every builder writes <out>/manifest.json
  export_nist.py export_msp.py export_panels.py                                                 [lane A]
  label.py msp_env.md                                                                           [lane B]
  package_data.py build_kaggle.py gate1.py                                                      [lane C]
  export_glacier_ckpt.py package_glacier_weights.py   fine-tuned weights for the fusion GL_CKPT flag
kaggle/             generated kernels (kernel-metadata.json + notebook)                         [lane C]
tests/              pytest, synthetic data only
```
`solutions/isomer-ranker/isoranker` is imported read-only (evaluate, spectra.PeakStore, identity); tests add it to
`sys.path` via `tests/conftest.py`.

## Data contracts (`data/fm-adapt/`, git-ignored; `$FMADAPT_OUT` overrides)
Inputs (read-only): `data/isoranker/{rows.parquet, peaks/, structures.parquet, split.json, train_rows.npy, pool/,
panels/}` — schemas in `solutions/isomer-ranker/AGENTS.md`.

- `external/nist14_rows.npy` int64 sorted train `row_index` values matching GNPS-NIST14-MATCHES
  (`external/GNPS-NIST14-MATCHES.mgf`). Match = same ion mode, |precursor Δ| ≤ 0.1 Da, equal peak counts of the whole
  cleaned spectra (both sides `isoranker.spectra.preprocess`), and the m/z of the up-to-8 most intense peaks agree
  pairwise within 0.01 Da after sorting by m/z. (Comparing only the top-8 lengths also flags other labs' spectra of
  the same compound, cosine 0.76-0.97, incl. 8 enveda-np-examples rows: 6,701 vs 5,205 rows.)
  `external/nist14_rows.manifest.json`: counts by `ingest_lib`, sha256s.
- `msp/` is an ms-pred dataset directory:
  - `labels.tsv` (tab): `spec` (`r<row_index>`), `smiles`, `ionization` (ms-pred adduct, `ADDUCT_TO_MSP`), `formula`,
    `inchikey` (= isoranker `ikey`), `instrument` (`INSTR_TO_MSP`), `collision_energies` (python list string of the
    rounded eV, e.g. `['40']`), `precursor` (float), `dataset` (`ingest_lib`), `stratum` (`tims` | `other`),
    `group` (int).
  - `splits/split.tsv` (tab): `name`, `split` ∈ {train, val, test}. val and test rows come only from `split.json` VAL
    groups (disjoint rows; val ≤ 10,000, test ≤ 1,000).
  - `spec_files.hdf5`: one SIRIUS `.ms` text per `spec` under key `<spec>.ms` (written like `HDF5Dataset.write_str`),
    byte-compatible with ms-pred's `common.parse_spectra` and `HDF5Dataset.read_str`: meta lines `>compound`,
    `>formula`, `>parentmass`, `>ionization`, `>InChIKey`, `>instrumentation`, a blank line (required: the reader
    groups consecutive `>` lines), then one `>collision <rounded eV>` block of `mz intensity` lines (stored peaks).
  - after lane B (`tools/label.py`, env in `tools/msp_env.md`): `subformulae/no_subform.hdf5` (keys
    `<spec>_collision <ce>.json`), `magma_outputs/magma_tree.hdf5` (PredSpecDB, `<spec>/collision <ce>`),
    `magma_outputs/magma_tree_with_inten.hdf5` (keys `<spec>_collision <ce>`, JSON with `root_canonical_smiles`,
    `adduct`, `collision_energy`, `frags`, `raw_spec`; paths exactly as ms-pred's GLACIER training reads them);
    `labels.manifest.json` (per step: in/out counts, drops by reason, seconds, stamps) and `labels_logs/<step>.log`.
    Spectra without a MAGMa tree (no peak within 20 ppm of a fragment) are absent from the last file and are
    silently skipped by training.
  - `manifest.json`: params, input sha256s, counts by split / stratum / ionization / instrument / mode, seconds.
- Selection (`export_msp.py` defaults; all CLI-overridable, seeded):
  rows in `train_rows.npy` minus H_A groups (panel truths of `xinst_a`) ∪ (VAL rows for val/test) with `keep`,
  `adduct` ∈ `ADDUCT_TO_MSP`, finite `ce`, not in `nist14_rows.npy`, ≥ 3 peaks. Dedupe to ≤ 1 row per (`group`,
  adduct, rounded ce (half-up), `instr`). Strata: `tims` (`instr == 0`) sampled to 120,000 with ≤ 2 rows per group
  before any group gets a 3rd; `other` sampled to 130,000 with COCONUT structures (`pool.coconut`) first and negative
  mode ≥ 30 % when available. val/test take whole VAL groups (test first, then val). `--limit N` writes an ~N-row
  subsample of that selection (80/15/5 % train/val/test, round-robin over stratum × mode) to `msp-sample/`.
- `panels/<panel>.queries.parquet` (one row per query spectrum): `query_id`, `row_index`, `spec` (`r<row_index>`),
  `mode` int8, `adduct` (isoranker name), `msp_adduct` (null if unmapped), `instrument` (ms-pred), `ce` float32
  (rounded eV; NaN allowed), `precursor_mz` float64, `mz` list<float32>, `it` list<float32>, `truth_ikey`, `formula`.
  `panels/<panel>.candidates.parquet`: `query_id`, `order`, `cand_ikey`, `smiles` (pool), `formula`, `is_truth`.
  Panels: `np_b` (all 241 queries), `holdout_b` and `xinst_a` (800 queries each, seed 0). NIST14-matching spectra are
  dropped and queries left empty removed before the subsample. `panels/manifest.json`.
- Scores (lane C, `python -m fmadapt.score`; one run dir per checkpoint): `<run>/<panel>.scores.parquet` with
  `query_id`, `cand_ikey`, `score` float32 (NaN if no covered spectrum), `n_spec` int16; plus
  `<panel>.swap.scores.parquet` for the swap control (each query's candidates vs the spectra of a same-mode query,
  derangement seed 0). Also `<panel>[.swap].spec_scores.parquet` (`query_id`, `spec`, `cand_ikey`, `sim` float32; one
  row per candidate x covered spectrum; Gate 1 adduct/CE slices), `predictions/part-*.parquet` (cache keyed by
  `smiles`, `msp_adduct`, `ce`, `instrument`; post-processed peaks; one part per finished chunk of 10,000 entries, so a
  rerun resumes) and `manifest.json` (checkpoint sha256, per-panel counts).
  Covered spectrum = `msp_adduct` set and finite `ce`. Gate 1: `tools/gate1.py --base RUN --ft RUN` →
  `<ft>/gate1.{json,md}`.
- Kaggle dataset (lane C, `tools/package_data.py` → `data/fm-adapt/kaggle_dataset/`, id
  `ilkeryasin8/casmi26-fmadapt-data`, private): `ms-pred/` (git archive of the pin, unpatched), `patches/`, `src/`
  (fmadapt, tools/gate1+paths, isoranker subset), `ckpt/best.ckpt` (extracted from the sha-checked official zip, since
  Kaggle may unpack uploaded zips), `panels/`, `msp/` (only what `train_joint.py` reads: `labels.tsv`,
  `splits/split.tsv`, `magma_outputs/magma_tree_with_inten.hdf5`, plus every `manifest.json`) and `manifest.json`
  (id, sha256s). Kernels run all model code in a uv-managed Python 3.11 venv (Kaggle's system Python is 3.13).
- Fusion weights (`tools/package_glacier_weights.py --ckpt <run>/last.ckpt` → `data/fm-adapt/kaggle_glacier/`, id
  `ilkeryasin8/casmi26-fmadapt-glacier`, private): `glacier_ft.pt` = `tools/export_glacier_ckpt.py` output
  (`{'hyper_parameters': plain dict, 'state_dict': float32}`, `torch.load(weights_only=True)`, the file casmi26-glacier's
  `gl_runner.py --ckpt` loads), `README.md` (provenance, MIT note), `manifest.json` (source + out sha256, tensor counts,
  source `gate1.json` pass). The fusion side reads it with `CFG['GL_CKPT'] = 'casmi26-fmadapt-glacier/**/glacier_ft.pt'`;
  that flag (with `GL_EXTRA` and `VAL_EXT`) is not in `solutions/fusion-v4n` on `main` but on branch
  `ideas/fusion-v4n-ilker-flags`. Converter check: the official zip exports to a state_dict equal to casmi26-glacier's
  `ckpt/glacier.pt` (`export_glacier_ckpt.py ckpt/GLACIER_checkpoint.zip <out>.pt --compare <that glacier.pt>`).

## Checks
- Tests: `.venv/bin/python -m pytest solutions/fm-adapt/tests -q`
- Types: `env -u VIRTUAL_ENV .venv/bin/ty check solutions/fm-adapt --extra-search-path solutions/fm-adapt --extra-search-path solutions/fm-adapt/tools --extra-search-path solutions/isomer-ranker`
- Lint: `.venv/bin/ruff check solutions/fm-adapt`
