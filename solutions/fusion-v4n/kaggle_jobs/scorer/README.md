<!-- index: r0b retrain of the neural spectrum scorer (#3, sanpier/casmi-spectrum-model-v1) and its 80-epoch variant with the author's unchanged train.py on Kaggle: recipe decision, time budgets, quota, paired acceptance -->
# scorer: our retrains of the neural spectrum scorer (r0b #3) and of the 80-epoch second scorer

| File | What |
|---|---|
| `build_job.py` | writes the private code dataset `casmi26-r0-scorer-train-code` (byte copies of sanpier's code, no weight), the CPU prepare kernel, the two T4 training kernels (`s16`, `s80`), their second-session (refit-only) variants and the smoke kernel |
| `accept_job.py` | `kernel`: private CPU kernel that scores the trainer's held-out identities with the public and our checkpoints; `summarize`: paired bootstrap, the pass rule, the 0.5 / 0.5 z-score blend |
| `../../tests/test_scorer_jobs.py` | data-free tests |

## Recipe decision (written 2026-11-08, before any Kaggle run)

**Trainer.** Saner Turhaner's `sanpier/casmi-spectrum-model-v1` (Apache-2.0 card), files `train.py`, `model.py`,
`features.py`, `prepare.py`, `config.json` as published on 2026-10-23 (sha256 equal to the author's own `sha256.json`;
checked by `build_job.py` and again in every kernel). `train.py`, `model.py` and `features.py` run byte-identical.
One patch is unavoidable: the published `prepare.py` maps SMILES only from `smiles` / `canonical_smiles`, and
`train.parquet` has only `normalized_smiles`, so it stops on its own column assert. The patch adds that alias, the one
change the dataset card documents and the same one alexchilton's v80 kernel applies (`PREP_SUBS` in `build_job.py`,
`prepare.py` sha256 `3cd819e7…` before, `18dfddd5…` after, both pinned).

**Recipe = config.** Every key of the published `config.json` is kept except the ones below:

| Net | Training seed | epochs (max) | patience | steps / epoch | holdout_hours / refit_hours | Source of the recipe | Bundle folder, dataset |
|---|---|---|---|---|---|---|---|
| `s16` | 20261108 (ours) | 16 | 4 | 500 | 3.0 / 3.0 | sanpier `config.json` | `casmi_spectrum_model_r0/`, `ilkeryasin8/casmi26-r0-scorer` (the r0b replacement of #3; equal quality expected) |
| `s80` | 20261023 (published) | 80 | 4 | 500 | 5.0 / 6.0 | alexchilton/casmi26-scorer-train-v80 (bgunshui's recipe: config verbatim except epochs 16 -> 80 and budgets that do not bind) | `casmi_spectrum_model_r0_s80/`, `ilkeryasin8/casmi26-r0-scorer-s80` (the lever candidate) |

Both run `train.run(cfg)` unchanged: holdout stage (early stop on the diagnostic MRR@25 with patience 4, or on the
`holdout_hours` deadline), then the full-data refit for `best_epoch` epochs (deadline `refit_hours`). `s80` keeps the
published seed so that it is the published recipe verbatim; `s16` takes a new seed so that it is not a rerun of the public weight.

**Split.** The holdout identities are drawn by `prepare.py` from `sha256(seed + key)`. `prepare.prepare` is called once
with the published seed 20261023 for both nets, so the held-out identities are exactly sanpier's (27,383 of 273,833).
The training seed only reaches `train.train_stage` (initialisation, batch draws). The two calls get two copies of the
config; nothing in the code changes. This makes sanpier's own holdout model `best_validation_model.pt` a clean held-out
twin for the acceptance. `config.json` / `config_used.json` in the bundle are the training config (architecture keys
unchanged, so the public inference code loads it); the split seed is recorded in `run.json` and TRAINING.md.

**Data.** `train.parquet` of the competition only (sha256 `9423f90e…`, the file sanpier's `data_audit.json` names);
`external_paths: []`; no other spectra, no test file, no NIST. RDKit 2026.03.3 from `metric/rdkit-2026-3-3-wheel`
(the identities are tautomer-canonical InChIKey14). The prepare kernel requires that it reproduces sanpier's identity
counts and the content digest of the published `molecules.parquet` (key, split), and a spectrum count within 10 of his
2,430,327; exact equality of the counts and of `spectrum_split_manifest.parquet` (key, split, row order) is reported. The
tolerance exists because `prepare.py` deduplicates on float16 / float32 bytes: the local run on this Mac (numpy 2.5.4, the
author had 2.0.2; 2026-11-08, 42 min) kept 2,430,328 spectra (`duplicate_model_input` 10,241 instead of 10,242) with
identities, split, SMILES and formulas identical to the published files. The training kernel checks the digest of the
trainer's `validation_candidates.npz` (it depends on the identities only) against the published one.

**Where the GPU time goes.** `prepare.py` is single-threaded RDKit work (tautomer canonicalisation of 277,566 SMILES
plus 2.5 M peak rows). It needs no GPU, so it runs once in a CPU kernel (`casmi26-r0-scorer-prep`, no GPU quota) and both
training kernels mount its output (sha256 of every file checked against its `run.json`). The T4 kernels only train.

**Outputs** (`/kaggle/working/<dataset>/<bundle folder>/`): `final_model.pt` (full refit), `best_validation_model.pt`
(holdout twin, for the acceptance), `model.py`, `features.py` (byte copies), `config.json`, `config_used.json`,
`training_history.json`, `refit_history.json`, `training_result.json`, `validation_predictions.csv`,
`validation_candidates.npz`, `data_audit.json`, `TRAINING.md`, `run.json` (sha256 of every input file: code, prepared
cache, `train.parquet`; and of every output file; the builder's git commit; GPU, torch, timings, status), plus
`<dataset>/dataset-metadata.json` (private) and `<dataset>/code/kernel.py`. `/kaggle/working/resume/`: the holdout
stage's checkpoints and history, from which the refit-only second session continues if the first one is cut.

### Time budget per stage (T4) and its basis

Measured: sanpier's `training_history.json` / `refit_history.json` (his Kaggle GPU run of 2026-10-23, torch
2.10.0+cu128; the GPU model is not recorded, the T4 is the only Kaggle GPU since the P100 retirement [I]):
16.9-18.6 s per 500-step epoch, i.e. 29 steps/s, in both stages. On this Mac's CPU (M2 Pro, 4 torch threads, fp32) the
same `train_stage` runs 2.1 steps/s (40 steps in 19.1 s on a 150k-row prepared subset). `prepare.py` on the M2 Pro:
the full run took 42 min (2,537 s, single thread); a Kaggle CPU core is assumed 1.5-2x slower, i.e. 1.1-1.4 h. The validation pass (1,000 molecules, 256 candidates each) is not timed in
the published history; the smoke measures it.

| Stage | Expected on a T4 | Hard budget (trainer deadline) | Session |
|---|---|---|---|
| prepare (CPU kernel, once) | 1.1-1.4 h estimated; **measured 2.37 h** (v1, 2026-11-08, status complete) | none (12 h session) | CPU, no GPU quota |
| smoke: 2 x 150 holdout steps + validations + refit | 0.2 h | 0.5 h + 0.5 h | T4 |
| `s16` holdout: 16 x (17 s + validation) | 0.1-0.2 h | 3.0 h (published) | T4, one session with the refit |
| `s16` refit: 16 x 17 s | 0.08 h | 3.0 h (published) | |
| `s80` holdout: up to 80 x (17 s + validation); prvsiyan's same-recipe seeds stopped at epochs 61 / 66 | 0.4-0.7 h | 5.0 h (published) | T4, one session with the refit |
| `s80` refit: best_epoch x 17 s | 0.3-0.4 h | 6.0 h (published) | |

Each training kernel also copies and checks the 2.5 GB prepared cache (about 5 min) and is killed at 11.5 h after its
start (`HARD_CAP_H`); budgets + overhead stay below that (asserted by the builder: 3 + 3 and 5 + 6 h < 11.5 - 0.3 h).
If the kill or the refit deadline cuts the refit, `--resume_from <first kernel>` builds `<kernel>-s2`, which runs only
the refit stage (`train.train_stage(..., refit=True, epochs=best_epoch)`, the same call `train.run` makes) from `resume/`.
Expected T4 session time: smoke 0.2 h, `s16` 0.4 h, `s80` 1.0-1.3 h, total about 1.8 h. Worst case (every deadline
binds): `s16` 6.3 h, `s80` 11.3 h.

### Weekly GPU quota

About 30 h per week, reset Saturday 00:00 UTC; this week (2026-11-07 to 2026-11-13) the two running FPNet trainings
(`casmi26-r0-e1-train-fold0`, `-a`) use about 16 h, so about 14 h remain. The expected 1.8 h fits. The worst case
(17.6 h) does not, and neither do the two built but not pushed FPNets `b` and `full1` (about 8.2 h each) together with
these. Order: smoke first (it measures the epoch and validation time; if an epoch takes more than 4x the published 17 s the
budgets are recomputed before anything else is pushed), then `s16` (the r0b replacement, needed for compliance), then
`s80` (the lever). With the measured smoke both fit in the quota left this week together with one of `b` / `full1`.

### Prepare run (`ilkeryasin8/casmi26-r0-scorer-prep` v1, pushed 21:46 UTC 2026-11-08, complete 00:11 UTC 2026-11-09)

Python 3.13.18, RDKit 2026.03.3 (wheel), 2.37 h in `prepare.prepare`. Required checks pass: identity counts (273,833
molecules, 27,383 held out), `molecules.parquet` key / split digest and key / SMILES / formula digest equal to the
published run; 2,430,328 spectra (published 2,430,327; `duplicate_model_input` 10,241 against 10,242), the same count as
the local run, so the published spectrum manifest is not matched byte for byte (reported). The training kernels mount
this output.

## Acceptance rule (fixed 2026-11-08, before any number of our nets exists)

Query set: the trainer's own held-out identities, i.e. all 27,383 `validation` molecules of the split above (neither
the public holdout model nor ours saw them). One query per molecule = the mean spectrum embedding and fingerprint
prediction over all its competition spectra, scored against the trainer's own diagnostic candidates
(`train.candidate_sets` with `max_validation_molecules` = all: the truth plus 255 same-formula then nearest-mass
structures), with the trainer's formula `M.z / T + 2.0 * fp.p / 2048` and its pessimistic tie rule
(`rank = 1 + #(others >= truth)`). The first 1,000 queries are exactly the trainer's diagnostic set (checked: the
candidate digest as sets, and the public holdout model must reproduce its logged 0.4844).

- **Paired difference** ours - public of RR@25 (1 / rank if rank <= 25 else 0), mean and 95 % bootstrap interval
  (2,000 resamples, seed 0, resampling structures = queries, percentile 2.5 / 97.5).
- Comparison weights: ours `best_validation_model.pt` against sanpier's `best_validation_model.pt` (sha256 `969d1344…`),
  the two holdout twins. The public `final_model.pt` (sha256 `44436b2d…`) was refit on all identities, these included,
  so ours against it is in-sample on the public side; that row is reported (and the finals against each other, both
  in-sample) but carries no decision.
- Strata (each query is in one mass and one isomer stratum): mass < 300, 300-500, >= 500 Da; same-formula decoys 0,
  1-31, >= 32; and `diag1000` (the trainer's own diagnostic set).
- **PASS for `s16`**: mean over all queries >= -0.010 and no stratum clearly worse (its interval entirely below 0).
- **`s80`**: the same paired numbers against the public holdout model and the same PASS label; separately the blend
  `0.5 * z(public) + 0.5 * z(s80)` (z per query, ddof 0, clipped to +-5, as the public chain's z-features), both as
  (a) re-ranking ranks 2-25 of the public scorer's order (the leader stays at rank 1; the 24 below are re-ordered by
  the blend z computed over those 24) and (b) over all 256 candidates; paired difference blend - public alone.
  Evidence label for the lever: `supports` if (a)'s interval lies entirely above 0, else `no evidence`.

Check of the measurement on the local prepared cache (2026-11-08, public weights only, no net of ours exists yet): the
public `best_validation_model.pt` scores 0.4845 on `diag1000` (logged 0.4844) and 0.4802 on all 27,383 queries; the
public `final_model.pt` scores 0.5122 on the same queries, the in-sample advantage that makes it unusable as the decision
reference. The 1,000 candidate sets equal the published ones as sets; 26 differ in order, because 0.24 % of the masses
differ in the last bit on this Mac's RDKit build (published masses give the identical order). CPU cost: about 110 s per
checkpoint on the M2 Pro (247,434 spectra), so about 10-20 min each on a Kaggle CPU.

This set is a random-identity holdout from `train.parquet` with artificial candidate sets: it says whether our weights
are as good as the public ones, not what they do on the leaderboard (pitfalls 5 and 10 in rules-and-pitfalls).

## Commands

```bash
source .venv/bin/activate; J=solutions/fusion-v4n/kaggle_jobs/scorer
python $J/build_job.py                      # code dataset + prep kernel + s16, s80 (+ --smoke) under data/r0/scorer/jobs/
kaggle datasets create -p data/r0/scorer/jobs/casmi26-r0-scorer-train-code --dir-mode zip   # once (private)
kaggle kernels push -p data/r0/scorer/jobs/casmi26-r0-scorer-prep        # CPU
kaggle kernels push -p data/r0/scorer/jobs/casmi26-r0-scorer-smoke       # T4, after prep
kaggle kernels push -p data/r0/scorer/jobs/casmi26-r0-scorer-train-s16   # T4
kaggle kernels push -p data/r0/scorer/jobs/casmi26-r0-scorer-train-s80   # T4
python $J/build_job.py --nets s80 --resume_from ilkeryasin8/casmi26-r0-scorer-train-s80   # only if the refit was cut
python $J/accept_job.py kernel --nets s16,s80 && kaggle kernels push -p data/r0/scorer/jobs/casmi26-r0-scorer-accept
kaggle kernels output ilkeryasin8/casmi26-r0-scorer-accept -p <dir>
python $J/accept_job.py summarize --scores <dir>/scores --out data/r0/scorer/ACCEPT.json
```

## Results (2026-11-09; `data/r0/scorer/ACCEPT.json`; kernels `casmi26-r0-scorer-train-s16` v1, `-s80` v1, `casmi26-r0-scorer-accept` v1)

T4 smoke: 25.9 steps/s, 500-step epoch 19 s, validation 4.5 s. s16: 16 epochs, best epoch 14, 0.22 h; s80: stopped by
patience at epoch 48, best 44, 0.54 h. Public holdout model on the 27,383 held-out queries: 0.4799 (diag1000 0.4844 =
logged 0.4844). Decision pair = holdout twins; the public `final_model.pt` is in-sample there (0.5117).

| Net | Decision: ours best - public best, all | Clearly worse strata | Pass | Blend ranks 2-25 vs public alone | Lever |
|---|---|---|---|---|---|
| s16 | -0.0011 [-0.0049, +0.0027] | mass >= 500 Da -0.0151 [-0.0262, -0.0040]; same-formula decoys 0: -0.0170 [-0.0289, -0.0051] | **FAIL** | +0.0119 [+0.0110, +0.0128] | (not the lever) |
| s80 | **+0.1463 [+0.1421, +0.1502]** (top-1 0.367 -> 0.555 against the public final) | none | PASS | **+0.0358 [+0.0348, +0.0368]**; full blend +0.1172 | supports |

Reading: s16 reproduces the published recipe's level (mean -0.001) but two strata are clearly worse, so by the rule it is
not an equal replacement of #3; the public scorer stays in r0b (its code and data are public: allowed). s80 is a better
scorer on the trainer's own hold-out, by a margin the chain's constants were not tuned for. What reaches the final lists is
measured only by the full-size validation pair of the chain, not here.

## In the chain (2026-11-09; switch `scorer`, `../../r0/scorer_step.py`, `../../r0/scorer_blend.py`)

The s80 bundle is the private dataset `ilkeryasin8/casmi26-r0-scorer-s80` (version 2: `PROVENANCE.json` +
`casmi_spectrum_model_r0_s80/`, the training kernel's output folder unchanged, sha256 of every file equal to its
`run.json`), pinned in `manifest.r0a.json` and `manifest.r0b.json`. The chain uses its `final_model.pt`, the full-data
refit (the form of the public #3 bundle); `best_validation_model.pt` stays the acceptance's holdout twin.

| `--switch scorer=` | What the chain runs | Datasets |
|---|---|---|
| `public` (default) | the preset's #3 as before; builds byte-identical to those made before the switch | #3 only |
| `s80` | our bundle as #3: `MODEL_PINS` re-pinned (config.json, final_model.pt), every neural column s80's | ours only |
| `blend-s80` | #3 as before plus ours on the same candidates; `neural_score` = 0.5 z(public) + 0.5 z(s80) per molecule in the public scale, public leader pinned, outsiders mapped with the final list's z stats | both |

The blend sits where the scorer's two files are written (one inserted cell wrapping `score_final_lists` and
`score_outside_candidates`), so every downstream reader sees it; details in `../../r0/README.md` (Switches). Its z is
taken over the whole final list, not over ranks 2-25 as in the acceptance's form (a). The validation pair (four kernels,
built, not pushed) and its GPU estimate: `../../r0/README.md`, "Validation pair of the scorer switch".
