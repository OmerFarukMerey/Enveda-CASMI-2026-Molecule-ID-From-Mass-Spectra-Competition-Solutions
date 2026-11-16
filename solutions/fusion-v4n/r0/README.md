<!-- index: R0 compliance rebuild of MIDX 0.479: how the builder, the patch table, the manifests and the provenance guard fit together -->
# r0: MIDX 0.479 rebuilt from reproducible artifacts

The base is the public notebook `baidalinadilzhan/casmi26-midx-exact-dedup-fill-0-479` (stored verbatim in
[`../reference/midx/`](../reference/midx/README.md)). Its inference code is kept byte for byte; artifacts are swapped by
mounting our own datasets with the folder and file names the notebook's globs look for. Map of what it loads and how
it finds it: `scratch/r0/chain-map.md` (A.4-A.6, B); verdict per artifact: `docs/competition/dep-audit-2026-11-05.md`.

| File | What |
|---|---|
| `build_r0.py` | CLI: stored base -> patched notebook + `kernel-metadata.json` (never pushes) |
| `patches.py` | patch table: every patch is derived from the manifest (code pins) or from `--set` (config constants) |
| `manifest.py` | manifest schema, `load`, `validate` (strict: no planned or unhashed artifact) |
| `guard_cell.py` | the guard pasted as the first code cell (standard library only) |
| `variants.py` | variants: controls `v4g-bundle` (V4G layout of the 2026-11-05 parity runs), `keep-external-spectra`, `public-engine2`; `own-engine2` (r0a with our engine-2 nets and the rows built with them) |
| `variant.own-engine2.json` | data of `own-engine2`: datasets `casmi26-r0-e2nets` / `casmi26-r0-e2own` (each `replaces` a r0a dataset), #20-#22 pinned, one forbidden pattern |
| `variant.public-engine2.json` | data of the control `public-engine2`: the five public engine-2 datasets (#17-#19, #21, #22) in place of `casmi26-r0-engine2`, sha256 / size as the guard of `casmi26-r0-debundle` hashed them |
| `validation.py` | `--validation mix` / `ext`: the frozen cell-30 switch patch and the four inserted cells of a validation build; `ext_manifest` (the valext dataset in the guard's manifest) |
| `val_set.py` | validation set built in the kernel from `train.parquet` (pasted into an outer cell) |
| `val_set_ext.py` | `--validation ext`: the unseen-structure set (Enveda-180 structures absent from train), built locally into the private dataset `casmi26-r0-valext` |
| `val_ext_install.py` | `--validation ext`, kernel side (pasted into the outer set cell): checks and installs the shipped set, links train unchanged, asserts no answer key is a train key |
| `val_dump.py` | dump cell: stage table, fallback counts, MRR@25 per class on the metric key, one archive |
| `val_pool_purge.py` | `--val-pool-purge`: frozen-side helpers that make the purged answers PubChem-only (pasted into frozen cell 30) |
| `xlib_step.py` | switch `xlib_promote`: the outer cell of the external-library promotion step (pastes `xlib/promote.py`), inserted after base cell 15 when `strict` or `primary` |
| `scorer_step.py` | switch `scorer`: `public` (default), `s80` (our 80-epoch bundle replaces #3 through its `model_pins`), `blend-s80` (the outer cell `r0-scorer-blend` after base cell 9, pasting `scorer_blend.py`) |
| `scorer_blend.py` | the second-scorer blend: our bundle scores the same candidates, `neural_score` = 0.5 z(public) + 0.5 z(s80) per molecule in the public scale, public leader pinned |
| `xlib/` | our external reference library (MassBank, GNPS, MSnLib): build, measurement, compact copy, promotion rule and its offline replay ([`xlib/README.md`](xlib/README.md)) |
| `datasets.py` | `assemble`: the upload-ready private datasets `casmi26-r0-engine2` (or, with `--nets`, `casmi26-r0-e2own` + `casmi26-r0-e2nets`) and `casmi26-r0-priors` from `data/r0/`, `--only xlib`, and `--only engine1` (r0b: our four FPNets from their kernel outputs, the v4b byte copies, with `--ranker` our ranker and MANIFEST.json); `pin`: writes their sha256, sizes and producers into a manifest (uploads nothing) |
| `dryrun.py` | mock `/kaggle/input` from the built manifest (our assembled files linked, placeholders for the rest), strict guard |
| `manifest.r0a.json` | keep third-party artifacts with published code; replace engine-2 tables, nets and ranker rows (#17-#22); drop #14 |
| `manifest.r0b.json` | r0a plus our engine-2 nets and own-net rows (#20-#22, as `own-engine2`), FPNets (#5, #6, #7) and engine-1 ranker (#9); neural scorer #3 stays the public bundle (our s16 failed its acceptance) |

## Current state (2026-11-05)

- **r0a is strict-clean**: `validate(strict=True)` passes; no planned, no interim, no unhashed entry. Ours and pinned:
  engine-2 tables #17-#19 (`r0/tables/`), row files #21/#22 (`r0/eng2/rows.py`, variant **n200**), NIST-free masks
  `#13-own-*` (`r0/priors/pop_sources_no_nist.py`), all in two private datasets assembled under `data/r0/upload/` and
  not yet uploaded. Third-party, from the authors' datasets: everything else, including the engine-2 networks #20
  (`prvsiyan/casmi26-fp-models-v2`, author-code: trainers vendored in `r0/eng2/legacy/`).
- Built: `data/r0/upload/kernel-r0a/` (strict, `casmi26-r0a`, switches `neutralise` / `own-mask`, `BUILD.json` beside
  it). Not pushed. Local dry run (`dryrun.py`): every lookup resolves to the intended file, no forbidden hit.
- **r0a `--variant own-engine2`** (2026-11-06, strict-clean): r0a with our retrained engine-2 nets #20
  (`data/r0/casmi26-fp-models-v2/`, dataset `casmi26-r0-e2nets`, folder `fp-models/`) and the rows built with them #21/#22
  (rows variant `n200_own`, dataset `casmi26-r0-e2own`: `casmi26-r0-engine2` with those rows; a new slug, so a rerun of
  `casmi26-r0a` still finds the hashes it pins). Code difference to r0a: the engine-2 FP folder filter (frozen 32) and
  the receipt inventory (frozen 54). `prvsiyan/casmi26-fp-models-v2` is not attached and `casmi26-fp-models-v2/fp_*.pt` is
  forbidden. Nets and rows change only together: the variant takes both or nothing, `assemble` refuses rows built with
  other nets than the ones given, and `validate()` refuses #21 if its recorded `#20-*` inputs differ from the mounted nets.
  Built: `data/r0/upload/kernel-r0a-e2own/` (`casmi26-r0a-e2own`). Not pushed, datasets not uploaded.
- **`ilkeryasin8/casmi26-r0-xlib`** (2026-11-06, private; version 2 of 2026-11-16 pinned in r0a and r0b): folder `xlib/`
  with `xlib_compact.parquet` (593,041 spectra, 78,066 structures, cleaned peaks, licence per record; sha256
  `1726e25f…`, 129,281,299 bytes), `train_keys.parquet` (`9e1653e7…`, 5,316,408 bytes), the library's `BUILD.json`
  and the three sources' `PROVENANCE.json` (all byte-identical to version 1), and since version 2 `xlib_raw.parquet`
  (the same spectra with their raw peaks, `r0/xlib/raw.py` at a0130a1; `ff719a41…`, 218,825,773 bytes) with its
  `RAW_BUILD.json`. Attached with `xlib_promote` strict, primary (compact copy and train keys) or overlay (raw copy).
- **`ilkeryasin8/casmi26-r0-scorer-s80`** (2026-11-09, private, version 2, pinned in r0a and r0b): our 80-epoch retrain
  of sanpier's scorer, the output folder `casmi_spectrum_model_r0_s80/` of kernel `ilkeryasin8/casmi26-r0-scorer-train-s80`
  v1, all 16 files (sha256 of each equal to its `run.json`) plus a root `PROVENANCE.json`. Version 1 lost the folder
  (Kaggle flattens a zip upload whose only content is one folder); version 2 adds the root file and keeps it. The chain
  uses `final_model.pt` (sha256 `a84e938a…`, 11,872,818 bytes; `config.json` `b10a013e…`; `model.py` and `features.py` are
  byte copies of the public ones): the full-data refit for the holdout stage's best epoch 44, which is what the public
  #3 bundle ships too (its `final_model.pt` is a 16-epoch refit on every identity). `best_validation_model.pt` saw 90 %
  of the identities and exists for the acceptance against sanpier's holdout twin; using it in the chain would pair a
  model that has not seen 10 % of train against a public one that has, inside validation sets made of train structures.
  Attached only with `scorer` `s80` or `blend-s80`.
- **`ilkeryasin8/casmi26-r0-engine1`** (2026-11-09 version 1; 2026-11-11 version 2, private, pinned in r0b): our four accepted FPNets
  (`kaggle_jobs/e1_nets/`, kernel outputs v1, sha256 of each equal to its `run.json`) in the folders the patched
  lookups expect: `casmi26-v4b-models/fe_A.pt` = `fpnet_0.pt` = `casmi26-v3-models/fpnet_0.pt` (A, `b72f49ed…`),
  `fe_B.pt` = `casmi26-v3-models/fpnet_1.pt` (B, `5eaaa655…`), `casmi26-fpnet-full1/fpnet_full1.pt` (`f6a73ccc…`),
  `casmi26-fold-safe-fpnet/fpnet_fold0.pt` (`f5427a15…`) with our `MODEL_INPUTS.json` and the v2-pool `fp_bits.npy`;
  byte copies of the author's v4b `code/` (with `fe_v4/res/`, #2 / #10), `fe_D.pt` (#8) and `LICENSE-NOTICE.txt`, each
  checked against the author's MANIFEST.json; `training/` holds the four `TRAINING.md` / `run.json` and `ACCEPT.json`.
  80 files, 2.46 GB. A build applies the fold0 sha (frozen 26), v3 marker (frozen 26) and FP-bank glob (frozen 37) pins;
  a non-strict dry run of the guard resolves every #2, #5, #6, #7, #10 lookup to this dataset. Version 2 (2026-11-11,
  86 files, every path and size equal to BUILD.json sha256 `fa9004b2…`) adds our `ranker_v4b.pkl` (#9, `8c5c255d…`,
  14,304,953 bytes; simulated on RunPod, fitted on the team Mac, acceptance PASS in both pre-registered sets, see
  `../kaggle_jobs/e1_ranker/README.md`) with `training/ranker/` (run.json, ACCEPT.json, TRAINING.md) and the
  `MANIFEST.json` (#2-v4b-manifest, `873fecee…`) that lists it and anchors the fe_A / fe_B / fe_D lookups.
  `dryrun.py --preset r0b` (strict guard): ok, 87 artifacts, 0 forbidden hits, 0 violations.
- **r0b**: every artifact pinned. #3 stays the public bundle (our s16
  failed its acceptance; s80 rides behind the `scorer` switch). Its engine-2 entries (#17-#22, datasets `casmi26-r0-e2own`, `casmi26-r0-e2nets`) are pinned and
  equal those of `own-engine2`; the `prvsiyan/casmi26-fp-models-v2` interim is gone.

## Build

```bash
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --out <dir> [--slug ilkeryasin8/casmi26-r0a] [--strict] [--set COMMIT_MODE=smoke]
    [--switch growth_supplement=keep|neutralise] [--switch spectral_library_bit=keep|zero] [--variant v4g-bundle] [--variant keep-external-spectra]
# the 2026-11-05 parity layout again:
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --out <dir> --variant v4g-bundle --switch growth_supplement=keep --switch spectral_library_bit=keep
# r0a with our engine-2 nets and their rows (default slug casmi26-r0a-e2own; never combined with v4g-bundle):
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --variant own-engine2 --strict --out data/r0/upload/kernel-r0a-e2own --slug ilkeryasin8/casmi26-r0a-e2own
```
Non-strict builds work today: planned datasets are left out of `dataset_sources`, planned artifacts drive no patch, and the
guard reports them (`planned_not_mounted`, and `resolve_mismatch` while the third-party copy still wins). `--strict`
refuses a manifest with any planned or unhashed artifact and makes the guard raise before the first stage.
Settable constants: `patches.SETTABLE` (outer config cell). `--variant keep-external-spectra` is a control, not a
submission: it attaches the knowledge table at the base's place again (no inventory patch, `FROZEN_SHA256` stays the
base's), so the only difference to the preset is audit row #14.

Datasets (de-bundled, the default since 2026-11-06): every kept third-party file is mounted from its author's dataset
(ahmedberatozer v4b-models, v3-models, fpnet-full1, v2-pool, pubchem-tier, iceberg, glacier; dmitriigluzdov popularity
prior, panel, fold-safe FPNet; sanpier scorer; metric wheel). `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`
is not mounted; its folder layout survives only in the manifest's `bundle` section (`--variant v4g-bundle`). No discovery
code needs a patch for it: frozen cell 5 sets `V4G = None` and its one reader, the display of cell 9, sits in `try`.
The public originals of the planned engine-2 files (prvsiyan, sergiomalv, franciscoangulo, megayak) are attached as
`interim` datasets; they must go when ours are pinned (they would win the shortest-path match), and `--strict` refuses
them. r0b does not mount `ahmedberatozer/casmi26-v4b-models` (it would win `find('casmi26-v4b-models/**/MANIFEST.json')`
over our engine-1 copy); its code and res tables travel as byte copies inside ours.
Both presets also leave out `dmitriigluzdov/casmi26-natural-product-knowledge-table` (#14) and
`sanpier/catalogue-experiment-saner` (no reader in any cell or embedded module; it carries a decoy `test.parquet` and
`sample_submission.csv`, now a `forbidden` pattern). No assert counts all mounts, so dropping it needs no patch.

## Full-size validation (`--validation mix`; every later submission of this chain passes it first)

A saved Kaggle run of a submission build only processes the 12 visible molecules, all library hits, so the non-library
path (engine 2, PubChem channel, merge and promotion, neural, MIDX layer) is never exercised at size before a
submission. A validation build is the same notebook (same manifest, patches and guard) on held-out train molecules:

```bash
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --strict --validation mix --val-n 400 --val-seed 0 --out <dir>
#   -> ilkeryasin8/casmi26-r0a-val (default slug + '-val'; an explicit --slug must end in -val, others must not)
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --variant public-engine2 --validation mix --out <dir>
#   -> ilkeryasin8/casmi26-r0a-pube2-val: the T control (public engine-2 tables and rows, everything else r0a)
```

- **Set** (`val_set.py`, outer cell after the session cell): 5/8 of n from the Enveda NP panel (`enveda-np-examples`,
  all 250 structures at n = 400) and 3/8 from `enveda-180`, both timsTOF; one structure per metric key; per source even
  draw positions **purged** (every train row of the metric key and its twins removed from the train copy the chain
  builds its libraries from) and odd positions **kept** (only the test spectra removed); at most 4 eligible spectra per
  molecule from its own library. Seed-deterministic; ids and classes in `val_labels.csv` and `VAL_SET.json`. At n = 400,
  seed 0, on the real train: 1,352 spectra, 61 molecules without [M+H]+, 29,432 train rows purged, built in 32 s locally.
- **Rerun path**: the set cell switches `COMP`, `IS_RERUN`, `RUN_PIPELINE`, `SHOW`, `SAMPLE_IDS` in the outer notebook;
  a frozen cell-30 patch switches `COMP`, `IS_RERUN` and `E004_PREFLIGHT['input_ids']` before the smoke branch (frozen
  cell 28's assert on the competition path runs before it; cell 54 still hashes the mounted competition files).
  `FROZEN_SHA256` is re-pinned; the guard is unchanged and runs first.
- **Not a submission**: the set cell raises on a scoring rerun (`KAGGLE_IS_COMPETITION_RERUN`) and on any test but the
  visible one; the dump removes `submission.csv`.
- **Dump** (`val_dump.py`, last cell): `val_dump.tar.gz` (final list, pre-MIDX list, V2 control, consensus variants,
  frozen output, merge lists, engine-2 and PubChem lists, every report, audit, meta and log, the set itself,
  `val_ranks.csv` = answer rank per molecule and list) and `val_summary.json` (stage seconds and status, non-empty
  engine-2 / PubChem lists, neural / outsiders / consensus / parallax / MIDX status, ICEBERG / GLACIER meta,
  `ERROR logits`, `FAILED`, timeouts and fallback lines in every log, null collision energies, guard, MRR@25 / top-1 /
  hit@25 per list and class with RDKit 2026.03.3). Everything else in `/kaggle/working` is removed.
- **Archive layout**: every list under its file name in `/kaggle/working` (`submission_pre_midx.csv`, `variants/`,
  `eng_lists.json`, `pc_lists.json`, `e004_candidate_inputs.json` with the merge lists, ...), except the final MIDX list,
  stored as `lists/final_midx.csv`; the set under `val_set/`. (The docstring of `val_dump.py` says `lists/` for all of
  them; it is pasted into the notebooks already run and stays as it is so that they rebuild byte for byte.)
- **`--val-pool-purge`** (`val_pool_purge.py`, `validation.POOL_PURGE_PATCHES`; default slug `<slug>-pc-val`): the
  purged answers also behave like a hidden answer that is in PubChem but not in train. Engine-2 lists (frozen 32) and
  engine-1 pool candidates (frozen 39; generated rows stay) drop them, the PubChem channel's pool exclusion
  (`_W['pool_keys']`, frozen 34) and the runner's `best_pool_fz` (the `rel` of slots and promotion) ignore them, and the
  MIDX layer (outer 15) gives them no `pool_popularity` entry. `eng_lists.json` then holds the filtered engine-2 lists
  the chain uses (the runner's own output is kept as `eng_lists_unfiltered.json`). Not closable: every network that trained on these
  structures (both FPNet ensembles, engine-2 nets and rows, the neural scorer, ICEBERG / GLACIER).
- **What it cannot show**: validation answers are train structures, so the public networks have seen them, and the
  PubChem channel does not list pool structures. External spectra, growth supplement and source mask are not measured;
  earlier validations of this kind predicted LB gains with the wrong sign. Read it as stage health and as a paired
  measurement of a change inside the chain, not as an LB forecast.

### Validation pair of the scorer switch (built 2026-11-09 at 7d1d234, run 2026-11-09 and 2026-11-14)

Same set as R0a's runs (n 400, seed 0, max 4 spectra): each notebook equals its R0a counterpart
(`data/r0/upload/kernel-r0a-val`, `kernel-r0a-pc-val`, the notebooks of the runs) except the builder commit, the slug,
the notice, the embedded manifest and the scorer change itself (two `MODEL_PINS` lines for `s80`; the inserted cell for
`blend-s80`), checked cell by cell. All four: private, T4 GPU, internet off, competition attached; `s80` mounts 15
datasets (`sanpier/casmi-spectrum-model-v1` out, `casmi26-r0-scorer-s80` in), `blend-s80` 16 (both).

```bash
V="--validation mix --val-n 400 --val-seed 0 --val-max-spec 4"
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --strict --switch scorer=s80 $V --out data/r0/upload/kernel-r0a-s80-val --slug ilkeryasin8/casmi26-r0a-s80-val
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --strict --switch scorer=s80 $V --val-pool-purge --out data/r0/upload/kernel-r0a-s80-pc-val --slug ilkeryasin8/casmi26-r0a-s80-pc-val
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --strict --switch scorer=blend-s80 $V --out data/r0/upload/kernel-r0a-bs80-val --slug ilkeryasin8/casmi26-r0a-bs80-val
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --strict --switch scorer=blend-s80 $V --val-pool-purge --out data/r0/upload/kernel-r0a-bs80-pc-val --slug ilkeryasin8/casmi26-r0a-bs80-pc-val
```

| Kernel | Pairs against | Expected T4 time | Basis |
|---|---|---|---|
| `ilkeryasin8/casmi26-r0a-s80-val` | `r0a-val` | about 4.1 h | `casmi26-r0a-val` log end 14,758 s (dump at 14,361 s); same architecture, same candidates, so the scorer stages (294 + 213 s) do not change |
| `ilkeryasin8/casmi26-r0a-s80-pc-val` | `r0a-pc-val` | about 4.4 h | `casmi26-r0a-pc-val` log end 15,975 s |
| `ilkeryasin8/casmi26-r0a-bs80-val` | `r0a-val` | about 4.25 h | 14,758 s + a second scoring of the final lists (294 s) and the outsiders (213 s) + parquet copies |
| `ilkeryasin8/casmi26-r0a-bs80-pc-val` | `r0a-pc-val` | about 4.6 h | 15,975 s + 306 s + 226 s |

About 17.4 GPU hours for the four, 8.5 h for one form's pair. Commands after a run (the paired comparison of
`data/r0/kernel-out/val/VAL_COMPARE.md`, `solutions/fusion-v4n/r0/val_compare.py <dirA> <dirB> <out>`, A = the new run):

```bash
K=r0a-s80-val; R=r0a-val      # then r0a-s80-pc-val / r0a-pc-val, r0a-bs80-val / r0a-val, r0a-bs80-pc-val / r0a-pc-val
mkdir -p data/r0/kernel-out/val/$K/x
kaggle kernels output ilkeryasin8/casmi26-$K -p data/r0/kernel-out/val/$K
tar xzf data/r0/kernel-out/val/$K/val_dump.tar.gz -C data/r0/kernel-out/val/$K/x
python solutions/fusion-v4n/r0/val_compare.py data/r0/kernel-out/val/$K/x data/r0/kernel-out/val/$R/x data/r0/kernel-out/val/compare_${K}_minus_${R}.json
```
Gate item 3 reads `paired.final.all` (`diff`, `ci95`), item 4 `rank1` (`A_right_B_wrong` against `B_right_A_wrong`);
the stage table and `NEURAL BLEND s80` / `FAILED` lines of `val_summary.json` give item 2. `compare_val.py` lives in
`scratch/` (not tracked), as it did for the R0a pairing.

**Results (2026-11-14).** All four runs COMPLETE with every stage healthy (400 of 400 molecules, no fallback, no failed
prediction). Paired final MRR@25 against R0a:

| Kernel | Pairs against | final, new - R0a | 95 % interval | better / worse | rank-1 wins / losses |
|---|---|---|---|---|---|
| `ilkeryasin8/casmi26-r0a-s80-val` | `r0a-val` | +0.0018 | [-0.0050, +0.0083] | 19 / 13 | 2 / 3 |
| `ilkeryasin8/casmi26-r0a-s80-pc-val` | `r0a-pc-val` | +0.0026 | [-0.0055, +0.0111] | 54 / 51 | 3 / 2 |
| `ilkeryasin8/casmi26-r0a-bs80-val` | `r0a-val` | +0.0013 | [-0.0025, +0.0051] | 9 / 4 | 0 / 1 |
| `ilkeryasin8/casmi26-r0a-bs80-pc-val` | `r0a-pc-val` | +0.0033 | [-0.0018, +0.0086] | 41 / 28 | 1 / 1 |

Neither form passes gate item 3 (no lower bound above 0 in either run), and both fail item 4 in the mix run
(`blend-s80` 0 / 1, `s80` 2 / 3), so neither is proposed. `s80` does not qualify as an equal-quality replacement of the
public #3 scorer either: its means are above -0.005 in both runs, but the clause also needs item 4 in both runs.
`blend-s80` is set aside. The rank-1 column was first recorded as 0 / 0 for three of the runs: `val_compare.py` had run
without RDKit, so every metric key was None; commit `efe9f4c` counts from the in-kernel `val_ranks.csv`.
Detail, strata and the next pair (r0b with `scorer=s80` and `xlib_promote=strict`): `../EXPERIMENTS.md`, "Results of
the remaining three runs of the pair and the gate verdict (2026-11-14/15)".

**Candidate pair (2026-11-15).** r0b with `scorer=s80` and `xlib_promote=strict`, kernels
`ilkeryasin8/casmi26-r0b-s80x-val` and `casmi26-r0b-s80x-pc-val` v1 (built at `5a46beb`), paired against R0a on the same
400 molecules. Detail, strata and reading: `../EXPERIMENTS.md`, "Candidate version r0b + scorer=s80 +
xlib_promote=strict: full-size pair against R0a, gate PASS (2026-11-15)".

| Kernel | Pairs against | final, candidate - R0a | 95 % interval | better / worse | rank-1 wins / losses |
|---|---|---|---|---|---|
| `ilkeryasin8/casmi26-r0b-s80x-val` | `r0a-val` | +0.0114 | [-0.0024, +0.0260] | 27 / 18 | 16 / 10 |
| `ilkeryasin8/casmi26-r0b-s80x-pc-val` | `r0a-pc-val` | +0.0763 | [+0.0495, +0.1068] | 85 / 46 | 52 / 11 |

1. PASS: strict manifest, guard 0 violations, submission notebook `kernel-r0b-s80x` rebuilds byte for byte.
2. PASS: every stage healthy in both runs, 400 of 400 molecules, no fallback, no failed prediction.
3. PASS: purge lower bound +0.0495 > 0, mix mean +0.0114 >= -0.005.
4. PASS: rank-1 wins not fewer than losses, 16 / 10 (mix) and 52 / 11 (purge).
5. Mechanisms written before the runs (xlib 2026-11-06, `s80` 2026-11-09); unmeasured: the board, the hidden class mix,
   the share of hidden answers among the library's 1,286 outside structures.

The version is proposed for a submission; it needs İlker's explicit yes.

## Gate before a submission is proposed (fixed 2026-11-06, after R0a scored 0.445)

The reference is R0a itself (LB 0.445), not the public chain: no offline instrument can show a compliant version to be
level with 0.479 (`../EXPERIMENTS.md`, sections of 2026-11-06). A version is proposed for the leaderboard only if all
of these hold, and every submission still needs İlker's explicit yes. No submission is made as a diagnostic.

1. Strict manifest, guard with 0 violations, and the submitted notebook rebuilds byte for byte from the tree.
2. Both full-size runs (`--validation mix`, and the same with `--val-pool-purge`) finish with every stage healthy:
   no skipped stage, no fallback, no timeout, no failed prediction.
3. Paired against R0a on the same 400 molecules, final MRR@25: a gain whose 95 % lower bound is above 0 in at least
   one of the two runs, and a mean not below -0.005 in the other.
4. Rank-1 changes are counted in both runs and wins are not fewer than losses.
5. The reason the change should help on the hidden set is written before the runs, and the proposal lists what the
   two runs cannot measure for it.

A change that only replaces a third-party artifact with one of equal quality (an own retrain, a rebuilt table) passes
on the checks of its own acceptance test and on items 1, 2 and 4 with a mean not below -0.005 in both runs; it is not
submitted alone, it rides with a version that passes item 3.

**Known blind spot (2026-11-15).** R0b-s80x passed items 1-5 and scored 0.396 (R0a 0.445). Every validation answer is a
train structure that all refits have seen, and the pool purge makes such a structure look new while the public libraries
still hold it, so items 3 and 4 cannot see how model replacements or library steps behave on the hidden set
(`../EXPERIMENTS.md`, "R0b-s80x on the board"). Until a fold-safe instrument exists, no version is proposed on the gate
alone. The candidate instrument is `--validation ext` below; it is being calibrated (R0a against R0b-s80, 2026-11-16).

## Unseen-structure validation (`--validation ext`, 2026-11-16)

Same build as `mix` (frozen cell-30 switch, timing cells, dump cell, the guard), but the answers are Enveda-180
structures whose metric key (tautomer-canonical InChIKey14, RDKit 2026.03.3) is the key of no `normalized_smiles` in
`train.parquet`, so no network of the chain, public or ours, has trained on them; train stays the competition's own
file, nothing is purged. `val_dump.py` and `val_compare.py` are unchanged (strata come through `val_labels.csv`
`val_class`; `source` is `e180_ext`).

```bash
# the set (local; RDKit 2026.03.3, sklearn); writes data/r0/upload/casmi26-r0-valext/{valext/,BUILD.json,dataset-metadata.json}
python solutions/fusion-v4n/r0/val_set_ext.py --n 300 --seed 0 --max-spec 4
kaggle datasets create -p data/r0/upload/casmi26-r0-valext --dir-mode zip          # ilkeryasin8/casmi26-r0-valext
V="--validation ext --val-n 300 --val-seed 0 --val-max-spec 4"
python solutions/fusion-v4n/r0/dryrun.py --preset r0a --validation ext                  # ok, 17 mounts, 0 violations
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --strict $V --out data/r0/upload/kernel-r0a-ext-val --slug ilkeryasin8/casmi26-r0a-ext-val
python solutions/fusion-v4n/r0/build_r0.py --preset r0b --strict --switch scorer=s80 $V --out data/r0/upload/kernel-r0b-s80-ext-val --slug ilkeryasin8/casmi26-r0b-s80-ext-val
```

- **Source**: `aryanawasthiteykik/casmi26-e180-not-in-train` (downloaded 2026-11-16 into
  `data/external/aryanawasthiteykik__casmi26-e180-not-in-train-2026-11-16/`, read as data, its script never run):
  14,471 timsTOF spectra of 3,719 structures from Enveda-180 (Zenodo 20436851 + 21346580, CC BY 4.0). Checked here:
  every structure has a SMILES and a metric key, 0 of 3,719 keys are train keys (277,566 train smiles, 274,195 keys),
  0 source InChIKey14 are train InChIKey14. Columns: ik14, smiles, adduct, mode, precursor_mz, mzs, intensities (no
  collision energy, no base-peak intensity).
- **Set** (`val_set_ext.py`): positive `[M+H]+` / `[M+NH4]+` spectra within 10 ppm of the answer's mass (702 eligible
  structures), at most 4 per molecule (`[M+H]+` first, then file order). Strata (`val_class`): `pubchem` = answer in the
  PubChem tier the channel searches (`pc_ik14.npy`, 105.9 M rows), `other_db` = only in COCONUT / ChEBI-LMSD /
  PubChemLite / the engine-1 pool, `none` = nowhere; drawn 0.7 : 0.2 : 0.1, a short stratum filled from `pubchem`. The
  set is drug-like: 681 eligible structures are in the tier, 0 only in another table, 21 nowhere, so n = 300 holds
  279 pubchem + 21 none (69 filled). Collision energy, which the chain needs (frozen `parse_ce(None)` is NaN in engine 2's
  FPNet input), is inferred per spectrum by a classifier fitted on train's enveda-180 `[M+H]+` / `[M+NH4]+` spectra
  (classes 20, 40, 60, 20,40,60 eV; held-out accuracy 0.992 on 10,588 spectra; on the set, 146 of 149 four-spectrum
  groups get the four classes once each). `base_peak_intensity` is null (train's form for libraries without it; the
  chain does not read it). Test and sample files ship as `ext_test.parquet` / `ext_sample_submission.csv`: a mounted
  `test.parquet` would be taken for the competition's (the guard's dry run caught it).
- **Kernel** (`val_ext_install.py`, outer cell `r0-val-ext-set` where mix puts `r0-val-set`): checks every shipped
  file's sha256 and n / seed / max_spec, copies the set into `/kaggle/working/val_comp`, symlinks the competition's
  `train.parquet` there, keys every train `normalized_smiles` through the shipped `train_keys.parquet` (all must be
  keyed) and asserts no answer key among them. The dump cell recomputes the answer keys with the kernel's RDKit
  (`val_ext_check.json` in the archive). The dataset is attached and pinned in the guard's manifest (`#v-valext-*`)
  only in ext builds; `--val-pool-purge` is refused; slug `<slug>-ext-val`.
- **Size**: n = 300 for about 3.2 h per run. From the r0a mix runs: 24 molecules 1,721 s and 400 molecules 14,361 s
  notebook time, so 33.6 s per molecule and 914 s fixed; about 400 s more for the dump and the save (log end 14,758 s);
  the R0b-s80x run took 2.6 % longer than R0a. A: 914 + 300 x 33.6 + 400 = 11,394 s (3.2 h); B: (914 + 10,080) x 1.026
  + 400 = 11,680 s (3.2 h); n = 310 would give 3.3-3.35 h. Unmeasured: drug-like precursors (median m/z 319) may have
  denser PubChem windows than the mix set.
- **What it can show**: how the chain and a model change behave on structures no network has seen, per stratum.
  **What it cannot**: natural products (the set is drug-like), library hits (no answer has a
  reference spectrum in any library the chain searches), the hidden class mix; collision energies are inferred, not
  measured. A set like this must never train a global rule: a reranker trained on one scored 0.08-0.17 on the board.

**Calibration pair (pushed 2026-11-16 15:58 UTC, built at `cf23a1e`, set `valext` v1).** `ilkeryasin8/casmi26-r0a-ext-val`
(16 datasets) and `ilkeryasin8/casmi26-r0b-s80-ext-val` (14), each cell-identical to the mix build of the same preset
except the notice, the guard manifest, the set cell and the dump cell. The board says R0b-s80 is about 0.05 below R0a
(R0b-s80x 0.396 with the strict library step; R0a 0.445). If B is clearly below A on ext, ext sees what mix could not,
and model questions (our engine-2 rows against the public ones, own refits) can be answered offline. If level, ext is
used for stage health and its strata only, and the retrain line stays closed. Compare with
`val_compare.py <dir of r0b-s80-ext-val> <dir of r0a-ext-val> <out>`.

## Patches (all derived; none applies unless the manifest differs from the base)

| Site | Applied when | Why (evidence in the base) |
|---|---|---|
| frozen 54 `V43_DATASET_SOURCES` | attached frozen-inventory datasets differ from the base list | the receipt cell asserts that every listed slug is mounted; without the knowledge table it would fail (`assert len(dataset_roots) == len(V43_DATASET_SOURCES)`) |
| frozen 26 fold0 sha pin | `#5-fpnet-fold0` pinned with another sha256 | `assert sha256(FOLD0_PATH) == 'ddf6…'` |
| outer 8 `MODEL_PINS` (per file) | a `model_pins/*` artifact pinned with another sha256 | `bundle.find_bundle` takes the single directory whose four files match |
| frozen 26 v3 marker | `v3_marker` artifact pinned with another pattern | `V3MOD = dirname(find('casmi26-v3-models/**/ranker_0.pkl'))`: a folder marker, not a load |
| frozen 32 engine-2 FP filter | `e2_fp_filter` artifacts pinned with another `contains` | eng_runner uses every `**/fp_*.pt` whose path contains `casmi26-fp-models-v2`: with V4G still mounted its two files would join ours |
| frozen 37 FP-bank glob | `full1_glob` artifact pinned with another pattern | `glob(...casmi26-fpnet-full1/**/fpnet_full1.pt)[0]` is unsorted: with two copies mounted the winner is arbitrary |

Not needed (checked in the code): frozen cell 36 falls back to `Library('work')` when `TABLE` is `None`
(`_build_external_reference_cache` records the error, `_external_reference_engine` builds the plain engine); frozen
cells 16 and 18 read `PANEL` / `TABLE` inside `try`; nothing else reads the knowledge table.

## Switches (manifest `switches`; `--switch` overrides; defaults of r0a and r0b: `neutralise`, `own-mask`, `off`, `public`)

| Switch | Value | Patches (`patches.GROWTH_SITES`, `SRC_SITE`) | Why (`docs/competition/yellow-closure-2026-11-06.md`) |
|---|---|---|---|
| `growth_supplement` | `neutralise` | frozen 34 V17_PATCH store loop `('delta_pc', 'growth_pc')` -> `('delta_pc',)`; frozen 26 presence tuple without the two `growth_pc_*` names; printed growth length -> `0`. No `growth_pc_*` file is read; the guard marks them `unused` | section 1.4: no producer, its PubChem 2026-10-19 snapshot is gone |
| `spectral_library_bit` | `zero` | frozen 26 `SRC_BONUS, SRC_BITS = 0.5, 1` -> `0, 1`; outer config `SPEC_W = 0.0` | section 1.5: the bit counts the NIST Mass Spectrometry Data Center as a depositor |
| `spectral_library_bit` | `own-mask` | weights unchanged; every reader of the two NIST-bearing files is pointed at our rebuilt copies in `casmi26-r0-priors` (`patches.OWN_MASK_SITES`): frozen 26 existence assert -> `CASMI_SRC_MASK = find('casmi26-r0-priors/casmi26-pubchem-popularity-prior/pc_src_mask.npy')`; frozen 34 worker `np.load(CASMI_SRC_MASK)`; outer 15 and frozen 12 (display) glob our `pool_popularity.csv`. `pool_src_mask.npy` has no reader | the author's prior stays mounted and would win both name-only lookups (`POP` dir; lexicographic `sorted` glob: `dmitriigluzdov` < `ilkeryasin8`) |
| `xlib_promote` | `off` (default) | none: no cell, `casmi26-r0-xlib` not attached, the switch and its `assembled` entry not embedded, so the build is byte-identical to one made before the switch existed | `../EXPERIMENTS.md`, "Decision on the external library" (2026-11-06): the step rides with the next version that passes gate item 3 |
| `xlib_promote` | `strict` / `primary` | no patch; a new outer cell `r0-xlib-promote` after base cell 15 (the MIDX layer's final `submission.csv`), before the display cells and the validation dump. It reads `casmi26-r0-xlib/xlib/xlib_compact.parquet` and `train_keys.parquet`, takes the library structures whose metric key is not among the keys of `COMP/train.parquet` (in a validation build the purged copy), searches them with the measurement rule and puts the best structure at rank 1 when cosine >= 0.96 with >= 8 peaks (`strict`; `primary` 0.87 / 6) and the chain's `LIB_MAX` of the molecule is below 0.87. Writes `submission_pre_xlib.csv`, `xlib_promotions.json`, one `XLIB PROMOTE` line; on error the list stays and the line says FAILED | same section; replay in `xlib/README.md` "Promotion step and replay": `strict` passes the adoption rule, `primary` is information only |
| `xlib_promote` | `overlay` | no patch; the same outer cell `r0-xlib-promote` after base cell 15, pasting `xlib/promote.py` and `xlib/overlay.py`: the public fork line's in-train overlay on the GNPS and MassBank spectra of `casmi26-r0-xlib/xlib/xlib_raw.parquet` (sqrt cosine >= 0.80, >= 4 peaks, any structure, chain library match below 0.90); attaches the library and `#14-own-xlib-raw` only | `../EXPERIMENTS.md`, "In-train external-library overlay on R0a" (2026-11-16): replay, the source choice, the build |

| `scorer` | `public` (default) | none: the preset's #3 bundle via `find_bundle(MODEL_PINS)` (outer 9); `casmi26-r0-scorer-s80` not attached; the switch and the `scorer` conditions are left out of the embedded manifest, so the build is byte-identical to one made before the switch existed | in r0b too: r0b's #3 entries are the public `sanpier/casmi-spectrum-model-v1` pins of r0a (our s16 failed its acceptance; the planned `casmi26-r0-scorer` was dropped 2026-11-09) |
| `scorer` | `s80` | outer 8 `MODEL_PINS`: `config.json` and `final_model.pt` re-pinned to ours (derived from the `#3-s80-*` artifacts' `model_pins`; `features.py`, `model.py` equal). The preset's #3 dataset is not attached, so `find_bundle` finds our folder alone; every neural column (score, cos, fp, std) is s80's, on its own scale | `../kaggle_jobs/scorer/README.md`, Results: +0.146 over the public holdout twin |
| `scorer` | `blend-s80` | no patch; outer cell `r0-scorer-blend` after base cell 9 (`scorer_step.py`, pastes `scorer_blend.py`). It wraps `score_final_lists` and `score_outside_candidates`, which base cell 11 calls by name: after each public stage our bundle (`#4-s80-*`, shortest match of `casmi26-r0-scorer-s80/casmi_spectrum_model_r0_s80/final_model.pt`, sha256 of the four files checked in the cell) scores the same evidence with the same `neural_scores.py`, and `neural_score` in `neural_candidate_features.parquet` / `outsider_neural_features.parquet` is replaced by the blend (below). Raw outputs kept as `*.public.parquet`, `*.s80.parquet`; report `neural_blend_s80.json`; one `NEURAL BLEND s80 |` line per stage; on error the public file stays and the line says FAILED | the public 0.480 chain's second scorer (audit row #4), with the weights 0.5 / 0.5 its notebook states |

`keep` is the base behaviour (no patch). The priors dataset and the `#13-own-*` artifacts carry `when: {spectral_library_bit:
own-mask}`: builds with another value do not attach them (`manifest.select`). `when` also takes a list: the xlib dataset
and its two artifacts carry `when: {xlib_promote: [strict, primary]}`; the s80 dataset carries `when: {scorer: [s80, blend-s80]}`,
its `#3-s80-*` artifacts `{scorer: s80}`, its `#4-s80-*` artifacts `{scorer: blend-s80}`, and the preset's #3 dataset and
artifacts `{scorer: [public, blend-s80]}`. Pins must agree only between artifacts that can be in one build (compatible
`when`), and `patches.pin_states` counts only the selected ones. `--set SPEC_W=...` together with `spectral_library_bit=zero` fails (two patches on
one anchor).

**Where the blend sits, and why there.** The chain reads the neural scorer only through the two files the scorer
stages write: `neural_candidate_features.parquet` (read by the public 0.466 file, consensus, the fragment check of outer
12, the provenance reranker of outer 13/14 when on, and the MIDX layer of outer 15) and `outsider_neural_features.parquet`
(consensus rescue, the fragment check's tail slot, the MIDX outsider fill). Blending at the source, where those files are
written, is the one place every consumer sees; blending in consensus or the MIDX layer would leave the others on the
public score. Per molecule over its final-list candidates (both scorers `neural_ok`, else the public values stay):
`z = clip((x - mean) / sd, ±5)` with ddof 0 and sd floored at 1e-6 (as `kaggle_jobs/scorer/accept_job.py`),
`b = 0.5 zp + 0.5 zo`, `neural_score = mean_pub + sd_pub * b`, so the score stays in the public scorer's units.
(Consensus and the MIDX layer use the neural order; the fragment check uses margins in units of the list's `neural_sd` and
absolute `neural_cos` / `neural_fp` margins, the latter tuned on the public scorer: with `s80` they apply to s80's values.) The public scorer's leader (its
first argmax, the order consumers break ties in) is pinned: if the blend reaches it, its value is raised to the next
representable number above the best other. Ranks 2-25 of the neural order are the blend's. Outsiders are mapped with the
same molecule's final-list means and sds and are not pinned, so list and outsider scores stay comparable (the fragment
check and the MIDX fill compare them). `neural_cos`, `neural_fp`, `neural_std` stay the public scorer's. Differences to
the acceptance's form (a): there the z was taken over ranks 2-25 only; here over the whole final list, the set the
scorer scores. bgunshui's own blend code is not public (his kernel blends per-molecule z-scores of both scorers on the
final lists, per `docs/experiments.md` #124; `alexchilton/casmi26-scorer-train-v80` is only the trainer), so the leader
pin and the outsider mapping are ours.

## Our datasets, the kernel, and the run (later step; nothing below has been run on Kaggle)

```bash
python solutions/fusion-v4n/r0/datasets.py assemble --rows-variant n200          # data/r0/upload/casmi26-r0-engine2 (0.93 GB), casmi26-r0-priors (0.39 GB)
python solutions/fusion-v4n/r0/xlib/compact.py && python solutions/fusion-v4n/r0/datasets.py assemble --only xlib   # casmi26-r0-xlib (0.13 GB)
python solutions/fusion-v4n/r0/datasets.py pin --manifest solutions/fusion-v4n/r0/manifest.r0a.json
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --strict --out data/r0/upload/kernel-r0a --slug ilkeryasin8/casmi26-r0a
python solutions/fusion-v4n/r0/dryrun.py --preset r0a                            # must print ok=True, violations 0
python solutions/fusion-v4n/r0/dryrun.py --preset r0a --switch xlib_promote=strict   # the same with the promotion step
# scorer s80 bundle: the kernel output folder, copied as is (sha256 of every file = its run.json), plus a root PROVENANCE.json
kaggle kernels output ilkeryasin8/casmi26-r0-scorer-train-s80 -p <empty dir> --file-pattern 'casmi_spectrum_model_r0_s80/'
kaggle datasets create -p data/r0/upload/casmi26-r0-scorer-s80 --dir-mode zip   # version 2 = with PROVENANCE.json
python solutions/fusion-v4n/r0/dryrun.py --preset r0a --switch scorer=s80        # and --switch scorer=blend-s80
# r0b engine 1: the four kernel outputs under data/r0/e1nets/weights/<net>/casmi26-r0-e1-net-<net>/ and the unpacked
# ahmedberatozer/casmi26-v4b-models download (--v4b); --ranker <e1_ranker fit output with ACCEPT.json> adds #9 and MANIFEST.json
python solutions/fusion-v4n/r0/datasets.py assemble --only engine1 && kaggle datasets create -p data/r0/upload/casmi26-r0-engine1 --dir-mode zip
python solutions/fusion-v4n/r0/datasets.py pin --manifest solutions/fusion-v4n/r0/manifest.r0b.json
# own-engine2: the rows' BUILD.json must name exactly the nets given (else refused)
python solutions/fusion-v4n/r0/datasets.py assemble --only engine2 --rows-variant n200_own --nets data/r0/casmi26-fp-models-v2
python solutions/fusion-v4n/r0/datasets.py pin --manifest solutions/fusion-v4n/r0/variant.own-engine2.json   # and manifest.r0b.json
python solutions/fusion-v4n/r0/dryrun.py --preset r0a --variant own-engine2
# upload (private; --dir-mode zip sends each subfolder as an archive that Kaggle unpacks into a folder of that name;
# skip would drop the subfolders the lookups need; tar is the uncompressed equivalent)
kaggle datasets create -p data/r0/upload/casmi26-r0-engine2 --dir-mode zip
kaggle datasets create -p data/r0/upload/casmi26-r0-priors --dir-mode zip
kaggle datasets status ilkeryasin8/casmi26-r0-engine2      # repeat until "ready"; same for casmi26-r0-priors
kaggle datasets files ilkeryasin8/casmi26-r0-engine2 --page-size 200   # paths must be <folder>/<file>, sizes as in BUILD.json
kaggle kernels push -p data/r0/upload/kernel-r0a
kaggle kernels status ilkeryasin8/casmi26-r0a              # poll every few minutes
kaggle kernels output ilkeryasin8/casmi26-r0a -p <empty dir> --file-pattern '^(submission.*\.csv|eng_lists\.json|pc_lists\.json|provenance_report\.json|submission_pipeline\.log)$'
```
After the run: `provenance_report.json` must show `ok: true` (the guard is strict, so the kernel stops otherwise). Then
compare with `ilkeryasin8/casmi26-r0-debundle` (same chain with the public engine-2 tables and rows, `zero` instead of
`own-mask`) on `submission.csv`, `submission_control_V2.csv`, `submission_baseline0465.csv`, `submission_public0466.csv`:
rows that differ, first differing rank, rank-1 changes, candidate-set changes (added / dropped per row); `eng_lists.json`:
molecules whose engine-2 top-40 differs, overlap@10 / @40 and rank-1 agreement per molecule; `pc_lists.json`: list and
top-1 changes and the shift of `S`. On the 12 visible molecules these are operational checks, not a score.

## Pinning a replacement (no code edit)

1. Upload the dataset with the folder names the manifest gives (e.g. `casmi26-r0-engine2/coconut-casmi26-candidates/coco_fp.npy`),
   set the dataset's `planned` to false and remove the `interim` public originals it replaces.
2. For each artifact: `status: pinned`, `sha256`, `size`, and for `ours` the producer's `script`, `commit` and `command`.
3. Pins follow automatically: e.g. pinning both `#20` files applies the FP-filter patch with their `contains`
   (`/casmi26-r0-e2nets/fp-models/`), and the guard then requires that exactly those two files match.
   Until then `patches.effective_manifest` gives the guard the base value, so it models the code as built.
4. Path pins (`e2_fp_filter`, `full1_glob`, `v3_marker`) of an artifact outside V4G must name its own dataset:
   `contains: '/<slug>/<folder>/'`, `pattern: '<slug>/...'`. `validate()` rejects anything else, because the patched
   code would otherwise still pick up V4G's copies (the filter keeps every match, the FP-bank glob takes an unsorted `[0]`).
5. Build with `--strict`; the guard must report no violation.

## Guard

Checks mounts against `datasets` by owner/slug (both mount layouts), sha256 and size of every artifact (directories by
tree digest), each `resolves` entry with the pipeline's own rule (`shortest` = frozen `find()` / `dataset_dir()`,
`sorted`, `unique`, `all`, `bundle`, see `guard_cell.py`), and `forbidden` patterns; writes
`/kaggle/working/provenance_report.json`. The C0 guard (`nb/embed/clean_guard.py`) denies by file name and cannot be
used here because our files keep the public names.

## Verified on Kaggle (2026-11-05, private kernels, smoke commit on the 12 visible molecules, no submission)

Compared: `submission.csv`, `submission_control_V2.csv`, `submission_baseline0465.csv` (frozen 0.465 output),
`submission_public0466.csv`, `eng_lists.json`, `pc_lists.json`, row by row against the public MIDX kernel's own output
(`kaggle kernels output baidalinadilzhan/casmi26-midx-exact-dedup-fill-0-479`, run 2026-10-30).

| Kernel (v1) | Build | Result |
|---|---|---|
| `ilkeryasin8/casmi26-r0-parity` | r0a non-strict (knowledge table and #14 dropped, catalogue still attached) | 399/400 rows identical in all four files; `m_02d188` reordered (same 25 candidates, same rank 1, first change at rank 15 in the frozen output); engine-2 and PubChem lists identical. Guard: 8 mounts, 17.5 GB hashed in 105 s; only planned #17-#22 flagged |
| `ilkeryasin8/casmi26-r0-parity-ctl` | same, `--variant keep-external-spectra` (frozen payload = base, `d1e757c2…`) | **400/400** identical to MIDX in all four files: the `m_02d188` difference is the external reference spectra (#14), not run-to-run noise or a builder change |
| `ilkeryasin8/casmi26-r0-parity-nodecoy` | r0a with `sanpier/catalogue-experiment-saner` removed, manifest sha256 filled | **400/400** identical to `casmi26-r0-parity` in all four files; guard: 7 mounts, every kept artifact's sha256 matched, only planned #17-#22 flagged |
| `ilkeryasin8/casmi26-r0-debundle-keep` (2026-11-05) | de-bundled r0a, `--switch growth_supplement=keep --switch spectral_library_bit=keep`; 18 datasets, no V4G | **400/400** identical to `casmi26-r0-parity-nodecoy` in all four files, engine-2 and PubChem lists identical. Guard: 19 mounts, 17.4 GB hashed in 86 s, no hash mismatch: every original file has the sha256 of its V4G copy |
| `ilkeryasin8/casmi26-r0-debundle` (2026-11-05) | de-bundled r0a with the defaults `neutralise` / `zero` | runs clean ("growth 0 rows"). Against debundle-keep: `submission.csv` 2 of 400 rows reordered (`m_01e922` ranks 9-18, `m_06e13d` ranks 5-13; same candidates), no rank-1 change; the frozen output, V2 control and public0466 identical; PubChem-channel lists of 9 of 12 molecules change score (top S by at most 0.002, one list reordered, no top-1 change) but none of it reaches the frozen output. On 12 visible molecules only |

The sha256/size of the kept artifacts in both manifests come from the parity run's `provenance_report.json` (the
fold0 and neural-bundle pins of the base code matched); every later run re-verified them, the de-bundled ones on the
authors' original files.

Tests: `tests/test_r0_build.py`, `tests/test_r0_guard.py`, `tests/test_r0_manifest.py`, `tests/test_r0_datasets.py`,
`tests/test_r0_validation.py`, `tests/test_r0_validation_ext.py` (no data, no network).
