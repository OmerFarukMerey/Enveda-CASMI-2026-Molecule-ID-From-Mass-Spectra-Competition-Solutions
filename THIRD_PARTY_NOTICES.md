<!-- index: licences and origins of copied code (Apache-2.0 public notebooks) and runtime Kaggle datasets -->
# Third-party notices

This repository is MIT-licensed ([LICENSE](LICENSE)) except for the files below, which keep their original licence.

## solutions/fusion-v4n
Code derived from public Kaggle notebooks for this competition, released under the **Apache License 2.0**
(Kaggle's default for public competition notebooks):

| Files | Origin |
|---|---|
| `reference/v4n/*` (verbatim), `nb/0[1-8]_*.py` (restructured), `nb/embed/pc/*`, `nb/embed/eng/eng_runner.py` (parametrised) | [CASMI26 \| v4n + Engine Fusion + Union [LB 0.399]](https://www.kaggle.com/code/seyitkaangunes/casmi26-v4n-engine-fusion-union-lb-0-399), Seyit Kaan Güneş, building on ahmedberatozer's v3/v4 inference notebooks |
| `nb/embed/eng/pv.py`, `pv_fp.py`, `casmi_engine.py` | prvsiyan's analog-propagation pipeline (public notebook, 2026-09-16 version), as embedded in the notebook above |
| `nb/embed/pc/probe_core2.py` (appended `init_worker_pop` / `probe_one_pop`), `GL_MH_ONLY` filter in `nb/07_rescore.py` | [casmi26 v29 fusion pop glmh](https://www.kaggle.com/code/wangpenghua/casmi26-v29-fusion-pop-glmh), wangpenghua ("v17 patch": popularity prior in the PubChem channel; GLACIER on [M+H]+ only) |
| `train/train_fpnet.py` (threads instead of fork, NP- and timsTOF-weighted sampling, resume, GPU guard, hold-out breakdown) | `train_fpnet.py` of the dataset [dmitriigluzdov/casmi26-fold-safe-fpnet](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet) (Apache-2.0); it imports the `casmi` package of ahmedberatozer/casmi26-v4b-models at run time (not redistributed) |
| `clean/train_fpnet.py` (the loop of `train/train_fpnet.py` on our own model and data modules `clean/fpnet.py`, `clean/specdata.py`: worker processes, step schedule, resume, GPU sharing, ledger, bucketed forward) | `train_fpnet.py` of the dataset [dmitriigluzdov/casmi26-fold-safe-fpnet](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet) (Apache-2.0); imports only our own modules (no `casmi` package) |
| `train/comply/e1_engine_rows.py` (`build_engine`: the `fragnet.prepare` replacement), `train/comply/fit_fragnet.py` (stage A / B driver around `save_stageA`, `stageB_features`, `BNAMES`), the stack1 compliance step-2 notebook switch cell (same `prepare` replacement) | the `fe_v4` package of the dataset [ahmedberatozer/casmi26-v4b-models](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v4b-models), **MIT** (card, 2026-10-13); imported at run time, not redistributed; the replacement mirrors its five-line `prepare` with our file paths |
| `kaggle_jobs/e1_nets/build_job.py` (`FP16_SUBS`: four replaced lines of `scripts/06_train_fpnet.py`, used only with `--precision fp16`), `kaggle_jobs/e1_nets/accept_job.py` (`ranks`: the window ranking of `casmi/traindata.window_mrr`, per query; the validation-set draws of `06_train_fpnet.py`) | [ahmedberatozer/casmi26-training-code](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-training-code), **MIT**; the code itself is not in git, its byte copy travels in our private dataset `ilkeryasin8/casmi26-r0-e1-train-code` with its LICENSE |
| `kaggle_jobs/e1_nets/accept_job.py` (fold-0 `eval_groups`) | `eval_ckpt.py` / `train_fpnet.py` of [dmitriigluzdov/casmi26-fold-safe-fpnet](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet) (Apache-2.0); those scripts and the published `split.parquet` travel unchanged in `ilkeryasin8/casmi26-r0-e1-train-code` |
| `kaggle_jobs/scorer/build_job.py` (`PREP_SUBS`: one replaced line of `prepare.py`, the `normalized_smiles` alias; `RUNNER` refit-only mode: the tail of `train.run` re-stated around an unchanged `train.train_stage` call), `kaggle_jobs/scorer/accept_job.py` (query scoring: the score formula and tie rule of `train.validate`, on `train.candidate_sets`) | Saner Turhaner's [sanpier/casmi-spectrum-model-v1](https://www.kaggle.com/datasets/sanpier/casmi-spectrum-model-v1), **Apache-2.0** (dataset card). Its code is not in git; byte copies travel unchanged in our private dataset `ilkeryasin8/casmi26-r0-scorer-train-code` (sha256 in its `SOURCES.json`, equal to the author's `sha256.json`); the patch is applied to a staged copy in the kernel and recorded in each `run.json` (this row is the notice of modification, section 4(b)). The same alias substitution and the 80-epoch recipe (epochs 80, `holdout_hours` 5, `refit_hours` 6) are those of alexchilton's public notebook [casmi26-scorer-train-v80](https://www.kaggle.com/code/alexchilton/casmi26-scorer-train-v80) (Apache-2.0, Kaggle's default for public notebooks; pulled 2026-11-08 to `data/external/alexchilton__casmi26-scorer-train-v80/`, not redistributed) |
| `r0/e1res/*` (drivers that run the author's producers unchanged in his repository layout; two path lines and a pool size edited in a scratch copy only) | `fe_v4/res_*.py`, `fe_v4/fams/*`, `class3_v2/priors*.py`, `casmi/` of [ahmedberatozer/casmi26-training-code](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-training-code), **MIT**; not redistributed |
| `clean/ms2ds_core.py` (`load_encoder`, `bin_csr`, `embed`: reimplementation of the encoder forward pass and spectrum tensorisation) | [matchms/ms2deepscore](https://github.com/matchms/ms2deepscore) 2.7.2 (`SiameseSpectralModel.SpectralEncoder`, `tensorize_spectra.vectorize_spectrum`, `MetadataFeatureGenerator`), **Apache-2.0**; the weights it loads are MS2DeepScore 2.0 (Zenodo 17826815, **CC BY 4.0**, de Jonge et al.), not redistributed here |
| `tools/metric.py` (reimplementation) | follows the rules of [metric/casmi-mean-reciprocal-rank](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank) |

Changes are marked in the files ("ours:" comments) and listed in `solutions/fusion-v4n/README.md`.

Kaggle datasets used at runtime are **not** redistributed here. Each keeps its own licence (see its data card):
ahmedberatozer (casmi26-v2-pool, v3-models, v4b-models, fpnet-full1, iceberg, glacier, pubchem-tier; ICEBERG / GLACIER
are ms-pred MassSpecGym checkpoints, MIT), prvsiyan (fp-models-v2, ranker-features, COCONUT and ChEBI+LIPID MAPS
candidates), megayak (simulated ranker rows), metric (rdkit wheel).

Preset `configs/v53a-v33b-popsplit.json` (flag `POP_SPLIT`, off by default) reads our dataset `casmi26-pop-split`, a
derived table of [sergiomalv/casmi-pubchem-popularity](https://www.kaggle.com/datasets/sergiomalv/casmi-pubchem-popularity)
(**CC0 1.0**; counts of PubChem substance records per InChIKey first block from the public PubChem FTP files of
2026-10-01; PubChem data are in the public domain, cite Kim S. et al., Nucleic Acids Res. 53:D1516, 2025). Only
`sid - spec` enters the notebook: the substance records that were *not* deposited by MassBank Europe, MoNA, the NIST
Mass Spectrometry Data Center or RIKEN NPDepo. No spectra and no NIST data are involved
(`solutions/fusion-v4n/reviews/popsplit-2026-10-08.md`).

Option `E006_FUSE` (off by default; presets `configs/v65a-v59a-e006-rrf.json`, `configs/v65b-v59a-e006-fill.json`) runs a second,
complete public notebook inside ours and fuses the two submission tables
(`solutions/fusion-v4n/reviews/e006-2026-10-10.md`):

| Files | Origin |
|---|---|
| `solutions/fusion-v4n/reference/e006/casmi26-e006-window-40-ice-fallback-true.ipynb`, `kernel-metadata.json` (verbatim, as pulled on 2026-10-10; sha256 of the .ipynb `ee55b55c…9ad7e53`); its 30 code cells are embedded unchanged by `tools/build_notebook.py` when the option is set | [CASMI26 E006 Window 40 ICE Fallback True](https://www.kaggle.com/code/canqiang/casmi26-e006-window-40-ice-fallback-true), canqiang, version 1, **Apache License 2.0**. It is flexonafft's "public baseline adaptation experiments" v80 reproduced, on obstacledeveloper's "V1.1 metric audit and safe tail", bobthebot369's v18, wangpenghua's v29, ahmedberatozer's v3 / v4 inference notebooks and prvsiyan's analog-propagation pipeline, with the rule "ICEBERG where GLACIER has no score" from samanyu1808 (all public Apache-2.0 notebooks; the notebook's own credit cells are kept in the snapshot). Its copy of the official metric helpers comes from [metric/casmi-mean-reciprocal-rank](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank) (Apache-2.0) |
| `solutions/fusion-v4n/nb/embed/e006_stage.py`, `nb/09_e006.py` (ours) | our own code. At run time `e006_stage.script_from_cells` applies three marked text patches to the cells above (work folder `/kaggle/working/e006`; engine-2 lists handed over from our own run instead of a second engine-2 run; full run on request) and defines a no-op `display`. Stated here as the notice of modification that the licence asks for |

Inputs: the snapshot's input `prvsiyan/chebi-lipidmaps-casmi26` (CC BY-NC-SA 4.0) is **not** used; the second pipeline reads
`sergiomalv/casmi-chebi-lmsd-structures` (CC BY 4.0), as our own engine 2 does since v59a. `hengck23/hengck23-dreams-enveda-casmi26`
(MIT) and `eveliaveldrine/rdkit-wheels` (Apache-2.0), attached by the original, are not attached to our combined notebook (never read
on the pinned Python 3.12 image); the private stand-alone rerun `casmi26-e006r` (`scratch/e006/e006r/`) keeps them attached.
A third preset of the same option, `configs/v65c-v59a-e006-rrf-w03.json` (the second table at weight 0.3, `E006_RRF_W`), uses the
same snapshot and code path; nothing else is added.


Option `E006_BASE` (off by default; presets `configs/v67a-e006-ours-base.json` and the other `v67*` files; `reviews/e006imp-2026-10-10.md`) runs
the same embedded cells as the main pipeline with our own base lists. `e006_stage.script_improved` applies four more marked text patches to the
cells at run time, each tagged `# ours: patch N` on the changed line and inert unless its environment variable is set: (4) our base list in
place of the notebook's engine call for molecules handed over, (5) another threshold for the `rel > 250` branch of its promotion rule,
(6) GLACIER on every covered spectrum instead of [M+H]+ only, (7) a row promoted by its popularity branch also leads the final list. This
paragraph is the notice of modification for those patches (Apache License 2.0, section 4(b)); no file of the snapshot is changed on disk, and
no dataset is added (the notebook's inputs are those of `configs/v59a-v33b-ccby.json`).
`train/glacierft/` (GLACIER fine-tune, `solutions/fusion-v4n/train/glacierft/README.md`) imports the official
[coleygroup/ms-pred](https://github.com/coleygroup/ms-pred) code at commit `708148c2a8eb` (**MIT License**, Copyright (c) 2023
Samuel Goldman; GLACIER `JointModel`, its losses and `configure_optimizers`, `TreeProcessor`, `IntenContrDataset.collate_fn`,
`iceberg.graph_mutate.mutate`, `common.process_spec_file` / `max_inten_spec`) from a local checkout at run time; no ms-pred file is
copied into this repository or modified. Starting weights: the authors' open MassSpecGym GLACIER checkpoint (MIT, as packaged in
ahmedberatozer/casmi26-glacier). `train/glacierft/shim/pygmtools/` is our own pure-torch stand-in for the two
[pygmtools](https://github.com/Thinklab-SJTU/pygmtools) functions the losses call (`sinkhorn`, `hungarian`; pygmtools is
MulanPSL-2.0; no pygmtools code copied). The dgl / torch_scatter / LinSATNet stand-ins used at run time are those of the
casmi26-glacier package (own code, see its LICENSE-NOTICE).

R0 compliance rebuild (`solutions/fusion-v4n/r0/`, `solutions/fusion-v4n/reference/midx/README.md`):

| Files | Origin |
|---|---|
| `solutions/fusion-v4n/reference/midx/casmi26-midx-exact-dedup-fill-0-479.ipynb`, `kernel-metadata.json` (verbatim, as pulled on 2026-11-05; sha256 of the .ipynb `e1a63709…bd81b9b81`) | [casmi26 midx exact dedup fill [0.479]](https://www.kaggle.com/code/baidalinadilzhan/casmi26-midx-exact-dedup-fill-0-479), baidalinadilzhan, **Apache License 2.0**. It embeds, unchanged: Roman Tamrazov's Spectral Parallax v22 (fragment check `parallax_physical.py`, provenance reranker), Roman Rozen's `consensus.py` and `outsiders.py`, Saner Turhaner's six helper modules (`runner.py`, `export_evidence.py`, `neural_scores.py`, `submission.py`, `ranking.py`, `bundle.py`), Huseyin Emre Aksoy's `frag_rescore.py` (Apache-2.0), busyaprime's 0.477 merge, and as `FROZEN_B64` the public 0.465 pipeline notebook (canqiang E006 on ahmedberatozer's engine and packages, prvsiyan's `pv.py` / `pv_fp.py` / `casmi_engine.py`, megayak, seyitkaangunes, flexonafft, obstacledeveloper, bobthebot369, dmitriigluzdov; their credit cells are kept in the snapshot). All public Kaggle notebooks, Apache-2.0 |
| `solutions/fusion-v4n/r0/eng2/frozen/casmi_engine.py`, `pv.py`, `pv_fp.py`, `eng_runner.py` (verbatim; `frozen/SOURCE.md` lists the sha256 of each) | the engine-2 modules embedded in the MIDX notebook above (frozen cell 32), **Apache License 2.0** as declared by that notebook: `pv.py` and `pv_fp.py` are prvsiyan's analog-propagation components and FPNet ([analog-propagation-casmi-2026-baseline](https://www.kaggle.com/code/prvsiyan/analog-propagation-casmi-2026-baseline), 2026-09-16 version, additions marked `# ADDED`), `casmi_engine.py` is megayak's engine ([casmi26-two-rankers-one-engine](https://www.kaggle.com/code/megayak/casmi26-two-rankers-one-engine)) with later additions, `eng_runner.py` the notebook's runner. Imported unchanged by `r0/eng2/rows.py` |
| `solutions/fusion-v4n/r0/eng2/legacy/**` (verbatim; `legacy/UPSTREAM.md` lists path and sha256 of each file) | [cubres/enveda-casmi-2026](https://github.com/cubres/enveda-casmi-2026), `reproduction/legacy-v2/` at commit `242e4b3c`, Copyright 2026 cubres, **Apache License 2.0** granted only for the paths listed in `legacy/NOTICE` (every vendored file is on that list; licence text `legacy/LICENSE-SOURCE`). These are the published trainers (`train_fp3.py`, `train_fp4.py`, `fpmodel.py`) and cache builders of the `prvsiyan/casmi26-fp-models-v2` checkpoints that r0a keeps; our retrained checkpoints (private dataset `ilkeryasin8/casmi26-r0-e2nets`, r0a `--variant own-engine2` and r0b) were trained with them unchanged |
| `solutions/fusion-v4n/r0/build_r0.py`, `patches.py`, `manifest.py`, `guard_cell.py`, `variants.py`, `datasets.py`, `dryrun.py`, `manifest.r0*.json`, `variant.own-engine2.json` (ours) | our own code. The builder writes a modified copy of the notebook above: anchored text patches listed in `r0/patches.py` (each applied only when the preset's manifest differs from the base, recorded in a notice cell at the top of the built notebook), a re-encoded `FROZEN_B64` with its recomputed `FROZEN_SHA256`, and an inserted provenance guard cell. This is the notice of modification the licence asks for (section 4(b)); the snapshot file itself is not changed |

Inputs of the R0 presets are listed with owner, licence and producer per file in `r0/manifest.r0a.json` and `r0/manifest.r0b.json`;
datasets are not redistributed here. Preset r0a does not attach `dmitriigluzdov/casmi26-natural-product-knowledge-table` (external
reference spectra without generation code, audit row 14).

Data licences of the engine-2 candidate tables we rebuild (`r0/tables/`, uploaded as the private dataset
`ilkeryasin8/casmi26-r0-engine2`, and the same files in `ilkeryasin8/casmi26-r0-e2own`): COCONUT 09-2026 is CC0; ChEBI (release 255) and LIPID MAPS LMSD are **CC BY 4.0**
(attribution: ChEBI, EMBL-EBI; LIPID MAPS Lipidomics Gateway); PubChemLite (exposomics 20260828, Zenodo record 22143400)
is **CC BY 4.0** on Zenodo, although the Kaggle copies (`cosmicbe/casmi26-pubchemlite`,
`franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints`) label it CC0; we follow the Zenodo licence.
