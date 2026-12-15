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
| `clean/ms2ds_core.py` (`load_encoder`, `bin_csr`, `embed`: reimplementation of the encoder forward pass and spectrum tensorisation) | [matchms/ms2deepscore](https://github.com/matchms/ms2deepscore) 2.7.2 (`SiameseSpectralModel.SpectralEncoder`, `tensorize_spectra.vectorize_spectrum`, `MetadataFeatureGenerator`), **Apache-2.0**; the weights it loads are MS2DeepScore 2.0 (Zenodo 17826815, **CC BY 4.0**, de Jonge et al.), not redistributed here |
| `prototypes/ens3/train_scorer_seeds.py` (embedded `features.py` / `model.py` with the competition's adduct names and an ensemble wrapper; preparation, training loop and evaluation rewritten: parallel structure preparation, scaffold folds, warm-up + cosine schedule, seed mode) | sanpier's spectrum-scorer kit `casmi-spectrum-model-v1` (`features.py`, `model.py`, `prepare.py`, `train.py`), **Apache-2.0**; the 52-epoch schedule follows bgunshui's public kernel [casmi26-scorer-train-public](https://www.kaggle.com/code/bgunshui/casmi26-scorer-train-public) (Apache-2.0) |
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

## submissions/ax13n-0.488
`notebook.ipynb` is the public Kaggle notebook [casmi-2026](https://www.kaggle.com/code/analyticaobscura/casmi-2026) by
analyticaobscura (**Apache-2.0**), itself derived from
[casmi26-lb-0-487-peaks-to-structures-scorer](https://www.kaggle.com/code/alexchilton/casmi26-lb-0-487-peaks-to-structures-scorer)
by alex chilton (**Apache-2.0**), unchanged except for an added notice cell. The datasets it reads at run time are not
redistributed and keep their own licences (see `kernel-metadata.json` and the folder's `README.txt`).

## submissions/tp5-0.495
`notebook.ipynb` is the public Kaggle notebook
[casmi26-lb-0-495-network-fr-p5-tail](https://www.kaggle.com/code/taeyangg4/casmi26-lb-0-495-network-fr-p5-tail) by
Taeyang (**Apache-2.0**), built on the analyticaobscura / alex chilton / mathleteutd line credited in its cells; changed
only by a notice cell and a filter that drops NIST-matched rows from the external library. Its run-time datasets are
not redistributed and keep their own licences (taeyangg4's two are CC BY-NC-SA 4.0).

## submissions/fpn-0.496
`notebook.ipynb` is the public Kaggle notebook
[casmi26-lb-0-495-network-fr-p5-tail](https://www.kaggle.com/code/taeyangg4/casmi26-lb-0-495-network-fr-p5-tail) by
Taeyang (**Apache-2.0**), with our team's changes (Ömer's fp5 / p12 / n5 edits to the FR and P5 tail cells, and the
NIST-row filter in the external-library overlay). Its run-time datasets are not redistributed and keep their own
licences (taeyangg4's two are CC BY-NC-SA 4.0).

## submissions/gfp5-0.500
`notebook.ipynb` is the public Kaggle notebook
[enveda-casmi-stack-aprior-uniq-lb-0-498](https://www.kaggle.com/code/goodpjw2008/enveda-casmi-stack-aprior-uniq-lb-0-498)
by goodpjw2008 (**Apache-2.0**), itself built on taeyangg4's
[casmi26-lb-0-495-network-fr-p5-tail](https://www.kaggle.com/code/taeyangg4/casmi26-lb-0-495-network-fr-p5-tail)
(**Apache-2.0**), with one change of ours (the FR 3-25 cell moved after the P5 tail). `build_om.py` patches those public
notebooks; `vh_aprior.py` reuses goodpjw2008's APRIOR featurizer. Run-time datasets are not redistributed and keep their
own licences (taeyangg4's two are CC BY-NC-SA 4.0).

## submissions/gfpe-0.501
`notebook.ipynb` is the public Kaggle notebook
[Stack + E180X + APRIOR + UNIQ](https://www.kaggle.com/code/goodpjw2008/enveda-casmi-stack-aprior-uniq-lb-0-498) by
goodpjw2008 (**Apache-2.0**; itself built on taeyangg4's Apache-2.0
[casmi26-lb-0-495-network-fr-p5-tail](https://www.kaggle.com/code/taeyangg4/casmi26-lb-0-495-network-fr-p5-tail)),
including its E180X cell unchanged, with our team's changes (FR moved after the P5 tail, fpn's P5 tail cell, markdown
cells trimmed). Its run-time datasets are not redistributed and keep their own licences (taeyangg4's two are
CC BY-NC-SA 4.0).

## submissions/gnx11-0.505
`notebook.ipynb` is the public Kaggle notebook [CASMI26 LB 0.505](https://www.kaggle.com/code/kozykappa/casmi26-lb-0-505)
by kozykappa (**Apache-2.0**; goodpjw2008's Stack + E180X + APRIOR + UNIQ plus kozykappa's NPX cell, on taeyangg4's
Apache-2.0 base), with goodpjw2008's E180X 1.1 cell from
[Stack + NPX + E180X 1.1](https://www.kaggle.com/code/goodpjw2008/enveda-casmi-stack-npx-e180x-1-1-lb-0-505) (Apache-2.0)
and our fpn P5 tail cell. Its run-time datasets are not redistributed and keep their own licences.

## submissions/gnxv2-0.509
`notebook.ipynb` is the public Kaggle notebook
[CASMI26 LB 0.509: 47.7M virtual natural products](https://www.kaggle.com/code/ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products)
by ishankarnick (**Apache-2.0**, the Kaggle default for public notebooks; kozykappa's 0.505 stack plus the virtual natural-product tier cell), with goodpjw2008's
E180X 1.1 cell (Apache-2.0) and our NP-extra cell. Its run-time datasets are not redistributed and keep their own
licences: ishankarnick/casmi26-vt0, casmi26-vtlp and casmi-scorer-x1full are CC BY-NC-SA 4.0;
qwertykeypadapple/casmi26-lotus-candidates is CC0.

## submissions/vt-tier-cosu-0.534
`notebook.ipynb` is cosmorin's public Kaggle notebook
[How to Reach Silver: CASMI26 0.532 Reproduction](https://www.kaggle.com/code/cosmorin/how-to-reach-silver-casmi26-0-532-reproduction)
(Kaggle public notebook, **Apache-2.0** by Kaggle's default; no other licence stated), itself sanpier's
[0.531 neural rank-1 swap](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap) on jnliang's e160 and
José Pedro Solano's V66AG, with one change of ours inside the packed e160 cell (s531u's rank-1 unlock, built by
`solutions/vt-tier/submit/build_an2v.py --unlock --no-vote`). Its run-time datasets are not redistributed and keep
their own licences.

## solutions/vt-tier
`harness/vt_merge.py` (`zs`, `neural_rerank`, `merge`, verbatim) and the decoded VT modules the harness builder reads
come from the public Kaggle notebook
[CASMI26 LB 0.509 | 47.7M Virtual Natural Products](https://www.kaggle.com/code/ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products)
by ishankarnick (**Apache-2.0**). The harness kernels are built from that notebook (copied as our private kernel
`ilkeryasin8/casmi26-sub-vt9`) and Hemre's vh2 cells. `tools/` generates the tier with the transform table of
`casmi/derive.py` in [ahmedberatozer/casmi26-v4b-models](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v4b-models)
(**MIT**), imported at run time, not redistributed. `ishankarnick/casmi26-vt0`, `casmi26-vtlp` and `casmi-scorer-x1full`
(CC BY-NC-SA 4.0) are read at run time for comparison and are not redistributed.
`analog/analog_core.py`, `analog_gen.py`, `analog_fpnet.py`, `frag_rescore.py` and `analog_ranker3.txt` are copied
unchanged from the output of the public Kaggle notebook
[casmi26-v66ag](https://www.kaggle.com/code/josepedrosolano/casmi26-v66ag) by José Pedro Solano (Kaggle public notebook,
**Apache-2.0**); `frag_rescore.py` is the public 0.466 notebooks' MetFrag-lite module it bundles. The ranker training
code in `analog/` is ours.
`submit/build_an517.py` builds from the public Kaggle notebook
[CASMI26 Parent Spectrum Reranking](https://www.kaggle.com/code/dennis6886/casmi26-parent-spectrum-reranking) by dennis6886
(a V66AG reproduction; Kaggle public notebook, **Apache-2.0**), pulled at build time and not redistributed.

## solutions/self-ref-veto
`reference/casmi26-0-492-test-set-network-rerank.ipynb` and `reference/kernel-metadata.json` are a verbatim copy of the
public notebook [CASMI26 0.492 | Test-Set Network Rerank](https://www.kaggle.com/code/mathleteutd/casmi26-0-492-test-set-network-rerank)
(**Apache-2.0**), which is [rogersjohnson/casmi26-l4-lam035](https://www.kaggle.com/code/rogersjohnson/casmi26-l4-lam035) =
[analyticaobscura/casmi-2026](https://www.kaggle.com/code/analyticaobscura/casmi-2026) with the network weight 0.35; the
credits of every upstream author are inside the notebook. The generated notebooks in `kaggle/` are that notebook plus
our cells (`cells/*.py`, MIT like the rest of this repository); the Kaggle inputs they attach keep their own licences
and are not redistributed.

## submissions/s531u-0.532
`notebook.ipynb` is the public Kaggle notebook
[CASMI26 LB 0.531 | Neural Rank-1 Swap](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap) by sanpier
(Kaggle public notebook, **Apache-2.0** by Kaggle's default; built on jnliang's e160, kozykappa / dennis6886's 12 analog
neighbours, our STRAT and José Pedro Solano's V66AG, credited in its cells) with one change of ours inside the packed
e160 cell (`unlock.diff`). `build_s531u.py` is ours. Its run-time datasets are not redistributed and keep their own
licences: ishankarnick/casmi26-vt0, casmi26-vtlp and casmi-scorer-x1full and taeyangg4's two are CC BY-NC-SA 4.0.

## submissions/u521tw0-0.524
`notebook.ipynb` is our public Kaggle notebook
[Rerank only where it helps](https://www.kaggle.com/code/omerfarukmerey/rerank-only-where-it-helps): the union of
koushikrudra's and kozykappa's public 0.521 notebooks (Kaggle public notebooks, **Apache-2.0** by Kaggle's default; on
José Pedro Solano's V66AG and dennis6886's reproduction, credited in its cells) with our STRAT cell. Its run-time
datasets are not redistributed and keep their own licences: ishankarnick/casmi26-vt0, casmi26-vtlp and
casmi-scorer-x1full and taeyangg4's two are CC BY-NC-SA 4.0.
