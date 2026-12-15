<!-- index: human entry point: final result (bronze, private 0.375), the final pipeline and our parts in it, score history, where things are -->
# Enveda CASMI 2026: Molecule ID from Mass Spectra (team Arsokan)

Team repo for the Kaggle code competition
[Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra):
rank up to 25 candidate structures (SMILES) per unknown molecule from its LC-MS/MS spectra. Metric: MRR@25 on the
tautomer-canonical InChIKey first block. Submissions run offline in a Kaggle notebook (9 h, T4 GPU). The competition
closed on **2026-12-14**; this repository is archived in its final state.

> AI agents: start at [AGENTS.md](AGENTS.md). A generated file map is in [INDEX.md](INDEX.md).

## Final result

| | |
|---|---|
| **Private leaderboard** | **0.375, rank 719 of about 7,400 teams: bronze medal** |
| Public leaderboard | 0.534, rank 614 |
| Final picks | **cosu** (public 0.534, private 0.375) and **ALL3** (public 0.534, private 0.373) |
| Submissions | 250, from 2026-09-30 to 2026-12-14 ([every one with its public and private score](docs/all-submissions.md)) |
| Team (Kaggle) | omerfarukmerey (Ömer), huseyinemreaksoy (Hemre), ilkeryasin8 (İlker), samiberkanakkaya, yldzelf |

## The final solution

Both picks run the same pipeline: the strongest public line of the last week, plus two rules of ours. One of them,
STRAT, every later public top notebook also kept; the other, the rank-1 unlock, only we had.

```
V66AG retrieval + LightGBM ranker          catalogue + spectral library + 47.7M virtual natural products + analog channel (12 neighbours)
  -> VT x analog agreement merge
  -> formula-consensus overlay + AN2       (the analog channel's best structure at rank 2)
  -> six-scorer isomer fusion (e160)       ICEBERG + GLACIER + 4 neural scorers re-rank same-formula candidates, ranks 2-25
       + OUR RANK-1 UNLOCK (s531u)         outside the weak group, without a library match, the fusion may also move rank 1
  -> OUR STRAT                             weak molecules get their list from before the overlay back
  -> neural rank-1 swap (sanpier)          ICE-blind lists: a challenger all 4 neural scorers prefer takes rank 1
  -> twelve-scorer refusion (cosmorin)     ranks 2-25, rank 1 locked
```

**cosu** (İlker, 2026-12-10) is cosmorin's public 0.532 notebook with our rank-1 unlock rebuilt inside it.
**ALL3** (Hemre, 2026-12-14) adds three more changes to cosu: the refusion of ranks 2-25 also on library-matched lists,
a stricter swap that needs all 12 (or 13) scorers to agree, and hukumjailer's DreaMS + GINE encoder as a thirteenth
scorer. Each tied cosu on the public board; on the private board cosu was the better of the two (0.375 vs 0.373).
Exact notebook of cosu: [submissions/vt-tier-cosu-0.534/](submissions/vt-tier-cosu-0.534/); both are described in
rows 188 and 212-216 of [docs/experiments.md](docs/experiments.md).

### Our two rules in it

**STRAT: rerank only where it helps** (Ömer, 2026-12-04, public 0.524, then the top of the public board).
The *weak* group is the molecules without a good library match (best library cosine < 0.825), where the external
library did not change rank 1, with positive-mode spectra only (270 of the 400 visible placeholder molecules). There the late stages
(formula-consensus overlay, AN2, forward-model isomer fusion) moved right leaders away more often than they found new
ones, because no reference spectrum backs the leader and the answer often sits at ranks 2-4. STRAT gives these molecules
their list from just before those stages and leaves every other molecule alone.

| Arm | Change on the 0.521 public union | Public | Private |
|---|---|---|---|
| u521 | none | 0.521 | 0.363 |
| **u521tw0 (STRAT)** | late stages undone **inside** the weak group | **0.524** | 0.364 |
| u521tn0 (mirror) | late stages undone **outside** the weak group | 0.515 | 0.357 |

We published it as the notebook
[Rerank only where it helps](https://www.kaggle.com/code/omerfarukmerey/rerank-only-where-it-helps) (gold medal). jnliang's
0.526, sanpier's 0.531 and cosmorin's 0.532 all kept it. Folder:
[submissions/u521tw0-0.524/](submissions/u521tw0-0.524/).

**Rank-1 unlock** (Ömer, 2026-12-08, public 0.532 and private 0.370 against 0.531 / 0.364 for the same notebook
without it). The six-scorer isomer fusion of the 0.526 notebook locked rank 1 everywhere. Our attribution runs said rank-1
moves pay outside the weak group (undoing the late stages there cost 0.006; locking the overlay's rank 1 cost 0.004), so
s531u lets the fusion move rank 1 on exactly those lists: outside the weak group, scored by ICEBERG / GLACIER, without
a library match. The fusion weighs the current order as much as all six scorers together, so a leader only falls when
the scorers agree strongly. A 37-line change of the packed e160 cell:
[submissions/s531u-0.532/](submissions/s531u-0.532/) (with six sibling arms and their scores).

## Score history

Each new team best, with the scores Kaggle shows now (the early ones were rescored after Kaggle's metric fix of
2026-10-07, so they differ from the numbers logged at the time). "Copy" means a public notebook resubmitted; our own
changes are named.

| Date | Submission | By | What | Public | Private |
|---|---|---|---|---|---|
| 09-30 | Stage D | İlker | own pipeline from scratch: library search + catalogue + fragmentation ranking | 0.260 | 0.255 |
| 09-30 | fusion-v4n v1 | Hemre | the public 0.399 pipeline rebuilt with every knob in one config | 0.398 | 0.333 |
| 10-03 | v13a | Hemre | + PubChem join (100 candidates ranked by the main engine) | 0.424 | 0.366 |
| 10-06 | v33b | Hemre | + our ranker fitted on molecules the fingerprint model had not seen (0.442 at the time) | 0.432 | 0.365 |
| 10-15 | stack1 | Ömer | public 0.444 + engine-2 rank-2 insert + PubChem promotion at rel > 150 | 0.451 | 0.358 |
| 10-18 | q1 | Hemre | copy: stack1 + PubChemLite + popularity + GLACIER proxies | 0.456 | 0.352 |
| 10-26 | B1 | Ömer | romanrozen 0.468 with the baseline leader locked | 0.468 | 0.353 |
| 10-28 | bp1 | Hemre | copy of busyaprime 0.477 | 0.477 | 0.348 |
| 11-02 | frrtop | Ömer | public 0.479 + our learned fragment-explanation isomer re-ranker | 0.479 | 0.350 |
| 11-04 | ae1 | Ömer | public 0.480 + our spectral analog-edit overlay | 0.480 | 0.356 |
| 11-16 | n0 | samiberkanakkaya | copy of mathleteutd 0.492 (in-test network rerank) | 0.492 | 0.359 |
| 11-19 | tp5 | Hemre | copy of taeyangg4 0.495 without its NIST-matched library rows | 0.495 | 0.367 |
| 11-22 | **gfp5** | Ömer | goodpjw2008 0.498 with the fragment re-ranker moved after the P5 tail; published, base of the public 0.501-0.509 line | 0.500 | 0.367 |
| 11-24 | gnx11 | Hemre | public 0.505 (built on gfp5) + our P5 tail + E180X 1.1 | 0.505 | 0.358 |
| 11-24 | gnxv2 | Hemre | public 0.509 + 20,113 real natural products missing from the pool as extra tier rows | 0.509 | 0.357 |
| 11-30 | vtfrg | Ömer | public 0.512 + the pipeline's fragment scorer (FRNet) added to the virtual tier's re-order | 0.513 | 0.362 |
| 12-02 | an517own | İlker | public 0.517 (V66AG analog channel) with our own analog ranker | 0.517 | 0.365 |
| 12-03 | k521own | İlker | public 0.521 with our own analog ranker | 0.521 | 0.363 |
| 12-04 | **u521tw0** | Ömer | STRAT on the union of the two public 0.521 notebooks | 0.524 | 0.364 |
| 12-07 | s531 | Hemre | copy of sanpier 0.531 (neural rank-1 swap; built on STRAT) | 0.531 | 0.364 |
| 12-08 | **s531u** | Ömer | rank-1 unlock outside the weak group | 0.532 | 0.370 |
| 12-10 | **cosu** ★ | İlker | cosmorin 0.532 + our rank-1 unlock | 0.534 | **0.375** |
| 12-14 | ALL3 ★ | Hemre | cosu + library-list refusion + 12-scorer swap + DreaMS/GINE scorer | 0.534 | 0.373 |

★ final picks. Every submission is in [docs/all-submissions.md](docs/all-submissions.md); the write-ups are in
[docs/experiments.md](docs/experiments.md).

## What we learned

- **The public board saw about 125 molecules.** One rank 2 to rank 1 move was worth 0.004, so most changes were
  invisible at three decimals, and public and private often disagreed: our best private score (0.383) came from an
  October submission that scored 0.426 public (v24b, ICEBERG / GLACIER weights 0.5), and in December the arm with the
  best private score of the late line (WLOG, 0.378, above both picks) had lost 0.007 on the public board.
- **Where a stage acts mattered more than adding stages.** Our two lasting gains (STRAT, the rank-1 unlock) add no
  model: they split the molecules by the evidence behind the leader and let each stage act only where the board said it
  helps. Mirror arms (undo a stage inside a group, then outside it) were the cheapest way to find out.
- **Offline harnesses agreed with the board on harm, rarely on gains.** Several hold-out wins (stricter library
  overlay, APRIOR re-weighting, an intensity prior, GLACIER fine-tuning) lost or tied on the board; the test spectra
  (timsTOF, natural products) differ from the training libraries.
- **Compliance first.** NIST data and anything derived from it were banned; we dropped NIST-matched rows from copied
  notebooks and used only the host-allowed GNPS-NIST14-MATCHES library ([rules](docs/competition/rules-and-pitfalls.md)).

## Solutions in this repo

| Solution | Owner | What it is | Best public |
|---|---|---|---|
| [`solutions/fusion-v4n`](solutions/fusion-v4n/) | Hemre | the public 0.399 pipeline rebuilt: config-driven, stage dumps, tested fusion core, PubChem join, a ranker fitted on unseen molecules; the vh2 hold-out harness | 0.442 (at the time) |
| [`solutions/vt-tier`](solutions/vt-tier/) | İlker | the virtual natural-product tier rebuilt with our own code and prior, our own analog ranker, builders and probes on the 0.53x line | **0.534** (cosu) |
| [`solutions/arsokan-fable`](solutions/arsokan-fable/) | Arsokan | stages and offline harnesses on the public 0.487 / 0.492 notebooks (train-analog evidence rerank, network-step harness) | 0.492 |
| [`solutions/self-ref-veto`](solutions/self-ref-veto/) | Ömer | five changes on the public 0.492 notebook (self-reference veto, leader-safe network, TA-1 on ranks 2-25); none beat it | 0.492 |
| branch `research/competition-analysis` | İlker | from-scratch pipeline with leak-aware validation | 0.260 |

Other branches hold İlker's earlier research lines (`clean/r-rebuild`, `clean/c0-anchor`, `solutions/own-models`,
`ideas/*`). The notable submissions (exact notebook, Kaggle inputs, a README with evidence) are in
[submissions/](submissions/README.md).

## Credits

The final notebooks stand on public work of many competitors, credited in each notebook and in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): José Pedro Solano (V66AG) and dennis6886 (its public reproduction),
ishankarnick (virtual natural-product tier), koushikrudra (AN2) and kozykappa (formula-consensus overlay, guarded
ICEBERG / GLACIER, 12 analog neighbours), adityaraj0612 (ICEBERG + GLACIER fusion) and ahmedberatozer (their datasets),
jiyuhao1213 (rank-1 lock), jnliang (six-scorer fusion and four neural scorers), sanpier (neural rank-1 swap), cosmorin
(twelve-scorer refusion) and hukumjailer (DreaMS + GINE encoder), and before them taeyangg4, goodpjw2008, mathleteutd,
analyticaobscura, alexchilton, romanrozen, dmitriigluzdov and canqiang.

## Where things are

| You want… | Go to |
|---|---|
| Task, metric, data columns, test novelty classes | [docs/competition/](docs/competition/) |
| What is allowed (NIST banned, offline, 9 h) and known traps | [docs/competition/rules-and-pitfalls.md](docs/competition/rules-and-pitfalls.md) |
| Leaderboard, public notebooks, forum insights | [docs/landscape/](docs/landscape/) |
| Every submission with its final public and private score | [docs/all-submissions.md](docs/all-submissions.md) |
| What each submission changed and why | [docs/experiments.md](docs/experiments.md) |
| The exact notebook, inputs and write-up of a notable submission | [submissions/](submissions/) |
| The plan as it evolved | [docs/plan/roadmap.md](docs/plan/roadmap.md) |
| Data layout (not in git) | [data/README.md](data/README.md) |

## Reproducing

The submitted notebooks run on Kaggle as they are: import `notebook.ipynb` from a `submissions/` folder, attach the
inputs listed in its `kernel-metadata.json` and submit. The builders in those folders patch the public base notebook,
which they expect pulled next to them (`kaggle kernels pull <owner>/<slug> -p <dir> -m`). For the rebuilt fusion-v4n
pipeline:

```bash
# 1. Accept the competition rules on kaggle.com, then `kaggle auth login` (browser OAuth) or put an API token in ~/.kaggle/
# 2. Python env (Python 3.12/3.13; RDKit is pinned to 2026.3.3 = the metric's version)
python -m venv .venv && .venv/Scripts/python -m pip install -r solutions/fusion-v4n/requirements.txt
# 3. Data -> data/input/ (mirrors /kaggle/input)
.venv/Scripts/python solutions/fusion-v4n/tools/download_data.py
# 4. Build and push a notebook
.venv/Scripts/python solutions/fusion-v4n/tools/build_notebook.py
.venv/Scripts/kaggle kernels push -p solutions/fusion-v4n/kaggle
```

(`.venv/bin/...` on Linux/macOS.)

## Rules for this repo

- **Never commit competition data, model weights or run outputs.** `data/`, `runs/`, `*.parquet`, `*.pt`, … are git-ignored.
- One folder per approach under `solutions/`, each with `README.md`, `AGENTS.md`, `solution.json`.
- Regenerate the index after adding or removing files: `python tools/gen_index.py`.

Licence: MIT ([LICENSE](LICENSE)). Third-party code keeps its own licence, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
