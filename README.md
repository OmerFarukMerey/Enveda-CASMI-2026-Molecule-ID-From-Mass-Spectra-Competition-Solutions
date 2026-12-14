<!-- index: human entry point: solutions table, where things are, quick start, repo rules -->
# Enveda CASMI 2026: Molecule ID from Mass Spectra (team solutions)

Team repo for the Kaggle code competition
[Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra):
rank up to 25 candidate structures (SMILES) per unknown molecule from its LC-MS/MS spectra. Metric: MRR@25 on the
tautomer-canonical InChIKey14. Final submission deadline: **2026-12-14**.

> AI agents: start at [AGENTS.md](AGENTS.md). A generated file map is in [INDEX.md](INDEX.md).

## Solutions

| Solution | Owner | Idea | Public LB | Status |
|---|---|---|---|---|
| [`solutions/fusion-v4n`](solutions/fusion-v4n/) | Hemre | The public 0.399 pipeline (two engines + PubChem channel + ICEBERG / GLACIER isomer re-scoring + rank fusion) rebuilt with every knob in one config, stage dumps, a tested fusion core and a local replay of the final stages; on top of it the PubChem join and a ranker fitted on molecules the fingerprint model has not seen | **0.442** | v33b: popularity prior + library gate (0.409) → PubChem join, 100 candidates (0.431) → forward-model weights 0.75 (0.437) → our ranker averaged in below the library gate (0.442). [How we got there](solutions/fusion-v4n/README.md#best-submission-public-lb-0442-v33b) |
| [`solutions/arsokan-fable`](solutions/arsokan-fable/) | Arsokan | Stages on the public 0.487 / 0.492 notebooks: TA-1 train-analog evidence rerank, offline harnesses for the network step, negative PubChem-wide rerank | **0.492** (n0, public copy) | t0 (n0 + TA-1) scored 0.461; TA redesign being measured offline |
| [`solutions/vt-tier`](solutions/vt-tier/) | İlker | The public 0.509 virtual natural-product tier rebuilt with our own code and prior, then builders and pre-registered probes on the public 0.524 → 0.531 → 0.532 line | **0.534** (cosu) | cosmorin's 0.532 + s531u's rank-1 unlock (0.534); every overlay on top tied or lost. [Log](solutions/vt-tier/EXPERIMENTS.md) |
| `research/competition-analysis` (branch) | İlker | Built from scratch: leak-aware validation, library search, PubChem/COCONUT catalog, fragmentation ranking (Stage D) | 0.260 | active on its branch |

See [solutions/README.md](solutions/README.md) for how a solution is laid out.

## Submissions and scores

Public leaderboard (MRR@25). Best in the scoring regime in force since 2026-10-07: **0.468** (B1: romanrozen's public 0.468, n1 + a second neural weight for ranks 2-25, with the baseline leader locked; before that n1o 0.467, n1 0.466 and s1 0.465, see docs/experiments.md rows 91-101; 0.464: D0 / r1, copies of dmitriigluzdov's Data Behind notebook v16 / v19, whose gain over the 0.456 line is flexonafft's "N1 challenger"; before that 0.456, q1: stack1 + PubChemLite structures in engine 2 + PubChem-only popularity 0.15 + N1A GLACIER proxies, a copy of the public v465 notebook; stack1 0.451; our own pipeline: v59a 0.434). Before the change: 0.442 (v33b). Folders with the exact notebook, config and a detailed
`README.txt` are in [submissions/](submissions/); every row with its details is in [docs/experiments.md](docs/experiments.md).

| # | Date | Solution | Version | Change | Public LB | Folder |
|---|---|---|---|---|---|---|
| 1 | 09-30 | competition-analysis | Stage F v1 | library search + catalogue fallback | 0.193 | |
| 2 | 09-30 | competition-analysis | Stage F v2 | training + COCONUT pool only | 0.163 | |
| 3 | 09-30 | competition-analysis | Stage D | pool re-ranked by fragmentation + analog propagation | 0.260 | |
| 4 | 09-30 | fusion-v4n | v1 | reproduction of the public 0.399 notebook | 0.399 | |
| 5 | 09-30 | fusion-v4n | v2 | + popularity prior 0.15 + gap-mode MetFrag re-score | 0.404 | |
| 6 | 10-01 | fusion-v4n | v3b | v2 with the MetFrag term on all molecules | 0.390 | |
| 7 | 10-01 | fusion-v4n | v4a | v2 + forward models off for library hits | 0.404 | |
| 8 | 10-01 | fusion-v4n | v4b | v4a + popularity prior 0.25 | 0.409 | |
| 9 | 10-01 | fusion-v4n | v5a | replica of a public 0.415 notebook | 0.393 | |
| 10 | 10-01 | fusion-v4n | v5c | v4b + PubChem-channel popularity + GLACIER on [M+H]+ only | 0.405 | |
| 11 | 10-02 | fusion-v4n (teammate) | np1 | v4b + NP-tuned FPNet in engine 2 | 0.413 | |
| 12 | 10-02 | fusion-v4n | v7b | v4b + GLACIER on [M+H]+ only + engine-2 gate | 0.405 | |
| 13 | 10-02 | fusion-v4n (teammate) | v7a | v4b + isomer-ranker channel | 0.400 | |
| 14 | 10-02 | fusion-v4n | v10a | v4b + order-free ties in the ranker | 0.408 | |
| 15 | 10-02 | fusion-v4n | v11 | v4b + five small changes at once | 0.405 | |
| 16 | 10-03 | fusion-v4n | v12a | v4b + PubChem join, 50 candidates | 0.420 | [folder](submissions/fusion-v4n-v12a-0.420/) |
| 17 | 10-03 | fusion-v4n | v13a | v12a with 100 candidates in the join | 0.431 | [folder](submissions/fusion-v4n-v13a-0.431/) |
| 18 | 10-03 | fusion-v4n | v14a | v13a with 200 candidates | 0.406 | |
| 19 | 10-03 | fusion-v4n | v14c | v13a + GLACIER on [M+H]+ only | 0.431 | |
| 20 | 10-03 | fusion-v4n | v14b | v13a with the join gate at 0.8 | 0.416 | |
| 21 | 10-04 | fusion-v4n | v15b | v13a with a PubChem shortlist of 20,000 | 0.431 | |
| 22 | 10-04 | fusion-v4n | v15a | v13a + our own ranker blended in | 0.417 | |
| 23 | 10-04 | fusion-v4n | v17b | v13a + confidence gate for the join | 0.430 | |
| 24 | 10-04 | fusion-v4n | v20a | v13a + fine-tuned ICEBERG intensity model | 0.401 | |
| 25 | 10-04 | fusion-v4n | v19a | 200 candidates + confidence gate | 0.409 | |
| 26 | 10-05 | fusion-v4n | v22a | v13a, joined candidates selected by a fine-tuned FPNet | 0.423 | |
| 27 | 10-05 | fusion-v4n | v24a | v13a with ICEBERG / GLACIER weights 0.75 | 0.437 | [folder](submissions/fusion-v4n-v24a-0.437/) |
| 28 | 10-06 | fusion-v4n | v24b | v13a with ICEBERG / GLACIER weights 0.5 | 0.433 | |
| 29 | 10-06 | fusion-v4n | v24c | v13a with ICEBERG / GLACIER weights 0.6 | 0.430 | |
| 30 | 10-06 | fusion-v4n (teammate) | v24a-fmgl | v24a + fine-tuned GLACIER weights | 0.414 | |
| 31 | 10-06 | fusion-v4n | **v33b** | v24a + our ranker (fitted on unseen molecules) averaged with the public one below the library gate | **0.442** | [folder](submissions/fusion-v4n-v33b-0.442/) |
| 32 | 10-07 | fusion-v4n | v34a | v33b with the forward models off in the first re-rank of the base list | 0.431 | |
| 33 | 10-07 | fusion-v4n (teammate) | – | v24a with the engine-2 fusion weight 0.6 → 0.3 | 0.406 | |
| 34 | 10-07 | fusion-v4n | v33a | v33b with our ranker alone (no average) below the library gate | 0.434 | |
| 35 | 10-07 | fusion-v4n | v40a | v33b + wider protection of library hits (no engine-2 fusion at lib_max ≥ 0.97, no popularity / fragment term) | 0.442 | |
| 36 | 10-08 | fusion-v4n | v44a | v33b with the popularity prior at 0.35 | 0.432 | |
| 37 | 10-08 | fusion-v4n | v46c | v44a + popularity prior inside same-formula groups below the library gate | 0.426 | |
| 38 | 10-08 | fusion-v4n | v35a | v33b with the engine-2 rank fusion constant 3 → 1 | 0.437 | |
| 39 | 10-08 | fusion-v4n | v47a | v33b with the popularity prior at 0.15 | 0.426 | |
| 40 | 10-08 | fusion-v4n | v48a | v33b with our ranker refitted with inverse-fame weights | 0.436 | |
| 41 | 10-09 | fusion-v4n | v33b again | row 31 unchanged, scored after Kaggle's scoring change of 10-07 | 0.433 | new-regime baseline |
| 42 | 10-09 | fusion-v4n | v59a | v33b with the CC BY ChEBI / LIPID MAPS set (licence fix) | 0.434 | current reference |
| 43 | 10-09 | fusion-v4n | v60a | probe: first row only | 0.377 | |
| 44 | 10-09 | fusion-v4n | v60b | probe: first two rows only | 0.413 | |
| 45 | 10-09 | fusion-v4n | v54a | v59a with fusion constant 1 and fragment weight 0.25 | 0.431 | |
| 46 | 10-10 | fusion-v4n | v62a | v59a + generated analogs, 5 rows from position 6 | 0.433 | |
| 47 | 10-10 | fusion-v4n | v62b | v59a + generated analogs, 5 rows from position 11 | 0.434 | |
| 48 | 10-10 | fusion-v4n | v65c | v59a fused with the public e006 pipeline (weight 0.3) | 0.430 | |
| 49 | 10-10 | fusion-v4n | v66a | v59a + e006's strong-branch promotion | 0.434 | |
| 50 | 10-10 | fusion-v4n | v66c | v66a + popularity 0.10 on joined rows | 0.428 | |
| 51 | 10-11 | public rerun | **e006r** | public e006 notebook unchanged, CC BY ChEBI set | **0.443** | [folder](submissions/e006r-0.443/) |
| 52 | 10-11 | fusion-v4n | v67a | e006's chain fed with our base list (join + rank average) | 0.411 | |
| 53 | 10-11 | fusion-v4n | v67b | v67a + promoted row kept first | 0.410 | |
| 54 | 10-11 | fusion-v4n | v67d | e006's chain + our PubChem join only | 0.398 | |
| 55 | 10-11 | fusion-v4n | v67e | e006's chain + our rank average only | 0.411 | |
| 56 | 10-12 | e006 patch | v69e | e006r + joint ICEBERG + GLACIER re-rank in complete groups below LIB_TAU and library shield above it (v69a + v69b) | 0.440 | |
| 57 | 10-12 | e006 patch | v69c | e006r with the fused shortlist before the last simulator re-rank at 80 rows instead of 40 | 0.443 | |
| 58 | 10-12 | e006 patch | v69b | e006r + library shield: at lib_max ≥ LIB_TAU the row leading before the engine fusion stays first | 0.443 | |
| 59 | 10-12 | e006 patch | v69d | e006r + the PubChem row promoted by the popularity branch leads the final list too | 0.443 | |
| 60 | 10-12 | e006 patch | v69a | e006r + joint ICEBERG + GLACIER re-rank in complete same-formula groups below LIB_TAU | 0.440 | |
| 61 | 10-13 | public rerun | pub-p2 | public e006 + fragment re-rank notebook, CC BY ChEBI set | 0.444 | |
| 62 | 10-13 | public rerun | pub-p4 | public meta-consensus notebook, CC BY ChEBI set | 0.443 | |
| 63 | 10-13 | e006 patch | v70a | e006 + fragment re-rank + library shield + promoted row first | 0.444 | |
| 64 | 10-14 | public rerun | pub-p1 | public e006 + fragment re-rank notebook (restructured version), CC BY ChEBI set | 0.444 | |
| 68 | 10-15 | stack1 chain (team) | E2R2 | pub-p2 + engine 2's top candidate at rank 2 | 0.445 | |
| 69 | 10-15 | team | – | no description | 0.425 | |
| 70 | 10-15 | public patch (team) | iso005-pub446 | public 0.446 notebook + isomer-fragmentation re-rank | 0.419 | |
| 71 | 10-15 | stack1 chain (team) | **stack1** | E2R2 + PubChem promotion at rel > 150 | **0.451** | [notebook](https://www.kaggle.com/code/omerfarukmerey/casmi26-om-stack1) |
| 72 | 10-15 | stack1 patch | v71b | stack1 + our multi-spectrum net as PubChem selector | 0.439 | |
| 73 | 10-16 | fusion-v4n (team) | A3 | v24a + union-ranker PubChem rows at slots 3-11 | 0.401 | |
| 74 | 10-16 | clean chain (team) | C0 | chain without third-party weights (floor) | 0.347 | |
| 75 | 10-16 | stack1 patch (Ömer) | v72a | stack1 + PubChem leader floored at rank 5 | 0.451 | |
| 76 | 10-16 | probe (team) | AE | analog-edit candidates only (probe) | 0.035 | |
| 65 | 10-17 | stack1 patch | v72b | stack1 + forward-model arbitration of the rank-2 insert | 0.451 | |
| 66 | 10-17 | stack1 compliance | comply-s1m | stack1 with the PubChem channel on our own networks | 0.444 | |
| 67 | 10-17 | stack1 patch | v73a | stack1 + our net's PubChem order, stack1's promotion decisions | 0.439 | |
| 77 | 10-17 | stack1 patch (Ömer) | v74a | v72a + engine-2 tree depth 7 | 0.451 | |
| 78 | 10-17 | stack1 compliance | comply-s2 | s1m + engine 1 on our own network, fragnet and ranker | 0.403 | |
| 79 | 10-18 | LB probe | G-current | generated candidates only, at their ranks | 0.000 | |
| 80 | 10-18 | LB probe | G-first | generated candidates only, at rank 1 | 0.000 | |
| 81 | 10-18 | public copy | **q1** | stack1 + PubChemLite in engine 2 + popularity 0.15 + N1A | **0.456** | |
| 82 | 10-18 | q1 patch | q1s | q1 + library shield | 0.456 | |
| 83 | 10-18 | q1 patch | q1d | q1 + engine-2 tree depth 7 | 0.450 | |
| 84 | 10-19 | q1 patch | q1p | q1 + PE promotion (PubChem top = engine-2 top -> rank 1) | 0.452 | |
| 85 | 10-19 | q1 patch (Ömer) | q1g | q1 + dual-gate PubChem promotion (rel > 130 & pop >= 2.5) + PCF5 | 0.456 | |
| 86 | 10-22 | public copy | r1 | latest Data Behind (v19) | 0.464 | |
| 87 | 10-21 | q1 patch (Ömer) | S0 | q1 + determinism + dataset receipt | 0.456 | |
| 88 | 10-21 | LB probe (Ömer) | I2 | analog-edit products not in S0's 25, at rank 1 | 0.007 | |
| 89 | 10-21 | public copy (Ömer) | **D0** | Data Behind v16 (N1 challenger) | **0.464** | [notebook](https://www.kaggle.com/code/dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures) |
| 90 | 10-21 | D0 patch (Ömer) | T1 | D0 + engine-2 tree depth 5 | 0.455 | |
| 102 | 10-22 | D0 patch (Ömer) | T_A | D0 + engine-1 pool popularity 0.25 | 0.456 | |
| 103 | 10-26 | public copy + patch (Ömer) | **B1** | romanrozen 0.468 (n1 + neural 0.50 on ranks 2-25) with the baseline leader locked | **0.468** | [notebook](https://www.kaggle.com/code/romanrozen/0-468-casmi-from-peaks-to-structures) |
| 131 | 11-13 | public copy | **ax13n** | analyticaobscura/casmi-2026 unchanged (alexchilton v13 + N-1c in-test network rerank) | **0.488** | [folder](submissions/ax13n-0.488/) |
| 140 | 11-16 | public copy (Arsokan) | **n0** | mathleteutd "0.492 Test-Set Network Rerank" (N-1c at LAM 0.35) | **0.492** | [folder](submissions/n0-0.492/) |
| 141 | 11-16 | n0 + own stage (Arsokan) | t0 | n0 + TA-1 train-analog evidence rerank (harmful on the hidden test) | 0.461 | [notebook](solutions/arsokan-fable/kaggle/t0/) |
| 143 | 11-20 | public copy | **tp5** | taeyangg4 "0.495 Network + FR + P5 Tail" without its 117 NIST-matched library rows | **0.495** | [folder](submissions/tp5-0.495/) |
| 151 | 11-20 | team merge (Ömer + Hemre) | **fpn** | Ömer's fp5 + p12f + n5f (FR after P5, 12-parent P5, NetGen) on tp5, without the 117 NIST-matched library rows | **0.496** | [folder](submissions/fpn-0.496/) |
| 159 | 11-22 | public base + own change (Ömer) | **gfp5** | goodpjw2008 "Stack + APRIOR + UNIQ" (0.498) with FR 3-25 after the P5 tail; highest public notebook; GNPS-NIST14-MATCHES rows kept (host-allowed) | **0.500** | [folder](submissions/gfp5-0.500/) |
| 161 | 11-22 | team base + public cell (Ömer + Hemre) | **gfpe** | Ömer's gfp5 (0.500) + goodpjw2008's E180X cell + fpn's P5 cell; team best, | **0.501** | [folder](submissions/gfpe-0.501/) |
| 167 | 11-24 | public 0.505 line + team P5 | **gnx11** | kozykappa's 0.505 (Ömer's gfp5 + E180X + NPX) with fpn's P5 cell and E180X 1.1; team best | **0.505** | [folder](submissions/gnx11-0.505/) |
| 169 | 11-24 | public 0.509 + own candidate block | **gnxv2** | ishankarnick's 0.509 (0.505 stack + virtual natural-product tier) with E180X 1.1 and 20,113 real natural products missing from the pool as extra tier rows; team best | **0.509** | [folder](submissions/gnxv2-0.509/) |
| 188 | 12-10 | public 0.532 + team rule | **cosu** | cosmorin's 0.532 (sanpier's 0.531 + a ranks 2-25 twelve-scorer re-fusion) with s531u's rank-1 unlock rebuilt in the e160 cell; team best | **0.534** | [folder](submissions/vt-tier-cosu-0.534/) |

## Where things are

| You want… | Go to |
|---|---|
| Task, metric, data columns, test novelty classes | [docs/competition/](docs/competition/) |
| What is allowed (NIST banned, offline, 9 h) and known traps | [docs/competition/rules-and-pitfalls.md](docs/competition/rules-and-pitfalls.md) |
| Leaderboard, public notebooks, forum insights | [docs/landscape/](docs/landscape/) |
| The plan and the next experiments | [docs/plan/roadmap.md](docs/plan/roadmap.md) |
| Every submission and its score | [docs/experiments.md](docs/experiments.md), table above |
| The exact notebook, config and write-up of a submission | [submissions/](submissions/) |
| Data layout (not in git) | [data/README.md](data/README.md) |

## Quick start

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
- Log every leaderboard submission in [docs/experiments.md](docs/experiments.md).
- Regenerate the index after adding or removing files: `python tools/gen_index.py`.

Licence: MIT ([LICENSE](LICENSE)). Third-party code keeps its own licence, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
