# Stage D: reranking pool candidates with fragmentation and analog propagation

**Date:** 30 September 2026. **Scope:** add structure-dependent evidence to the ranking of candidate structures, measure it on fixed proxy panels, integrate it into the offline submission and submit once. Aggregate numbers only.

## Why this stage

Two submissions (0.193 PubChem, 0.163 train ∪ COCONUT pool) showed that candidate *ranking*, not candidate *source*, was limiting. [Discussion 743254](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254) reports that about 98% of ranking errors lose to a same-formula isomer. A survey of public notebooks explained the leaderboard: the 0.31–0.34 cluster is the prvsiyan "Analog Propagation" family; everything above 0.35 descends from Ahmed Berat Özer's engine. prvsiyan's own ablation, as stated in that notebook, is:

| Step | Leaderboard |
| --- | ---: |
| library search only | 0.151 |
| + analog propagation + ranker | 0.233 |
| + class-weight calibration | 0.245 |
| + MetFrag-lite | 0.266 |
| + fingerprint model | 0.299 |
| + merged-spectrum model pair | 0.335 |

Our submissions sat at its "library search only" level. Stage D therefore adds the two cheapest structure-dependent channels: MetFrag-lite fragmentation and analog propagation. The fingerprint model and learned ranker come later. Only ideas were taken from public notebooks; no code was copied. Several public assets are labelled non-commercial and are not used; the host states that the winning solution must not depend on non-commercial terms.

## Components

| Module | Content |
| --- | --- |
| `src/fragmentation.py` | MetFrag-lite. Fragments are connected heavy-atom sets with boundary ≤ 2 bonds (cost = boundary size), with H shifts −2..+3 (positive) or −3..+2 (negative) and tolerance max(0.005 Da, 10 ppm). Intensity is linear, 2-bond fragments are weighted 0.6, and the score is the weighted fraction of peaks explained. Parameters follow the recipe published in the discussion and were **not tuned**. Tests compare the fragment set with a brute-force oracle. Median 0.5 ms per molecule. |
| `src/analogs.py` | One representative spectrum per training structure and polarity, preferring TOF instruments (253k positive, 110k negative). Fragment and neutral-loss vectors are binned at 0.01 Da; similarity = max of the two cosines. The top 100 analogs within ±200 Da contribute; candidate score = max over analogs of sim⁴ × Tanimoto(Morgan r2, 2048). The index is 275 MB, built in 5–15 min. |
| `src/pipeline.py` | Pool candidates (≤ 2,000 per molecule; first stage = spectrum support, then library-spectrum count) are reranked by **frag + 4·analog + 0.25·prior**, with prior = 1 − log1p(index)/log1p(n). Each channel takes the max over the molecule's spectra. Library hits with cosine ≥ 0.7 still come first. |
| Kaggle | The pinned RDKit 2026.3.3 wheel installs offline from a private dataset. Kaggle and local official keys matched 42/42. The analog index and pool are private datasets. |

The work was split across parallel lanes: two Codex implementation lanes (fragmentation, evaluation harness), a Codex lane for analog propagation, a subagent for the offline RDKit wheel and one for the public-notebook survey. Integration and all decisions were made in the main loop.

## Measurements

### Candidate-only panels (`scripts/evaluate_reranking.py`, official metric, no library search)

Panels are `np` (250 enveda-np-examples timsTOF class-1 queries) and `holdout` (a fixed 500 GNPS + 500 RIKEN sample of the structure holdout). Held-out answers reach the pool only through COCONUT.

| Source | Panel | First stage | Fragmentation | Analog | Answer in candidates |
| --- | --- | ---: | ---: | ---: | ---: |
| Pool (median 32–56 candidates) | holdout | 0.041 | 0.148 | 0.176 | 39.5% |
| Pool | np | 0.851 | 0.379 | 0.490 | 100% |
| PubChem, top 500 by PubMed links | holdout | 0.167 | 0.177 | – | 57.2% |
| PubChem | np | 0.749 | 0.166 | – | 100% |

On the pool, both channels rank unseen structures far better than the library-count first stage; conditional MRR when the answer is present rises from 0.10 to 0.37–0.43. Among 500 PubChem candidates, fragmentation alone barely helps. The first stage is strong on `np` because its structures have many library spectra.

### Choosing the fusion weights without peeking (`scripts/evaluate_fusion.py`)

The split was fixed before looking at results. Tune = holdout RIKEN + half of `np`; test = holdout GNPS + the other half. The grid w_analog ∈ {0…4} × w_prior ∈ {0…2} is scored by key matching. The pipeline order is simulated exactly: strong library hits, fused pool, weak library hits. The mean of the two tune parts selected **w_analog = 4, w_prior = 0.25**.

| Test split | First stage | Frag only | Analog only | **Selected** |
| --- | ---: | ---: | ---: | ---: |
| holdout GNPS | 0.023 | 0.090 | 0.105 | **0.103** |
| np | 0.919 | 0.841 | 0.852 | **0.887** |

### Whole submission pipeline on all proxies (`scripts/evaluate_pipeline.py`, official metric)

| Proxy | Submission 1 (PubChem) | Submission 2 (pool) | **Stage D** |
| --- | ---: | ---: | ---: |
| Class-1 (250) | 0.911 | 0.927 | 0.903 |
| Structure holdout (5,200) | 0.145 | 0.036 | **0.154** |
| …GNPS (3,660) | 0.099 | 0.025 | 0.130 |
| …RIKEN (1,540) | 0.255 | 0.062 | 0.213 |

Stage D recovers the unseen-structure performance that the pool lost and slightly exceeds the PubChem submission there, at a small class-1 cost. The proxy run took 4,887 s locally.

### Kaggle run

Kernel version 5 ran the placeholder in 24 min, with the pipeline itself taking 1,434 s. Its output was byte-identical to the local run, and strict validation passed (all SMILES parseable, no duplicate official keys). The hidden test has about 1,500 spectra, so the expected run time is under about 2 h [INFERENCE].

### Public leaderboard

| Entry | Public MRR@25 |
| --- | ---: |
| PubChem catalog, no reranking | 0.193 |
| Training ∪ COCONUT pool, no reranking | 0.163 |
| **Stage D: pool + fragmentation/analog reranking** | **0.260** |

The gain over the best previous entry is +0.067, about four standard errors of a two-submission difference for about 130 public molecules. The proxies did **not** predict it: the structure holdout moved only 0.145 → 0.154.

The most likely reason is what the proxy excludes [INFERENCE]. The holdout removes every spectrum of each held-out structure, so an analog can never be the same structure. In the hidden test, a molecule whose structure has public spectra only on other instruments may fail the exact-adduct, cosine ≥ 0.7 library gate. It still reaches the pool through its training structure, and the analog channel then matches it to its own cross-instrument spectra (Tanimoto 1). The analog channel therefore also acts as a lenient cross-instrument library search, which neither proxy measures.

A proxy for that case is needed before the next change is judged: timsTOF queries whose structure is in the library only with other instruments or adducts, and whose library cosine falls below 0.7.

## Limits

- The proxies are single-spectrum. The hidden test has 1–16 spectra per molecule; channels use the max over spectra, which was not measured.
- The analog index for Kaggle uses every labelled training row, while the proxies exclude held-out structures. The proxies measure unseen structures correctly, but the absolute leaderboard effect depends on the unknown class mix.
- The fusion weights come from a small grid on ~600 queries. The fragmentation parameters were not tuned at all.
- Kaggle runs the analog channel in a single process. It fits the time limit, but it is the slowest step.

## Next

In the public ablation, the next largest gains after analog propagation and fragmentation came from:

1. **A learned ranker over channel features**, trained on simulated class-1/class-2 queries with structure-disjoint folds.
2. **A spectrum-to-fingerprint model**, whose f·z score was worth +0.03 in the public ablation.
3. **Merging a molecule's spectra.**

Each change must be measured on the fixed proxies before spending a submission.
