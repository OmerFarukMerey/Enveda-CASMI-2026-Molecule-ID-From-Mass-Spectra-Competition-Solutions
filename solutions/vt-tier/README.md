<!-- index: vt-tier: the 0.509 public stack's virtual natural-product tier (VT), rebuilt with our own code, de-biased and extended; plan, provenance, status -->
# vt-tier: the virtual natural-product tier, reproducible and corrected

Owner: İlker. Started 2026-11-24. Branch `solutions/vt-tier` (was `ilker/vt-frontier` until 2026-12-14).

## Status (2026-12-14)

Best public score **0.534**: COSU, cosmorin's public 0.532 with s531u's rank-1 unlock rebuilt in the e160 cell
(`submit/build_an2v.py --unlock --no-vote`; exact notebook in
[`submissions/vt-tier-cosu-0.534/`](../../submissions/vt-tier-cosu-0.534/)). Every probe on top of it tied or lost
(R2P 0.534, WHALF 0.533, SIMX 0.532, WLOG 0.527); recall checks (AN2W, Tay 67M) failed offline and were not built.
Board rows 175-193 of `docs/experiments.md`; reasoning and pre-registrations in `EXPERIMENTS.md`. The sections below are
the original tier plan.

## Why

The highest public notebook with a verified score (ishankarnick, public 0.509 on 2026-11-23) is the public 0.505 stack
plus one cell. That cell searches `ishankarnick/casmi26-vt0`: 47.7 M one-step derivatives of the 710,701-structure
candidate pool, made with the 45 transforms of the pipeline's `casmi/derive.py`. Two problems make it unsafe to select
as it stands, and one makes it weak where the private set needs it:

1. **Reproducibility.** `casmi26-vt0` and the learned prior `casmi26-vtlp` ship without generation code. Since 11-04 the
   host has treated intermediates that cannot be reproduced as grounds for disqualification (threads 753662, 756893).
2. **Copies.** pablodiegoo v31 and ozertuu v63 embed the same cell with the same settings, so VT does not separate a
   team from the copy mass on the private board.
3. **Prior bias.** The prior predicts "this derivative is already a pool structure". On the shipped files PubChem
   members get a mean logit of −1.9 and non-members −8.1. Removal transforms are favoured up to 67× over their base rate.
   A hidden class-3 answer is outside PubChem by definition.

Evidence and sources: `scratch/land1124/research-signal.md` (not in git; summary in `EXPERIMENTS.md`).

## Plan

| Step | What | Acceptance |
|---|---|---|
| R1 | Rebuild vt0 with our code from `ahmedberatozer/casmi26-v2-pool` and the 45 transforms; also store each row's first parent | key overlap with `casmi26-vt0` measured both ways, differences explained |
| R2 | Our own tier prior, training code in this folder | rank agreement with `vt_lp_e1` reported; neutral on the panel |
| H | Held-out panel on the 0.509 stack: H1 class 1, H2 class 2, H3 simulated class 3 | V0 levels read per stratum |
| A | De-biased tier score: `lp − β·pc`, NPX logit, W_LP 0 | pre-registered rule in `EXPERIMENTS.md` |
| C | Rank-1 insertion gate c1 = 1.5 / 2.0 / ∞ | pre-registered rule in `EXPERIMENTS.md` |
| B | Parent-anchored tier bonus and two-step derivatives | pre-registered rule in `EXPERIMENTS.md` |

## Rebuild the route prior (R2)

```bash
.venv/bin/python solutions/vt-tier/prior/build_prior.py
```

This writes `scratch/vt-tier/kaggle/casmi26-vt-prior/`, a private offline CPU job. Attach the **completed**
`ilkeryasin8/casmi26-vt-merge` output as a kernel source. The job also mounts the exact candidate pool and transform
code from the merge, the pinned RDKit wheel, and the two public reference datasets for comparison only.

The target is pool membership: every `vt_poolhit_*` route is a positive; 1.5 million uniform virtual-tier rows are
sampled as negatives. LightGBM uses the transform bits, route multiplicity, pool-parent descriptors, and counts read
from packed product SMILES bytes. It does not train on PubChem membership or the reference logits. The model is
cross-fitted over five deterministic groups of pool parent metric keys; a tier row uses the fold of its recorded first
parent. Positive multiplicity and transform unions are formed only from routes eligible in the training or validation
partition. The negative sampling odds correction is applied to the raw logits.

- `vt_lp_full.npy`: deployment logits, one float16 per merge row.
- `vt_lp_noH.npy`: same layout; its training drops positive routes with either endpoint in `vh3_selection.json`
  and negative tier rows with a held product or any held parent. It resolves product identities by exact metric key
  after a heavy-element count shortlist and regenerates products of held parents to catch alternate ancestry.
- `vt_prior_report.json`: tier and panel hashes, held-out-fold AUCs, PubChem-flag mean logits, per-transform enrichment
  among the highest-scoring 1% of rows, and Spearman rank agreement on shared exact SMILES within 5 µDa of product
  mass from a uniform 100,000-row sample. The panel decision remains separate.

## D100+FR board veto probe

Build the private fast-commit notebook with `.venv/bin/python -I solutions/vt-tier/submit/build_vt9own.py --d100`.
It writes `scratch/land1124/vt9d100`; only the VT cell differs from `vt9own` (own tier and `vt_lp_full.npy`).
The VT shortlist is 100 candidates. Its two spectrum scorers keep their existing weights; the FRNet logit is
z-normalized over the same shortlist at weight 3. Missing FR logits add zero. Only the candidate order changes;
the merge still uses the original `s` for insertion. The cell reuses the earlier, hash-pinned FRNet model on CPU.

The D panel did not pass its adoption rule ([results](EXPERIMENTS.md#2026-11-28-candidate-d-wider-vt--frnet--fail-not-adopted));
this separate probe is for a board veto, not evidence to override the held-out verdict. The commit run exercises
12 visible queries and times FRNet; the scoring rerun keeps the original pipeline CSV on any VT or FRNet error,
incomplete VT runner output, or timeout. VT has up to 6,000 s plus up to 1,500 s for FRNet, with an 8.5 h absolute
session cutoff. The saved-input parity test is `solutions/vt-tier/submit/test_vt9d100.py`.
The D CPU harness measured 1.76 s per 100 finite FR logits (about 12 min for all 400 queries; the deployed
stratum gate scores fewer). Its K=300 VT neural inference took 24.7 s for 420 queries. Scaling the measured
CPU window work from K=300 to K=100 projects about 76 min for 400 queries, excluding setup and FRNet.
The `casmi26-sub-vt9d100` v1 fast commit passed: 12/12 neural-scored (1 s), 1,200/1,200 finite FR logits
(8.7 s, 0.73 s/query), and no merge failures. Its VT overlay took 90 s, versus 75 s for the `vt9own` fast commit.

## Provenance

| Input | Source | Licence | Note |
|---|---|---|---|
| Candidate pool | `ahmedberatozer/casmi26-v2-pool` `pool_meta.parquet` (train, COCONUT, LOTUS) | see dataset card | parent structures |
| Transforms | `casmi/derive.py` of the pipeline (`ahmedberatozer` code, MIT), the 45 names in `casmi26-vt0/vt_tf_names.json` | MIT | |
| Reference tier for comparison only | `ishankarnick/casmi26-vt0`, `ishankarnick/casmi26-vtlp` | CC BY-NC-SA 4.0 | not redistributed |
| 0.509 notebook | `ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products` | Apache 2.0 | base of the submissions |

No NIST data or NIST-trained weights. The base notebook drops the 117 GNPS-NIST14-MATCHES rows of the external
library.
