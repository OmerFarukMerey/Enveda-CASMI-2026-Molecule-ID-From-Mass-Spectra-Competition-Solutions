<!-- index: vt-tier: the 0.509 public stack's virtual natural-product tier (VT), rebuilt with our own code, de-biased and extended; plan, provenance, status -->
# vt-tier: the virtual natural-product tier, reproducible and corrected

Owner: İlker. Started 2026-11-24. Branch `ilker/vt-frontier`.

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

## Provenance

| Input | Source | Licence | Note |
|---|---|---|---|
| Candidate pool | `ahmedberatozer/casmi26-v2-pool` `pool_meta.parquet` (train, COCONUT, LOTUS) | see dataset card | parent structures |
| Transforms | `casmi/derive.py` of the pipeline (`ahmedberatozer` code, MIT), the 45 names in `casmi26-vt0/vt_tf_names.json` | MIT | |
| Reference tier for comparison only | `ishankarnick/casmi26-vt0`, `ishankarnick/casmi26-vtlp` | CC BY-NC-SA 4.0 | not redistributed |
| 0.509 notebook | `ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products` | Apache 2.0 | base of the submissions |

No NIST data or NIST-trained weights. The base notebook drops the 117 GNPS-NIST14-MATCHES rows of the external
library.
