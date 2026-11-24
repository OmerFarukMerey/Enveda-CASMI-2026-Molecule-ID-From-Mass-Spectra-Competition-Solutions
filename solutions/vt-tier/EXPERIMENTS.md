<!-- index: vt-tier experiment log: pre-registered decision rules for R1/R2/A/B/C (written before any run), then results in order -->
# vt-tier experiments

## Pre-registration (2026-11-24, before any code or run)

Board facts this rests on: the public part is ~31% of the hidden test (~124 molecules), the private part ~69% (~276).
One molecule moving from rank 2 to rank 1 changes the public score by ~0.004. The board is used as a **veto only**: a
variant that scores ≥ 0.006 below the plain-VT copy on public is dropped; no variant is adopted on a public gain.

Panel (step H): 300 held-out molecules on the 0.509 stack, every learned component fold-safe or retrained without them.
- **H3** (~120, simulated class 3): structure removed from train spectra and labels, the pool, the tier (as parent and
  as product), the PubChem tier, the NP tables, the external libraries, and from APRIOR / NPX / E180X training. The
  library channel also loses the spectra of structures with Tanimoto ≥ 0.85 to the truth. Chosen so that a one-step
  pool neighbour remains; results reported by tercile of the best remaining neighbour similarity.
- **H2** (~90, class 2) and **H1** (~90, class 1): real truths kept; used to measure harm.
- Reported per stratum: ΔMRR with paired bootstrap 90% CI, wins / losses, correct rank-1 leaders demoted, truths pushed
  from ranks 2-10 to ≥ 11, tier inserts at rank 1 / 2 / ≥ 3.
- Reach calibration: if the simulated tier-only score outside the author's weak group is more than 3× the public anchor
  (0.024 per the author), simulated gains are scaled down by that factor before they are read.

Rules:

| Step | Adopt iff |
|---|---|
| R1 | Our tier and `casmi26-vt0` agree on ≥ 99% of metric keys in both directions, or every difference is explained (e.g. sanitisation or product-cap order) and the panel gives V0(ours) − V0(theirs) ≥ −0.001 on H1+H2+H3 |
| R2 | Our prior swapped for `vt_lp_e1`: H1+H2 ΔMRR ≥ −0.001 and no extra correct leader demoted; H3 ΔMRR ≥ −0.002 |
| A (V1 `lp − β·pc`, V2 V1 + NPX logit, V3 W_LP = 0) | on H3, ΔMRR vs V0 ≥ +0.004 with 90% lower bound > 0 and wins ≥ 2× losses; on H1+H2, correct leaders demoted ≤ V0's count and ΔMRR ≥ −0.001 |
| C (c1 = 1.5 / 2.0 / ∞) | if VT at c1 = 1.5 demotes ≥ 1 correct leader per ~100 H1+H2 molecules with no matching H3 rank-1 win, set c1 = ∞; otherwise keep 1.5 |
| B (parent-anchored bonus, two-step) | on H3, ΔMRR ≥ +0.006 over the best of A / plain VT with 90% lower bound > 0, and 0 correct leaders demoted on H1+H2 |

Final selection (by 2026-12-13, İlker approves every submission): one submission is the plain 0.509 stack (with our own
tier and prior if R1 and R2 pass), the other is that stack plus every adopted change.

## Results

*(none yet)*
