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

**B clarification (2026-11-25, before any B result):** “0 correct leaders demoted on H1+H2” is measured against
the selected best A / plain-VT comparator, the same reference used for the H3 ΔMRR. Demotions versus the pre-VT
tower are reported as a diagnostic only.

Final selection (by 2026-12-13, İlker approves every submission): one submission is the plain 0.509 stack (with our own
tier and prior if R1 and R2 pass), the other is that stack plus every adopted change.

## Results

### 2026-11-25: vh3 run 1 (V0 table, step H)

Kernel `ilkeryasin8/casmi26-vh3-vt9` v1 (full, 420 molecules: vh2's 300 + H3 120), about 6.7 h on a T4 (upper bound from polling), `--h3-tier off`, `--vt-fpnet fold0`.
Replay assertion passed: 420 / 420 lists identical to the kernel's VT output; VT changed 209 lists. Full tables (all strata, VT-stratum views, H3 by source and by
neighbour-similarity tercile): `harness/results_vh3_v1.md`. Leaks and deviations: `harness/README.md`.

**Deviations that bound what these numbers mean.** (1) VT logits from `fpnet_fold0` only, not the deployed A + B + fold 0: V0 is a *clean VT*; variant comparisons stay valid, the absolute VT level does not.
(2) `--h3-tier off`: the tier holds no row for an H3 truth, so H3 measures harm only; V0 on H3 is 0 by construction and VT scores 0.0040 (2 lists, a duplicate-key row).
Every H3 / finding half of the rules is therefore **not yet decidable**; rerun with `--tier-kernel ilkeryasin8/casmi26-vt-merge --h3-tier poolhit`.
(3) The x1full / v2 scorers and the prior `vt_lp_e1` saw train (replay variant `N0_neural_off`).

**What this run does show (harm side, H1 + H2 = vh2_300).**
- Clean VT lowers the vh2 panel: 0.7869 -> 0.7373 (delta -0.0496, 90% CI [-0.0651, -0.0352], 0 wins / 41 losses, 9 correct leaders demoted, 30 truths pushed from ranks 2-10 to 11+). nphard 0.7312 -> 0.6744, npref0 0.8552 -> 0.7802, e180 0.8387 -> 0.8062.
  Held-out answers are pool structures the engines already rank high, so this is the harm the harness measures, not a verdict on VT's class-3 gain.
- Rule C: c1 = inf gives +0.0314 [+0.0179, +0.0460] on vh2_300 (15 wins / 0 losses, no leader demoted); c1 = 2.0 gives +0.0101. V0 demotes 9 correct leaders per 300 (3 per 100, above the 1 per 100 trigger); the "no matching H3 rank-1 win" half cannot be tested until the H3 tier is on.
- Rule A, harm side only: V1 (`lp - beta*pc`, beta 3 / 6) +0.0061 / +0.0060, 0 losses, no extra leader demoted: passes. V2 (NPX logit 0.1 / 0.25) and V3 + NPX demote 2-18 leaders and lose: fail. V3 (W_LP = 0) alone -0.0051, 4 leaders demoted: fails. The H3 half (delta >= +0.004, lower bound > 0) is not decidable.
- `N0_neural_off`: -0.0057 [-0.0118, -0.0012]: the scorers help on this panel, with the leak in their favour.

#### V0 at every stage snapshot: MRR@25 (top-1) per group

| snapshot | nphard (n) | npref0 (n) | e180 (n) | vh2_300 (n) | h3 (n) |
|---|---|---|---|---|---|
| a_pre_network | 0.7218 (87) (150) | 0.8667 (27) (35) | 0.6661 (52) (115) | 0.7174 (300) | 0.7902 (80) (120) |
| b_network | 0.7273 (89) (150) | 0.8667 (27) (35) | 0.6881 (52) (115) | 0.7285 (300) | 0.7912 (80) (120) |
| c_extlib | 0.7273 (89) (150) | 0.8524 (26) (35) | 0.6881 (52) (115) | 0.7269 (300) | 0.8481 (91) (120) |
| d_p5 | 0.7270 (89) (150) | 0.8524 (26) (35) | 0.6881 (52) (115) | 0.7267 (300) | 0.8481 (91) (120) |
| e_fr | 0.7302 (89) (150) | 0.8560 (26) (35) | 0.6913 (52) (115) | 0.7300 (300) | 0.8501 (91) (120) |
| f_aprior | 0.7272 (89) (150) | 0.8552 (26) (35) | 0.6932 (52) (115) | 0.7291 (300) | 0.8454 (91) (120) |
| g_uniq | 0.7272 (89) (150) | 0.8552 (26) (35) | 0.6932 (52) (115) | 0.7291 (300) | 0.8454 (91) (120) |
| h_npx | 0.7312 (90) (150) | 0.8552 (26) (35) | 0.6458 (45) (115) | 0.7129 (300) | 0.8454 (91) (120) |
| i_e180x11 | 0.7312 (90) (150) | 0.8552 (26) (35) | 0.8387 (84) (115) | 0.7869 (300) | 0.8454 (91) (120) |
| j0_h3_before | 0.7312 (90) (150) | 0.8552 (26) (35) | 0.8387 (84) (115) | 0.7869 (300) | 0.8454 (91) (120) |
| j1_h3_after | 0.7312 (90) (150) | 0.8552 (26) (35) | 0.8387 (84) (115) | 0.7869 (300) | 0.0000 (0) (120) |
| k_vt | 0.6744 (84) (150) | 0.7802 (23) (35) | 0.8062 (84) (115) | 0.7373 (300) | 0.0040 (0) (120) |

h3 before `j1_h3_after` still holds the truth through the pool (leak); `j1` is 0 by construction; `k_vt` is VT.


#### vh2_300 (n = 300)

| row | MRR base | MRR | delta | 90% CI | W / L | leaders demoted | 2-10 -> 11+ | inserts @1 / @2 / @3+ |
|---|---|---|---|---|---|---|---|---|
| V0 vs tower | 0.7869 | 0.7373 | -0.0496 | [-0.0651, -0.0352] | 0 / 41 | 9 | 30 | 21 / 50 / 1291 |
| C_c1_2.0 | 0.7373 | 0.7473 | +0.0101 | [+0.0025, +0.0186] | 4 / 0 | 0 | 0 | 16 / 49 / 1297 |
| C_c1_inf | 0.7373 | 0.7687 | +0.0314 | [+0.0179, +0.0460] | 15 / 0 | 0 | 0 | 0 / 43 / 1317 |
| V1_b3 | 0.7373 | 0.7434 | +0.0061 | [+0.0007, +0.0126] | 5 / 0 | 0 | 0 | 19 / 44 / 1294 |
| V1_b6 | 0.7373 | 0.7433 | +0.0060 | [+0.0006, +0.0125] | 5 / 0 | 0 | 0 | 19 / 44 / 1291 |
| V2_b6_n0.1 | 0.7373 | 0.7325 | -0.0048 | [-0.0116, +0.0019] | 2 / 11 | 2 | 2 | 27 / 53 / 1292 |
| V2_b6_n0.25 | 0.7373 | 0.6883 | -0.0490 | [-0.0664, -0.0329] | 2 / 35 | 13 | 7 | 44 / 79 / 1244 |
| V3_wlp0 | 0.7373 | 0.7322 | -0.0051 | [-0.0169, +0.0063] | 6 / 11 | 4 | 1 | 22 / 59 / 1305 |
| V3_wlp0_n0.25 | 0.7373 | 0.6755 | -0.0617 | [-0.0833, -0.0408] | 2 / 39 | 18 | 11 | 51 / 89 / 1262 |
| V1_b6_c1_inf | 0.7373 | 0.7692 | +0.0320 | [+0.0185, +0.0465] | 17 / 0 | 0 | 0 | 0 / 38 / 1314 |
| V3_wlp0_c1_inf | 0.7373 | 0.7682 | +0.0309 | [+0.0173, +0.0456] | 18 / 4 | 0 | 0 | 0 / 51 / 1335 |
| N0_neural_off | 0.7373 | 0.7315 | -0.0057 | [-0.0118, -0.0012] | 0 / 10 | 1 | 2 | 24 / 56 / 1317 |

#### h3 (n = 120)

| row | MRR base | MRR | delta | 90% CI | W / L | leaders demoted | 2-10 -> 11+ | inserts @1 / @2 / @3+ |
|---|---|---|---|---|---|---|---|---|
| V0 vs tower | 0.0000 | 0.0040 | +0.0040 | [+0.0000, +0.0095] | 2 / 0 | 0 | 0 | 5 / 20 / 545 |
| C_c1_2.0 | 0.0040 | 0.0040 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 | 0 | 0 | 3 / 19 / 548 |
| C_c1_inf | 0.0040 | 0.0040 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 | 0 | 0 | 0 / 19 / 551 |
| V1_b3 | 0.0040 | 0.0021 | -0.0019 | [-0.0043, +0.0000] | 0 / 2 | 0 | 1 | 5 / 17 / 546 |
| V1_b6 | 0.0040 | 0.0009 | -0.0030 | [-0.0067, +0.0000] | 0 / 2 | 0 | 1 | 5 / 15 / 548 |
| V2_b6_n0.1 | 0.0040 | 0.0009 | -0.0030 | [-0.0067, +0.0000] | 0 / 2 | 0 | 1 | 9 / 21 / 554 |
| V2_b6_n0.25 | 0.0040 | 0.0009 | -0.0030 | [-0.0067, +0.0000] | 0 / 2 | 0 | 1 | 18 / 39 / 550 |
| V3_wlp0 | 0.0040 | 0.0045 | +0.0006 | [-0.0022, +0.0039] | 1 / 1 | 0 | 0 | 7 / 18 / 562 |
| V3_wlp0_n0.25 | 0.0040 | 0.0049 | +0.0010 | [-0.0022, +0.0051] | 1 / 1 | 0 | 0 | 20 / 45 / 552 |
| V1_b6_c1_inf | 0.0040 | 0.0009 | -0.0030 | [-0.0067, +0.0000] | 0 / 2 | 0 | 1 | 0 / 14 / 554 |
| V3_wlp0_c1_inf | 0.0040 | 0.0045 | +0.0006 | [-0.0022, +0.0039] | 1 / 1 | 0 | 0 | 0 / 18 / 569 |
| N0_neural_off | 0.0040 | 0.0021 | -0.0019 | [-0.0043, +0.0000] | 0 / 2 | 0 | 1 | 5 / 25 / 560 |

Per-group and VT-stratum tables: `harness/results_vh3_v1.md`.

### R1 step 1: vt0 semantics (2026-11-24, Kaggle CPU probes, RDKit 2026.03.3)

Probes: `casmi26-vt-probe` v3 (3,063 s), `-probe-pool` v2, `-probe-cut` v1; raw output in `scratch/vt-tier/results/`.
Sample sizes: 3,000 rows, 150 mass windows, 500 / 2,000 pool parents regenerated with the `derive.py` of `casmi26-v4b-models`.

| Question | Answer | Evidence |
|---|---|---|
| Layout | `vt_mass` f8 sorted ascending (18.0106 … 1275.806, 0 descents), `vt_off` **u8** (n+1 entries, 0 … 3,248,720,002), `vt_smiles` u1, `vt_npar` **u2**, `vt_tfmask` u8 (bits 0-44, none unknown, none empty), `vt_pc` u1 (0/1; 500,265 ones = 1.05%) | `semantics.json` reference.arrays / counts; 47,702,392 rows, 0 zero offsets |
| SMILES form | RDKit canonical **non-isomeric**, no stereo markers, not tautomer-canonical | 3000/3000 equal `MolToSmiles(isomeric=False)`; 0 with stereo syntax; tautomer-canonical SMILES equal in only 2583/3000 |
| Mass | monoisotopic mass of the product, 1e-12 float noise | 3000/3000 within 5e-6 Da, max abs delta 6.8e-13, 1508 bit-equal |
| Unique rows | by SMILES and by **raw** InChIKey14 (first block of the non-tautomerised molecule); **not** by metric key | 64,855 rows in 111 complete mass windows: 0 duplicate SMILES, 0 duplicate raw keys; 107 duplicate metric keys in 7,377 rows of 12 windows (1.45%) |
| Pool structures removed | by raw key / SMILES against the pool, not by metric key | 0/3000 rows are pool SMILES or pool raw keys; 3/3000 (0.1%) have a pool metric key (tautomers) |
| max_products | 64 (default) reproduces; 128 and 1000 add nothing | tf-matched routes 34,513 at cap 64 = at 128 = at 1000 (32 gives 34,201) |
| Parent / SMILES order | stored vs isomeric vs non-isomeric parent, three product SMILES modes: identical numbers (the pool has no stereo) | 36,675 routes in every cell |
| `vt_tfmask` | OR of the transform bits of all routes | 34,484/34,487 sampled rows contain all our bits; 33,918 equal (the rest have parents outside the sample) |
| `vt_npar` | number of (parent, transform) routes | popcount(tfmask) <= npar in all 47.7 M rows; npar = 1 rows have popcount 1 in 47,182,869 of 47,182,869; never below the sampled route count; max 7,959 |
| `vt_pc` | raw InChIKey14 of the product occurs in the **base** PubChem tier (`pc_smiles`, isomeric); `delta` / `growth` supplements never match | flag 1: 54/54 matches by raw key (2 by exact SMILES), 52/52 metric keys; flag 0: 0/202 raw, 0/80 metric. 52 + 48 windows were too dense to scan |
| Parents covered | **pool parents with `pool_meta.mass` <= 1100 Da** (pool rows are sorted by mass inside the tail); products of heavier parents are absent unless another parent makes them | every sampled parent with mass > 1101 (33) has 0-3 of its 79-403 products in vt0; every sampled parent below 1099 has none missing except tautomer-SMILES duplicates; products still reach 1275.8 = 1100 + glucuronyl |
| Remaining misses | ~0.3% of routes: SMILES strings that differ from the stored one for the same raw key (dedupe keeps the first parent's string, e.g. `[nH]` tautomers), 411 of 7,868 absent routes have their raw key in vt0 | probe-cut |

Size limits (heavy atoms, SMILES length, mass, atoms with H) do not explain the misses: for every limit, rows of vt0 lie above or absent routes lie below it (e.g. SMILES length: 34 vt0 routes > 160, 4,809 absent routes <= 170).

Generator policy used (`tools/policy.json`): stored parent, non-isomeric product SMILES, max_products 64, dedupe / pool filter / PubChem match on raw InChIKey14, base PubChem table only, product mass; merge filter `max_parent_mass = 1100`.

Unknown: the order in which vt0 picked the kept SMILES of a raw key (we keep the first parent's, in pool order), and parent 690430 (mass 1022.6) has 95 of 191 routes absent without a cause found.

Cost note: metric-key canonicalisation costs 44 ms per product (measured locally), so 58 M products would take ~700 core-hours. All identities in the generator and the first comparison pass are raw keys / SMILES; the comparison canonicalises only raw keys present in one tier.

### R1 step 2-4: generation, dataset, comparison

Kernels: routes `casmi26-vt-routes-00..02` (routes-02: 37,249 s, near the 12 h CPU limit), PubChem index
`casmi26-vt-pc-00..03` (5,082-12,184 s), merge `ilkeryasin8/casmi26-vt-merge` v1 (output is the tier, attached as a
kernel source; no dataset), comparison `casmi26-vt-cmp-index-00..03` + `casmi26-vt-cmp-report` v1 (output
`comparison.json`). Merge policy: raw-key dedupe and pool filter, non-isomeric SMILES, 64 products per route,
parents ≤ 1100 Da, PubChem match on raw key against the base tier.

| | ours | `casmi26-vt0` |
|---|---:|---:|
| rows (= metric keys) | 47,703,618 (47,703,616 metric keys) | 47,702,392 |
| reference metric keys found in ours | | 47,702,392 / 47,702,392 (100%) |
| our metric keys not in the reference | 1,226 (1,211 non-pool, 13 pool, 2 duplicate rows) | |
| identical SMILES on shared keys | 47,700,551 (99.996%) | |
| npar / tfmask equal on exact-SMILES pairs | 99.9993% / 99.9993% | |
| vt_pc equal | 99.99999% | |
| mass | max |Δ| 2.3e-13 on exact pairs | |

The 1,841 shared keys without an identical SMILES are the same raw key written as another tautomer; which SMILES vt0
keeps for a raw key is not determined (we keep the first parent's in pool order).

**R1 overlap half: passes** (≥ 99% of metric keys both ways: 100% of the reference in ours, 99.997% of ours in the
reference). The panel half (V0 ours − V0 theirs ≥ −0.001) is read from `casmi26-vh3-own` against vh3 run 1 on H1 + H2;
that run also swaps in our prior (R2), so it tests R1 and R2 together.

### R2: reproduced route prior (2026-11-25)

`ilkeryasin8/casmi26-vt-prior` v1 completed in 5,506.6 s (91.8 min) on four Kaggle CPU workers. The kernel
scored all 47,703,618 merge rows in order for both float16 files. Training used 622,619 pool-hit routes and
1,500,000 uniformly sampled tier negatives across five parent folds. `noH` removed 3,990 positive routes
and 1,024 sampled negatives (1,001 first-parent matches, 22 alternate-parent matches and one product-only
match). The 420 panel entries represent 419 distinct metric keys.

| Prior | Held-out-fold AUC | Mean logit, pc=1 | Mean logit, pc=0 | Spearman vs `vt_lp_e1` |
|---|---:|---:|---:|---:|
| `vt_lp_full.npy` | 0.93428 | −4.3249 | −6.8999 | 0.77050 |
| `vt_lp_noH.npy` | 0.93412 | −4.3239 | −6.9023 | 0.77161 |

Rank agreement used 99,989 of 100,000 sampled rows matched by exact SMILES within 5 µDa of product mass.
PubChem status was not a feature; the mean-logit gap nevertheless remains about 2.58 (500,424 members vs
47,203,194 nonmembers). Enrichment in the 477,037 highest-scoring rows remains concentrated in removal
transforms:

| Transform | Full enrichment | NoH enrichment |
|---|---:|---:|
| `dehexose` | 98.61× | 98.57× |
| `dedeoxyhexose` | 98.04× | 97.95× |
| `depentose` | 91.59× | 91.57× |
| `deacetyl_O` | 56.33× | 55.17× |
| `demethoxy` | 44.93× | 44.86× |

All transform counts, fold AUCs and input hashes are in the kernel's `vt_prior_report.json`.
Rank agreement and AUC do not decide the pre-registered panel rule; **R2 adoption is not decided by this run**.
