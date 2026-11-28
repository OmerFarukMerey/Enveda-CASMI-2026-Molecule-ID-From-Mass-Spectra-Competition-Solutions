<!-- index: vt-tier harness vh3: held-out panel (vh2's 300 + simulated class-3 group H3) on the 0.509 stack, builder, selection, offline replay, leaks -->
# vh3: held-out harness for the 0.509 stack and its virtual tier (never submitted)

vh2's method (`solutions/fusion-v4n/kaggle/vh2/`, Hemre's) applied to the vt9 notebook (ishankarnick's public 0.509 = the 0.505
pipeline + the virtual natural-product tier VT, copied verbatim as our kernel `ilkeryasin8/casmi26-sub-vt9`). Purpose: judge
changes to VT (prior de-bias, rank-1 gate, parent anchoring; rules in `../EXPERIMENTS.md`) on molecules whose answers the stack
has not been tuned on, **without re-running the pipeline per variant**: one kernel run saves everything VT's merge needs, and
`replay_vt.py` re-merges offline.

## Panel

| group | n | what | source |
|---|---|---|---|
| `nphard` | 150 | natural products in an NP table, no external reference spectrum, TOF-type query spectra within 5 ppm | vh2 selection, unchanged |
| `npref0` | 35 | enveda-np-examples answers without an external reference | vh2 |
| `e180` | 115 | enveda-180 controls | vh2 |
| `h3` | ~120 | **simulated class 3**: fold-0 structures that are one tier-transform away from another pool structure | `vh3_select_h3.py` |

nphard + npref0 + e180 are vh2's 300 (same builder logic, same seeds, same cap): numbers are comparable with Hemre's run up to the
VT cell and the pipeline differences between the gnx11 and vt9 notebooks (`vt9` has ishankarnick's variants of cells 7, 15, 17, 22).
Reading of the old groups against the pre-registered strata: nphard + npref0 (no reference spectrum, answer in the pool) are class 2
(H2), e180 are the class-1-like controls (H1); reports give all three groups and their sum `vh2_300`.

### H3

H3 truth T: a structure of identity fold 0 (`split.parquet` `hold`: fpnet_fold0 never saw it), a train structure of the pool
(pool source 1 or 3), and a product of some other pool structure P under one of the 45 tier transforms (verified forward with
`casmi/derive.py`, `vh3_h3_structures.py`). Natural-product-like: pool source 3 (also in COCONUT / LOTUS), or
source 1 passing `nplike` (Fsp3 >= 0.25, >= 1 stereocentre, >= 2 rings, >= 15 heavy atoms, no halogen). Query spectra are chosen as vh2's nphard
(TOF-type, CE 20-60 eV, >= 5 peaks, 5 ppm, cap 4). Every truth keeps a parent that is not held out. Per truth the selection file stores
`src`, the parents and `nbr_sim` (best Morgan-2 Tanimoto to any other pool structure, for the terciles in the report).

**Composition of the final H3 (120, `vh3_selection.json`, pick kernel `casmi26-vh3-select` v2)**: 110 pool source 3 (also in a
COCONUT / LOTUS table: natural products by table membership) and 10 source 1 passing `nplike`; no enveda-180 or enveda-np-examples
structure (excluded by library). nphard for comparison: 150 of 150 source 3. The pool's `np_likeness` column is empty for sources 1 and 3
(filled only for table-only structures), so no np_likeness distribution exists; the `nplike` flag is the crude heuristic above.
Exact mass (Da) min / quartiles / max: H3 250.1 / 317.2 / 412.8 / 542.2 / 798.2 (the mass cap 800 comes from the stage-1 run, see below);
nphard 118.1 / 315.1 / 406.2 / 548.2 / 1292.7. `nbr_sim` (best other pool structure, Morgan-2): 0.60 / 0.8 / 0.9 / 0.9 / 1.0, high because the
truths are one-step derivatives by construction. Parents per truth: median 3. Only 437 of 3,073 shortlisted structures pass the spectra rules; source 1
(synthetic-leaning) supplies just 10 of them, so source 3 filled the rest rather than relaxing any spectra rule: the rules are vh2's nphard
rules unchanged (TOF-type instrument, adduct in the visible test's set, CE 20-60 eV, >= 5 peaks, 5 ppm).
H3 is therefore mostly NP-table structures (source 3), so NPX / E180X see them as known natural products (leak 5).
Stage 1 covered 250-800 Da and
verifies parents by plain InChIKey-14 for pool neighbours (tautomer-only neighbours are missed), so H3 under-represents very large and
tautomer-linked derivatives.

Run 2 spectrum composition (`vh/audit.json`):

| group | spectra | positive / negative | `[M+H]+` | `[M-H]-` | `[M+Na]+` | `[M+NH4]+` | `[M+CH2O2-H]-` | `[M+Cl]-` | `[M+K]+` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h3 | 409 | 288 / 121 | 171 | 114 | 93 | 23 | 5 | 2 | 1 |
| nphard | 522 | 399 / 123 | 231 | 116 | 135 | 32 | 0 | 7 | 1 |

In the run, right before the VT cell (`vh3_cell_h3.py`):

* **(a)** every H3 truth is removed by metric key from every list of `submission.csv` (snapshots `j0_h3_before`, `j1_h3_after`).
  After it V0 on H3 is 0 by construction; what is measured is whether VT, given only the pipeline's remaining lists, finds the truth.
* **(b)** VT's run-time pool-key exclusion drops the H3 keys (a pool structure is normally never proposed), and, with
  `--h3-tier poolhit`, the H3 truths' tier rows are added as an EXTRA tier built from the rebuilt tier's side files
  `vt_poolhit_{prod,parent,tf}.npy` (`vh3_h3_tier.py`): one row per truth that keeps a parent that is not held out; `npar` = kept
  parents, `tfmask` = their transforms, `pc` = 0, `lp` = route-only stand-in (below). With `--h3-tier off` (the default until
  the rebuilt tier from `ilkeryasin8/casmi26-vt-merge` is ready) no explicit H3 rows are added; any incidental metric-key matches
  in the reference tier do not measure the intentional class-3 coverage gain.

## Kernels and how to run

```
python -I solutions/vt-tier/harness/build_vh3.py --smoke                       # kernels/casmi26-vh3-smoke  (12 molecules)
python -I solutions/vt-tier/harness/build_vh3.py                               # kernels/casmi26-vh3-vt9    (full panel)
python -I solutions/vt-tier/harness/build_vh3.py --h3-tier poolhit --tier-kernel ilkeryasin8/casmi26-vt-merge \
       --vt-fpnet fold0 --lp-kernel ilkeryasin8/casmi26-vt-prior --lp-file vt_lp_noH.npy --name casmi26-vh3-own
kaggle kernels push -p solutions/vt-tier/harness/kernels/<name>
python solutions/fusion-v4n/kaggle/vh2/vh_fetch.py ilkeryasin8/<name> <out_dir>     # only vh/ is fetched
python solutions/vt-tier/harness/replay_vt.py <out_dir>/vh --selection solutions/vt-tier/harness/vh3_selection.json --md replay.md
```

The builder is deterministic. The notebook's markdown cells are dropped to stay under Kaggle's 1 MiB limit; every other stage cell
is byte-identical except where listed in `build_vh3.py` (frozen-source patches of vh2, one line in the NPX cell, hooks in the VT
cell and its two embedded modules). `--tier-kernel` and `--lp-kernel` mount named kernel outputs instead of the corresponding
`--tier-ds` and `--lp-ds` datasets. The reference `vt_lp_e1.npy` is indexed by the reference tier's exact row order, so the builder
rejects it with a rebuilt tier. The v1 merge manifest records 47,703,618 rows, 1,226 more than the reference's 47,702,392;
even equal counts would not establish row alignment. Run H3-on with the rebuilt prior once both kernels complete. Preflight
checks the prior length, verifies `vt_prior_report.json` against the merge
`MANIFEST.json` SHA-256, and checks the selection SHA-256 for `vt_lp_noH.npy`. Keep `--vt-fpnet fold0` for comparison with
vh3 run 1; the rebuilt tier and the new prior both change, so the run-to-run difference does not isolate the prior effect.

Selection (H3 only; vh2's 300 are reused from `vh2_selection.json`):

```
python solutions/vt-tier/harness/vh3_h3_structures.py --out scratch/vt-tier/h3_structures.json    # local, ~25 min
python solutions/vt-tier/harness/vh3_select_h3.py shortlist --structures scratch/vt-tier/h3_structures.json --out solutions/vt-tier/harness/h3_shortlist.json
python -I solutions/vt-tier/harness/build_vh3.py --selection-kernel                              # kernels/casmi26-vh3-select (CPU script, needs train.parquet)
kaggle kernels push -p solutions/vt-tier/harness/kernels/casmi26-vh3-select   ->  h3_pick.json
python solutions/vt-tier/harness/vh3_select_h3.py assemble --pick h3_pick.json --out solutions/vt-tier/harness/vh3_selection.json
```

## What a run writes (`vh/`)

| file | content |
|---|---|
| `sub_a_pre_network.csv` ... `sub_i_e180x11.csv` | submission after each stage (vh2's) |
| `sub_j0_h3_before.csv`, `sub_j1_h3_after.csv` | around the H3 removal; `tower.csv` = the lists VT read (= j1) |
| `sub_k_vt.csv` | after VT (the kernel's own VT output; the replay must reproduce it exactly) |
| `vt_lists.json` | VT's record per molecule: 50 tier candidates with `s`, `fz`, `prior`, `pc`, `nb`; `fz_mean`, `fz_sd`, `tower_keys`, `tower_fz` (the pipeline's z); the neural scorers' raw scores `nz` with weights `nw` and the state `pre` before the neural re-order |
| `vt_strat.json` | molecules inside VT's stratum (`notrestpos`); the others keep the pipeline list |
| `vt_npx.json` | NPX p_np of every tier candidate (the model the NPX stage trained in this run) and whether its key is in an NP table |
| `vt_settings.json`, `h3_audit.json`, `h3_keys.json`, `h3_tier/`, `audit.json`, `answers.csv`, `scores.json` | settings; H3 bookkeeping; the synthetic test's audit and answers; MRR / top-1 per group for every snapshot |

## Replay (`replay_vt.py`)

Reproduces the kernel's VT output exactly from `vt_lists.json` with VT's own merge (`vt_merge.py`, the three functions of the
notebook's `vt_core.py`, asserted byte-identical by the builder) and **stops if any list differs**; then rebuilds the shipped
candidate order from the pre-re-order record and asserts that too. Variants (`--variants file.json` to change them):

* V1 `lp - beta*pc` (beta 3, 6), V2 = V1 + NPX logit (weight 0.1 / 0.25), V3 `W_LP = 0` (with / without NPX), `N0` neural scorers off,
* C: rank-1 gate c1 = 2.0 / inf (also crossed with V1_b6 and V3).

Per stratum (each group, `vh2_300`, `all`, each of them restricted to VT's stratum, and for H3 by pool source and by tercile of
`nbr_sim`): MRR of tower / V0 / variant, ΔMRR against V0 with a paired bootstrap 90% interval (10,000 resamples, seed 20261124),
wins / losses, correct rank-1 leaders demoted, truths pushed from ranks 2-10 to >= 11, VT inserts at rank 1 / 2 / >= 3. The `V0 vs tower` row
measures VT itself against the pipeline list.

Replay limits: a variant re-orders the 50 candidates the kernel kept (K = 50) and re-applies the neural re-order to the same first 40 (the
only ones with raw scores); it cannot promote a candidate that the shipped `s` ranked below 50, so prior changes that would pull deeper
candidates into the window are under-measured. `lp` is recovered as `prior / W_LP` (W_LP = 0.25, exact in float).

### B: parent anchors and two-step candidates

Add `--vt-anchor --smoke --name casmi26-vh3-anchor-smoke` to the own-tier command above. Without `--vt-anchor`,
the builder emits the same notebook and metadata bytes as before. The anchor pass is replay-only: the kernel still merges plain VT.

- Evidence `E` is the top five candidates in the cleaned list VT receives. The N-1c cell keeps its graph in memory
  inside `run()` and does not export edges, so no neighbouring query's leader is used.
- `P1` deduplicates the 45 one-step transforms of `E` by raw InChIKey-14, using the merge policy (`stored` parents,
  non-isomeric output, 64 products per transform). `anchor.anchored` in `vt_lists.json` aligns with each saved tier
  candidate in pre-neural order. Replay adds `W_ANC = 0.5 / 1.0 / 1.5` to that candidate's `s`.
- `P2` applies the same transforms to at most 128 P1 parents with a route to the VT mass window. It considers at most
  128 distinct raw keys in the exact window, excludes raw keys anywhere in the base tier and metric keys already in the
  pipeline list, saved candidates, pool exclusion or H3 extension, and exports up to 32 candidates by `s`.
  These `anchor.two_step` rows reuse the baseline window's fingerprint mean/SD and median prior, with no PC or
  spectrum-neural term. The two-step control (`W_ANC = 0`) separates the effect of these new rows from the bonus.
- `vt_anchor_report.json` records wall time, coverage and H3 truth reach in `E`, `P1` and the mass-window `P2`, before
  candidate exclusion. Truth is used only to report reach and to apply the same pool-key exclusion as plain H3.
  Each molecule gets at most 8 s for chemistry (checked between transforms and before scoring); the second pass uses
  at most 900 s of VT's remaining budget. Incomplete passes are reported; unverified P2 tier membership is not admitted.

Replay the smoke with `replay_vt.py <out_dir>/vh --anchor-base V0`. For the full run, set `--anchor-base` to the
selected A / plain-VT comparator and pass `--anchor-scale` with the H3 gain calibration factor from run 2, not
a comparator or factor chosen from the B result. B must gain at least +0.006
on H3 with a positive 90% lower bound and demote zero correct H1+H2 leaders against that comparator; leaders demoted
against the pre-VT list are diagnostic only. The anchor bonus can move a saved tier candidate into the head but cannot
recover a one-step tier row absent from the baseline's 50 saved candidates.

### D: widening VT's shortlist

Run `python -I solutions/vt-tier/harness/build_vtonly.py --smoke` for the private CPU smoke notebook, then
drop `--smoke` for a single full notebook. To run the 420 queries as two CPU kernels in parallel, build
with `--part 1` and `--part 2`; each gets alternating IDs in descending run-2 window-size order (ID tie-break).
`--device cuda` opts into T4 scoring for x1full, v2, and FRNet; FPNet always runs on CPU.
The only inference stages are VT and the optional FRNet fragment scorer: the
kernel rebuilds the test from the existing selection and requires exact agreement of its spectra and answers
with `ilkeryasin8/casmi26-vh3-own` v1. Frozen `sub_j1_h3_after`, H3 tier rows and exclusion keys, and the VT
stratum mask come from run 2; the same own tier, `vt_lp_noH.npy`, and `fpnet_fold0` are mounted. The kernel
exports one wide shortlist and report before checking `K=50/NEURAL_K=40` replay against run 2. Up to two
V0 list mismatches across the whole panel are logged and excluded from all paired comparisons (both sides);
more than two invalidates the run. Except for this parity check, no new exclusions are made. FRNet is the
pinned stack scorer, not a fold-safe refit.
Kaggle may mount notebook outputs at `notebooks/<owner>/<slug>`, `<owner>/<slug>`, or `<slug>` under
`/kaggle/input`. The harness tries those locations in order and rejects duplicate matches within a mount.

`vh/vt_d_wide.json` records the truth's physical rank in the stable `s` order over the full scored mass window
(before pool exclusion and metric-key deduplication) for H3 in full runs and all 12 molecules in the smoke.
The probe reuses metric keys the shortlist pass already computed and otherwise only canonicalizes rows
with matching heavy-element multisets. The export also records the truth's rank if retained in the top 300
for every molecule, whether or not its full window was probed.
The latter is the actual pre-neural shortlist and includes `s`, `fz`, the prior contribution, `pc`, both raw VT
neural scores, and the tower's `tz`. Truth is used only for diagnostics, not for candidate ordering or merging.
Missing scorer logits are null. The wide VT process is capped at 19,200 s plus up to 600 s for exit; FRNet
has a 14,400 s cap on CPU or 7,200 s on CUDA. The exported report separates FPNet, window scoring, neural
rerank and FRNet wall time, and breaks down the window stage by summed worker time.

Fetch the minimal D outputs with the vh2 `vh_fetch.py <owner/kernel> <target_dir>` helper and regex
`^vh/(answers\.csv|tower\.csv|sub_k_vt\.csv|run2_vt\.csv|vt_(lists|strat|settings|d_wide|d_report)\.json)$`.
Run `python solutions/vt-tier/harness/replay_vt.py <target_dir>/vh --d --out replay.json --md replay.md`.
If the kernels ran as two halves, pass the first `vh/` directory as above and add `--d-part <part_2_dir>/vh`.
Replay rejects overlaps or incomplete halves and scores the pooled 420-query panel, not an average of scores.

Replay tests `NEURAL_K={40,100,300}` with `K=max(50,NEURAL_K)` and the existing VT weights. If FRNet finishes,
the crossed arms add `3 × z(FRNet)` (population SD within the active prefix; missing scores contribute zero)
to the ordering score, not to the original `s` used in the VT insertion gate. That is not the stack's
FR pass over ranks 3–25. The report gives the full-window diagnostic first and applies the pre-registered
H3 factor of 6.3192 and control-panel harm limits.

## Leaks and assumptions (read before reading any number)

**Deviation from the submitted cell**: VT's FPNet logits here come from `fpnet_fold0` alone; the deployed VT averages the v3 pair (A, B) and fold 0. V0 is a *clean VT*, not the shipped one: comparisons between variants stay valid, the absolute VT level does not. `--vt-fpnet prod` restores the shipped ensemble (then A and B leak the held-out spectra).

Cleaned: the main engine (`fpnet_fold0`), the train file (every row of every held-out structure and of structures sharing its metric key),
VT's FPNet logits (`VH_VT_FOLD0_ONLY`: vt_runner averages FPNets A, B and fold 0 by default; A and B were fitted on every train
molecule, so the runner here uses fold 0 alone: **weaker than production's ensemble**, so VT's absolute level is a lower bound), the pipeline
lists of H3 (truth removed) and VT's pool-key exclusion for H3.

Remaining leaks, all of them favour VT / the held-out truth, none is removed:

1. **Spectrum scorers `x1full` (`ishankarnick/casmi-scorer-x1full`, weight 0.375) and `v2` (`bgunshui/casmi26-scorer-v2-model`, 0.125)**
   in VT's neural re-order were trained on all of train, including every held-out molecule. `N0_neural_off` replays without them.
2. **Prior `vt_lp_e1` (`ishankarnick/casmi26-vtlp`)** was fitted leave-one-out on the pool itself (positives: derivatives that are pool
   structures; the author's description, no code), so held-out pool structures were among its positives and its values for tier rows of the same
   parents are not out-of-sample. For an H3 row there is no prior value (it was fitted on tier rows, which exclude pool structures): the
   extra row gets the mean over its transforms of the median prior of the tier rows made by exactly that transform (route-only stand-in,
   `route_lp_medians`). Assumption of the harness; it does not reward pool membership. `pc` of an H3 row is 0 (a class-3 answer is
   outside PubChem by definition), which favours variants that subtract `beta*pc`.
3. **The pool still holds every H3 structure for the engines**; only the final lists are cleaned. Candidate evidence, the neighbour network,
   APRIOR / UNIQ / FR / NPX / E180X and the library channel ran with the truth present before the removal, so the surviving ranks are the
   ranks of a list that once contained it (usually the same order minus one entry). Candidate-coverage gains of any other kind are not measured.
4. **FPNets A and B inside the pipeline's PubChem channel** (frozen cell 34) saw every held-out molecule (vh2 has the same limit); only the main
   engine is cleaned.
5. **External tables are not cleaned**: NPX trains on the natural-product table (COCONUT / LOTUS / NPAtlas), which contains the source-3
   H3 truths and most nphard answers as natural positives; the knowledge table, E180X tables and the external spectral libraries are as shipped.
   H3 truths of source 3 are therefore easier for NPX than a genuinely new natural product would be (reported separately: `h3 src3` / `h3 src1`).
6. **Deviation from the pre-registration**: the library channel keeps the spectra of structures similar to an H3 truth (the registration
   removes those with Tanimoto >= 0.85). They are one-step neighbours by construction, as in class 3 with an analogue in the library; the report
   therefore stratifies by `nbr_sim` instead.
7. **Class-1 / class-2 grouping**: vh2's groups are not the registration's H1 / H2 by construction (see Panel).
8. **VT stratum**: VT only changes molecules in its `notrestpos` stratum (`vt_strat.json`); strata reports give both views.
9. Held-out answers stay in the pool, so the old vh2 caveat holds for H1 / H2: the engines rank pool structures with train spectra far higher;
   use H1 / H2 for harm checks and H3 for finding checks, not for rank-1 rules that trust the engine.

## Files

| file | purpose |
|---|---|
| `build_vh3.py` | builder: kernels (smoke / full / own tier) and the selection kernel |
| `build_vtonly.py`, `vh3_vtonly_run.py`, `vt_diagnostic.py` | run-2 conformance gate and VT-only window/neural export for D |
| `vh3_cell_builder.py`, `vh3_cell_preflight.py`, `vh3_cell_h3.py`, `vh3_cell_export.py`, `vh3_cell_score.py`, `vh3_cell_cleanup.py` | the cells inserted |
| `vh3_h3_tier.py` | pure functions that make the H3 extra tier (inlined into the H3 cell) |
| `vh3_h3_structures.py`, `vh3_select_h3.py`, `vh3_select_kernel.py` | H3 selection stages 1-3 |
| `vh3_selection.json` | the 300 + H3 selection (absent until the H3 pick has run; the builder then uses vh2's selection and no H3 group) |
| `vt_merge.py`, `replay_vt.py` | VT's merge verbatim; offline replay and scorer |
| `tests/test_vh3.py` | runs without competition data (builder tests need the vt9 notebook in `scratch/`) |
| `kernels/` | generated by the builder; not authoritative |

Third-party: `vt_merge.py` copies functions from ishankarnick's notebook (Apache 2.0).
