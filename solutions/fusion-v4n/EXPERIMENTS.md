<!-- index: fusion-v4n detailed experiment log -->
# fusion-v4n experiment log

One row per change. Local = `tools/refuse.py` on the visible placeholder test (plumbing check, optimistic), LB = public leaderboard.
LB rows are also appended to `../../docs/experiments.md`.

| # | Date | Version | Change | Local | LB | Note |
|---|---|---|---|---|---|---|
| 0 | 2026-09-30 | ours-v1-baseline | Reproduction of the reference v4n (default CFG) | – | – (ref 0.399) | Kaggle commit v1 (notebook095c91ef58): COMPLETE in 1089 s on T4, 12-molecule smoke run. All stages ran: engine-2 12/12, PubChem 12/12, base lists 0 errors, derivation self-test 0 mismatches, ICE and GL 11/11 covered molecules scored (755/773 candidates). submission.csv valid (400 rows, 23–25 parseable guesses per smoke molecule). Not submitted. |
| 0b | 2026-09-30 | ours-v1-baseline | + cell ids, drop ice_site at the end (output hygiene only) | 0.958 (12 visible molecules; all exact library hits, plumbing check only) | **0.399** (submitted as Kaggle v3 = v1 code from the editor) | reproduces the reference exactly |

Queue of next experiments: [../../docs/plan/roadmap.md](../../docs/plan/roadmap.md) (P1–P4).
| 1 | 2026-09-30 | v2-pop015-fraggap05 | POP_MU=0.15, FRAG_LAM=0.5, FRAG_MODE=gap (Kaggle v4). Commit run: all stages OK in 1023 s, popularity applied 12/12, frag re-rank used 2×. Chosen before the held-out validation finished (user asked for a pre-reset submission); frag gains measured only on a same-formula isomer panel (+0.056 ± 0.015, optimistic) | 0.958 (12 visible) | **0.404** (+0.005 vs 0.399) | scored 2026-10-01 ~02:15 |

## Validation run val1 (2026-10-01): leaked, do not tune on it

`VALIDATION=True` held out the 250 enveda-np-examples structures and purged their spectra from the library (Kaggle
`casmi26-ours-val`, 2 h 42 min, default fusion MRR 0.626). Per-channel truth recall shows that the v1 engine still
**knows** these molecules: its truth is top-1 in 93.6% of cases and always in the list. Its FPNet, ranker and v2 pool were
all built from the full train.parquet, and its spectra were in training. Engine-2 builds its pool at runtime from the
purged train, so it has the truth in only 7.6% of lists. Consequences:
- every knob that trusts v1 more "wins": FUSE_ALPHA 0.3 / KRR 1 → 0.876 (+0.25), LambdaRank stacking → 0.985 (top feature
  b_rank). This contradicts the public LB sweep, where α=0.6 was best. **Channel-balance knobs cannot be tuned here.**
- re-scoring knobs are confounded the same way (a lower ICE/GL weight keeps v1's memorised top-1).
  ICE 1.0 / GL 0.5 +0.012 ± 0.006, POST_GL 0.5 +0.007 ± 0.006, FUSE_ENG_K 25 +0.003 ± 0.002, TOPN 80 +0.001: treat as not evidence.
- FILL_25 changes nothing here (lists are full).
Lesson: public artefacts trained on all of train.parquet leak into any train-derived holdout. Only untrained components
(frag_rescore, isomer-panel test) and the LB give trustworthy signal for this pipeline.

## v3 candidates (2026-10-01), each = v2 + one change. Commit runs all clean (16–19 min).

Validation (val1/val2, 250 held-out molecules, leaked: see above) paired vs v2, `tools/compare_configs.py`:

| Config | val MRR | Δ vs v2 ± SE | W/L | top-1 changed | top-25 changed | smoke (12 visible) |
|---|---|---|---|---|---|---|
| v1 (LB 0.399) | 0.6258 | −0.0001 ± 0.0096 | 21/27 | 35 | 242 | 0.958 |
| v2 (LB 0.404) | 0.6259 | — | — | — | — | 0.958 |
| v3a-fpens (S1) | 0.6239 | −0.0020 ± 0.0031 | 5/7 | 5 | 208 | 0.958 |
| v3b-fragall025 (S2) | 0.6272 | +0.0012 ± 0.0065 | 13/19 | 15 | 246 | 0.958 |
| v3c-icegl15 (S3) | 0.6255 | −0.0005 ± 0.0094 | 18/36 | 26 | 214 | **0.917** (one library hit demoted) |
| v3d-pop025 (S4) | 0.6237 | −0.0022 ± 0.0043 | 5/11 | 6 | 187 | 0.958 |

The validation cannot separate them: v1 vs v2 is −0.0001 here but +0.005 on the LB. Use the change counts as effect size: S1/S4
are tiny (likely below LB noise), S2/S3 are the informative LB probes. Presets: configs/v3*.json.

## v3b result and the de-leaked proxy (2026-10-01)

**v3b-fragall025 scored 0.390 on the public LB (v2: 0.404, −0.014 ≈ 5–6 molecules).** Predicted 0.406; wrong. The frag term
must not be applied to molecules ICE/GLACIER already score. The combo (v3e, frag all + FPNet ensemble) was never submitted.

`tools/sim_isomer_eval.py` shuffles same-formula candidates inside the base lists of val1 to erase the v1 ranker's
memorised isomer order (6 seeds). Calibration against the three LB points:

| Config | LB | sim MRR | Δ vs v2 ± SE |
|---|---|---|---|
| v1 | 0.399 | 0.408 | −0.044 ± 0.008 |
| v2 | 0.404 | 0.452 | — |
| v3b | 0.390 | 0.453 | +0.001 ± 0.004 |

It gets v2 > v1 right (gain overstated: enveda-np-examples are deliberately common compounds, so popularity is over-rewarded)
and misses v3b's drop. val1 has no library hits (class-2-like only); the drop may come from class-1 molecules. A class-1
validation (`VAL_PURGE='lib'`: only the held-out timsTOF rows are purged, all 250 structures keep 55.6k spectra from
other libraries) is running as `casmi26-ours-valc1`.

## v4 candidates: library gate (2026-10-01)

On 400 exact library hits (vis) v2 loses 18 answers to the ICE/GLACIER re-rank (MRR 0.975; re-rank off: 1.000).
Gate = ICE_LAM_LIB / GL_LAM_LIB for molecules with lib_max ≥ 0.9. Paired vs v2:

| Config | Library regime (400) | Class-2 sim (250, 6 seeds) | Smoke (12) | LB |
|---|---|---|---|---|
| v4a hard gate 0/0 | +0.0255 ± 0.0060, 18/0 | −0.0031 ± 0.0014, 1/7 (analog hits) | 1.000 | **0.404** (= v2: the gate at 0.9 is neutral on the LB) |
| v4c soft gate 0.5/0.5 | +0.0196 ± 0.0050, 16/0 | +0.0001 ± 0.0004, 3/4 | 0.958 | not submitted |
| gate 0.25/0.25 | +0.0238 ± 0.0056, 18/0 | −0.0004 ± 0.0004, 2/5 | – | – |
| v4b hard gate + POP_MU 0.25 | +0.0255 | +0.0193 ± 0.0037 (popularity-biased) | 1.000 | **0.409** (+0.005 vs v4a: popularity 0.25 > 0.15) |

Predictions made before scoring: v4a 0.404–0.410, v4b 0.400–0.414. v4a vs v2 isolates the gate; v4b vs v4a isolates
popularity 0.25. Soft vs hard is too small for the LB to resolve; decide it on the class-1 validation (valc1).

## Class-1 validation valc1 and the gate threshold (2026-10-01)

`VAL_PURGE='lib'` (Kaggle `casmi26-ours-valc1`): same 250 molecules, only their timsTOF rows purged, 55.6k spectra from
other libraries kept. Default fusion MRR 0.876; lib_max ≥ 0.9 in only 26% of molecules (≥ 0.8: 78%, median 0.86).
Paired vs v2 (class-2 sim = val1 isomer shuffle, 6 seeds; exact hits = vis):

| Config | Class-2 sim | Class-1 (valc1) | Exact hits (vis) |
|---|---|---|---|
| v1 | −0.044 | −0.026 ± 0.009 (8/22) | −0.004 |
| v3b frag all (LB 0.390) | +0.001 | +0.008 ± 0.005 (10/6) | +0.001 |
| S3 ICE/GL 1.5 | +0.011 | **−0.028 ± 0.008 (1/23)** | **−0.018** |
| S4 POP_MU 0.25 | +0.024 (biased) | +0.011 ± 0.004 (9/2) | +0.001 |
| v4a hard gate, τ 0.9 (submitted) | −0.003 | +0.012 ± 0.006 (6/0) | +0.026 (18/0) |
| v4b hard gate + POP 0.25 (submitted) | +0.019 (biased) | +0.023 ± 0.007 (14/1) | +0.026 |
| hard gate τ 0.8 (via LIB_TAU) | −0.017 ± 0.006 | +0.028 (17/5) | – |
| v4c soft gate 0.5, τ 0.9 | +0.000 | +0.006 (5/0) | +0.020 (16/0) |
| **v4d soft gate 0.5, GATE_TAU 0.8** | **+0.002 ± 0.004 (15/17)** | **+0.024 ± 0.007 (14/0)** | **+0.020 (16/0)** |
| soft gate, GATE_TAU 0.7 | −0.004 ± 0.005 (23/40) | +0.041 (22/0) | +0.020 |
| v4d + POP 0.25 | +0.026 (biased) | +0.029 ± 0.008 (19/1) | +0.020 |

GATE_TAU separates the re-score gate from LIB_TAU (which also steers the PubChem merge). None of the three regimes shows
v3b's LB drop, so these are "does no harm / helps here" checks, not LB predictions. All three still carry the v1 ranker's
memorisation, which favours trusting the ranker; the LB results of v4a/v4b test whether the gate transfers.

## v5: PubChem-channel popularity + GLACIER [M+H]+ only (2026-10-01)

From wangpenghua's public v29 notebook (reported LB 0.415). Commit runs clean; the popularity variant of the probe was
active (fz_top present for 12/12 molecules, arrays row-aligned with the tier) and GLACIER scored 11 of 12 molecules.
Predictions before scoring: v5a 0.408–0.418, v5c 0.410–0.425.

| Preset | Content | Smoke (12) | LB |
|---|---|---|---|
| v5a-v29replica | POP_MU 0.15, PC_POP_LAM 0.25, PC_POP_UNION 200, GL_MH_ONLY | 0.958 | **0.393** (predicted 0.408–0.418: wrong) |
| v5b-v29-fraggap-softgate08 | v5a + frag gap + soft gate at 0.8 | 0.958 | not submitted (superseded by v5c) |
| v5c-v4b-pcpop-glmh | v4b (POP_MU 0.25, frag gap, hard gate) + PC popularity + GL_MH_ONLY | 1.000 | **0.405** (v4b: 0.409; predicted 0.410–0.425: wrong) |

**Post-mortem (2026-10-01).** v5a was not a replica: wangpenghua has no public datasets, so the two blank inputs of v29
are his private popularity arrays. We substituted dmitriigluzdov/casmi26-pubchem-popularity-prior. With it, "PubChem-channel
popularity + GLACIER [M+H]+" costs −0.004 on top of v4b and about −0.01 on top of reference + pool popularity (bob 0.401,
v2 0.404). The research notes had already flagged that thivnti's notebook (v4n + PubChem-channel popularity + pool μ 0.2,
same public dataset) sits below v4n. Working hypothesis: the PubChem-channel prior with this dataset is the harmful part;
GLACIER [M+H]+ alone is untested by us. Lesson: a code replica without the same data is not a replica; say so before submitting.
Best remains v4b at 0.409.

## Test harness v2: leak-reduced validation (2026-10-01, evening)

Why the old harness misled us: the engine's FP bank `fpnet_full1` was trained on every training structure, including
enveda-np-examples (89% top-1 there), whereas `FPNet A` (fpnet_0.pt, also in casmi26-v4b-models) excludes that library
(42% top-1; figures from dmitriigluzdov/casmi26-natural-product-panel-benchmark). The same author's fold-safe FPNet
reports that a popularity prior helps famous natural products and **hurts ordinary molecules** (top-1 71% -> 58% at
0.25; even NP-catalogue answers peak at 0.15-0.25 and fall at 0.6). val1 held only famous NPs (median popularity 13.0),
so it over-rewarded popularity.

New validation runs (`VAL_EXTRAS` also dumps the PubChem channel with popularity and GLACIER on [M+H]+ only, so v5-style
configs can be replayed locally):

| Run | Structures | FP bank (never saw them) | Popularity median |
|---|---|---|---|
| valA (`casmi26-ours-vala`) | 250 enveda-np-examples, all spectra purged | FPNet A | 13.0 (famous) |
| valF (`casmi26-ours-valf`) | 244 NP-catalogue structures of the fold-0 hold-out, all spectra purged, 6 spectra each from any library | fold-safe `fpnet_fold0` | 5.4 (ordinary) |

Acceptance test for the harness: it must reproduce the order of our seven LB results
(v4b 0.409 > v5c 0.405 > v2 = v4a 0.404 > v1 0.399 > v5a 0.393 > v3b 0.390) before any config chosen with it is submitted.

## Reviews of 2026-10-02 (reports in reviews/) and what changed

**Audit** (reviews/audit-2026-10-02.md): metric identical to the official one on 37 submission/label pairs; six LB configs
match what ran; 12 Kaggle runs re-fuse exactly; the PubChem-popularity port matches v29 line for line; pool popularity arrays
aligned. Harness bugs found and fixed: (1) the validation purge used the stored inchikey14, leaving tautomer twins of 14/250
answers (27/244 in valF) in the library -> purge and sample by the metric key from train_structs.parquet; (2) valF relabelled
Orbitrap/QTOF spectra as timsTOF -> real labels kept for non-np-examples sets; (3) regime_eval's result cache ignored
PC_POP_LAM / GL_MH_ONLY; (4) the isomer shuffle ran on the 80-deep cache before the TOPN cut and lost the truth in ~15% of
molecules -> lists are cut first (earlier sim numbers are affected); (5) TOPN 60 replay of an 80-deep cache is inexact in
stage C for 38-57 of 250 lists -> future validation runs dump at TOPN 60. Structural limits: the public LB is ~132
molecules, so nearly all gaps between our seven scores are under 2 SE; validation truths are never PubChem-only, so
PubChem-channel changes cannot be measured locally; popularity alone scores 0.726 on val1.

**Research** (reviews/research-2026-10-02.md): the 0.415 notebook's popularity arrays are private ("Dataset private");
its code with public arrays scores 0.393-0.401 for three teams. With public data the PubChem-channel prior costs
0.007-0.018 and GLACIER on [M+H]+ only gains 0.007-0.010 (analyticaobscura: bob v10 + that filter = 0.408-0.411).

**Directions** (reviews/directions-2026-10-02.md): an estimated 38-46% of hidden molecules score ~0 (truth never listed);
isomer order is the main loss when the truth is listed; engine-2 has the truth in 7.6% of its lists without library
analogs and its fusion costs class-2-like molecules -> FUSE_MIN_LIB (no cost on valc1: +0.002, 2-3 wins / 0-1 losses).

valA / valF (running since 23:05 on 2026-10-01) were built before fixes (1), (2) and (5): drop the twin molecules when
scoring valA; treat valF as low-trust.

## valA / valF results (2026-10-02): the harness fails its acceptance test

Both runs finished with VAL_EXTRAS; molecules whose metric key has a twin left in the library were dropped (valA 250 -> 236,
valF 244 -> 217). Per-channel truth recall on the twin-free sets:

| Run | FP bank | v1 base top-1 / listed | engine-2 top-1 / listed |
|---|---|---|---|
| valA (famous NPs) | FPNet A (never saw them) | 94.9% / 100% | 0.4% / 2.5% |
| valF (ordinary NPs) | fpnet_fold0 (never saw them) | 76.5% / 90.8% | 0.0% / 0.5% |

Swapping the FP bank did not remove the leak: the v1 ranker and its feature resources still recognise training structures.
`tools/calibrate.py` over our seven LB points: valA Spearman -0.13 (2/10 large gaps ordered correctly), valF **-0.95** (0/10).
valF penalises popularity (ordinary molecules), the LB rewards it. **No local set orders our submissions like the LB;
local numbers are "does it harm" checks only.**

Paired vs v4b (0.409):

| Config | valA (236) | valF (217) |
|---|---|---|
| v6a: GL_MH_ONLY | +0.007 ± 0.005 (9/4) | -0.002 ± 0.005 (7/7) |
| FUSE_MIN_LIB 0.5 | **+0.125 ± 0.016 (52/1)** | **+0.139 ± 0.018 (53/0)** |
| FUSE_MIN_LIB 0.7 | +0.187 ± 0.019 (79/1) | +0.183 ± 0.019 (73/1) |
| POP_MU 0.15 | -0.000 ± 0.004 | +0.002 ± 0.005 |
| POP_MU 0.4 | +0.014 ± 0.006 (16/9) | -0.011 ± 0.006 (10/22) |
| FRAG_LAM 0 | +0.005 ± 0.005 | -0.000 ± 0.003 |
| PC_POP_LAM 0.25 | -0.001 ± 0.001 | +0.001 ± 0.004 |

The size of the FUSE_MIN_LIB gain is inflated (v1 is memorised here, so skipping the fusion and its second ICE/GL
re-rank keeps a correct top-1). The premise is leak-independent: without library analogs engine-2 lists the truth for
0.5-2.5% of molecules. Presets v7a (v4b + FUSE_MIN_LIB 0.5) and v7b (v7a + GL_MH_ONLY) have commit runs; nothing submitted.
A teammate's submission "np1" (v4b + NP-tuned FPNet in engine-2) was made on 2026-10-02 06:09 UTC and is not from this tree.


## Adduct surrogate for ICEBERG (2026-10-02): flag added, not submitted

Source: `reviews/coverage-2026-10-02.md`. The packaged ICEBERG checkpoint has trained weights for [M+H]+ and [M+Na]+
only (the other 12 adduct columns are still at their initial values), GLACIER for [M+H]+ only. `ICE_SURROGATE`
(`nb/embed/surrogate.py`, default off) rewrites [M+NH4]+ spectra (precursor minus NH3, peaks above the [M+H]+ m/z
dropped) and water-loss spectra (relabelled) so the runner scores them against the [M+H]+ prediction. `'gap'` adds
them only for molecules without a native [M+H]+ / [M+Na]+ spectrum, `'all'` for every molecule. `GL_SURROGATE` hands
the same spectra to GLACIER (untested, default off). [M+K]+ and negative mode are not touched: both were at chance.

| Measurement (ICEBERG alone, truth's formula group, val1) | n | Result |
|---|---|---|
| [M+NH4]+ surrogate against native [M+H]+, same molecules | 18 | in-group MRR 0.340 against 0.331 |
| Water-loss surrogate against native [M+H]+, same molecules | 20 | 0.422 against 0.551 (worse than native) |
| Molecules with no covered spectrum, surrogate only | 16 | top-1 0.188, MRR 0.322 ± 0.092 (chance 0.035 / 0.123) |
| Covered molecules, native → native + surrogates | 44 | 0.487 → 0.545 (+0.059 ± 0.036) |

Coverage: np-examples hold-out 86.4% → 92.8% of molecules with `'gap'` (16 of 250); `'all'` adds spectra to 54
molecules (649 → 779 spectra, about +20% ICE jobs for those). Expected LB effect +0.001 to +0.006, below what one
submission resolves, so it should go in together with a larger change. No pipeline-level replay yet (needs an ICE
run with the flag on a validation set). Preset: `configs/v8a-v7b-icesurr-gap.json`, to be built on whichever of
v4b / v7b is best once the v7b score is known.

## PubChem merge: earlier slots and a forward-model tier (2026-10-02): flags added, not submitted

Source: `reviews/pubchem-2026-10-02.md`. Why popularity inside the PubChem channel lost on the LB (v5a 0.393, v5c
0.405): the channel lists only structures outside the pool, documented structures are already in the pool (81–95% of
those with pop ≥ 8), and a structure outside the pool has a median popularity of 1.1; at that level the prior removes
17–37% of what the channel returns. Keep `PC_POP_LAM = 0`. The public panel's 0.718 promotion rule is a fame artefact
(0.394 with the popularity masked, below the plain list at 0.424).

New knobs (default off; `tests/test_pc_fwd.py` checks stage B against `prototypes/pubchem_merge.py`, rule C):
- `SLOTS_GENTLE=[3, 6, 9, 12, 15]` (was 4, 8, 12, 16, 20): proposals one place earlier.
- `PC_FWD_T1=0.0`: the early slots (2, 4, 6, 8, 10) also when the best new proposal beats every same-formula base
  candidate of the top 25 in each forward model that scored both.

Gain side (the agent's PubChem-only simulation on valA, answer moved from the pool into the PubChem list, v7b):
0.188 → 0.242 (+0.054 ± 0.006, 114 wins, 0 losses). Cost side, replayed here with `tools/compare_configs.py`, paired
against v7b on molecules whose answer is in the pool:

| Config | valA (236) | valF (217) | valc1 (250) |
|---|---|---|---|
| slots 3, 6, 9, 12, 15 | +0.009 ± 0.006 (17/6) | +0.002 ± 0.002 (7/11) | +0.003 ± 0.003 (3/2) |
| `PC_FWD_T1` 0.0 | −0.001 ± 0.001 (0/1) | −0.001 ± 0.001 (0/3) | −0.000 (0/1) |
| both (rule C) | +0.011 ± 0.005 (17/6) | +0.001 ± 0.002 (7/13) | +0.003 ± 0.003 (3/2) |

The positive in-pool numbers are an artefact of the leaked sets (a PubChem decoy below a correct rank 1 protects the
answer in the later fusion); count them as zero cost. Expected LB effect 0 / +0.004 / +0.009: the PubChem list alone
scored 0.037 on the LB (reference author's probe), so even a perfect merge is worth about +0.03. Below what one
submission resolves; ship with another change. Preset: `configs/v8b-v7b-icesurr-pcfwd.json` (v7b + `ICE_SURROGATE`
gap + rule C).

## Library gate for the forward models, honest-prior sweep (2026-10-02)

Trigger: `docs/landscape/update-2026-10-02.md` 2.2. A copy of the v29 code that ran on CPU, where ICEBERG reached only
the 90 molecules with the lowest `lib_max`, appears to score 0.411; the same code on a GPU scores 0.393 (our v5a and
two others). Question: should ICEBERG / GLACIER be switched off above a much lower `lib_max` than 0.9?

`scratch/gate_sweep.py`, paired against v7a (v4b + `FUSE_MIN_LIB` 0.5), fp-honest regime of the isomer study (inside
each formula group of the base top-60 the order of an FPNet that never saw the molecule). "+ GL" = `POST_GL_LAM` 1.0,
a GLACIER-only re-rank after the engine fusion, as in the CPU run.

| Variant | valA, class-2-like (236) | valF, class-2-like (217) | valc1, class-1-like (250) |
|---|---|---|---|
| v4b (no engine-2 gate) | −0.088 ± 0.014 (5/48) | −0.072 ± 0.015 (10/44) | −0.001 ± 0.002 |
| hard gate τ 0.8 | −0.005 ± 0.005 | −0.013 ± 0.006 | −0.001 ± 0.012 |
| hard gate τ 0.8 + GL | +0.008 ± 0.006 (10/6) | −0.005 ± 0.006 (20/12) | +0.034 ± 0.011 (23/9) |
| hard gate τ 0.7 + GL | +0.004 ± 0.008 | −0.006 ± 0.006 | +0.050 ± 0.013 (33/9) |
| hard gate τ 0.5 + GL | −0.015 ± 0.012 | −0.012 ± 0.010 | +0.053 ± 0.013 (35/9) |
| hard gate τ 0.4 + GL (about the CPU run's quarter) | −0.024 ± 0.013 | −0.020 ± 0.011 | +0.053 ± 0.013 |
| hard gate τ 0.5, no GL | −0.083 ± 0.016 | −0.038 ± 0.013 | +0.007 ± 0.015 |
| **soft gate 0.5, τ 0.8** | **−0.000 ± 0.005 (8/8)** | **−0.001 ± 0.008 (17/14)** | **+0.034 ± 0.010 (21/6)** |
| soft gate 0.5, τ 0.6 | −0.018 ± 0.009 | +0.001 ± 0.010 | +0.047 ± 0.011 (29/6) |
| no stage-C re-rank (`POST_*` 0) | −0.088 ± 0.015 | −0.026 ± 0.010 | +0.024 ± 0.010 |

lib_max quartiles: valA 0.40 / 0.59 / 0.76, valF 0.25 / 0.58 / 0.85, valc1 0.81 / 0.86 / 0.90. So `lib_max` does not
separate the classes below about 0.8 (purged molecules reach 0.6 to 0.8 through analogs).

Reading:
- The engine-2 gate is the large effect: +0.07 to +0.09 on both class-2-like sets with an honest prior, neutral on
  class 1. This is what v7b tests on the LB.
- For class-1-like molecules the forward models hurt, and a gate at 0.7 to 0.8 gains 0.03 to 0.05. For class-2-like
  molecules a gate at 0.8 costs nothing and one at 0.5 or below costs 0.01 to 0.02. The CPU run's cut (lowest quarter,
  about τ 0.4) is therefore not what the caches recommend; the soft gate at 0.8 takes the class-1 gain without the
  class-2 cost. Expected LB effect with 16 to 33% class 1 and the valc1 gain halved for optimism: +0.003 to +0.008.
- Forward-model scores on these sets are optimistic (the models have probably seen the molecules), which if anything
  understates the gate.

Presets with clean commit runs pending: `v9a-v7b-softgate08` (v7b + soft gate 0.5 at τ 0.8) and
`v9b-v9a-icesurr-pcfwd` (v9a + `ICE_SURROGATE` gap + PubChem rule C). Nothing submitted.

## v7b result: 0.405 (2026-10-02). The engine-2 gate does not transfer

v7b = v4b + `GL_MH_ONLY` + `FUSE_MIN_LIB` 0.5 scored **0.405** against 0.409 for v4b. Predicted 0.421 (range 0.400 to
0.435): inside the range, 0.016 below the central value, the fourth optimistic miss out of six predictions.

- `GL_MH_ONLY` alone is worth about +0.004 for other teams (0.401 → 0.405, 17 teams). So the gate is about −0.008,
  one public-LB molecule, which a single submission cannot separate from zero. What is certain: it is not the +0.02 the
  roadmap carried, and nowhere near the local +0.13 (plain) or +0.07 to +0.09 (honest prior).
- Why the local sets are blind here (hypothesis): engine-2 searches its own candidate set (COCONUT, ChEBI, LIPID MAPS,
  training structures) with its own fingerprint models. In every local set the answer is a structure of the main
  pool, where the v1 engine already lists it, so engine-2 can only disturb the order. On the hidden test it can supply
  or support answers the v1 engine ranks badly or not at all. The same blindness applies to the PubChem channel.
- Consequence: `FUSE_MIN_LIB` stays off. Presets v7a, v7b, v8a, v8b, v9a, v9b are not to be submitted as they are
  (all carry the gate). v6a (v4b + `GL_MH_ONLY`) remains valid, expected 0.409 to 0.413.
- Consequence for validation: the honest-prior regime of `scratch/isomer/e9_pipeline.py` joins the plain caches as
  "harm check only". `lb_points.json` now has eight points.

## Ranker study (2026-10-02): the tie-order leak, our ranker, truth removed from the pool

Source: `reviews/ranker-2026-10-02.md`. The v1 engine now runs on the local machine (`prototypes/local_engine.py`,
4.2 s per molecule on one CPU thread; same top-1 as the Kaggle run for 250 of 250 molecules).

**Tie-order leak.** `casmi/engine.py::_rank_norm` breaks ties by candidate order = pool row order: training structures
first, COCONUT-only structures after them. Inside one formula `mass_ppm_rank`, `sf_rank` and `el_rank` are therefore
row-order codes, and the public ranker learned "earlier row = more likely". In-group top-1 on 3,100 hold-out molecules
with every fingerprint model fold-safe: 0.870 as run, 0.748 with order-free ties, 0.683 when the truth sits where a
COCONUT-only row sits, 0.469 for FPNet alone. For a hidden class-2 molecule (structure known, no spectrum) the truth
is a COCONUT-only row, so this prior points the wrong way; for class 1 (truth is a training structure) it is correct.
This is the first defect found that exists only on the hidden test and that no train-derived validation set can show.

**Flags (default off).** `RANKER` = `public` | `public_free` (public ranker, rank features recomputed with average
ties) | `ours` (our LightGBM ranker, private Kaggle dataset `huseyinemreaksoy/casmi26-ours-ranker`, 250 features,
trained on 3,788 hold-out molecules + the 250 enveda-np-examples molecules) | `blend` (z(ours) + z(public_free));
`RANKER_LIB_GATE` = lib_max at or above which the public ranker is kept as it is. `nb/embed/ranker_infer.py`,
`nb/05_v1_engine.py`, `nb/06_base_lists.py`. On commit runs the ungated branch is exercised on every molecule and any
error fails the run; on the scoring rerun an error falls back to the public ranker.

Pre-fusion whole-list MRR, paired against the public ranker in the same situation (class 2 = truth placed as a
COCONUT-only row):

| Variant, gated at lib_max 0.7 | class 2, enveda-np-examples (236) | class 2, valF (217) | class 2, hold-out (3,100) | class 1, enveda-np-examples (250) |
|---|---|---|---|---|
| `public_free` | +0.039 ± 0.013 | +0.068 ± 0.015 | +0.034 ± 0.003 | −0.005 ± 0.005 |
| `blend` | +0.046 ± 0.014 | | | −0.008 ± 0.007 |

After the whole v4b fusion on the three stage caches every variant is within ±0.02 and none is distinguishable from
zero (gated `public_free`: +0.009 ± 0.008, +0.013 ± 0.009, −0.002 ± 0.002; gated `blend`: +0.005, +0.007, −0.002): the
forward-model terms and the engine fusion absorb most of the base-list change. These caches have the truth in the
pool, like the ones that mispredicted v7b, so they do not predict the LB.

**Truth removed from the pool** (800 hold-out molecules, `drop_pid`; engine-2 and the PubChem channel not run): MRR
0.083 against 0.724 with the truth present. The generator proposes the truth for 15.5 ± 1.3% (natural-product
catalogue 20%, synthetic 2%); 49% of the molecules get no generated candidate. A classifier on list-shape features
tells truth-absent from truth-present lists with AUC 0.89 (0.76 for natural products).

Presets with commit runs: `v10a-v4b-tiefree-gate07` (v4b + `public_free`, gate 0.7; no new dataset) and
`v10b-v4b-blend-gate07` (v4b + `blend`, gate 0.7). Expected LB effect of either: −0.005 / +0.002 / +0.010. Nothing
submitted.

Commit runs of v10a and v10b (2026-10-02): clean. The ranker files load on Kaggle, the ungated branch ran on all 12
smoke molecules without error, 0 fallbacks. v10b's smoke `submission.csv` is byte-identical to v4b's; v10a's differs
in one molecule (m_068354, lib_max 1.0, ranks 12 and below). That is not the new code: the v1 engine itself has two
states for this molecule (base scores differ by up to 0.15 between runs with identical settings, e.g. v9a against
v9b), probably a time-budgeted feature. Known quirk: smoke outputs are comparable byte for byte only up to this molecule.

## Mixed regime (2026-10-02): why v7b failed, and a harness that sees answers outside the pool

Source: `reviews/mixed-regime-2026-10-02.md` (`prototypes/mixed_regime.py`, `scratch/mixed/`). Engine-2 and the PubChem
channel now run locally as well.

**Root cause of the v7b miss: a harness artefact.** Engine-2's COCONUT and ChEBI / LIPID MAPS files contain no
training structure (40 keys of 275,810). Training structures reach engine-2 only through the `train.parquet` it is
given, and every class-2 validation run (val1, valA, valF) deleted the hold-out structures from that file. Engine-2
therefore never had the answer (truth in its top 40: 3.0%, 0.9%, 8.0%; 99.6% on valc1) and could only add wrong
candidates, so gating it off looked like +0.07 to +0.14. On the hidden test a class-2 answer is a COCONUT row of
engine-2 like any other. **Every earlier local statement about engine-2 on class-2 molecules is void**, including
"engine-2 lists the truth for 0.5 to 7.6% of molecules without library references".

The regime: 380 hold-out molecules, each with the truth in the v1 pool and with it removed, 150 also class-1-like;
types `c1`, `c2` (truth in both engines' candidates), `dA` (truth only among engine-2's), `dB` (in neither), `c2x`
(the old harness). v4b level per type (no forward models / with ICEBERG on a 169-molecule prefix): c1 0.83 / 0.85,
c2 0.74 / 0.74, dA 0.28 / 0.40, dB 0.085 / 0.13. v7b − v4b: c1 −0.002, c2 −0.010, dA −0.088, dB +0.018, c2x +0.149;
−0.003 to −0.011 under mixtures at the LB level, against −0.004 on the LB. It does not reproduce v3b below v2 (frag
for all), so it is not a calibrated predictor; it is the first harness that gets the engine-2 question right.

What it supports (paired against v4b, three assumed mixtures): `RANKER='blend'` + gate 0.7 +0.005 to +0.011;
`public_free` + gate +0.003 to +0.006; `SLOTS_GENTLE=[3,6,9,12,15]` +0.002 to +0.004; `PC_FWD_T1=0.0` +0.003 (ICEBERG
prefix only). Rejected: `FUSE_MIN_LIB` at any value, `FUSE_ALPHA` 0.8 and 1.0. Not supported (weak evidence): the soft
library gate. With LB 0.41 the type levels imply that about half of the hidden molecules are `dB`-like: the answer is
in neither candidate set. That is where the score is lost.

Engine-2 finds an answer the v1 list lacks for 83 to 85% of such molecules (median rank 1 to 2), but the
reciprocal-rank fusion gives an engine-2-only candidate the weight of v1 rank 3.7, so it is almost never first.

Preset `v11-v4b-bundle`: v4b + everything the regime or the LB supports (`RANKER='blend'` gate 0.7, slots 3-6-9-12-15,
`PC_FWD_T1` 0.0, `GL_MH_ONLY`, `ICE_SURROGATE` gap). Each part is below what one submission resolves; together the
regime puts them at about +0.01 to +0.02. Commit run pushed, nothing submitted.

## Simulated spectra for FPNet (2026-10-02): pilot

Source: `reviews/simspec-2026-10-02.md`, `train/README.md` question 2. ICEBERG [M+H]+ spectra at 20 / 40 / 60 eV for
11,523 structures (37 predictions/s). Fine-tune `ft_sim25` against `ft_ctrl`, top-1 on real spectra: structures whose
simulated spectrum was trained on 0.407 → 0.520 (+0.113 ± 0.008; outside the MassSpecGym sources +0.131 ± 0.018),
structures not simulated +0.014 ± 0.007, everything else unchanged. Most of the gain is a prior for "fingerprints the
model was trained on": against a competitor that was simulated too the gain is +0.010 ± 0.006 per pair, and a truth
that was not simulated loses 0.027 against a simulated competitor. The same prior exists today for training structures
against COCONUT-only structures, which is the fingerprint-model twin of the ranker's tie-order code. Second
experiment running (`scratch/simspec/run_chain5_y11.sh`): all 21,014 window competitors of 431 targets simulated too.

## v10a result: 0.408 (2026-10-02)

v10a = v4b + `RANKER='public_free'`, `RANKER_LIB_GATE=0.7` scored **0.408** against 0.409 for v4b. Predicted 0.411
(0.404 to 0.419); the mixed regime gave +0.003 to +0.006. One public-LB molecule at rank 1 is 0.0076, so the result is
"no measurable effect": removing the tie-order code neither helps nor hurts at this resolution. It does not test our
own ranker (`blend`), which the mixed regime rates about twice as high (+0.005 to +0.011) and which is in v10b / v11.
Nine submissions of this pipeline now lie between 0.390 and 0.409. Changes to how pool candidates are ordered do not
move the public score; consistent with the estimate that about half of the hidden answers are in no candidate set.

## Simulated spectra, second experiment (2026-10-02): competitors simulated too

`scratch/simspec/run_chain5_y11.sh`, fine-tune `ft_simw`: the 21,014 window competitors of 431 targets were simulated
as well, so "the model was trained on this fingerprint" no longer singles out the truth (the situation of a full run).
Real spectra, paired against `ft_ctrl`:

| Queries | n | control top-1 / MRR | pilot (`ft_sim25`) | `ft_simw` | `ft_simw` − control, top-1 | MRR |
|---|---|---|---|---|---|---|
| T outside the MassSpecGym sources | 404 | 0.334 / 0.489 | 0.465 / 0.603 | 0.399 / 0.541 | +0.064 ± 0.017 | +0.051 ± 0.011 |
| np panel half Tp (timsTOF) | 246 | 0.325 / 0.501 | 0.451 / 0.598 | 0.378 / 0.526 | +0.053 ± 0.024 | +0.025 ± 0.017 |
| ... [M+H]+ queries | 129 | 0.395 / 0.582 | 0.643 / 0.755 | 0.512 / 0.649 | +0.116 ± 0.039 | +0.067 ± 0.026 |
| ... negative queries | 115 | 0.243 / 0.421 | 0.296 / 0.470 | 0.252 / 0.409 | +0.009 ± 0.023 | −0.012 ± 0.017 |
| C (not simulated) | 2,185 | 0.399 / 0.558 | 0.413 / 0.569 | 0.403 / 0.563 | +0.004 ± 0.007 | +0.005 ± 0.004 |
| np panel half Cp (not simulated) | 253 | 0.320 / 0.501 | 0.316 / 0.488 | 0.304 / 0.484 | −0.016 ± 0.022 | −0.017 ± 0.014 |
| hold all / hold not NP-catalogue | 3,000 | 0.669 / 0.702 | | 0.678 / 0.704 | +0.009 / +0.002 | |

About half of the pilot's gain survives: +0.05 to +0.06 top-1 inside the 10 ppm window for a natural product whose
simulated spectrum was trained on, and only for [M+H]+ queries (the simulation is [M+H]+ only; negative queries gain
nothing). Pairwise, the truth gains nothing against simulated competitors (−0.001 ± 0.006 on Tp) and +0.01 to +0.03
against competitors with real training spectra: the effect is the removal of the model's preference for structures it
has real spectra of. A structure that is not simulated loses 0.017 ± 0.005 per pair against simulated competitors,
which would apply to PubChem-only and novel answers after a full run.

Decision: the full run (436,515 structures, about 13 h of simulation and 5 to 10 h of training, then fine-tuning every
fingerprint model of the pipeline and re-fitting the ranker on the new features) is not started. The gain is a
fingerprint-level +0.05 top-1 for pool answers measured in [M+H]+; the ranker and the fusion sit on top of it, and
v10a showed that a change of similar size in how pool candidates are ordered does not move the public score. It stays
on the list behind the work on answers that are in no candidate set.

## PubChem join (2026-10-02/03): PubChem candidates ranked by the v1 engine

Source: `reviews/pcjoin-2026-10-02.md`, `nb/embed/pc_join.py`. Flags (default off): `PC_JOIN_N` (how many of the best
PubChem-only candidates enter the v1 engine as extra candidates and are placed by the ranker), `PC_JOIN_MAX_LIB` (no
injection at or above this `lib_max`), `PC_JOIN_ORDER`, `PC_JOIN_MIN_REL`. The PubChem channel lists
`max(25, PC_JOIN_N)` structures; the fusion still sees the first 25 for the slot merge. On commit runs every smoke
molecule is joined regardless of the gate so that a bug fails the commit; on the scoring rerun any failure falls back
to the run without injection.

Local measurement in the mixed regime (380 hold-out molecules; N 50, public ranker, against today's slot merge):

| Molecule type | no forward models | ICEBERG prefix (169) |
|---|---|---|
| truth only in PubChem (has a record) | 0.080 → 0.274, +0.194 ± 0.018 (153 / 27) | +0.116 ± 0.022 |
| ... natural-product catalogue structures only | +0.107 | +0.067 |
| truth in the pool, no spectra | +0.013 ± 0.006 | −0.005 ± 0.009 (gate 0.7) |
| class 1 | −0.006 ± 0.006; −0.029 ± 0.010 on the v1 side alone | −0.006 ± 0.004 (gate 0.7) |
| with the gate `lib_max` < 0.7 | truth only in PubChem +0.163 ± 0.018 (116 / 11), class 1 on the v1 side −0.002 | +0.098 ± 0.020 |
| gate 0.7 + `RANKER='blend'` | +0.204 ± 0.019 (128 / 9) | +0.127 ± 0.021 (47 / 3) |

The class-1 cost sits in lists with `lib_max` 0.7 to 0.9 and is hidden by engine-2 after the fusion; the gate at 0.7
removes it and keeps 84% of the gain. Runtime: about +1 s per molecule on Kaggle. Conditional LB range for the gated
join with the public ranker: +0.002 / +0.010 / +0.03 (scaled by the one public probe of the PubChem list alone, 0.037);
the mixtures of the mixed regime give +0.02 to +0.04. Caveats: the truths are masked training structures, engine-2 and
ICEBERG have seen them, natural-product structures gain a third of what synthetic ones gain.

Presets: `v12a-v4b-pcjoin50-lib07` (v4b + join, one change) and `v12b-v4b-pcjoin50-blend` (v12a + `RANKER='blend'`,
gate 0.7). Commit runs pushed 2026-10-03.

## v11 result: 0.405 (2026-10-03)

v11 = v4b + `RANKER='blend'` (gate 0.7) + slots 3-6-9-12-15 + `PC_FWD_T1` 0.0 + `GL_MH_ONLY` + `ICE_SURROGATE` gap
scored **0.405** against 0.409 for v4b. Predicted 0.415 (0.403 to 0.428); the mixed regime gave about +0.01 to +0.02.
Ten submissions of this pipeline now lie between 0.390 and 0.409. Our ranker, the order-free ties (v10a 0.408) and the
small fusion changes do not move the public score; the mixed regime does not predict effects of this size (it got the
sign of v7b right, not the size of v11). v12b (join + blend) is therefore not submitted; v12a (join, public ranker,
one change against v4b) goes in at the daily reset.

## v12a result: 0.420, new best (2026-10-03)

v12a = v4b + PubChem join (`PC_JOIN_N=50`, `PC_JOIN_MAX_LIB=0.7`, public ranker) scored **0.420** against 0.409 for
v4b: the first of eleven submissions of this pipeline outside the 0.390 to 0.409 band, and the first change that acts
on answers outside the main pool. Predicted 0.415 (0.403 to 0.44); the agent's probe-scaled range was +0.002 / +0.010
/ +0.03, its central value matches. The scoring run took about 3 h 50 min (others about 3 h 10 min).

## v13a result: 0.431, new best (2026-10-03)

v13a = v12a with `PC_JOIN_N=100` (was 50) scored **0.431** against 0.420: a second step of +0.011 from the same
mechanism, so the join is now supported by two submissions (0.409 → 0.420 → 0.431). Predicted 0.423 (0.412 to 0.432).
Local paired difference N 100 − N 50 (public ranker, no gate): truth only in PubChem +0.016 ± 0.007 without forward
models and +0.033 ± 0.014 on the ICEBERG prefix; truth in the pool without spectra +0.005 ± 0.008; class 1 −0.001 to
−0.005. The LB step from 50 to 100 is as large as the step from 0 to 50, which the local sets did not predict (they
show diminishing returns): hidden answers sit deeper in the PubChem list than the local, well-documented ones.
Next: deeper lists (N 200), the gate at 0.8, and `GL_MH_ONLY` on top; commit runs pushed, nothing submitted.

## v14a result: 0.406, and the diagnosis (2026-10-03/04)

v14a = v13a with `PC_JOIN_N=200` scored **0.406** against 0.431 (N 100), 0.420 (N 50) and 0.409 (no join). Predicted
0.436; the mixed regime said +0.010 to +0.024 on PubChem-only answers and about −0.002 elsewhere.

Not a silent failure. Two full-size commit runs on the 400 visible molecules with the join forced on every molecule
(`casmi26-diag-n100`, `casmi26-diag-n200`): 0 errors and 0 join fallbacks in both, resident memory at most 10.2 GB
(N 100) and 11.8 GB (N 200), the same run time (2.8 h), ICEBERG and GLACIER complete for all covered molecules, and
MRR 1.000 on the visible molecules in both.

So the drop is an effect of the extra candidates. `reviews/next-levers-2026-10-03.md` finds the mechanism locally at
about a fifth of the size: on the v1 side 11 / 17 / 24 of 188 correct top-1s of answers in the pool are lost to injected
rows at N 50 / 100 / 200, while a truth from fingerprint rank 101 to 200 is placed at reciprocal rank 0.09 by the public
ranker (none of 13 first). Locally engine-2 repairs most of the loss after the fusion; on the hidden test it evidently
does not. **N 100 is the best known depth; the regime cannot judge how many outside candidates should enter.**

Same day, from the two finished studies (`reviews/training-plan-2026-10-03.md`, `reviews/next-levers-2026-10-03.md`):
no model is worth GPU time now (a ranker fitted on joined lists is not distinguishable from the existing blend after
the fusion; a retrieval model for the PubChem window does not beat the fingerprint score; the simulated-spectra
fine-tune would cost 15 to 20 GPU hours for a feature block worth 0.015 to 0.05 MRR before the fusion). Supported small
changes at N 100: `PC_N1=20000` (the first pass cuts the truth for 7.7% of PubChem-record molecules), an early slot or
injection for engine-2's candidates, a 5 ppm window. Not supported: deeper N, a natural-product prior in the
selection, the gate at 0.8.

## Fusion credit for joined rows (2026-10-04): tested locally, no net gain

Idea: in the engine fusion a joined PubChem row can only collect the v1 share, because engine-2 cannot list it, so a
pool decoy that both engines list overtakes a joined truth that the v1 engine ranked first. `FUSE_INJ_CREDIT` (default
0; joined rows carry pool id −2 in the base list) gives a joined row that share of the engine-2 weight at its own rank.
`scratch/inj_credit_eval.py`, public ranker, N 100, gate 0.7, no forward models, paired against credit 0:

| Credit | truth only in PubChem (325) | truth in the pool, no spectra (380) | class 1 (150) |
|---|---|---|---|
| 0.5 | +0.027 ± 0.005 (57 / 0) | −0.013 ± 0.004 (0 / 20) | +0.002 |
| 1.0 | +0.049 ± 0.008 (71 / 0) | −0.037 ± 0.007 (0 / 37) | −0.003 |
| 2.0 | +0.075 ± 0.011 (77 / 1) | −0.171 ± 0.013 (1 / 139) | −0.009 |

The engine-2 half of the fusion is what keeps joined decoys below correct pool answers; what the credit gives to
PubChem-only answers it takes from pool answers at about the same rate. Under the assumed mixtures the net is zero,
and v14a showed the hidden test punishes extra decoys harder than the regime does. Not submitted; the flag stays off.

## v14b 0.416, v14c 0.431, v15b 0.431, v15a 0.417 (2026-10-04): what moves the join and what does not

All four are single changes on v13a (0.431, N 100, join gate `lib_max` < 0.7, public ranker).

| Submission | Change | Public LB | Local regime said |
|---|---|---|---|
| v14c | GLACIER on [M+H]+ only | 0.431 | not replayable |
| v15b | `PC_N1` 5,000 → 20,000 | 0.431 | +0.017 on PubChem-only answers |
| v14b | join gate 0.7 → 0.8 | 0.416 | about +0.01 on PubChem-only answers, 0 elsewhere |
| v15a | `RANKER='blend'` (gate 0.7) | 0.417 | +0.048 / +0.030 on PubChem-only answers, +0.017 / +0.003 on pool answers |
| v14a | N 100 → 200 | 0.406 | +0.010 to +0.024 on PubChem-only answers |

The three losses share one property: more joined rows end above pool candidates (deeper list, wider gate, a ranker
that scores joined rows higher: a joined decoy tops 18% of pool-answer lists under the blend against 8% under the
public ranker). The two neutral changes do not alter how many joined rows outrank pool rows. The public ranker's
accidental penalty on joined rows (last among ties, list-relative features) is therefore not a defect to remove but
the thing that makes N 100 work. Ranker work is closed: our ranker lost with the join (0.417) and did nothing without
it (0.405 to 0.408 against 0.409).

Same day, local studies (reports in `reviews/`): engine-2 scoring the joined rows (`eng2-join`), MIST as a second
retrieval model (`mist`) and a calibration of the regime to the leaderboard (`lbcal`) are negative; a 5 ppm PubChem
window with the +2 ppm [M+H]+ offset corrected (`masscal`) is a small coverage gain; a confidence gate that joins only
when the unjoined list looks wrong (`confgate`, flag `PC_JOIN_CONF`) keeps 88 to 94% of the local gain while touching
16 to 29% of the pool-answer lists instead of 72%. v17b (`PC_JOIN_CONF=0.7`) is submitted. `STRICT` (fail the run if
any stage fell back) exists for a diagnostic resubmission of N 200.

2026-10-05: v20a (v13a + `ICE_FT`, `STRICT`) scored **0.401** on the public leaderboard, 0.030 below v13a. The run
completed, so with `STRICT` no stage fell back on the hidden test: the loss comes from the fine-tuned ICEBERG intensity
model itself (ahmedberatozer/casmi26-ice-ft), not from a failure. It also shows that v13a's stages run clean on the
hidden test. `ICE_FT` stays off; a model fine-tuned on the training spectra without a held-out check is not to be
submitted again.

v19a (`PC_JOIN_N=200`, `PC_JOIN_CONF=0.5`) scored **0.409**: the score of the pipeline without any join. N 200
without the gate was 0.406 (v14a), N 100 with the gate at 0.7 was 0.430 (v17b). Restricting the deep join to lists
that look wrong does not rescue it, so the loss at N 200 is in the lists that need the join, not in the pool-answer
lists the gate protects: candidates 101 to 200 push the answer down among the first 100. N stays at 100; depth is
closed as a lever unless the selection of the candidates improves.

v22a (v13a with the 100 joined candidates selected by the hard-negative fine-tune, `PC_MODELS='hn'`) scored **0.423**,
0.008 below v13a; the scoring run took 4 h 50 min (second channel pass). Locally the selection holds the answer in the
first 100 for 77.8% instead of 70.5% of unseen molecules and the v1 side gains +0.028 on answer-removed molecules
(`reviews/hardneg-2026-10-05.md`); the full replay with real ICEBERG / GLACIER scores (`reviews/fwd-replay-2026-10-05.md`,
finished after the submission) showed dA +0.015, dB +0.030, c2 −0.005 and a joined row on top of 8.2% instead of 6.6%
of the pool-answer lists. The leaderboard again follows the exposure number, not the answer-removed gain: every change
that raised the share of pool-answer lists topped by a joined row has lost (N 200, gate 0.8, ranker blend, now the
fine-tuned selection, whose candidates look more like measured structures and are scored higher by the ranker and the
forward models). `PC_MODELS` stays off. Rule from here on: a join variant is not submitted unless the full replay with
real forward-model scores shows the exposure on c2 / c1 at or below v13a's.

## NP-tuned FPNet in engine 2 (2026-10-05): flag added, not submitted

Source: `reviews/np-eng2-2026-10-05.md`. The teammate's np1 (0.413 on v4b 0.409) used `goooman/casmi26-fp-npx4-soup`
(`fp_single_npx4soup.pt`, Apache-2.0): it joins the per-spectrum group of engine 2's fingerprint models. Flag
`ENG_EXTRA_FPNET` (default `None`), preset `v25a-v13a-np-eng2` = v13a + the flag. Full replay with real forward scores
on the 380 mixed-regime molecules, with minus without: `c1` +0.0044 ± 0.0035, `c2` +0.0020 ± 0.0023, `dA` +0.0028 ±
0.0018, `dB` -0.0026 ± 0.0023 (none beyond two standard errors); pool-answer lists topped by a joined row 25 -> 24
(`c2`) and 6 -> 6 (`c1`); engine 2's own list +0.008 ± 0.003. Limits: engine 2's fingerprint features are NaN for 58%
of the local molecules (a spectrum without collision energy makes the logits NaN; 0% of Enveda spectra in train), and
the regime holds no timsTOF natural product. The training data of the soup's base model is undocumented: not for a
final selection until the author answers. No commit run was built.

2026-10-06: v24a (v13a with `ICE_LAM` = `GL_LAM` = 0.75) scored **0.437**, +0.006 on v13a and the new best; the scoring
run took a little over 4 h. It is the first submission since the join that gains, and the first test of the exposure
rule in the gaining direction: in the full replay it lowers the pool-answer lists topped by a joined row from 25 to 22
(answer lost first 8 to 5) with c1 +0.005 ± 0.004, c2 +0.011 ± 0.004 (22 / 5), dA +0.001, dB +0.001
(`reviews/combo-2026-10-05.md`, context rows), and on the Enveda panel c1 / c2 gain in all four arms with dB −0.004 to
−0.009 (`reviews/panel2-2026-10-05.md`). The parameter search had found the same direction as its only consistent
signal (`reviews/param-search-2026-10-05.md`). Same-day studies that did not lead to a submission: calibration of the
replay to the leaderboard (none; veto only), parameter search, joined-row verifier, their combination, the pair-tail
ranker of engine 2, an NP-tuned engine-2 FPNet of our own, mass-window pruning, the Enveda panel regime (reviews of
2026-10-05). Next on the same axis: weights 0.5 (replay: c2 +0.026, c1 +0.009, dA −0.004, dB −0.007, 19 exposed lists).

Line search on the forward-model weights (`ICE_LAM` = `GL_LAM`, everything else v13a): 1.0 → 0.431 (v13a), 0.75 →
**0.437** (v24a), 0.6 → 0.430 (v24c), 0.5 → 0.433 (v24b). The curve is not monotone on either side of 0.75, so the four
points mostly measure the noise of a single submission, about ±0.004 here; the +0.006 of v24a is at the edge of it.
0.75 stays as the best measured setting, and no further submissions go to this axis. Lesson for the next candidates:
a single-knob change needs an expected effect well above 0.005 to be read off one submission.

2026-10-06, evening: v33b scored **0.442**, +0.005 on v24a and the new best. v33b = v24a with, below `lib_max` 0.7, the
base list from the rank average of the public ranker and a LightGBM ranker fitted to the fold-safe FPNet's features on
molecules that bank has not seen (`RANKER=fs_avg`, `nb/embed/fs_pass.py`, dataset casmi26-ours-ranker-fs;
`reviews/rankbank-2026-10-06.md`, `reviews/fsranker-2026-10-06.md`). The same day closed, all without a submission:
adduct surrogates, fingerprint-bank ensembles, the DreaMS NP heads, the Enveda-180 Zenodo release as a library, a fix
of the forward stage for molecules with extra adduct spectra, the generator join (reviews of 2026-10-06), and the
teammate's fine-tuned GLACIER (0.414). What the day showed: better fingerprint models do not reach the list through
the public ranker (it is fitted to the public models' features on molecules they memorised), but a ranker fitted in the
unseen-molecule regime does. Found on the way: the public engine breaks merged-adduct ties by set order, so base lists
differ between sessions for about a quarter of the molecules (a source of the ±0.004 leaderboard noise; not fixed yet).

2026-10-07: v34a (v33b with `FWD_A_SCALE=[0,0]`: no ICEBERG / GLACIER term in the first re-rank of the base list) scored
**0.431**, 0.011 below v33b: about three public molecules, outside the noise of one submission. Locally it was the cleanest
candidate we ever had (all eight type cells positive on two sets, exposure 23 → 20, family-wise p 0.002;
`reviews/fsranker2-2026-10-07.md`). The local sets therefore understate what the forward models contribute on the hidden
test, in spite of the argument that their leak should make them look better locally; the same was already visible in
the line search (0.6 → 0.430, 0.5 → 0.433) and in both fine-tuned forward models (0.401, 0.414): the stage is far more
sensitive on the leaderboard than in any replay. Closed: weakening or removing forward-model terms. `FWD_A_SCALE` stays
off. A teammate's run with `FUSE_ALPHA` 0.3 on v24a scored 0.406 (−0.031): the engine fusion at 0.6 also stays. The
same day's studies: no ranker refit beats the production recipe and more training lists help slowly
(`fsranker2`); engine 2's ranker rows contain the Enveda panel, so panel replays are in-sample for engine 2, and
`FUSE_KRR` 1 is the one candidate left from the audit (`regime-audit`, preset v35a, not submitted); run-to-run
variation inside the notebook is 0.0003 on 400 molecules, and the public leaderboard has about 130 molecules, so one
answer moving between place 1 and 2 is 0.0038 (`determ`).

2026-10-07, afternoon and evening. Two more submissions on v33b, neither above it.
- v33a (`RANKER='fs'`: our fitted ranker alone below the gate) scored **0.434** (−0.008). With v24a (weight 0, 0.437) and
  v33b (rank average, 0.442) the axis is closed: the two rankers complement each other and the average is the point to keep.
- v40a (v33b + `FUSE_SKIP_LIB=0.97`, `POP_LIB_OFF`, `FRAG_LIB_OFF`) scored **0.442**, the same as v33b. It was submitted on
  outside evidence (two forks of our public notebook moved this way, one at 0.426 against 0.421); the local replay, run
  afterwards, showed composite −0.002 ± 0.001 (`reviews/libprotect-2026-10-07.md`). Neutral on the public leaderboard.
  From here on every candidate is replayed locally BEFORE it is submitted.
- Not submitted: v41a (v40a + `FP_BANK='ens'`). Local replay with the true `fpnet_full1` bank: v33b, v40a and v41a are
  indistinguishable; `ens` alone is about +0.001, the protection about −0.002 (`reviews/fpens-2026-10-07.md`).
Studies of the day that closed a direction: more training lists for our ranker (flat curve, `fsranker3`), a coherent
leak-free chain for engine 2 from megayak's FPNets and rows (worse; his rows carry an answer-position leak, `eng2fs`),
a local regime with nothing seen before the forward models (does not track the leaderboard: 5 of 11 signs, `uregime`),
molecular networking among the test molecules (too sparse, oracle ceiling +0.004, `testnet`), DreaMS embedding
similarity for analog search (not better than the v1 kernel, `dreamsim`). Open: FIORA (open weights, MIT, MSnLib) as a
forward model for negative-mode-only molecules (`docs/landscape/forward-models-2026-10-07.md`), not downloaded yet.

2026-10-08: more popularity loses. v44a (`POP_MU` 0.35) scored **0.432** (−0.010 on v33b) and v46c (v44a + in-group
prior below the library gate) **0.426** (−0.016). Both were replayed locally first: v44a +0.0035 ± 0.0016 on the Enveda
panel and +0.0008 on the mixed natural products; v46c +0.016 on the panel, +0.002 mixed, −0.003 on the less famous half,
pooled null p 0.0008 (`reviews/popmu-2026-10-07.md`, `popgroup-2026-10-08.md`). The leaderboard is monotone the other way
(0.25: 0.442, 0.35: 0.432, plus in-group: 0.426), each step well outside one answer (0.0038): the hidden answers are far
less famous than any local set, as the circularity check had warned (in the bottom count quartile 45 to 78% of the
prior's signal comes from the library deposit itself, `reviews/popmodel-2026-10-08.md`). Closed: strengthening the
popularity prior in any form. Open question raised by the size of the loss: whether 0.25, chosen on an earlier chain
without the join and without our ranker (0.15 → 0.25 gave +0.005 then), is now too high; to be replayed locally before
anything is proposed. Studies of the day before: fitted popularity model (its gain is one membership flag; loses in the
replay), availability / vendor signal (adds nothing over the substance count), FIORA for negative mode (at chance on
natural products), a third ranker in the average (no diversity beyond reweighting), inference of the hidden fame
profile from past scores (not identifiable).

2026-10-08, after the two popularity losses: six studies, no candidate. None was submitted.
- `poplow`: a weaker prior (`POP_MU` 0.15, preset v47a) loses locally (−0.004 ± 0.002 on both sets); it gains only when
  the answer's own fame is masked. `obscure`: restricting or reweighting the local sets to little-documented answers does
  not make them track the leaderboard better (8 and 5 of 14 signs on the full sets; no subset interval excludes zero), so
  fame is not the one variable, and v47a stays unsupported (−0.004 on every real stratum).
- `nplike`: structure-only natural-product-likeness (RDKit NP_Score, own COCONUT-against-PubChem model, leak closed) is at
  chance on pool rows and weak on joined rows; 16 replay cells, none passes. Flags `NP_MU` / `NP_JOIN_MU` stay, default off.
- `newinfo`: the data has no CCS, retention time, MS1 or batch id; row order, isotope peaks, base-peak intensity and a
  source-organism prior carry nothing; the adduct set is real chemistry but too weak (`ADD_JOIN_MU`, preset v50a, not
  recommended).
- `metafit`: a final combiner fitted in the unseen regime (606 molecules) gains locally only by widening the join
  (exposure 24 → 42 lists) or by picking constants that already lost on the leaderboard (forward weights 0.5, `POP_MU`
  0.35); without those levers +0.002 ± 0.005. The hand-set constants are not measurably wrong.
- `rankobs`: ranker variants that lean less on fame (inverse-fame weights, obscure-only training, dropped or residualised
  feature families) do not beat a reseed of the production recipe on the obscure tercile; inverse-fame weights gain only
  on answers without a PubChem record (+0.0085 ± 0.0039, four seeds) and are neutral in the full replay (preset v48a,
  dataset not uploaded).

2026-10-08, evening: three single-change probes on v33b, all below it. v35a (`FUSE_KRR` 1) **0.437**, v47a (`POP_MU` 0.15)
**0.426**, v48a (inverse-fame ranker) **0.436**. Caveat that governs the reading: Kaggle changed the scoring on 2026-10-07
(stereo stripped before the tautomer key at 21:32 UTC, one-electron fix of the hidden test's peak masses at 23:49 UTC;
`docs/landscape/update-2026-10-08.md`) and announced a rerun of all submissions that had not landed by 2026-10-09 18:00
UTC. v33b's 0.442 is from before the change; all five submissions since (0.432, 0.426, 0.437, 0.426, 0.436) are from
after it, and every one is lower, including v48a, which is neutral locally. The popularity axis is non-monotone across
the change (0.15: 0.426, 0.25: 0.442 old regime, 0.35: 0.432), which a regime offset of about −0.005 to −0.010 on v33b
explains more simply than a sharp optimum at 0.25. Until v33b has a score in the new regime, none of the five deltas is
interpretable; the next submission is v33b itself, unchanged. Other studies of the day (no candidate): the one-electron
shift moves v33b by at most one or two answers locally and needs no correction (`emass`); stereo-collapsed rows 0 of 400
(`KEY_NOSTEREO`, off); engine 2 with 4 seeds and `N_ANALOG` 250 is flat; a library-split popularity count is inert
(`popsplit`, `POP_SPLIT`, off); `FUSE_KRR` is monotone locally and moves the same lists as v34a and `FUSE_ALPHA` 0.3
(`combo2`).

2026-10-09: the new scoring regime, measured. v33b resubmitted unchanged scores **0.433** (0.442 before Kaggle's change of
2026-10-07; the announced rerun of old submissions never landed). Against that baseline the probes of 10-08 read: v35a
+0.004, v48a +0.003, v44a −0.001, v47a −0.007, v46c −0.007; one answer between place 1 and 2 is 0.004 on the public
part (about 124 molecules), so nothing there is distinguishable from v33b, and the reading "hidden answers are
obscure" drawn from v44a / v46c is withdrawn. v59a (licence fix: CC BY ChEBI / LIPID MAPS set) **0.434**, the new
reference; v54a (`FUSE_KRR` 1 + `FRAG_LAM` 0.25) **0.431**: the locally additive +0.011 does not show.
Two diagnostic submissions of v59a: first row only **0.377**, first two rows **0.413**. So on the public part 37.7% of
the answers are at rank 1, 7.2% at rank 2, ranks 3–25 carry 0.021 in total (about 10% of the molecules at the local
mean reciprocal rank of such answers), and roughly 45% of the molecules have NO answer among our 25 rows (bounds 3% to
49%). Where we list the answer at all we are right at rank 1 in about two cases of three; the loss is coverage, not
ranking. Class fit with local profiles (`reviews/budget-2026-10-10.md`, `scratch/budget/b6_mix.py`): about 44% of the
hidden answers behave like "in none of our candidate sources or never listed". Consequences: constants around the
reference are closed for good; the open work is candidate coverage for answers outside the pool and the joint
spectrum–structure model as selector (`train/joint/`, phase 1 running). Other studies of the day without a candidate:
open MS/MS spectra dataset (93% already in train, `extlib`), metric-key votes and tail fill (answer affected in 0 lists,
`keyvote`), more engine-2 representatives (flat), public 0.436 / 0.433 notebooks (nothing we lack, `pubdiff`), fewer
spectra per molecule ("low-observation" means a small sample; no second regime mismatch, `lowobs`).

2026-10-10: coverage, first leaderboard test. v62a (generated one-step analogs, five rows from position 6) **0.433** and
v62b (from position 11) **0.434**, against v59a 0.434: no answer gained on the public part, none lost. The hidden
answers that we do not list are not one biotransformation away from our best-ranked parents (the F-like end of
`reviews/gen3-2026-10-10.md`), or the five slots are too few. Same day, without a candidate: our PubChem source is
complete inside its filter and other catalogues add nothing (`coverage2`); a joint spectrum–structure model adds
+0.013 ± 0.004 to our ranker on DEV but nothing or less on Enveda spectra, gate failed (`joint1`); the public 0.440
notebook (canqiang e006 = flexonafft v80 + ICEBERG-only re-rank where [M+H]+ is missing) has nothing we lack, and
showed a hole of ours: GLACIER's scores are dropped when ICEBERG returns nothing (`FWD_GL_ALONE`, off; `canqiang-e006`).
Licences: the host cleared datasets that are non-commercial only by inheritance from train.parquet, PubChem and COCONUT
(thread 745072, 2026-10-09); open: code without a licence, training-code delivery, prvsiyan's CC BY-NC-SA sets
(`docs/competition/clean-chain-plan-2026-10-10.md`). Running: own fold-safe fingerprint nets (`clean/`), an ensemble
with the e006 pipeline.

2026-10-10, evening: three probes built on the public 0.440 notebook (canqiang e006), none above v59a (0.434).
v65c (our list fused with e006's at weight 0.3) **0.430**; v66a (our pipeline + its strong-branch promotion) **0.434**:
the promotion changed nothing, as with popularity masked locally; v66c (v66a + popularity 0.10 on joined rows)
**0.428**: the joined-row popularity term costs. All differences are below one answer at rank 1 (0.008). A fusion
scoring below both parents (0.434 and 0.440) says the two lists are not complementary on the public part, or that the
public notebook's 0.440 is itself within noise of 0.434. e006r (the public notebook unchanged, CC BY ChEBI set) was
submitted on 10-11 to measure that. Prepared, not submitted: v67a / b / c (e006's chain fed with our base list,
`reviews/e006imp-2026-10-10.md`). Own fold-safe fingerprint net and refitted ranker (`clean/`, preset v63a): level with
the third-party net on all 11 hold-out subsets and on DEV / FINAL; the natural-product weakness is not the instrument
(same structures on timsTOF and elsewhere: −0.019 ± 0.022) but isomer density among catalogue structures
(`reviews/ownfp-2026-10-10.md`).

2026-10-11: e006r, the public e006 notebook rerun unchanged with the CC BY ChEBI set, scores **0.443** (its page: 0.440;
v59a 0.434). It is the baseline from here on (`submissions/e006r-0.443/`). Submitted on top of it the same day: v67a
(its chain fed with our base list), v67b (plus the final promotion), and the two halves of v67a, v67d (join only) and
v67e (rank average only), if their commit runs pass.

2026-10-12: the v67 line failed. v67a **0.411**, v67b **0.410**, v67d (join only) **0.398**, v67e (rank average only)
**0.411**, against e006r 0.443: four to six answers lost each. v67e differs from e006r only below the library gate and
by a rank average that gained in our own chain, so a real effect of this size is implausible; the scores match what
our base list scores WITHOUT forward models (the stand-in table the stage writes before e006's chain runs). Working
hypothesis: on the hidden set the e006 stage fails or runs out of time and the notebook submits the stand-in; the
commit runs could not show it because all 12 visible molecules are library hits. Not verified: hidden-run logs are
not available. Lesson: a path that the commit run cannot exercise must be run at full size (validation mode on
Kaggle) before it is submitted; four submissions went on one untested path.

2026-10-13: five single-switch patches of e006r (0.443), all in its own chain on its own lists: window 80 **0.443**,
library shield **0.443**, promoted row kept first **0.443**, joint ICEBERG + GLACIER **0.440**, joint + shield **0.440**.
Three change nothing on the public part; the joint re-rank costs 0.003 (less than one swap between rank 1 and 2), the
sign of the public pair (0.438 against 0.440) and the opposite of the local replay (+0.005 to +0.007). The promotion
being neutral here as in v66a says the hidden PubChem answers it would promote are already first. Re-ranking inside
the public chain is closed. Same days: the v67 loss is real, not a silent fallback (full-size validation on Kaggle,
`reviews/diag67-2026-10-12.md`); the metric has no tail effect (`tailfx`); GNPS-NIST14-MATCHES is allowed by the host
by name but 1,498 of its 1,508 structures are already in train (`docs/competition/gnps-nist14-2026-10-12.md`); a
learned fingerprint-conditioned generator fails its gate even with true fingerprints (top-25 10.6% / 0% / 4.0% against
the rule-based 53.1% / 4.5% / 43.0%, `reviews/fpgen-2026-10-12.md`).

## R0a result: 0.445 (2026-11-06)

R0a (`ilkeryasin8/casmi26-r0a` v1, submission 58040186) scored **0.445** against 0.479 for the MIDX chain it rebuilds
(`r0/README.md`). The estimate before the score was 0.476 (band 0.470-0.481, 5% below 0.465); it was wrong because it
leaned on the 12 visible molecules, which are all library hits, while the lib75 probe (0.131) says about 0.35 of MIDX's
score comes from lists without a good library match, the part the four differences touch: external spectra dropped (E),
growth supplement neutralised (G), NIST-free source mask (M), our engine-2 tables and rows (T). For comparison, MIDX with
rank 1 only scores 0.440. Scoring took about 4 h 20 min. The cause is not attributed yet. Not verified: whether a stage
fell back on the hidden set (hidden-run logs are not available). The lesson of 2026-10-12 applies again: a path the
commit run cannot exercise was submitted without a full-size validation.

## Full-size validation of R0a, and what it clears (2026-11-06)

The builder now has a validation mode (`r0/README.md`: `--validation mix`, control `--variant public-engine2`). Two
private Kaggle runs on the same 400 held-out molecules built from train.parquet in the kernel (250 NP panel + 150
enveda-180, half with their structures purged from the libraries): arm A = R0a, arm B = R0a with the public engine-2
tables and rows. About 4 h each on a T4.

- Stage health at 400 molecules: no stage skipped, fell back or timed out in either arm; engine-2 lists 400/400,
  PubChem lists 396/400 (the 4 empty ones are small molecules, the same in both arms), neural 400/400, parallax and
  the MIDX layer applied, 0 null collision energies.
- Our engine-2 tables and rows inside the full chain: final MRR@25 A - B = **+0.0029 [-0.0067, +0.0119]** (paired
  bootstrap, 2,000 resamples). Rank 1 differs in 16 of 400 lists: A right 7, B right 5, neither 4; 14 of the 16 first
  appear at the two-engine fusion, none at the merge or the MIDX layer. The engine-2 lists themselves differ in 396 of
  400 and agree on their leader in 82 %, so the chain damps engine 2 strongly.
- Reading: a loss of 0.02-0.03 from the engine-2 rebuild is outside this interval. The 0.034 of R0a is therefore not
  explained by anything this run can see.
- What it cannot see: validation answers are train structures, so the PubChem channel never lists them (MRR 0.000 on
  its own lists in both arms). The NIST-free mask, the growth supplement and the external spectra are not measured;
  the mask's effect on the promotion gate (`pop_top >= 5`) is the largest unmeasured item. Validations of this kind
  have had the LB sign wrong before (v67a). Report: `data/r0/kernel-out/val/VAL_COMPARE.md` (not in git).

## Why our rank_train differs from the public one, and the decision to keep n200 (2026-11-06)

The stability study (`scratch/r0/tstab/REPORT.md`, not in git) found that our engine-2 row file #21 is a different row
distribution of equal quality: fits on it disagree with fits on the public file by 4.1 pp (c1) and 6.8 pp (c2) more
than two refits of the same file disagree. Diagnosis (`r0/eng2/README.md`; scripts in `scratch/r0/rows21/`):

- Pool: the public file was built on train ∪ COCONUT, 80-1400 Da. With that mask our group sizes match the public ones
  in 85 % of the 250 aligned groups. It closes `log_ncand` but not the decisions.
- Molecules: part A is the same 250 structures in the same order; part B is a different draw of 569 (169 of the public
  groups identified, 80 in our B, 89 in our evaluation set). The overlap does not explain the disagreement.
- Class 1 in part B: the public rows hide the whole query library, ours hid the truth's spectra only.
  `--class1-lib` reproduces the signature and most of the B-c1 feature gap.
- Analog count: public 80, run time 200.
- Analog and library index: the public channels match a precursor-mass index without the timsTOF preference (top
  similarity exact in 93 %) and not the frozen run-time index (76 %). The run-time engine cannot produce them.
- Fingerprint logits: the public column 17 is about 1.2 times ours on matched groups; its producer is not in the
  published code.

So the public file carries a train/serve skew that ours does not have. Five variants built from the diagnosis, gates of
the stability study, 10 x 10 bootstrap fits on the 600 held-out molecules, control = public #21 + #22:

| #21 | G1 MRR vs public [95 % CI] | G2 leader agreement c1 / c2 | G3 excess c1 / c2 | G4 wins-losses c1, c2 |
|---|---|---|---|---|
| n200 (default) | +0.0065 [-0.0029, +0.0172] | 0.860 / 0.768 | +0.041 / +0.068 | 23-18, 33-34 |
| n80 | +0.0018 [-0.0076, +0.0123] | 0.852 / 0.767 | +0.044 / +0.071 | 21-20, 28-35 |
| n200_lp (legacy pool) | +0.0094 [-0.0007, +0.0206] | 0.850 / 0.768 | +0.050 / +0.076 | 27-20, 37-31 |
| n80_lp | +0.0003 [-0.0098, +0.0117] | 0.845 / 0.763 | +0.048 / +0.076 | 24-25, 32-35 |
| n200_lpq_c1lib | +0.0017 [-0.0082, +0.0123] | 0.863 / 0.783 | +0.039 / +0.063 | 22-22, 30-33 |
| n80_lpq_c1lib | +0.0002 [-0.0094, +0.0112] | 0.867 / 0.780 | +0.038 / +0.063 | 21-22, 28-35 |

Every variant passes G1 and G4; none passes G3 (upper bound <= 0.020) and only `n80_lpq_c1lib` reaches the G2 line, on
c1 alone. Matching the public construction where the run-time engine can does not move the decisions.

Decision: keep n200 as the default. No emulation of the older index or of the unknown logit producer: it would build
the public skew into a chain whose rows are consistent with what the engine sees at run time, to chase agreement with a
file, with no gain in quality. G2 and G3 stay as diagnostics and stop being acceptance gates for engine-2 rows. The
acceptance evidence is G1, G4 and the paired comparison inside the full chain (A - B = +0.0029 [-0.0067, +0.0119],
section above).

Not verified: 400 of the 569 public B groups and their selection rule; the hidden test. The fingerprint columns of the
row build are not bit-identical between runs (6,776 cells in columns 15, 17, 18, at most 5e-4 on column 17), so the
dataset is reproducible to its pinned sha256 as an artifact, not by a rebuild.

## The PubChem channel at full size and the source mask at the promotion gate (2026-11-06)

Third private validation run, `ilkeryasin8/casmi26-r0a-pc-val` v1 (`--validation mix --val-pool-purge`, notebook sha256
`285c65fd…`, 4 h 20 min on a T4): the same 400 molecules, with the 200 purged answers also removed from the engine
pools, the channel's pool exclusion, `best_pool_fz` and the MIDX pool popularity, so that only the PubChem channel can
supply them. Not submitted.

- Health: guard strict with 0 violations; no stage skipped, fell back or timed out; neural 400/400; ICEBERG and GLACIER
  with 0 failed predictions. Merge: untouched 40, gentle 312, aggressive 44, no channel list 4, promoted 125.
- The 200 emulated answers: no channel list 3, truth outside the channel's 25: 3, untouched 9, truth promoted to rank 1:
  88 (60 by `rel > 150`, 28 by `S > 6 and pop >= 5`), another structure promoted 23, slotted 77. Final MRR of promoted
  truths 0.698 (top-1 0.545: the fusion and later layers take rank 1 from 40 of the 88), of slotted truths 0.224.
- Leakage: the fingerprint networks trained on these structures, so the truth is at channel rank 1 for 166 of the 194
  listed answers. Counts of leading and promoted truths are inflated.

Replay of the channel order and gate for the 194 listed answers under the two masks (`scratch/r0/val/replay_gate.py`,
not in git; modelled, the truth's bit is imposed: 1 with the public mask, 0 with ours, a change of 0.5 in `pop` and
0.075 in `S`; rivals keep their real bits, 80 of 4,850 have the public bit only). The replay of the measured world
reproduces the kernel's promotion decision for 182 of 185 molecules.

| Truth's fingerprint score | Truth leads, public / own mask | Truth promoted | Molecules that flip | Loss per NIST-only answer (RR) |
|---|---|---|---|---|
| as measured (leaky) | 170 / 163 | 91 / 84 | 20 | 0.0203 |
| lowered until it leads in about 75 % | 149 / 145 | 65 / 61 | 30 | 0.0204 |
| about 50 % | 101 / 97 | 13 / 13 | 32 | 0.0017 |
| about 30 % | 62 / 59 | 7 / 7 | 43 | 0.0057 |

Every flip sits at a threshold edge (`S` within 0.075 of 6, or a runner-up within 0.075). On the leaderboard the effect
is share of channel-supplied answers x share of those deposited by NIST only x loss: at a channel share of 0.485 (set
by the design of this run, not observed) it is -0.0098 if every such answer is NIST-only and -0.0025 at a quarter, and
below -0.003 in the two weaker-truth rows. The growth supplement was not scored: 183 growth rows fall in 90 answer
windows, none is an answer, and they exist only as rivals in the public chain, so leaving them out cannot cost us.

Where the 0.034 stands after the three runs and the two studies:

| Difference from MIDX | Evidence | Share |
|---|---|---|
| Engine-2 tables and rows | measured, full chain, 400 molecules | +0.003 [-0.007, +0.012] |
| Source mask | modelled replay on measured channel lists | -0.001 to -0.005, at most -0.010 |
| External spectra | author's own test (0 of 32 answers changed); 1 of 12 visible lists, at rank 15 | about 0 |
| Growth supplement | rivals only, vendor bulk | 0 or in our favour |

About 0.025 to 0.03 is not attributed to any single difference. What the runs do show is how many lists change: rank 1
moves in 16 of 400 pool-world lists from the engine-2 rebuild and 20 of 194 channel-supplied answers flip under the
mask, each near a tie. A loss of four or five leaders among that many re-drawn near-ties on a 132-molecule split that
the public chain was tuned on needs no failure; it cannot be told apart offline from a hidden-only effect. Not
verified: the hidden run's logs, the channel and NIST-only shares on the hidden set, rivals beyond the listed 25.
Reports: `data/r0/kernel-out/val/PC_REPLAY.md`, `PC_DESIGN.md` (not in git).

## Augmented MIST as a second fingerprint opinion (2026-11-06): closed, it only knows structures it has seen

Question from `docs/landscape/update-2026-11-06.md`: the MIST checkpoint trained with 78 M GLACIER-simulated spectra
(`mist_msg_aug.ckpt`, Zenodo 23303289, MIT, MassSpecGym plus simulated spectra, no NIST; code coleygroup/MIST at
`48e339b`; loaded with `weights_only=True`) scores 40.3 % hit@1 on the corrected MassSpecGym benchmark against 9.6 %
for the checkpoint our study of 10-04 used. Measured locally against the fold-safe FPNet (`fpnet_fold0.pt`, which saw
neither fold 0 nor the natural-product panel; its published numbers reproduce exactly: hold MRR 0.7892, np 0.5060,
np timsTOF top-1 0.347 / MRR 0.527). Same pool windows; MIST gets one input per distinct candidate formula; the
combination is an equal-weight sum of per-query z-scores. Rule fixed before the run: integrate only if the combination
beats FPNet on the panel with a 95 % lower bound above 0 and is not worse on the fold-0 hold-out by more than 0.005.

| Set | n (MIST-supported) | FPNet MRR@25 | MIST alone (supported) | Combination minus FPNet [95 % CI] |
|---|---|---|---|---|
| np panel | 499 (284) | 0.506 | 0.839 | +0.154 [+0.129, +0.178] |
| fold-0 hold-out | 3,000 (1,949) | 0.789 | 0.532 | **-0.0126 [-0.0212, -0.0045]** |
| hold-out, structure has spectra from MassSpecGym's source libraries in train | 624 | 0.776 | 0.694 | +0.044 [+0.022, +0.067] |
| hold-out, no such spectra | 1,325 | 0.850 | 0.455 | -0.049 [-0.066, -0.034] |

The rule fails on the hold-out. The gain on the panel is leakage in MIST's favour: every MIST-supported panel
structure has spectra in train from the libraries MassSpecGym is built from (the 10-04 study found 205 of 212 panel
structures in MassSpecGym), so MIST has seen those structures and the fold-safe FPNet has not. Where neither has seen
the structure, MIST reaches top-1 0.331 against 0.749. With the true formula (an upper bound the test does not offer)
the hold-out combination is +0.003 [-0.005, +0.011] and still negative on unseen structures. MIST covers [M+H]+ and
[M+Na]+ only and no negative mode. Cost would have been small (0.08 s per query on CPU). No code committed; scripts and
outputs in `scratch/r0/mistaug/` (not in git).

Not verified: the seen / unseen split is a proxy from train's library sources, not MassSpecGym's own structure list;
exact equivalence of the peak-subformula preprocessing with MassSpecGym's precomputed inputs; MIST inside
PubChem-sized windows (about 52 formulas per query against 5 to 6 here, where formula mismatch would cost more).

## Own external reference library from MassBank, GNPS and MSnLib (2026-11-06): built and measured, not integrated

Replaces audit #14 (dropped for lack of a published harmonisation script) with `r0/xlib/` (fetch, policy, build,
measure; rule fixed in `r0/xlib/README.md` and committed before the full run). Sources: MassBank-data 2026.03, the
GNPS2 per-library JSON export (59 community libraries; propagated, imported, aggregated, NIST14-matches, SCIEX, MSnLib
copy, Dereplicator and MassQL libraries dropped by name), MSnLib Zenodo 21105617 (2026-07-01). 914,111 records read,
**593,041 spectra / 78,066 structures kept, 1,163 structures not in train** (962 GNPS, 821 of them multiplexed-synthesis
alkylamine amides; 152 MassBank; 74 MSnLib); 941 of the 1,163 are in none of the engine-1 pool, COCONUT or
PubChemLite tables (the PubChem tier was not checked).

Queries: 814,480 Enveda timsTOF spectra of 179,943 train molecules; train is never searched. Greedy cosine 0.01 Da,
same adduct, structure mass within 10 ppm + 1 mDa.

| | n | Result |
|---|---|---|
| NP-panel structures in the library | 250 | 244 (97.6 %) |
| `enveda-180` structures in the library | 182,941 | 2,285 (1.25 %) |
| other train sources' structures in the library | 93,543 | 76,900 (82 %) |
| structures only Enveda's sources hold, in the library | 180,652 | 3 |
| in-library molecules, top-1 correct with no threshold | 2,499 | 93.8 % (panel 86.9 %) |
| **primary threshold (cos >= 0.87, >= 6 peaks)**: false promotion, not-in-library | 177,444 | 0.94 % |
| ... true hits, in-library | 2,499 | 78.1 % (panel 75.8 %) |
| ... wrong promotions, in-library | 2,499 | 1.2 % (panel 5.7 %) |
| ... false promotion, own structure removed | 2,499 | 3.7 % (**panel 20.5 %**) |
| secondary threshold (cos >= 0.96, >= 8 peaks): true hits / own-structure-removed false | 2,499 | 43.4 % / 0.88 % (panel 52.9 % / 7.8 %) |
| promotions of a structure outside train at the primary threshold | 177,444 + 2,499 | 1 + 1 |

Reading: the library is mostly the data train was built from. The 1 % threshold is set by `enveda-180`'s synthetic
chemistry; on natural products with their own structure removed it promotes an isomer or analog for one molecule in
five, so the stricter threshold is the one to use on NP-like queries. No train molecule can measure the true-hit rate on
the 1,163 new structures (none is in train by definition); the in-library rate is a proxy from Orbitrap-heavy
references (spectrum-level top-1 96 % with an Orbitrap / FT reference, 85 % with QTOF).

Integration (decision open): the frozen cell-36 hook only takes train structures (rows without a train sid are
skipped) and only rescores pool candidates, so none of the 1,163 can reach a list through it; it also needs re-pinned
sha256s and counts, and uses entropy similarity rather than cosine. Recommended: a separate last step that puts a
library structure outside train at rank 1 when its match clears the threshold and the list has no train-library match
above the chain's own gate. Not verified: the hidden test's share of these 1,163 structures; any run of the chain.

## Decision on the external library (2026-11-06, written before the integration): a promotion step behind a switch

The deciding numbers above were checked against `measure/MEASURE.json` (chosen 0.87 / 6: true 0.7807, false 0.0094;
leave-own-out NP panel 0.2049; secondary 0.96 / 8: true 0.4338, false 0.0088; new-only promotions 1 + 1).

**Mechanism.** A last step after the final list, switch `xlib_promote` (`off` in r0a and r0b; `strict` = cosine >= 0.96
with >= 8 matched peaks; `primary` = 0.87 / 6, information only). At run time the step takes the library structures
whose metric key is not among the run's train structures, searches them with the measurement rule (same adduct, mass
within 10 ppm + 1 mDa, greedy cosine 0.01 Da on the cleaned peaks), and moves the best structure to rank 1 of the
molecule when its score clears the threshold and the chain's own train-library match of that molecule is below the
chain's gate (0.87). Nothing else in the list changes; rank 26 drops. The library ships whole, with its licence column,
so the step's "outside train" set is computed from the run's train copy and not from a slice made here.

**Why it should help on the hidden set.** Class-1 hidden molecules are in public spectral libraries. If their
structures were held out of train, they are exactly the library structures outside train, and nothing in the chain can
list them through the frozen hook (train sids only, pool candidates only). Expected size on the board: within one
molecule (the public step claims +0.004 for the same idea), so the step is **not proposed for the board alone**; it rides
with the next version that passes gate item 3 on its own.

**Measurement fixed now.** (1) Offline replay on the two R0a validation runs already on disk (`r0a-val`, `r0a-pc-val`;
no GPU): the 200 purged answers are absent from the train copy, so they emulate held-out class-1 molecules (244 of the
250 panel structures are in the library); the 200 kept answers are train structures, so any promotion on them is wrong.
Reported per run and threshold: paired MRR@25 gain with its 95 % interval, promotions right / wrong, rank-1 changes.
Reading rule: the gain is an upper bound (the host calls the hidden molecules novel; their share in the library is
unknown); the step is adopted at `strict` if wrong promotions on kept molecules are at most 1 % in both runs and the
gain's lower bound is above 0 in at least one. `primary` is recorded, not adopted, unless a later written decision says
so. (2) Kaggle: a private dataset pinned by sha256, guard with 0 violations, byte-for-byte rebuild, smoke on the
visible molecules once a GPU slot is free. Not measurable here: the share of hidden structures among the 1,163.

**Result (2026-11-06, replay; added after the text above, which is unchanged).** `r0/xlib/replay.py`, numbers in
`data/r0/xlib/replay/REPLAY.json` (not in git). The step's code (`r0/xlib/promote.py`) is the one the notebook cell
runs; the chain's lib match is its own value (max `library_max` per molecule, the MIDX layer's `LIB_MAX`); the train
copy was rebuilt from `val_set.py` and matched the runs' labels, counts, ids and test spectra. Purged answers in the
library: 123 / 200 (61.5 %), all searchable; the 35 kept `enveda-180` molecules whose train rows all became test spectra
are not train structures in the run (none of them is in the library).

| Run | Mode | Promotions (right / wrong) | Wrong on kept | Rank-1 wins / losses | MRR@25 | Gain [95 % CI] |
|---|---|---|---|---|---|---|
| `r0a-val` | strict | 52 (52 / 0) | 0 / 200 | 8 / 0 | 0.8832 -> 0.8941 | +0.0108 [+0.0037, +0.0187] |
| `r0a-pc-val` | strict | 52 (52 / 0) | 0 / 200 | 40 / 0 | 0.6725 -> 0.7494 | +0.0769 [+0.0552, +0.1006] |
| `r0a-val` | primary | 91 (91 / 0) | 0 / 200 | 16 / 0 | 0.8832 -> 0.9041 | +0.0208 [+0.0112, +0.0312] |
| `r0a-pc-val` | primary | 91 (91 / 0) | 0 / 200 | 72 / 0 | 0.6725 -> 0.8136 | +0.1411 [+0.1111, +0.1735] |

Rule applied literally: wrong promotions on kept molecules <= 1 % in both runs PASS (0 %, 0 %); lower bound above 0 in
at least one run PASS (+0.0037, +0.0552): **`strict` is adopted as the step's setting**; `primary` is recorded only.
Defaults stay `off` (r0a, r0b): the step rides with the next version that passes gate item 3. The gains are an upper
bound (every in-library purged answer is searchable; the hidden share among the 1,163 is unknown). Built and pinned:
switch `xlib_promote`, cell after base cell 15, private dataset `ilkeryasin8/casmi26-r0-xlib` version 1
(`xlib_compact.parquet` sha256 `1726e25f6ff2a681f4b856aefdaa24953d177e08ad20e4117cbbf86159324772`), guard dry run with
`strict` ok, 0 violations; `off` builds byte-identical. Not done: any Kaggle run with the step (no kernel pushed).

## R0b FPNets fold0 and A: own retrains accepted as equal to the public weights (2026-11-08)

Trained on Kaggle T4 with the authors' trainers (`kaggle_jobs/e1_nets/`; A in fp16 instead of the published bf16, recorded).
Paired against the public weights on the trainers' own held-out queries, RR@25 ours - public: fold0 +0.0002
[-0.0066, +0.0077] (n 3,499), A +0.0006 [-0.0039, +0.0050] (n 6,564); no stratum clearly worse (worst: np -0.005 with an
interval through 0 in both). Both pass the rule fixed in `accept_job.py`. They are replacements of equal quality, not
levers: by the gate they ride with a gaining version. B and full1 are training; the #9 ranker waits for all four.

## R0b FPNets B and full1 accepted; own scorers: s16 fails, s80 is a lever candidate (2026-11-09)

FPNets: b -0.0023 [-0.0078, +0.0033], full1 -0.0044 [-0.0088, +0.0001] (in-sample, accepted through its twin a); all four
own nets are now equal-quality replacements (`kaggle_jobs/e1_nets/README.md`). Scorers (`kaggle_jobs/scorer/README.md`):
s16 (published 16-epoch recipe, own seed) mean -0.0011 but two strata clearly worse (mass >= 500, no same-formula
decoys): FAIL, the public #3 stays. s80 (the public chain's 80-epoch recipe, patience 4, stopped at epoch 48): +0.146
[+0.142, +0.150] over the public holdout twin on all 27,383 held-out identities, every stratum positive; the public
chain's blend (0.5 z public + 0.5 z ours on ranks 2-25) gives +0.036 [+0.035, +0.037] on the same artificial 256-candidate
sets. Decision: s80 enters the chain behind a switch in two forms, replacement of #3 and the blend, and goes through the
full-size validation pair against R0a under the gate; the acceptance numbers are not a chain or board estimate.

**Pre-registered before the validation runs (2026-11-09).** Mechanism: the public #3 scorer is undertrained (16 epochs;
its own holdout twin scores 0.480 on the trainer's held-out identities) and s80 ranks those identities 0.146 higher, so
the neural term of the chain's ranking should tell the true structure from same-formula decoys better. Expected on the
hidden set: a gain, but much smaller than 0.146, because the scorer is one term among several (engine fusion,
consensus with the baseline order, fragment check, documentation prior) and the chain's constants were set on the
public scorer's scale; `blend-s80` keeps that scale, `s80` does not (its `neural_cos` / `neural_fp` meet the fragment
check's absolute margins). Gate applied to each form separately, paired against R0a on the same 400 molecules
(`r0/README.md`, "Validation pair of the scorer switch"): item 3, final MRR@25 with a 95 % lower bound above 0 in one
of the two runs (`--validation mix`, `--val-pool-purge`) and a mean not below -0.005 in the other; item 4, rank-1 wins
not fewer than losses in both runs; items 1 and 2 as always. The form with the better paired result is kept only if it
also passes the gate; otherwise the pre-stated preference is `blend-s80` (scale-preserving), which like any version is
proposed only if it passes. What the runs cannot measure: the board, and the hidden
set's class mix (the validation answers are train structures that both scorers' final refits have seen).

### Result of the first run of the pair: `blend-s80`, `--validation mix` (2026-11-09, kernel `casmi26-r0a-bs80-val` v1)

Every stage healthy (notebook 15,266 s; the two s80 scoring stages 304 s + 215 s; 400 of 400 molecules blended, the
public leader raised over the blend in 138 of them). Paired against `r0a-val` on the same 400 molecules
(`data/r0/kernel-out/val/compare_r0a-bs80-val_minus_r0a-val.json`):

| List | blend - R0a, MRR@25 | 95 % interval | better / worse |
|---|---|---|---|
| V2 (neural rerank) | +0.0023 | [+0.0004, +0.0044] | 7 / 1 |
| CUSTOM (consensus, the submitted candidate before MIDX) | +0.0033 | [+0.0009, +0.0059] | 11 / 3 |
| pre-MIDX | +0.0019 | [-0.0017, +0.0052] | 10 / 3 |
| **final** | **+0.0013** | **[-0.0025, +0.0051]** | 9 / 4 |

Rank-1: 2 changes, 1 win, 0 losses. Engine-2 and merge lists identical (the scorer sits after them). Gate reading: item 4
passes; item 3 is not met by this run (lower bound below 0; mean above -0.005, so it can serve as "the other run"), the
pair is decided by `casmi26-r0a-bs80-pc-val` after the quota resets on 2026-11-14. The blend's gain is real at the
neural and consensus lists and shrinks to +0.001 at the final list, where the MIDX layer already recovers most of the
same molecules by other means; this matches the public chain's +0.001. Not measured here: the replacement form (`s80`),
the purge world, and anything on the board.

### Results of the remaining three runs of the pair and the gate verdict (2026-11-14/15)

Pushed 2026-11-14 08:03-12:38 UTC after the Saturday quota reset; all three COMPLETE, every stage healthy, 400 of 400
molecules, no fallback, no failed prediction, rdkit 2026.03.3 ok, `answers_without_key` 0:
`casmi26-r0a-s80-val` v1 (`s80`, mix; notebook 14,538.6 s), `casmi26-r0a-s80-pc-val` v1 (`s80`, purge; 14,541.5 s),
`casmi26-r0a-bs80-pc-val` v1 (`blend-s80`, purge; 15,252.8 s, the two s80 scoring stages 290.5 s + 210.4 s). Paired
against R0a on the same 400 molecules (`r0a-val` for mix, `r0a-pc-val` for purge;
`data/r0/kernel-out/val/compare_<K>_minus_<R>.json`). In all four runs the `frozen_0465`, merge and engine-2 lists are
identical to R0a (0 lists differ), as expected: the switch only touches the neural term.

| Form | Run | List | new - R0a, MRR@25 | 95 % interval | better / worse |
|---|---|---|---|---|---|
| `blend-s80` | mix (2026-11-09) | V2 (neural rerank) | +0.0023 | [+0.0004, +0.0044] | 7 / 1 |
| | | CUSTOM | +0.0033 | [+0.0009, +0.0059] | 11 / 3 |
| | | pre-MIDX | +0.0019 | [-0.0017, +0.0052] | 10 / 3 |
| | | **final** | **+0.0013** | **[-0.0025, +0.0051]** | 9 / 4 |
| `blend-s80` | purge | V2 (neural rerank) | +0.0017 | [-0.0014, +0.0048] | 27 / 20 |
| | | CUSTOM | +0.0032 | [-0.0011, +0.0074] | 40 / 22 |
| | | pre-MIDX | +0.0035 | [-0.0016, +0.0085] | 30 / 19 |
| | | **final** | **+0.0033** | **[-0.0018, +0.0086]** | 41 / 28 |
| `s80` | mix | V2 (neural rerank) | +0.0024 | [-0.0012, +0.0060] | 17 / 10 |
| | | CUSTOM | +0.0039 | [-0.0003, +0.0081] | 22 / 10 |
| | | pre-MIDX | +0.0012 | [-0.0054, +0.0079] | 22 / 17 |
| | | **final** | **+0.0018** | **[-0.0050, +0.0083]** | 19 / 13 |
| `s80` | purge | V2 (neural rerank) | +0.0011 | [-0.0041, +0.0067] | 42 / 45 |
| | | CUSTOM | +0.0027 | [-0.0039, +0.0093] | 48 / 41 |
| | | pre-MIDX | +0.0037 | [-0.0045, +0.0125] | 46 / 47 |
| | | **final** | **+0.0026** | **[-0.0055, +0.0111]** | 54 / 51 |

Rank-1 (`rank1`, A = new run; wins = A right B wrong, losses = B right A wrong; every change first appears at
pre-MIDX or V1):

| Form | Run | changed | wins | losses | neither | wins / losses (molecules) |
|---|---|---|---|---|---|---|
| `blend-s80` | mix | 2 | 0 | 1 | 1 | - / `m_480c54` |
| `blend-s80` | purge | 4 | 1 | 1 | 2 | `m_e5c4f3` / `m_480c54` |
| `s80` | mix | 12 | 2 | 3 | 7 | `m_2bf22b`, `m_a092c4` / `m_480c54`, `m_c93f9c`, `m_feafc8` |
| `s80` | purge | 15 | 3 | 2 | 10 | `m_6d7113`, `m_a092c4`, `m_e5c4f3` / `m_480c54`, `m_c93f9c` |

Correction (2026-11-15): this section first recorded 0 changes (0 / 0) for `blend-s80` purge, `s80` mix and `s80`
purge. `r0/val_compare.py` had been run under an interpreter without RDKit, so `metric_key` returned None for every
SMILES and no rank-1 change was counted; commit `efe9f4c` takes wins and losses from `val_ranks.csv` (the in-kernel
rank table) and the list-based count under the repo's `.venv` RDKit 2026.03.3 agrees exactly. The table above is the
corrected count; the paired MRR@25 numbers were not affected. The 2026-11-09 entry above reads the `blend-s80` mix
run's rank-1 the other way round ("1 win, 0 losses"); the json says `A_right_B_wrong` 0, `B_right_A_wrong` 1,
`ids_B_gain` `["m_480c54"]`, so item 4 did not pass in that run. Strata of the `blend-s80` purge
final: enveda180 +0.0104 [+0.0011, +0.0211] (10 / 5), purged +0.0058 [-0.0021, +0.0148], np_panel -0.0010
[-0.0072, +0.0045], kept +0.0008; the one stratum with a lower bound above 0 is not the gate's quantity.

Verdict, applied exactly as pre-registered:

- **Gate item 3** (final MRR@25, 95 % lower bound above 0 in one run and mean >= -0.005 in the other): **fails for both
  forms**. `blend-s80` lower bounds -0.0025 (mix) and -0.0018 (purge); `s80` -0.0050 (mix) and -0.0055 (purge). All
  four means are positive (+0.0013 to +0.0033) but none is distinguishable from zero on 400 molecules.
- **Gate item 4** (rank-1 wins not fewer than losses in both runs): `blend-s80` **fails** in the mix run (0 wins, 1
  loss, `m_480c54`) and passes in purge (1 / 1); `s80` **fails** in the mix run (2 wins, 3 losses) and passes in purge
  (3 / 2).
- Neither form is proposed for a submission. `s80` does **not** qualify under the equal-quality-replacement clause
  (`r0/README.md`, "Gate before a submission is proposed"): it is an own retrain replacing the public #3 scorer, its
  acceptance test passed on 2026-11-10 and its means +0.0018 and +0.0026 are above -0.005 in both runs, but the clause
  also needs item 4 in both runs and the mix run has 2 wins against 3 losses. `blend-s80` is not a replacement (it
  keeps the public scorer) and does not qualify either. Both forms remain not proposed. (Before the correction above
  this bullet said that `s80` qualified, on rank-1 counts of 0 / 0.)
- The pre-stated preference for `blend-s80` does not apply, because it did not pass.
- What the runs cannot measure: the board, and the hidden set's class mix (the validation answers are train structures
  that both scorers' final refits have seen).

Consequence (next step): the candidate version for a full-size pair is r0b with `scorer=s80` and `xlib_promote=strict`
(`xlib strict` passed item 3 on replay: mix +0.0108 [+0.0037, +0.0187], purge +0.0769 [+0.0552, +0.1006], section
"Decision on the external library" above). Its own mix and purge runs are being built and pushed by the main session on
2026-11-15 as kernels `casmi26-r0b-s80x-val` and `casmi26-r0b-s80x-pc-val`; no result yet. (This paragraph was written
on the uncorrected rank-1 counts, which let `s80` ride; the pair was run with `s80` as built, and the next section
records the result and how `s80` is read inside the version.)

## Candidate version r0b + scorer=s80 + xlib_promote=strict: full-size pair against R0a, gate PASS (2026-11-15)

Kernels `ilkeryasin8/casmi26-r0b-s80x-val` v1 (mix) and `ilkeryasin8/casmi26-r0b-s80x-pc-val` v1 (purge), built at
commit `5a46beb`; 14 datasets (`sanpier/casmi-spectrum-model-v1` out, `casmi26-r0-scorer-s80` and `casmi26-r0-xlib`
in). Strict dry run: ok, 15 mounts, 89 artifacts (34 ours), 0 forbidden hits, 0 violations. Pushed 2026-11-14 21:04 UTC,
both COMPLETE by 01:37 UTC.

```bash
V="--validation mix --val-n 400 --val-seed 0 --val-max-spec 4"
python solutions/fusion-v4n/r0/build_r0.py --preset r0b --strict --switch scorer=s80 --switch xlib_promote=strict $V --out data/r0/upload/kernel-r0b-s80x-val --slug ilkeryasin8/casmi26-r0b-s80x-val
python solutions/fusion-v4n/r0/build_r0.py --preset r0b --strict --switch scorer=s80 --switch xlib_promote=strict $V --val-pool-purge --out data/r0/upload/kernel-r0b-s80x-pc-val --slug ilkeryasin8/casmi26-r0b-s80x-pc-val
```

**Health (gate item 2).** Every stage ok / done in both runs, no fallback, no failed prediction; 400 of 400 engine-2,
merge, frozen and final lists; PubChem 396 of 400 (the same 4 small molecules as in every run); neural 400 of 400, 0
feature errors; `rdkit_ok`, `answers_without_key` 0. Notebook 14,732.5 s (mix) and 15,863.0 s (purge). Own engine-1:
"errors 0 | popularity re-ranked lists 400" (mix) / 399 (purge). The xlib step, in both: status applied, `strict`,
threshold 0.96, min_peaks 8, gate 0.87, train_keys 273,960, outside_structures 1,286, outside_spectra 11,241,
molecules_with_proposal 117, proposals_above_threshold 57, promotions 52. Mix: lists_changed 9 (moved 9, inserted 0,
already_rank1 43), 367 s. Purge: lists_changed 41 (moved 40, inserted 1, already_rank1 11), 313 s.

**Paired against R0a** (A = candidate, B = R0a, same 400 molecules;
`data/r0/kernel-out/val/compare_r0b-s80x-val_minus_r0a-val.json`, `compare_r0b-s80x-pc-val_minus_r0a-pc-val.json`):

| Run | List | candidate - R0a, MRR@25 | 95 % interval | better / worse |
|---|---|---|---|---|
| mix | engine-2 | -0.0039 | [-0.0138, +0.0051] | 20 / 19 |
| | merge | +0.0002 | [-0.0120, +0.0119] | 13 / 14 |
| | `frozen_0465` | -0.0038 | [-0.0154, +0.0076] | 10 / 12 |
| | V2 (neural rerank) | -0.0007 | [-0.0125, +0.0113] | 21 / 21 |
| | CUSTOM | +0.0006 | [-0.0118, +0.0129] | 22 / 17 |
| | pre-MIDX | -0.0011 | [-0.0142, +0.0121] | 26 / 26 |
| | **final** | **+0.0114** | **[-0.0024, +0.0260]** | 27 / 18 |
| purge | engine-2 | -0.0019 | [-0.0069, +0.0021] | 7 / 4 |
| | merge | -0.0020 | [-0.0188, +0.0141] | 14 / 21 |
| | `frozen_0465` | -0.0020 | [-0.0157, +0.0119] | 29 / 39 |
| | V2 (neural rerank) | -0.0016 | [-0.0154, +0.0129] | 54 / 60 |
| | CUSTOM | +0.0002 | [-0.0141, +0.0156] | 57 / 53 |
| | pre-MIDX | +0.0014 | [-0.0131, +0.0173] | 58 / 61 |
| | **final** | **+0.0763** | **[+0.0495, +0.1068]** | 85 / 46 |

Strata of the final list:

| Stratum | mix | 95 % interval | better / worse | purge | 95 % interval | better / worse |
|---|---|---|---|---|---|---|
| np_panel | +0.0222 | [+0.0061, +0.0395] | 16 / 6 | +0.1196 | [+0.0793, +0.1591] | 68 / 31 |
| np_panel/purged | +0.0384 | [+0.0128, +0.0684] | 12 / 2 | +0.2346 | [+0.1634, +0.3108] | 64 / 26 |
| np_panel/kept | +0.0059 | [-0.0127, +0.0272] | 4 / 4 | +0.0045 | [-0.0149, +0.0259] | 4 / 5 |
| enveda180 | -0.0067 | [-0.0311, +0.0172] | 11 / 12 | +0.0043 | [-0.0213, +0.0302] | 17 / 15 |
| enveda180/purged | -0.0144 | [-0.0533, +0.0234] | 6 / 8 | +0.0074 | [-0.0337, +0.0496] | 12 / 11 |
| purged | +0.0186 | [-0.0031, +0.0435] | 18 / 10 | +0.1494 | [+0.0990, +0.2016] | 76 / 37 |
| kept | +0.0041 | [-0.0118, +0.0209] | 9 / 8 | +0.0032 | [-0.0126, +0.0201] | 9 / 9 |

Rank-1 (`rank1`, counted from `val_ranks.csv`): mix 31 changes, 16 wins, 10 losses, 5 neither; purge 76 changes, 52
wins, 11 losses, 13 neither. First stage of the changes, wins / losses: mix final (the xlib step) 5 / 0, merge 4 / 3,
pre-MIDX 3 / 1, frozen_fusion 2 / 3, engine-2 2 / 3; purge final (the xlib step) 28 / 0, engine-2 7 / 2, merge 7 / 4,
frozen_fusion 6 / 4, pre-MIDX 3 / 1, V1 1 / 0. Engine-2 lists differ from R0a's in 395 of 400 (own nets): top-1
agreement 0.92 (mix) / 0.90 (purge), overlap@10 0.85 / 0.84.

Gate, item by item:

1. **PASS.** Strict manifest, guard 0 violations; the submission notebook `kernel-r0b-s80x` (slug
   `ilkeryasin8/casmi26-r0b-s80x`, same preset and switches without `--validation`, built at `153b26c`), built twice,
   gives byte-identical `.ipynb` and `kernel-metadata.json` (`BUILD.json` differs only in its output path).
2. **PASS.** Health as above in both runs.
3. **PASS.** Purge lower bound +0.0495 > 0; mix mean +0.0114 >= -0.005.
4. **PASS.** Rank-1 wins not fewer than losses in both runs: 16 / 10 (mix), 52 / 11 (purge).
5. **Mechanisms written before the runs**: the xlib step in "Decision on the external library (2026-11-06, written
   before the integration)", `s80` in the pre-registration of 2026-11-09, the r0b components each accepted by their
   own tests (FPNets 2026-11-08/09, #9 ranker 2026-11-11).

Reading. Everything before the xlib step is level with R0a within noise in both runs (pre-MIDX -0.0011 / +0.0014), so
the gain is the external-library promotion, close to its replay on R0a (mix +0.0108, purge +0.0769). Its size on the
hidden set depends on how many hidden answers are outside train but inside the library's 1,286 outside structures,
which the runs cannot measure: the purge arm emulates answers absent from train, the mix arm the case where they are
present. Also not measured: the board; the hidden class mix; the slightly negative `enveda180/purged` stratum in mix
(-0.0144, wide interval). `s80` is inside the version as a score-neutral component (its own pair gave no gain and
failed item 4 in mix, previous section); the version was measured with it and is proposed as measured.

**Decision: the version is proposed for a submission; it needs İlker's explicit yes.** No submission has been made.

## R0b-s80x on the board: 0.396 (2026-11-15), and why the gate passed a version that loses

`ilkeryasin8/casmi26-r0b-s80x` v1 (the candidate of the previous section, built at 6671225, byte-identical to the
153b26c build), submission 58380617 after İlker's yes, scored **0.396**: R0a -0.049, MIDX -0.083. Scoring took about
4.7 h; the commit run took 30 min (the 12 visible molecules, `execution_receipt.json`: `processed_molecules` 12, as
designed). The notebook differs from the submitted R0a only by the intended changes (cell-by-cell diff of
`data/r0/upload/kernel-r0a` and `kernel-r0b-s80x`): the manifest, the frozen-payload pins, the `MODEL_PINS` of s80, the
`r0-xlib-promote` cell, and the mounts. Against R0a it carries five model changes at once, each accepted alone:

| Component | R0a | R0b-s80x | Its own evidence |
|---|---|---|---|
| engine-2 nets and ranker rows (#17-#22) | our tables and rows, public nets | our nets and the rows built on them | chain validation only; engine-2 lists differ from R0a's in 395 of 400, leader agreement 0.92 (mix) / 0.90 (purge) |
| engine-1 FPNets (#5-#7) | public | our fold0, A, B, full1 (fp16; fold0 stops at about 59k of 83k steps) | trainers' hold-outs, equal (2026-11-08/09) |
| engine-1 ranker (#9) | public | our refit on our nets | H twin +0.0035, S -0.0030 (2026-11-11) |
| neural scorer (#3) | public 16-epoch bundle | s80 (80-epoch recipe, stopped at 48), scale not preserved | holdout twin +0.146; in the chain no gain, item 4 failed in mix |
| external-library promotion | none | strict 0.96 / 8 peaks | replay and this pair |

**What the validation measured.** All 52 promotions of the pool-purge run were right, and all 52 were *purged* answers
(sources gnps 21, massbank 18, msnlib 13; scores 0.961-0.998; every query timsTOF; none a verbatim copy of a library
spectrum, checked peak by peak). The purge makes a train structure look absent from train while the public libraries
still hold it. On the hidden set an answer absent from train is an Enveda compound, which these libraries mostly do not
hold: without the purge only 1,163 library structures are outside train (821 of them alkylamines). Item 3 therefore
passed on an emulation whose hidden-set counterpart is probably close to empty. The step itself made no wrong promotion
in either run, so it does not explain a loss on its own.

**Where the loss can come from.** Every validation answer is a train structure that the public refits and ours have
both seen, so the paired chain validation cannot see how a replaced model generalises to new structures. Each
replacement passed a held-out test of its own as equal, but the chain was never measured with them on unseen
structures. R0a showed the same pattern (validation level, board -0.034 against MIDX); R0b-s80x adds -0.049. The
candidates are the four replacements in the table; the hidden-run logs are not available, so the loss is not attributed.
The s80 scale change against the fragment check's absolute margins was named as a risk in its pre-registration.

**Consequence for the gate.** The chain validation is not an instrument for model replacements: "level in validation
and equal on its own hold-out" did not hold on the board twice. Until replacements are measured on structures none of
the chain's models has seen (twins trained without the validation structures, or the board), no version is proposed on
items 3 and 4 alone.

Commit run (downloaded 2026-11-16): `provenance_report.json` ok, strict, 0 violations, cp312; the xlib step applied
with 274,195 train keys and 1,163 outside structures, 0 proposals and 0 changed rows on the visible placeholder. Not
verified: the hidden run's logs (Kaggle does not return them); the share of hidden answers that are in train.

## R0b engine-1 dataset pinned; the #9 ranker retrain is built, fe_D assessed (2026-11-09)

Pinned: `ilkeryasin8/casmi26-r0-engine1` v1 (private, dataset id 13208922, 80 files, 2.46 GB) with our four accepted FPNets
(#5 fold0, #6 A / B, #7 full1; sha256 equal to each training kernel's `run.json`) and byte copies of the author's v4b
`code/` + `fe_v4/res/` (#2, #10) and `fe_D.pt` (#8), checked against the author's MANIFEST.json. `manifest.r0b.json`
pins all of them; #3 points back at the public `sanpier/casmi-spectrum-model-v1` bundle (s16 failed; s80 stays behind
the switch). A strict r0b build is now blocked only by `#9-ranker-v4b` and `#2-v4b-manifest` (the MANIFEST.json lists the
ranker's hash and anchors the fe_A / fe_B / fe_D lookups); a non-strict guard dry run resolves every other engine-1 lookup
to our dataset.

#9: the trainer is public and byte-copiable (`ahmedberatozer/casmi26-training-code` README 2.3: `simulate_v1ctx.py`
seed 21 x 6 shards -> `build_feats.py` -> `train_v4_ranker.py`); the simulation needs a GPU (cuda and fp16 hard-coded).
Because the ranker's top features are the A / B / fe_D model views, the rows are simulated again on our A / B
(`kaggle_jobs/e1_ranker/`): three T4 kernels of two shards each (about 10-16 GPU hours, not measured) and one CPU
feature/fit kernel, all built, none pushed (GPU quota). Acceptance pre-registered in `e1_ranker/accept_job.py`: engine 1
as the chain runs it, CPU float32, ours (A, B, full1, ranker) - public, RR@25 paired by structure, mean >= -0.010 and no
stratum clearly worse in both a twin-fold set (156 structures, seeds 21-23) and an np / nplib set (seed 22). The public
arm's kernel `casmi26-r0-e1-ranker-accept-public` v1 was pushed on CPU to record its ranks now.

#8 fe_D (report only): a DreaMS fine-tune (official SSL checkpoint, Zenodo 10997887) by ahmedberatozer, trainer and data
public (`dreams_ft/review_fixes/train_dreams_fp.py`, 20k steps x 128, 1.75 h on an RTX 5090 laptop); an own retrain would
need the 1.39 GB SSL checkpoint as an input dataset, an fp16 copy of the bf16 trainer for the T4 and about 3.5-4 T4 hours,
and would have to come before #9 (the ranker reads its features). Details: `kaggle_jobs/e1_ranker/README.md`.

## R0b engine-1 ranker (#9) retrained on our nets: acceptance PASS, MANIFEST shipped (2026-11-11)

Simulation and features ran on one rented RunPod RTX A6000 (pod `v7vmf6vvingy43`, 7,342 s for the six shards, 0.31 h of
features, about 1.77 USD; two earlier attempts cost 0.45 USD and nothing); the fit ran on the team Mac in 161 s: 11,086
groups, 1,204,719 rows (published 1,204,705), the published 160 features. `ranker_v4b.pkl` sha256 `8c5c255d6e01…`,
14,304,953 bytes. Details: `kaggle_jobs/e1_ranker/README.md`.

Pre-registered acceptance (`accept_job.py`, 2026-11-09), engine 1 on the CPU, ours (A, B, full1, ranker) - public, RR@25
paired, 95 % bootstrap over structures; ours arm in three ranged CPU kernels, public in two:

| Set | n | public | ours | diff | 95 % CI | strata (diff, CI) | Verdict |
|---|---|---|---|---|---|---|---|
| H twin, 156 structures, seeds 21-23 | 1,503 | 0.7018 | 0.7053 | +0.0035 | [-0.0044, +0.0121] | c1 -0.0076 [-0.0210, +0.0049]; c2 -0.0030 [-0.0126, +0.0062]; c3 +0.0216 [+0.0035, +0.0420] | PASS |
| S np 250 + nplib 250, seed 22 | 2,048 | 0.7644 | 0.7614 | -0.0030 | [-0.0072, +0.0014] | np -0.0044 [-0.0106, +0.0015]; nplib -0.0007 [-0.0057, +0.0046] | PASS |

Decision: accepted as equal to the public ranker. `ranker_v4b.pkl`, its `ACCEPT.json` and the MANIFEST.json that lists it
(#9, #2-v4b-manifest) went into `ilkeryasin8/casmi26-r0-engine1` version 2 (86 files, checked against BUILD.json) and are pinned in `manifest.r0b.json`; `dryrun.py --preset r0b` (strict): ok, 87 artifacts, 0 violations. Not a chain
or board estimate: the r0 gate still decides r0b.

## In-train external-library overlay on R0a (2026-11-16): the public fork's rule on our library, replayed and built

**Why.** The team branch (`origin/solutions/fusion-v4n`, rows 128-133 of `docs/experiments.md` there) and alexchilton's
"What Moved the Board: 59 Arms" notebook (168 submissions, 59 one-knob arms) agree: the board's climb came from copying
new public notebooks, and the largest single knob was the external-library overlay's threshold, TAU 0.85 -> 0.80, +0.006
(0.478 -> 0.484; 0.80 -> 0.75, K_PEAKS 4 -> 3 and LIB_TAU 0.90 -> 0.95 flat). The p0 line's h0 - h1 put the overlay at
+0.005. Hemre's ax13t limited it to structures outside train and lost the whole gain (0.487 -> 0.481): the public gain is
a train structure that the pipeline misses and the external library holds. Our `strict` step searches only structures
outside train (1,163 of 78,066), which is why it made no proposal in R0b-s80x's commit run.

**Rule** (`r0/xlib/overlay.py`, new value `overlay` of the `xlib_promote` switch; our code, the fork's semantics so its
thresholds keep their meaning): query peaks with the precursor peak kept (m/z <= precursor + 0.5); reference peaks as
deposited, at least 3; references of the query's ion mode within 10 ppm + 0.002 Da of its precursor m/z; greedy cosine on
unit-length square-root intensities at 0.015 Da (equal to a transcription of the fork's function on 400 random pairs,
ties included, `tests/test_r0_xlib_overlay.py`); per molecule the first best reference with >= 4 peaks; promoted to rank 1
by metric key when its score is >= 0.80 and the chain's library match (LIB_MAX; equal to the fork's
`frozen_candidate_evidence` value for 400 of 400 molecules in both R0a runs) is below 0.90. Every structure counts,
train or not. The raw peaks ship as `xlib/xlib_raw.parquet` (`r0/xlib/raw.py` at a0130a1, 218,825,773 bytes, sha256
`ff719a41…`) in `ilkeryasin8/casmi26-r0-xlib` version 2; the compact copy and train keys are byte-identical to version 1.

**Replay on the two R0a validation runs** (`r0/xlib/replay.py --rule overlay`, the cell's own functions, no GPU; A = R0a
final list with the overlay, B = R0a final list; groups by validation class and by whether the answer's structure is in
the searched library):

| Group | n | all sources (593,041 spectra) | GNPS + MassBank (205,987 spectra) |
|---|---|---|---|
| kept (answer in train) | 200 | -0.0071 [-0.0196, +0.0046], 2 / 7 | **+0.0037 [-0.0021, +0.0121], 2 / 2** |
| answer in no searched library | 154 / 161 | -0.0076 [-0.0184, 0.0000], 0 / 3 | **0.0000, 0 / 0** |
| purged, answer in library, mix run | 123 / 120 | +0.0312 [-0.0041, +0.0664], 13 / 6 | +0.0236 [-0.0097, +0.0583], 11 / 6 |
| purged, answer in library, pool-purge run | 123 / 120 | +0.4058 [+0.3383, +0.4765], 65 / 2 | +0.3864 [+0.3195, +0.4545], 61 / 3 |
| all, mix run | 400 | +0.0060 [-0.0065, +0.0192] | +0.0090 [-0.0019, +0.0200] |
| promotions (right / wrong) | | 167 (151 / 16) | 153 (142 / 11) |
| rank 1, mix run (wins / losses) | | 15 / 10 | 13 / 6 |

No promoted reference is a verbatim copy of a query spectrum (checked peak by peak). The purged rows are the emulation of
the 2026-11-15 section (a train structure made to look new while the public libraries hold it) and are not read as a
hidden-set gain. The two rows that stand for the hidden set are the first two: answers in train that the overlay can lift
or push down, and answers in no library, where every promotion is a loss.

**Source choice, made after the replay.** With MSnLib (387,054 of the 593,041 spectra, mostly isomer-rich screening
libraries) the overlay lost on both representative rows; 13 of its 16 wrong promotions were same-formula isomers, 7 from
MSnLib. The fork's references are GNPS, MassBank and MoNA, without MSnLib. The overlay therefore searches GNPS and
MassBank only (`overlay.OVERLAY_SOURCES`), the kind of library its thresholds were set on. This choice was made with the
replay in view; it is recorded as such, and the all-source replay stays in `data/r0/xlib/replay/REPLAY_OVERLAY.all.json`.

**Built.** `build_r0.py --preset r0a --strict --switch xlib_promote=overlay` -> `data/r0/upload/kernel-r0a-xov`
(`ilkeryasin8/casmi26-r0a-xov`), built twice: notebook and metadata byte-identical; 16 datasets, the library attached.
`dryrun.py --preset r0a --switch xlib_promote=overlay`: ok, 17 mounts, 91 artifacts, 0 violations; r0b the same in the
tests. The strict and primary cells are unchanged (the strict cell equals the one in the submitted R0b-s80x notebook).
Default stays `off` in both presets.
Commit run of `ilkeryasin8/casmi26-r0a-xov` v1 (pushed 07:49 UTC, built at 8eb12b3, complete by 08:20): `provenance_report.json`
ok, strict, 0 violations, cp312; the overlay cell applied in 10.7 s on 205,987 GNPS + MassBank spectra (38,986
structures), 350 molecules with a proposal, 1 above the threshold and below the gate, 1 list changed on the visible
placeholder. No traceback.

**Reading.** One change against R0a, a library step that the fork line measured twice on the board (+0.005, +0.006) and
that the replay shows level-to-positive where the hidden set can be represented, with no loss on answers in no library.
Its public-board size is about one molecule, so a submission would not resolve it either. Not measured: the board; how
many hidden answers the pipeline misses that GNPS or MassBank holds; the cell inside a scored run (the commit run only
sees the placeholder). No submission; it needs İlker's explicit yes.

**Board (2026-11-16).** `ilkeryasin8/casmi26-r0a-xov` v1, submission 58427034 after İlker's yes ("tamam go"), scored
**0.450**: R0a +0.005, the same step the fork line measured for this rule (+0.005, +0.006), about one public molecule.
The expectation written before the score was 0.445-0.451, most likely about 0.448. It is the best compliant score so far
and the first change to the compliant chain whose board sign matched the expectation. Its size is within one rank step
on the public part, so it confirms the sign, not the size.

## Unseen-structure validation (ext): set, mode, calibration pair pushed (2026-11-16)

**Why.** `--validation mix` answers are train structures that every refit has seen. It called R0a level with MIDX (board
0.445 against 0.479) and R0b-s80x a gain over R0a (board 0.396 against 0.445). `--validation ext` runs the same chain
on Enveda-180 structures absent from train (plan: `docs/plan/score-plan-2026-11-16.md` 2.6; code and layout:
`r0/README.md`, "Unseen-structure validation").

**Source checks** (`aryanawasthiteykik/casmi26-e180-not-in-train`, Kaggle dataset id 13315350, files
e180_not_in_train.parquet sha256 2d55c117..., report.json fe8b8d90..., 83_e180_probe_lib.py dd9d7e38... read as data;
card: CC BY 4.0, Zenodo 20436851 + 21346580; report.json: 2,333,495 records read, 14,471 kept). 14,471 spectra, 3,719
structures, 13,488 positive / 983 negative, 32 adducts ([M-H2O+H]+ 2,820, [M+H]+ 1,408, [M-NH3+H]+ 1,114, [M+NH4]+ 988,
...). Every structure has a SMILES; 3 have two SMILES, which agree on the key. Metric keys (tools/metric.py ik14, RDKit
2026.03.3) of all 3,722 SMILES against the keys of all 277,566 train normalized_smiles (274,195 distinct keys,
`data/r0/xlib/train_keys.parquet`, every train SMILES present): **0 in train**; 0 source InChIKey14 in train either.
Nothing dropped. No collision energy and no base-peak intensity in the source. [M+H]+ / [M+NH4]+ precursors against
the SMILES mass: -6.3 to +3.3 ppm, none beyond 10.

**Set** (`r0/val_set_ext.py --n 300 --seed 0 --max-spec 4`, built at cf23a1e, clean tree; rebuilt into a scratch folder:
every file byte-identical). 702 structures with an eligible positive [M+H]+ / [M+NH4]+ spectrum. Strata: PubChem tier
681 (3,600 of the source's InChIKey14 and metric keys are in pc_ik14), another candidate table only 0 (over all source
keys: COCONUT 0, ChEBI-LMSD 0, PubChemLite 6, engine-1 pool 0; among the 702, one PubChemLite hit, also in the tier),
none 21. Wanted 210 / 60 / 30, drawn
**279 pubchem / 0 other_db / 21 none** (69 filled from pubchem). 1,007 spectra ([M+H]+ 588, [M+NH4]+ 419), 123
molecules without [M+H]+. Collision energy inferred (HistGradientBoosting on 12,000 train enveda-180 structures, fit on
three quarters, held-out accuracy 0.992 on 10,588 spectra; the confusion is mostly 40 against 60, 57 spectra); on the
set 20 eV 164, 40 eV 281, 60 eV 290, 20,40,60 272, and 146 of 149 four-spectrum structure-adduct groups receive the four
classes once each. VAL_SET.json sha256 769185d6...

**Dataset** `ilkeryasin8/casmi26-r0-valext` v1 (private, Kaggle id 13399048, CC BY 4.0, status ready): BUILD.json +
valext/ (VAL_SET.json 9,951 B, ext_sample_submission.csv 32,719, ext_test.parquet 4,530,186, train_keys.parquet
13,288,715, val_labels.csv 34,161), sizes equal to BUILD.json. The test and sample files carry an `ext_` prefix: the
first strict dry run failed with `resolve_mismatch #c-test / #c-sample-submission`, because a mounted
`valext/test.parquet` is a shorter `**/test.parquet` match than the competition's and the chain would have taken it
for the competition folder.

**N.** From the r0a mix runs (stage tables of `val_summary.json`): 24 molecules 1,721 s, 400 molecules 14,361 s notebook
time, so 33.6 s per molecule and 914 s fixed; the dump and save add about 400 s (log end 14,758 s); B-type runs take
about 2.6 % longer (R0b-s80x 14,733 s). n = 300: A 914 + 10,080 + 400 = 11,394 s (3.2 h), B 10,994 x 1.026 + 400 =
11,680 s (3.2 h); n = 310 would give 3.3-3.35 h, 300 keeps a margin for drug-like PubChem windows (median precursor
m/z 319), whose candidate density is not measured.

**Mode.** `build_r0.py --validation ext` (`validation.py`, `val_ext_install.py`), off / mix builds byte-identical
(`tests/test_r0_validation_ext.py` pins four builds made before the change). Dry runs strict: r0a ext ok, 17 mounts,
95 artifacts, 0 violations; r0b + scorer=s80 ext ok, 15 mounts, 92 artifacts, 0 violations.

**Calibration pair pushed** (15:58 UTC, built at cf23a1e, both v1 RUNNING at 15:58 UTC): `ilkeryasin8/casmi26-r0a-ext-val`
(A) and `ilkeryasin8/casmi26-r0b-s80-ext-val` (B, r0b with scorer=s80, no library step). Each equals the mix build of
its preset cell for cell except the notice, the guard manifest, the set cell and the dump cell. The board difference of
this pair is about -0.05 (R0b-s80x 0.396 with the strict library step, R0a 0.445). Reading, fixed before the runs: if B
is clearly below A on ext (paired final MRR@25, the 95 % interval below 0), ext sees what mix could not and model
questions (e.g. our engine-2 rows against the public ones) can be answered offline; if level, ext is used for stage
health and its strata only and the retrain line stays closed. Not verified yet: that both runs finish healthy, the run
time, the kernel-side key check (`val_ext_check.json`), and whether the inferred collision energies behave like
measured ones in the chain.

**Result of the calibration pair (2026-11-16).** Both runs healthy: every stage ok, 300 / 300 lists at every layer,
neural 300 / 300, `val_ext_check.json` 300 of 300 answer keys equal to the shipped ones; notebook 7,731 s (A, R0a) and
7,517 s (B, R0b + s80). Final MRR@25: A 0.2817, B 0.2967 (PubChem-tier stratum 0.3029 / 0.3191; `none` 0 in both).
Paired B - A (`data/r0/kernel-out/val/compare_r0b-s80-ext-val_minus_r0a-ext-val.json`):

| List | B - A | 95 % interval | better / worse |
|---|---|---|---|
| engine2 | 0.0000 | [0.0000, 0.0000] | 0 / 0 |
| merge | +0.0066 | [-0.0111, +0.0240] | 16 / 10 |
| frozen 0.465 | +0.0097 | [-0.0053, +0.0253] | 20 / 16 |
| CUSTOM | +0.0122 | [-0.0023, +0.0271] | 34 / 15 |
| **final** | **+0.0150** | **[+0.0002, +0.0305]** | 33 / 18 |

Rank 1: 73 changed, A right 9, B right 3. Engine-2 lists: MRR 0.0017 in both arms (top-1 agreement 0.76).

Reading, by the rule fixed before the runs: B is not below A, so ext does not see the board's -0.049 and does not
answer model questions; it stays a health check and a PubChem-tier stratum. Two further findings decide what it can
never measure: (1) engine 2 ranks almost nothing right on these drug-like structures (MRR 0.0017; its candidate tables
are natural-product and biochemical sets, the answers are PubChem-tier), so our engine-2 rows, the first suspect for
R0a's loss, are invisible to it; (2) on unseen PubChem-tier structures our own engine-1 nets, ranker and s80 are, if
anything, better than the public ones (+0.015 at the final list, 33 / 18), so R0b's board loss is not a general
generalisation failure of those nets on unseen structures; it lives where ext cannot look (natural products, engine 2,
or the public split itself). The retrain line stays closed for submissions; no model question is answered offline.

## In-test network rerank N-1c on R0a-xov (2026-11-16): pre-registered before any code or replay

What: the public fork line's N-1c cell (analyticaobscura/casmi-2026, the author's setting) in our own code, as a new
switch `network_rerank=n1c`, inserted after the MIDX final layer and before the external-library overlay (the fork's
order). Rule, fixed now: per molecule and adduct ([M+H]+ / [M-H]- only) the spectra are merged (peaks below precursor -
1.5 Da, each spectrum scaled to its base peak, m/z rounded to 0.01, maximum per bin, top 120 bins, square-root weights,
unit length); two molecules are neighbours when their modified cosine (offsets 0 and the precursor difference, 0.0101
Da window, greedy by descending product) is >= 0.6 over >= 6 peaks on a shared adduct; each candidate of a list with
neighbours gets N = sum over neighbours of w^4 * sum over the neighbour's top 5 candidates of p_j * Tanimoto (Morgan
radius 2, 2,048 bits), p_j proportional to 1 / rank; the list is re-sorted by z(-log rank) + LAM * z(N). **LAM 0.25,
TAU 0.6** (the author's values; rogersjohnson's 0.35 scored +0.004 on the public board and 0.50 scored -0.004, so 0.35
sits on a public-split peak and is replayed for information only).

Board evidence [C]: LAM 0.25 +0.001 (0.487 -> 0.488), 0.35 +0.004, 0.50 -0.004, TAU 0.5 flat. Hemre's local replay on
600 clean lists: LAM 0.25 +0.0006 (12 wins / 6 losses, top 1 never changed), 0.50 -0.0077 [C, origin/solutions/fusion-v4n].

Adoption rule, fixed now: replayed on both R0a validation runs (`r0a-val`, `r0a-pc-val`) as N-1c followed by the overlay
against the overlay alone, final MRR@25 per molecule: adopted for the next candidate if (1) the mean difference is >= 0
in both runs, (2) rank-1 wins are not fewer than losses in both runs, and (3) no validation class (kept, purged) has its
95 % interval entirely below 0. Expected: a difference of the order of +0.001, an interval around 0. What the replay
cannot measure: the hidden set's network density (how many hidden molecules have neighbours), and the private split.

**Replay result (2026-11-16; `r0/n1c_replay.py`, the cell's own functions; arm A = N-1c then the overlay, arm B = the
overlay alone, i.e. R0a-xov's chain).** Network: 365 of 400 molecules with [M+H]+ / [M-H]- spectra, 139 with
neighbours (kept 64, purged 75), 192 edges; the same in both runs (the network does not depend on the lists).

| LAM | run | lists changed | top 1 changed | A - B | 95 % interval | better / worse | rank 1 wins / losses |
|---|---|---|---|---|---|---|---|
| **0.25** | mix | 139 | 0 | **-0.0004** | [-0.0009, 0.0000] | 0 / 2 | 0 / 0 |
| **0.25** | pool-purge | 139 | 0 | +0.0004 | [-0.0002, +0.0010] | 9 / 2 | 0 / 0 |
| 0.35 | mix | 139 | 5 | +0.0017 | [-0.0012, +0.0058] | 2 / 3 | 2 / 0 |
| 0.35 | pool-purge | 139 | 4 | +0.0028 | [-0.0005, +0.0071] | 12 / 5 | 2 / 0 |

**Decision by the pre-registered rule: LAM 0.25 is not adopted** (mean -0.0004 in the mix run; rank 1 never changes,
as Hemre's replay found). LAM 0.35 is positive in both runs with 2 rank-1 wins and no loss in each, and the public
board scored it +0.004 [C]; but it was named "for information only" before the replay, so taking it now is a choice
made after the result, like the MSnLib exclusion of the overlay. It is built as its own switch value `n1c-035` so the
choice stays visible: `data/r0/upload/kernel-r0a-xov-n35` (`ilkeryasin8/casmi26-r0a-xov-n35`, R0a + overlay + N-1c
0.35, built at ec7b14f; N-1c cell 18, overlay cell 19), strict dry run ok (17 mounts, 91 artifacts, 0 violations),
commit run pushed 18:51 UTC. A submission needs İlker's explicit yes. Risk named before it: LAM is a tuned weight on a
curve that the public board shows peaked (0.25 +0.001, 0.35 +0.004, 0.50 -0.004), so part of 0.35's public gain may
not hold on the private part; the replay's +0.002 to +0.003 is the private-side estimate.
Commit run of `ilkeryasin8/casmi26-r0a-xov-n35` v1: `provenance_report.json` ok, strict, 0 violations; N-1c applied in
12.8 s (391 molecules with spectra, 114 with neighbours, 109 edges, 2 lists changed, top 1 unchanged on the visible
placeholder), then the overlay applied in 11.4 s (1 promotion). No traceback.

**Board result (2026-11-17; submission 58448217, submitted 00:01 UTC, scored 04:57 UTC): public LB 0.449, -0.001
against R0a-xov's 0.450.** The replay's +0.002 to +0.003 did not show on the public split, and the fork line's +0.004
for the same LAM on its 0.488 chain did not transfer to ours. A 0.001 step is inside the public split's resolution,
so the result reads as "no measurable gain", not as a measured loss. `network_rerank` stays `off` in both presets;
R0a-xov (0.450) remains the best compliant chain. Lesson kept: a weight picked after a replay, on a curve the board
shows peaked, carried no gain to a second chain; the pre-registered LAM 0.25, which the rule rejected, was right to be
rejected and 0.35 was not a better bet than leaving the step out.
