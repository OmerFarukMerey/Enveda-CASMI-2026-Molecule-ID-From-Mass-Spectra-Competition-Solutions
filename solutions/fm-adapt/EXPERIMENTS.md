<!-- index: fm-adapt experiment log: data export, base scores, Gate 1 runs, LB 0.414, runner/ext-v2/GL_EXTRA diagnostics -->
# fm-adapt experiments

MRR@25 throughout; Δ = fine-tuned − official weights unless stated; brackets are paired-bootstrap 95% CIs (10,000
resamples); W/L = queries or molecules won / lost. LB rows also go to `../../docs/experiments.md`.

## Gate 1 (pre-registered 2026-10-05, before any score was seen; IlkerOS `fm-adapt-plan.md`)
Panels from `data/isoranker/`: `np_b` (241 enveda NP timsTOF queries, 208 positive / 33 negative mode), `holdout_b`
(800-query seed-0 subsample, positive mode), `xinst_a` (information only). Base = official MassSpecGym GLACIER
checkpoint. PASS iff all of:
1. c1: `np_b` positive-mode queries, Δ CI lower bound > 0.
2. c2: `np_b` negative-mode queries, fine-tuned − random expected MRR CI lower bound > 0.
3. c3: `holdout_b` Δ ≥ −1 SE (no forgetting).

Report only: full `np_b`, adduct / CE slices, `xinst_a`, spectrum-swap control (shortcut flag if the fine-tuned swap
MRR beats random with CI lower bound > 0).

Amendments, both written before the model they concern was scored:
- 2026-10-05 (base scored, no fine-tuned model scored): query mode = majority of the query's spectra (the first scorer
  used the first spectrum and counted 51 negative queries; now 208 / 33). The base already passes c2, so c2 does not
  discriminate; the gate is unchanged and negative-mode learning is read from the report-only `np_b mode=0` row
  (negative spectra only, 142 queries).
- 2026-10-06 (after the accidental sample model, before the full-data model was trained): the full-data model is the
  primary candidate and must pass Gate 1 itself; if it fails and the sample model passed, the sample model goes to
  fusion; no other model is scored and selected.

## Log

| Date | Run | What | Result | Decision |
|---|---|---|---|---|
| 2026-10-05 | P0 export | NIST14: 5,205 train rows match GNPS-NIST14-MATCHES and are excluded everywhere. ms-pred dataset: 261,000 spectra (train 250,000 = timsTOF 120,000 + other 130,000; val 10,000; test 1,000), 107,866 groups, negative mode 72,349 (28%); H_B groups and `xinst_a` truths (H_A) not in training | ok | — |
| 2026-10-05 | P0 label | Local CPU (M2): subformulae 6.6 min, MAGMa 7.4 h (261,000 → 249,882; 11,117 spectra have no peak within 20 ppm of a fragment), intensities 4 min | ok | uploaded as private dataset `ilkeryasin8/casmi26-fmadapt-data` |
| 2026-10-05 | smoke | Kaggle T4 `casmi26-fmadapt-smoke` (third version). Kaggle's Python 3.13 has no torch-scatter wheel → uv CPython 3.11 venv; fp16 overflows inside ms-pred → fp32, batch 8, 1.7 steps/s on one GPU. Base scores: `np_b` 0.599 (random 0.168); `np_b` positive 0.640 (n 208); `np_b` negative queries 0.343 vs random 0.200, +0.143 [+0.053, +0.244] (n 33); negative spectra only 0.363 (n 142); `holdout_b` 0.572 (n 110; 670 of 800 queries excluded, no CE); `xinst_a` 0.887 (n 800); swap 0.173 vs random 0.168 | baseline recorded; no shortcut | first amendment (c2 not discriminating; gate kept) |
| 2026-10-06 | train v1 (accidental sample model) | `casmi26-fmadapt-train` v1 attached the previous dataset version (the 500-row sample; the upload showed "ready" before it had finished): 384 training spectra, 480 steps, ~4 min. Inference settings identical to the base | **Gate 1 PASS**. c1 0.640 → 0.701, +0.062 [+0.035, +0.091], W/L 55/24; c2 0.361 vs 0.200, +0.161 [+0.068, +0.264]; c3 `holdout_b` +0.020 (SE 0.022). Report: `np_b` all 0.599 → 0.655, +0.056 [+0.030, +0.083]; negative spectra +0.028 [−0.011, +0.068]; `xinst_a` +0.008 [−0.004, +0.018]; swap 0.172 vs 0.168 | not used; second amendment written; full-data training resubmitted |
| 2026-10-06 | train v3 (full data) | `casmi26-fmadapt-train` v3, started 2026-10-05 19:04 UTC: official checkpoint → fp32, DDP 2×T4, batch 8 per GPU, lr 1e-4, warmup 500, validation every 3,500 steps. 10.7 h, 89,655 steps, 6 epochs; val loss 0.326 and still falling when the 12 h session limit stopped it (outputs saved). `best.ckpt` sha256 3137b43b… | **Gate 1 PASS**. c1 0.640 → 0.741, +0.101 [+0.056, +0.148], W/L 67/31; c2 0.700 vs 0.200, +0.500 [+0.367, +0.631]; c3 `holdout_b` 0.572 → 0.663, +0.091 [+0.037, +0.148]. Report: `np_b` all 0.599 → 0.735, +0.136 [+0.092, +0.181]; negative spectra 0.363 → 0.692, +0.329 [+0.259, +0.397]; `[M+CH2O2-H]-` +0.424 [+0.297, +0.552]; `[M-H]-` +0.315 [+0.239, +0.390]; `[M+H]+` +0.040 [+0.001, +0.080]; `xinst_a` 0.887 → 0.947, +0.061 [+0.045, +0.076]; swap 0.182 vs 0.168, +0.015 [−0.010, +0.040] (no shortcut flag) | per the rule the full-data model goes to fusion: `glacier_ft.pt` (sha256 cfe90594…) in private dataset `ilkeryasin8/casmi26-fmadapt-glacier` |
| 2026-10-06 | LB | fusion-v4n v24a (0.437) with `GL_CKPT` = our weights, no other change (`casmi26-v24a-fmgl` v1). The team's GLACIER runner only sees `[M+H]+` / `[M+Na]+` spectra, so most of the negative-mode gain is unused. Submissions 56876102 and 56876372 ended in "Kaggle Error – A system error" within 5–7 min while another GPU session of the same account (`casmi26-xv2-v24a-fmgl`) was running; 56876711, the same notebook with no concurrent session, completed | **public LB 0.414** (v24a 0.437, Δ −0.023 ≈ 2 SE, about 3 molecules). Written prediction: 0.437–0.450 | Gate 1 did not predict the LB direction; not adopted |
| 2026-10-06 | diag | The team's GLACIER runner (`gl_runner`) on the same panels, official vs our weights (Kaggle `casmi26-fmadapt-runnerdiag`, ~35 min) | `np_b` (208 queries): 0.673 → 0.720, +0.046 [+0.007, +0.087], W/L 51/32 (our scorer on the same spectrum subset: +0.050; CE buckets identical, 628/628). `holdout_b` (626 queries, incl. the CE-less 20+40+60 summed-spectrum path): 0.767 → 0.794, +0.027 [+0.008, +0.046]; CE-less queries only +0.023 [+0.002, +0.043] | the gain survives the team's runner, so "different scorer" is ruled out. About 2/3 of the panel gain is on spectra the runner does not send to GLACIER (negative mode, `[M+NH4]+`, …) |
| 2026-10-07 | ext-v2 replay | GLACIER scores on ext v2 (xv2-v13a inputs) with both weights on Kaggle (`casmi26-fmadapt-xv2gl-run`, ~20 min; the regenerated official scores equal the stage cache, r = 1.0); fusion replayed locally with the v24a config (ICE/GL λ 0.75) | all 316: 0.7161 → 0.7231, +0.007 [−0.004, +0.018], W/L 17/12 (not significant). Known 150: −0.006 [−0.014, −0.001], 0/6. Novel 166: +0.019 [−0.000, +0.039], 17/6. PubChem-only answers 42: +0.020, 5/1. Pool answers 274: +0.005, 12/11 | the hypothesis "a stronger GLACIER pushes PubChem candidates above pool answers" is not supported (no source pattern at rank 1 among the 29 changed molecules). The LB drop stays unexplained; the small consistent loss on known molecules (0/6) is the only concrete negative signal |
| 2026-10-07 | GL_EXTRA | 102 of 316 ext-v2 molecules have no `[M+H]+` / `[M+Na]+` spectrum, so fusion never uses GLACIER for them. Pre-registered single change `GL_EXTRA='gap'`: score only those molecules, with our weights, on every adduct GLACIER knows (incl. negative mode). Rule: on that subset Δ > 0 and W > L; on covered molecules Δ exactly 0 | All 102 scored (7,735 candidates, 0 errors, 279 s on a T4); covered-molecule control r = 0.99996. Fusion 0.7161 → 0.7159 (Δ −0.0002, W/L 0/1): **FAIL**. Cause: fusion stage A applies GLACIER only to molecules that also have ICEBERG scores, and these molecules have none | not submitted |
| 2026-10-07 | exploratory | Not pre-registered: the same molecules with GLACIER added to the frag term instead | negative-mode uncovered molecules (83): +0.033 [+0.002, +0.069], W/L 10/4; positive water-loss / `[M+NH4]+` uncovered (17): −0.108, 0/4; all +0.003 | ext v2 has now seen this; a negative-only variant needs a new, pre-registered measurement |
