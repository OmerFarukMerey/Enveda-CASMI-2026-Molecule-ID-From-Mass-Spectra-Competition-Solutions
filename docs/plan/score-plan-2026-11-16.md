<!-- index: 2026-11-16 score plan for the compliant chain (R0a-xov 0.450): the 0.042 public gap to the fork line split into measured, claimed and inferred pieces, a compliant route and cost for each missing piece, what lies beyond the fork line, a ranked short list of eight items, a stop list, and the minimum set of single-change board probes with the action each result leads to -->
# Score plan for the compliant chain, 2026-11-16

Planning only. Nothing was submitted, pushed, started on Kaggle or RunPod, or edited in a tracked file; this file is
the only one created. Marks: **[V]** verified by me today (file read, code read, CLI output, or computed);
**[C]** claimed by someone else (a notebook author, the host, a teammate's note) and not re-checked; **[I]** my
inference or estimate. Board scores of other accounts are [C] throughout. One public molecule moving from rank 2 to
rank 1 is 0.004 on the public part (124 molecules); from absent to rank 1 it is 0.008 [I, arithmetic].

Read today: `solutions/fusion-v4n/r0/README.md`, `solutions/fusion-v4n/EXPERIMENTS.md` (2026-11-06 to the end),
`docs/experiments.md` rows 110-129, `docs/competition/dep-audit-2026-11-05.md`, `yellow-closure-2026-11-06.md`,
`docs/landscape/update-2026-11-06.md`, the team branch's `docs/plan/research-2026-11-13.md` (all 874 lines), the two
pulled fork notebooks (`ao`, `ax59`), four notebooks pulled today (heliosli 0.494 demo, huichieh N-1c ablation,
mathleteutd 0.492, prvsiyan analog propagation; read as data, not run), the leaderboard and the kernel list
(Kaggle CLI, 2026-11-16 about 15:00 UTC), `data/r0/casmi26-pubchem-popularity-prior/BUILD.json`, the growth
supplement's files in `data/external/`, and the builder modules `build_r0.py`, `patches.py`, `variants.py`,
`manifest.py`, `xlib_step.py`, `scorer_step.py`, `validation.py`.

## 0. Bottom line

1. **The public gap is 0.042 (0.450 against 0.492) and 0.034 of it is the four R0a differences, measured only as a
   sum.** The fork line's later steps that we lack are worth 0.008 on the public part: second scorer +0.003, N-1c at
   `LAM` 0.35 +0.005, mass prior 0.000. Our overlay already matches the fork's (+0.005 against +0.006). Section 1.
2. **No offline instrument we own can split the 0.034.** By elimination the engine-2 rows are the main suspect
   [I]: they are the only difference that changes many lists. The growth supplement is 11,177 fresh PubChem
   depositions with 4 natural products among them [V]; it can hardly cost anything. Three single-change submissions
   on the R0a-xov base would settle it, and every one of them builds today with existing flags. They are diagnostic
   submissions, which the standing rule forbids; that is İlker's call. Section 5.
3. **A good part of the public gap is probably not a private gap** [I]. The fork line is a public-split peak:
   averaging four more seeds of the same scorer recipe lost 0.016, second-scorer weights 0.3 / 0.4 / 0.6 all lost
   0.006 against 0.5, `LAM` 0.25 / 0.35 / 0.50 gives +0.001 / +0.005 / -0.003, and 33 of 59 one-knob arms fell while
   6 rose [C]. A chain that re-draws near-ties (ours) falls back from that peak on the public part. What it does on
   the private part cannot be read from the board. Section 1.3.
4. **The gold line (0.503 public) is not reachable for the compliant chain on the public part** [I, below 3 %].
   The only public evidence of a real signal above the fork line is heliosli's private stack (0.477 base to 0.494
   [C]): a joint ranker over all PubChem-tier isomers of the leader's formula, trained on structures its models had
   not seen. That is a two-week build with about one chance in four of a real +0.005. Section 3.
5. **The missing tool is a validation set of structures no chain model has seen.** One exists in public
   (3,719 Enveda-180 structures absent from train, timsTOF, CC BY 4.0 [C]). It can be calibrated against the one
   board pair we own (R0a 0.445 against R0b-s80x 0.396) before it is trusted. Section 2.6.

## 1. The gap, piece by piece

### 1.1 The fork line since MIDX [C scores; V code where marked]

| Step | Public | Evidence |
|---|---|---|
| MIDX (baidalinadilzhan) | 0.479 | several accounts, ours too (row 120) |
| + second scorer, 52 epochs (bgunshui) | 0.480 | his notebook; a replacement instead of a blend scored 0.460 |
| + mass prior and mass lead, constants (popwenman V22, `V8 = MASS`) | 0.481 | `V8` MASS -> BASE scored 0.481 = 0.481: the mass rules are worth 0.000 here |
| ozertuu notebook without the v80 scorer, overlay at `TAU` 0.85 | 0.478 | alexchilton's verbatim copy; overlay inert at 0.85 |
| + overlay `TAU` 0.80 | 0.484 | +0.006, the largest of 59 one-knob arms; 0.75, `K_PEAKS` 3, `LIB_TAU` 0.95 flat |
| + scorer v80 blended 0.5 / 0.5 (guhongbin v589) | 0.487 | +0.003; the same +0.003 separates 0.478 from 0.481 without the overlay |
| + N-1c, `LAM` 0.25 (analyticaobscura) | 0.488 | +0.001; `LAM` 0.15 gave 0.487 |
| + `LAM` 0.35 (rogersjohnson) | 0.492 | +0.004 more; `LAM` 0.50 gave 0.484 |

Read in the code today [V]: the 0.492 notebook's scorer step is bgunshui's blend with popwenman's v80 kernel output
attached (`_swap_to_ours`, cell 9 of the `ax59` copy): `neural_score = 0.5 z(public) + 0.5 z(v80)` per molecule over
the whole final list, `neural_cos` / `neural_fp` / `neural_std` averaged, and the outside candidates scored by the
v80 model alone. Its overlay cell runs `TAU` 0.80, `K_PEAKS` 4, `LIB_TAU` 0.90. N-1c is one function of about 60
lines that reads only `test.parquet` and `submission.csv` (cell 18). `popwenman/casmi26-scorer-train-v80` is a public
kernel [V kernel list].

### 1.2 Gap table (public part)

| Piece | Size | Grade | Note |
|---|---|---|---|
| R0a's four differences, together | **-0.034** | [V] board: 0.445 against 0.479 | split below is not measured |
| ... engine-2 tables and rows (T) | -0.010 to -0.025 | [I] | our chain validation says +0.003 [-0.007, +0.012] [V, EXPERIMENTS 11-06], but on train-structure answers only. The tables are near-identical to the public ones (399 of 436,389 COCONUT keys differ [V `r0/tables/README.md`]); the rows are a different distribution (leader agreement 0.82 on engine-2 lists, rank 1 moves in 16 of 400 final lists). The engine-2 ranker is fitted at run time on these rows, and one hyper-parameter of that fit moved the board by +0.004, 0.000 and -0.006 on four bases [C alexchilton]. It is the only difference with enough changed lists to carry 0.02 |
| ... NIST-free source mask (M) | -0.001 to -0.010 | [I] from a modelled replay [V, EXPERIMENTS 11-06] | 287,403 of 1,010,882 tier rows and 14,864 of 44,703 pool rows lose the bit [V `BUILD.json`]. A hidden answer that is in PubChem but in no public spectral library can only carry this bit through NIST, so the bit may mark answers more often than the replay assumed [I] |
| ... external reference spectra (E) | 0 to -0.004 | [C] author: 0 of 32 answers changed; [I] upper end | 751 spectra of 469 train structures added to the engine-1 library. Same mechanism as the overlay's gain molecule (a train structure whose own spectra match poorly), so one public molecule is possible |
| ... growth supplement (G) | about 0 | [V] contents, [I] conclusion | 11,177 rows, 9,399 created in PubChem between 09-28 and 10-19, 7,655 on one day, none with a PubMed link, 4 in COCONUT / LOTUS [V `GROWTH_MANIFEST.json`, arrays]. They are rivals, not answers |
| Overlay, ours against the fork's | -0.001 | [V] ours +0.005; [C] fork +0.006 | inside one rank step; nothing to fix |
| Second scorer v80, blended | -0.003 | [C] two pairs on one account | the author reports about 0.002 between reruns of identical code |
| Mass prior and mass lead | 0.000 | [C] MASS -> BASE arm | flat |
| `POP_W` / `SPEC_W` / `NP_W`, `LIB_HIT_GATE`, old leader pinned, LOTUS fill | 0.000 | [C] arms flat | flat |
| N-1c at `LAM` 0.25 | -0.001 | [C] | Hemre's replay on 600 lists: +0.0006 [C] |
| N-1c, `LAM` 0.25 -> 0.35 | -0.004 | [C] | his replay at 0.35: -0.0038, at 0.50: -0.0077 [C]; the board curve is not monotonic |
| **Sum** | **-0.043** | | observed 0.492 - 0.450 = 0.042 |

### 1.3 How much of this is real [I]

Evidence that the fork line's public score sits on a peak of the 124 public molecules:

- Five scorers of sanpier's exact recipe averaged instead of his one checkpoint: -0.016 (row 114). Three of our seeds
  taking half of bgunshui's weight: -0.011 and -0.008 (rows 124, 125). A noise reduction should not lose on a split
  the chain was not fitted to.
- Second-scorer weight 0.3, 0.4 and 0.6: each 0.474 against 0.480 at 0.5 [C]. A real effect is not flat on both
  sides of its optimum at -0.006.
- `LAM`: 0.487 / 0.487 / 0.488 / 0.492 / 0.484 at 0 / 0.15 / 0.25 / 0.35 / 0.50 [C mathleteutd]. rogersjohnson is
  probing 0.38, 0.40 and 0.42 today [V kernel list].
- Engine-2 `max_depth` 6 -> 7: +0.004 on one base, 0.000 on one, -0.006 on three [C].
- 59 one-knob arms: 33 fell, 20 tied, 6 rose [C].

What follows: every re-draw of near-ties (our rows, our retrains) regresses on the public part, whether or not it is
worse. R0a's -0.034 and R0b-s80x's further -0.049 mix that regression with whatever real loss there is, and no
measurement we have separates them. I do not put a number on the private gap. The practical rule: prefer steps with
a mechanism (a reference the pipeline lacks, a candidate the list lacks) over steps whose only evidence is a public
knob, and do not treat the public gap as the quantity to close at any price.

## 2. The pieces we lack: compliant route, cost, how we would know

### 2.1 Engine-2 rows (T), if the probes say they carry the loss

- Compliant routes. (a) The authors publish the generators (megayak's `e02_channels.py` / `e05_rank.py`, prvsiyan's
  row builder): then the public rows are usable as they are, under the host's "published author code is sufficient"
  [C 748882]. Every team on the fork line needs this, so asking costs one forum post (İlker's approval to post).
  (b) Our rows variant `n80_lpq_c1lib`, already built: the closest emulation of the public construction the run-time
  engine can produce (legacy pool, class-1 rows hide the whole query library, 80 analogs; best leader agreement
  with the public file, 0.867 / 0.780) [V EXPERIMENTS 11-06]. One candidate, chosen for a stated reason, not a sweep.
- Where. `datasets.py assemble --only engine2 --rows-variant n80_lpq_c1lib`, a new dataset slug (as `casmi26-r0-e2own`
  did), pinned by `datasets.py pin`; no code patch.
- Cost. CPU 1 h, one commit run (0.5 GPU h).
- Before a submission. The unseen-structure validation (2.6), pair public rows against n200 against the variant. The
  existing chain validation cannot see it.

### 2.2 Source mask (M)

- Compliant route. Ask the host whether a PubChem depositor flag ("NIST Mass Spectrometry Data Center deposited a
  substance record") is NIST-derived data. It is PubChem metadata, not NIST spectra [V yellow-closure 1.5]; my guess
  is two in three that it is allowed [I]. If yes: `--switch spectral_library_bit=keep`, a pure revert.
- Cost. One forum question. No build.
- Before a submission. The unseen-structure validation measures it directly on real PubChem-tier answers with their
  real bits (the 11-06 replay had to impose the truth's bit).

### 2.3 External reference spectra (E)

- Compliant route. Our own `external_delta.parquet` from `xlib_raw.parquet` (GNPS + MassBank spectra of train
  structures that are not copies of a train spectrum), fed to the frozen cell-36 hook that the public chain uses.
  New module `r0/xlib/delta.py`; new switch `external_spectra: off | own` in `manifest.SWITCHES`; the hook's sha256
  and row-count pins become `PIN_SITES` entries in `patches.py`; the dataset is `casmi26-r0-xlib` version 3.
- Cost. 1.5 days, CPU only. Risk: the author's selection rule for his 751 spectra is prose only, so ours will be a
  larger set, and a train-like library handed to the overlay lost 0.020 on the board [C bill123987]. The hook rescores
  pool candidates inside the pipeline and is guarded by the pipeline's own calibration, which is a different consumer,
  but the risk is the same kind.
- Build only if probe P3 shows a loss of 0.008 or more (section 5). The overlay already covers the rank-1 part.

### 2.4 Growth supplement (G)

- Compliant route. Our own supplement from a pinned PubChem snapshot with `CID-Date` as the cut-off (rule: connectivity
  absent from tier and delta, the tier's organic filter and mass range). New `r0/priors/pop_growth_own.py`; switch value
  `growth_supplement=own`; the ten `growth_pc_*` readers of frozen 34 are redirected the way `OWN_MASK_SITES` redirects
  the mask. 1 day, CPU.
- Not proposed: the rows are fresh synthetic depositions that act as rivals (1.2). Build only if a probe contradicts that.

### 2.5 The fork line's later steps

| Step | Compliant? | Where it goes | Cost | Before a submission |
|---|---|---|---|---|
| Second scorer, fork semantics, public v80 checkpoint | Yes [I]: public kernel, sanpier's published trainer, `train.parquet` only; the host accepts published author code without a rerun [C]. Keep a copy of the kernel source and its version id in the dataset's `PROVENANCE.json`, because bgunshui's training kernel was deleted later (audit row #4) | `scorer_step.py`: new value `blend-v80`; `scorer_blend.py`: a `fork` mode (z over the whole list, no leader pin, `cos` / `fp` / `std` averaged, outsiders scored by the second model). Weights as a private dataset `casmi26-r0-scorer-v80pub` with `#4-v80-*` artifacts, `origin: author-code` (the builder writes `kernel_sources: []`, so a kernel mount would need a builder change) | 1 day, 0.5 GPU h commit run, about +10 min run time | Stage health in one `--validation mix` run. Its public effect is 0.4 of a molecule, so nothing offline or on the board can confirm its size. Our own `blend-s80` exists and is the fallback if the provenance is doubted; its public effect is a coin flip of about +/- 0.006 [I from rows 114, 124, 125] |
| N-1c | Yes: code only, on test spectra; the host allows unsupervised use of relations between test spectra [C 752297]. Reimplement in our code | new `r0/net/n1c.py` and `r0/net_step.py`, switch `net_rerank: off | n1c`, outer cell after base cell 15 and before `r0-xlib-promote` (the fork's order); `LAM` and `TAU` as cell constants | 0.5 to 1 day, CPU; run time under 1 min | Replay on the two R0a validation dumps (400 lists with their spectra), the way `xlib/replay.py` works. Expect about zero; the gate is "no loss on kept answers" |
| Mass prior, mass lead | Yes (constants measured on train's NP examples) | would be an outer cell before base cell 15 | 0.5 day | Not proposed: 0.000 on the board, and the hidden test's precursor correction of 10-07 is an open question (landscape 11-06) |

### 2.6 The instrument: structures no chain model has seen

- What. `aryanawasthiteykik/casmi26-e180-not-in-train`: 14,471 timsTOF spectra of 3,719 Enveda-180 structures absent
  from train, from Zenodo 20436851 + 21346580, CC BY 4.0 [C card and Hemre's note; V the file exists, 50.8 MB]. None
  of the public weights and none of ours has seen them. Usable adducts: [M+H]+ 1,408 spectra, [M+NH4]+ 988 [C].
- Why. `--validation mix` answers are train structures, so it is blind to how a model generalises (README, "Known
  blind spot"). This set is drug-like, so it says nothing about natural products, but it covers the two cells where
  the score is lost: PubChem-tier answers (47 % of lost reciprocal rank) and answers in no database (32 %) [C Hemre].
- Calibration before trust. Run R0a and R0b with `scorer=s80` (no library step) on it. The board says -0.049. If the
  set shows a clear loss for R0b, it sees what the chain validation could not, and model questions can be answered
  offline from then on. If it shows level, either the board loss is public-split regression or the set is blind too;
  then it is used for stage health and the PubChem-tier stratum only, and the retrain line stays closed.
- Where. `validation.py`: `MODES = ('mix', 'ext')`; a new `val_set_ext.py` that builds the test file from a private
  dataset `casmi26-r0-valext` (at most 400 molecules, [M+H]+ / [M+NH4]+ only, stratified by "in the PubChem tier" from
  `pc_ik14.npy` against "in no database"), asserts in the kernel that no metric key is a train key, and leaves train
  untouched (nothing to purge). `val_dump.py` and `val_compare.py` unchanged.
- Cost. One 51 MB download (needs approval), 1 to 1.5 days of code and tests, 4.5 GPU h per run: 9 h for the
  calibration pair, 4.5 h more for the public-rows control. Next week's quota.
- A warning from the field: a reranker *trained* on this kind of set scored 0.08 to 0.17 on the board, because a set
  without library hits teaches distrust of the pipeline's list [C mathleteutd]. It is a paired-comparison instrument
  for its strata, never a training set for a global rule, and every change still has to show zero rank-1 losses on
  the kept and library strata of the existing mix run.

### 2.7 Compliance housekeeping with no score effect

`pc_np`, `pc_lotus_refs` and their `delta_` copies are reproduced byte for byte by `r0/priors/pop_np_lotus.py` [V
yellow-closure 1.3]. Recording our script as their producer in `manifest.r0a.json` closes four of the six open
arrays with identical hashes, so the chain's output does not change. `pc_lsynonyms` and `delta_pc_lsynonyms` are
reproduced to 98.6 % and 99.93 % (snapshot drift); shipping our rebuild would re-draw near-ties, so keep the author's
files, record the rule and the drift, and let the forum question of 2.2 cover it.

## 3. Beyond the fork line

| Path | Evidence | Expected (public and private alike) | Verdict |
|---|---|---|---|
| Joint ranker over all PubChem-tier isomers of the leader's formula | heliosli: 0.477 base to 0.488, 0.489, 0.494 with a private stack, no overlay and no network [C titles; V code comments]. His ranker uses the fold-safe FPNet model 0, the channel score, a retrieval model and NP membership, is fitted on structures none of them saw (in-domain top-1 0.461 against 0.324 for the channel score), swaps rank 1 only above a high margin (in-domain 91 % right) and otherwise inserts at rank 2 [C]. Against: our in-list rerankers lost or tied in all ten board results (rows 111-123), romanrozen's lost 0.021 [C] | +0.005, range -0.005 to +0.017; about 25 % for a real +0.005, 12 % for +0.010 [I] | The one long shot worth a slot. It differs from what we tried in two ways: it retrieves from the tier instead of re-ordering the 25, and it is trained and gated on unseen structures. It needs 2.6 first |
| Candidates for answers absent from every database | I2 probe 0.007, GEN lost, FRIGID pilot killed, heliosli's FRIGID merge +0.001 [C], two forum negatives [C] | about 0 | Stop |
| In-test network beyond N-1c | Hemre's 20 variants within +/- 0.001; the oracle with the neighbours' true structures loses; edges at cosine 0.6 link structures of median Tanimoto 0.19 [C] | about 0 | Stop |
| Adduct bridge in the overlay ([M+NH4]+, [M-H2O+H]+ against [M+H]+ references) | zz3t3rn41's adduct-aware tier at 0.487 = base [C] | 0 to +0.002 | Not now |
| Rank-2 tier for external matches in [0.70, 0.80) | Hemre's replay on the fork's files: +0.94 RR over 450 lists where the reference is outside the pipeline, -0.05 where the answer has none, never touches rank 1 [C] | +0.0005 | Cheap and safe; item 8 |
| Augmented MIST, MS2DeepScore, DreaMS heads, more scorer seeds | measured and closed (EXPERIMENTS 11-06, research 11-13) | 0 or negative | Stop |
| Literature since 2026-10 | one web search today found nothing newer than the 11-06 landscape note; a dedicated sweep is running in another agent | unknown | Not verified by me |

Honest reading: the leaders (0.549, 0.540, 0.536 [V leaderboard]) publish nothing, and the only visible mechanism
above the fork line is a better ranking of PubChem-tier isomers. Everything else in this table is worth under one
public molecule.

## 4. Ranked short list

Ordered by expected gain per unit of effort. "Gain" is my estimate for the public part; the private part is given
where I think it differs.

| # | Item | Expected gain (range) | Evidence | Cost | Compliance risk | How it is measured | Diagnostic submission? |
|---|---|---|---|---|---|---|---|
| 1 | Ask for the missing producers and one ruling: megayak and prvsiyan row generators, dmitriigluzdov's harmonisation script, the host on the depositor flag | +0.005 (0 to +0.030): each answer reverts one R0a difference with no build | [I]; the fork crowd shares the need | 1 h; İlker approves the posts | lowers it | the answer itself | no |
| 2 | Three single-change probes on R0a-xov (section 5), then the targeted fix | +0.008 (0 to +0.025) public, private perhaps half | [V] the -0.034 is real on the board; [I] the split | 3 submissions, 1.5 GPU h, no code | probes are non-compliant controls, labelled as such, never candidates | the board, at 0.008 resolution | **yes, three** |
| 3 | Unseen-structure validation (`--validation ext`) and its calibration pair | 0 direct; it decides items 2, 6 and every model change | [C] the dataset; [I] that it will see what the chain validation cannot | 1.5 days, 9 to 13.5 GPU h, one 51 MB download | none (validation data only) | reproduces the sign of R0a against R0b on the board, or it does not | no |
| 4 | Second scorer in the fork's semantics with the public v80 checkpoint (`scorer=blend-v80`) | +0.003 (-0.006 to +0.003) public; 0 to +0.002 private | [C] two board pairs on one account | 1 day, 0.5 GPU h | low; depends on the public kernel staying public | stage health; size not measurable | no (it is a candidate, not a probe) |
| 5 | Own external-reference delta through the cell-36 hook, or own growth supplement | 0 to +0.006, only if probe P3 shows a loss | [I] | 1 to 1.5 days CPU each | none | replay on the validation dumps; board | no |
| 6 | PubChem-tier joint ranker (`tier_rerank`) | +0.005 (-0.005 to +0.017) | [C] heliosli; against it, ten board results of our own in-list rerankers, none positive | 8 to 10 days, 10 to 20 GPU h | low (own code, `train.parquet`, PubChem tier, the public fold-safe FPNet) | item 3's set, tier stratum: swap precision of 0.85 or more at a fire rate of 5 % or more, paired lower bound above 0, zero rank-1 losses on kept and library strata | no |
| 7 | N-1c in our code, `LAM` 0.25 (`net_rerank=n1c`) | +0.001 public at 0.25 (+0.005 at 0.35); private 0 +/- 0.002 | [C] board; [C] Hemre's replay says about zero | 0.5 to 1 day CPU | none | replay on the R0a validation dumps | no |
| 8 | Rank-2 tier for overlay matches in [0.70, 0.80) | +0.0005 | [C] Hemre's replay on the fork's files | 2 h in `xlib/overlay.py`, replay on ours | none | `xlib/replay.py --rule overlay`, three scenarios | no |

On item 7's setting: 0.35 is the public peak of a curve that falls on both sides and loses in the only local replay.
I list 0.25, the author's value. Choosing 0.35 buys public points with a private expectation at or below zero.

### Stop doing

- Proposing a version because `--validation mix` or `--val-pool-purge` shows a gain for a model change. Keep both as
  stage-health checks and as replay sources for post-processing steps.
- Replacing public weights with our retrains (the R0b line), until item 3 exists and reproduces the board's sign.
  R0b stays what it was built as: insurance for a host ruling against the public weights.
- Last-stage rerankers that re-order the 25 listed candidates (isoxe, FREEZE, FRR, RR): ten board results of ours (rows 111-123) and romanrozen's -0.021 [C], none positive.
- Widening the overlay: more libraries (MSnLib, extlib2, a GNPS mirror), `TAU` below 0.80, any change to `LIB_TAU`.
  Board: -0.004 at 0.72, -0.020 with a train-like library, 0.415 without the guard [C].
- The strict outside-train promotion: 0 proposals in a scored run's commit log, 1,163 structures of which 821 are
  alkylamine amides.
- Network variants, `LAM` sweeps, class-3 generators, augmented MIST, mass prior, more scorer seeds, merged-energy
  references, new catalogue tiers (no answer is absent for lack of a catalogue [C Hemre 11.2]).
- Reading a public difference below 0.008 as a result.

## 5. Board probes: the minimum set

Why probes at all: T and M could in principle be measured on item 3's set, but G and E depend on whether hidden
answers sit in growth rows or match the 751 spectra, which no set of ours can show, and item 3 costs a week before
its first answer. The probes cost three submissions and no code. They conflict with the standing rule "no
diagnostic submissions" and need İlker's explicit exception for exactly this set.

All three change one thing against `ilkeryasin8/casmi26-r0a-xov` (0.450) and are built by the existing builder
(controls run with the non-strict guard):

| Probe | Build flags added to `--preset r0a --switch xlib_promote=overlay` | Reverts | My prior for the result |
|---|---|---|---|
| P1 | `--variant public-engine2` | T: public tables and rows | +0.010 to +0.025 |
| P2 | `--switch spectral_library_bit=keep` | M: public mask with the NIST depositor | 0 to +0.008 |
| P3 | `--switch growth_supplement=keep --variant keep-external-spectra` | G and E together | 0 to +0.004 |

Reading rule, fixed now: +0.012 or more = this difference carries most of the loss; +0.004 to +0.011 = a partial
share, one to three public rank steps; below +0.004 = cleared. Each probe's commit run must show a clean guard report
apart from the intended control artifacts.

| Result | Next step |
|---|---|
| P1 at +0.012 or more | Item 1's posts become urgent (megayak, prvsiyan). Build the one compliant candidate of 2.1 (`n80_lpq_c1lib` rows) and run item 3's T pair to learn whether the loss also exists on unseen structures. If the pair says level, the loss is a public-split effect: keep n200 and stop chasing it |
| P1 below +0.004 | Engine 2 is cleared; n200 stays; the rows variants are closed for good |
| P2 at +0.008 or more | Put the depositor-flag question to the host. Allowed: revert the switch (no build). Not allowed or no answer: accept the loss |
| P3 at +0.008 or more | One more probe with `growth_supplement=keep` alone to split G from E; then 2.3 or 2.4 |
| P1 + P2 + P3 below +0.015 in total | The loss is an interaction or a re-draw from the public peak. One control with all four reverted (expected about 0.484) checks that the builder itself is neutral on the hidden set. After that attribution stops and 0.445 is the compliant baseline |
| Any result within +/- 0.004 of a threshold | Resubmit R0a-xov unchanged once as a placebo, to learn our chain's rerun noise (the fork line reports about 0.002 [C]) |

Not a probe and not proposed: sweeping rows variants or constants on the board. Each probe above answers a question
whose answer changes what we build.

## 6. Schedule (GPU quota resets Saturday 00:00 UTC; about 8 h left this week)

| When | Work | GPU |
|---|---|---|
| 11-16 to 11-20 | Item 1 posts (after approval). Probes P1-P3 if allowed. Code, CPU only: `blend-v80` (item 4), N-1c (item 7) with its replay, `--validation ext` (item 3), rank-2 tier replay (item 8) | 1.5 h (probe commit runs) + 0.5 h |
| 11-21 to 11-27 | Item 3 calibration pair and the public-rows control. Fixes that the probes point to (item 5, or the rows variant). One candidate: R0a-xov + recovered pieces + `blend-v80` | 13.5 h + 5 h |
| 11-28 to 12-04 | Go / no-go on item 6 from item 3's result; if go, features and fit on the fold-0 hold-out, gate on the tier stratum | 10 to 20 h |
| 12-05 to 12-10 | Last candidate builds, byte-for-byte rebuild checks, guard reports. Nothing new after 12-10 | 5 h |

RunPod (4.08 USD) is held back for item 6's feature extraction, if it is started.

## 7. Not verified

- The split of the 0.034 (everything marked [I] in 1.2), and whether any of it exists on the private part.
- Every board score of another account, including heliosli's 0.494 (title only) and the `LAM` curve.
- The contents of `casmi26-e180-not-in-train` (not downloaded): how many structures have an [M+H]+ spectrum, how many
  are in the PubChem tier, and that none is a train structure by the metric key.
- That popwenman's kernel trains on `train.parquet` only (I read alexchilton's description of it and the notebook
  that loads its output, not the kernel itself).
- That the control variants combine with `xlib_promote=overlay` without a patch conflict (flags read in the code, no
  build run today).
- The forum since 11-13 (not read today; another agent is on it) and the literature (one search, no result).
- Our chain's rerun noise on the board.

## Sources

Repo: files named at the top. Team branch: `git show origin/solutions/fusion-v4n:docs/plan/research-2026-11-13.md`.
Notebooks (read as data): `scratchpad/fork-nb/ao/casmi-2026.ipynb`,
`scratchpad/fork-nb/ax59/casmi26-0-492-what-moved-the-board-59-arms.ipynb`, and under `scratchpad/planner/nb/`:
`heliosli/casmi26-0-494-public-demo`, `huichieh/casmi26-lb-0-487-n-1c-ablation`,
`mathleteutd/casmi26-0-492-test-set-network-rerank`, `prvsiyan/casmi-fox-analog-propagation`.
Kaggle CLI, 2026-11-16: `competitions leaderboard`, `kernels list --sort-by scoreDescending`,
`kernels list --user popwenman`, `datasets files aryanawasthiteykik/casmi26-e180-not-in-train`.
