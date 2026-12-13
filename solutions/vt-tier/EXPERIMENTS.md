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

**D pre-registration (2026-11-26, before any D code or run).** Why: B's two-step products reached 34 of 120 H3
truths and the tier itself holds 19 found ones, but VT ranks every window row by the FPNet score `s` and shows only
its top 50 (top 40 to the two spectrum scorers), so a truth outside that cut is never seen by a better scorer. D
widens the cut and re-scores more rows: NEURAL_K ∈ {40 (V0, K 50), 100, 300} with K ≥ NEURAL_K, the same two scorers and weights,
optionally plus the FR 3-25 fragment network (FRNet) score at the weight the stack uses for ranks 3-25. Measured on
a VT-only harness kernel that re-runs VT on run 2's saved pre-VT lists (`j1_h3_after`), so H1 / H2 / H3 and the leaks
are exactly run 2's. Diagnostic reported first: the rank of each H3 truth by `s` inside its window (how many sit in
ranks 41-300). Rule: the same as A's (on H3, calibrated ΔMRR vs V0 ≥ +0.004, 90% lower bound > 0, wins ≥ 2×
losses; on H1+H2, correct leaders demoted ≤ V0's count and ΔMRR ≥ −0.001), with the reach factor 6.3192 from
run 2. If more than one D variant passes, the one with the smallest K that passes is adopted.

**D clarification (2026-11-28, before any full-panel D variant result).** Compare the reconstructed `K=50`,
`NEURAL_K=40` lists to run 2 before evaluating any variant. If at most two molecule IDs differ across the
whole panel, record their IDs and exclude them from both sides of every D comparison, including the V0
control, paired bootstrap and demotion counts. If more than two differ, the experiment fails its parity
check and has no D verdict. The first CPU part-2 attempt flagged one V0 difference before FRNet or any
full-panel comparison ran; the exclusion is based only on this parity check, not variant scores or truth.

Final selection (by 2026-12-13, İlker approves every submission): one submission is the plain 0.509 stack (with our own
tier and prior if R1 and R2 pass), the other is that stack plus every adopted change.

## Results

### 2026-12-07: plan on the 0.531 line, and C2AB (arm a + strict arm b) — pre-registered

Round 10 (Astra, Gemini: `scratch/land1207/brief10.md`, `gemini_r10.md`). Board pattern 0.509 → 0.531: new signals and
narrow, gated overrides of a stage paid; knobs, weights, retrained rankers and blanket bans lost. Plan, in order, each
gated before any submission: (1) C2AB below; (2) AN2's analog chosen among the top 5 by the four scorers' unanimous vote
(offline oracle on enveda-np-examples first: top-5 must reach >= 3 more truths than top-1, distinct scaffolds); (3)
library-leader lock in vanilla formula consensus, only if the count of library_max >= 0.825 leaders it demotes is > 0,
bundled, never alone; (4) four-scorer revert of VT × analog rank-1 switches, only if > 0 lists qualify. Stop the line after
a probe at <= −0.004, or two consecutive probes not above 0.531, or a runtime above 8.6 h.

**C2AB** (`submit/build_c2ab.py` on sanpier's public 0.531, kernel `ilkeryasin8/casmi26-sub-c2ab`): arm a unchanged
(ICE-blind lists, 4/4 neural agreement, top 15); arm b switched on for ICE/GL-covered lists with the stock rule (4/4 neural
agreement, e160 fused margin > 0, top 15 by fused margin) plus a strict condition: every simulator covering the list scores
the challenger above the leader, both finite. Disjoint lists by construction; library_max >= 0.825 skipped. Unit check on
synthetic scores: simulator against or missing → no swap; simulator for → swap; arm a unchanged. Reading vs 0.531: Δ ≥
+0.004 corroborates, Δ ≤ −0.004 rejects, between inconclusive (no retune, no repeat).

**C2AB board: 0.531** (59525301) = the verbatim 0.531 (teammate's s531): inconclusive, no repeat. Arm b changed no public
molecule's reciprocal rank by a visible amount, so it is neither confirmed nor refuted. AN2V is built on the 0.531.

**Step 2 oracle gate** (`harness/an2_oracle.py`, 6 min): 250 np-examples, truth removed from the library; 232 with analog
candidates, 159 AN2-eligible (direct < 0.80). Published ranker (deployed): truth at top 1 for 74, in the top 5 for 91, top
50 for 106 → **17 truths in the top 5 but not at top 1, 16 scaffolds: PASS** (gate 3 / 3). Our ranker: 66 / 91 / 107.
The second stage (do V10/V9/CP/V11 pick the truth among the five?) has no clean offline panel: jnliang's scorers have no
published training split, and every panel we hold comes from train.parquet, so a win there may be memorisation.

**AN2V** (`submit/build_an2v.py`, built, not pushed; base = the 0.531 or, if C2AB is adopted, C2AB): the chosen AN2
molecules' top-5 analog structures join the e160 scoring pool; at the AN2 step the incumbent is replaced only when V10,
V9, V7 CrossPhys and V11 all put the same alternative first with finite scores for all five (unit-checked: unanimous →
change; split, unscored or incumbent first → keep). Eligibility, the 0.5 share, the rank-2 slot and every other stage
unchanged; V11 scores slates jointly, so the extra structures can shift its scores of those lists' other candidates.
Reading vs its parent: as C2AB.

**AN2V board: 0.531** (59565708) = parent: inconclusive. With C2AB this is the second consecutive probe not above 0.531,
so the registered stop rule ends the line: steps 3 (library-leader lock) and 4 (VT × analog revert) are not built.
Same day a teammate's s531u reached 0.532 (team best).

**U2V** (lead's call after the stop rule, on new information): a teammate's s531u (0.532) = the 0.531 with the six-scorer
fusion allowed to move rank 1 on ICE/GL-covered lists without a library match (library_max < 0.825); weak lists are still
restored by STRAT, ICE-blind lists still go to the swap cell. Hypothesis: AN2V tied on the 0.531 because its better
rank-2 analog could not rise past the rank-1 lock; with the lock off where s531u removes it, the fusion can promote it.
Build: `submit/build_an2v.py --unlock` (our rebuild of s531u's rule inside the e160 cell + AN2V), kernel
`ilkeryasin8/casmi26-sub-u2v`; the commit opens the library guard so the unlocked call runs on the visible lists.
Reading vs s531u's 0.532: ≥ 0.536 corroborates, ≤ 0.528 rejects, between inconclusive.

**U2V board: 0.532** (59607179) = s531u: inconclusive. The rebuild of s531u's rule scores the same as the teammate's
original, and AN2V on the unlocked base again changes no public molecule visibly. Three probes of AN2-side or rank-1
gating (C2AB, AN2V, U2V) have now tied their parents; no further overlay on this line from this lane.

**REV** (lead asked for one more idea on 0.532; Gemini r12's first remaining hole, `scratch/land1209/gemini_r12.md`):
every rank-1 rule on this line compares same-formula candidates only, so a wrong leader put first by the V66AG VT ×
analog agreement (possibly of another formula) is never challenged. Arm r in the swap cell, on our 0.532 rebuild (u2v):
agreement changed the leader's metric key (`submission_before_agree.csv` vs `submission_pre_overlay.csv`), that leader is
still first, the old leader is in ranks 2-25, library_max < 0.825, all four neural scorers score both and prefer the old
leader, no simulator that scored both disagrees → old leader to rank 1, current to rank 2; top 15 by the weakest z margin;
arm a unchanged and first. Unit check on synthetic files: unanimous → revert; split, unscored or library-guarded → none.
`submit/build_rev.py`, kernel `ilkeryasin8/casmi26-sub-rev`. Reading vs 0.532: ≥ 0.536 corroborates, ≤ 0.528 rejects.

**REV commit:** 0 errors; arm r ran (both agreement snapshots present), 0 eligible on the visible lists, as expected.

**COSU** (public watcher, 2026-12-10): cosmorin's public 0.532 (`cosmorin/how-to-reach-silver-casmi26-0-532-reproduction`)
= the 0.531 + a new last cell re-fusing ranks 2-25 (rank 1 kept) with 8 self-trained scorers + the four e160 scorers. It
does not touch rank 1; s531u (0.532) only touches rank 1 on covered, unmatched lists. Two public +0.001 changes on
disjoint ranks → stack: `submit/build_an2v.py --base <cosmorin> --unlock --no-vote`, kernel `ilkeryasin8/casmi26-sub-cosu`
(1.015 MB). Reading vs 0.532: ≥ 0.535 corroborates stacking, ≤ 0.529 rejects, between inconclusive.

**Board (2026-12-11):** COSU **0.534** (+0.002 vs both parents; under the pre-registered ≥ 0.535 gate, so inconclusive
as evidence that the two changes add, though it is the team's best public score). REV 0.532 = u2v (inconclusive; arm r
either fired on few hidden lists or broke even). No retune or repeat of either, per the reading rule.

**Round 13** (lead: keep searching; `scratch/land1211/brief13.md`, answers `astra_r13.md`, `gemini_r13.md`, `gemini_r13b.md`).
Both advisors: no wholesale weak-group skip, nothing beyond rank 25 from cell 39 (it featurizes the top 25 only), no
offline MRR on train-derived panels for cosmorin's models (training split unknown). Rank-1 gates: Astra's strict one
(4/4 jn4 + both simulators + cell 39's rank-prior score) is close to a no-op on COSU because s531u already lets the
six-scorer fusion promote such challengers; Gemini's 3/4 jn4 + 7/8 self8 rescue has a guessed margin and the 3/4 rule
lost 0.004 at cap 40 — neither built. Gemini's analog rescue (analog top 2-10 into rank 3) not built: `analog_cands.json`
stores SMILES for the top 5 only, AN2V already put those five in the scoring pool (tie), and the reach beyond COSU's
top 25 is unmeasured (held-out: 17 truths at analog ranks 2-5, 8 at 6-10, of 177 eligible).

**R2P** (Astra's first pick; `submit/build_r2p.py`, kernel `ilkeryasin8/casmi26-sub-r2p`, base COSU): after cell 39, on
lists outside STRAT's weak group with library_max < 0.80, where cell 39 moved the incoming #2 to ranks 3-5 and put a
same-formula structure with another metric key at #2, and ICEBERG and GLACIER both scored both and both strictly prefer
the incoming #2, the two swap back. One pair per list, no cap, rank 1 untouched; scoring rerun fails closed to cell 39's
list. Unit-checked: both simulators for → swap; one against, one unscored, weak, shielded or old #2 below rank 5 → none.
Expected effect small (a rank 3→2 fix is about +0.0013 public). Reading vs COSU 0.534: ≥ 0.538 corroborates, ≤ 0.530
rejects, between inconclusive; no retune, no repeat.

**R2P commit and board:** 0 errors; shield-off dry run on the 12 scored visible lists: cell 39 kept the incoming #2 on 10
and replaced it with a structure of another formula on 2 → 0 eligible. Board **0.534** (59702887) = COSU: inconclusive,
no retune or repeat. Cell 39 seldom moves rank 2 within a formula, so the disagreement R2P tests is rare.

**Round 14** (`scratch/land1212/brief14.md`; Astra, Gemini `gemini_r14.md`, Fable 5.2): all three say stop reordering
overlays. Gemini offers one cross-formula rank-1 swap by cell 39's twelve scorers (COSU-R1); Fable and Astra reject it
(rank-1 loosenings only lost here; V11 is an isomer scorer z-scored across formulas). Fable's one probe, AN2W, is
candidate recall, not reordering: in STRAT's weak group the answer is at rank 1 or absent (ranks 2-25 hold about 0.001,
`scratch/land1209/strat_cells.txt:12-15`), and the analog dump has no footprint there (VT does not act in that stratum;
STRAT undoes AN2). **AN2W:** last cell; weak-group lists with analog direct < 0.80: the dump's top 5 stored structures
(ranker order, minus rank 1's metric key) enter at ranks 2-6, tail de-duplicated, cut to 25; rank 1 byte-identical.
**Offline gate first** (`harness/an2w_replay.py`, vh3's 420 held-out molecules, base = arm PUB, weak proxy = vh3's VT
stratum; no cosmorin/jnliang model involved): as RP — calibrated net RR ≥ +1.0, ≥ 3 improved from ≥ 2 scaffolds,
losses ≤ improved / 3. Fail → not built. Pass → one board probe on COSU: ≥ 0.538 corroborates, ≤ 0.530 rejects.

**AN2W gate: FAIL** (`scratch/analog/an2w_replay.json`, 90 s): 118 eligible lists (of 210 in the stratum), all changed,
407 structures inserted. MRR 0.5519 → 0.5587 raw (+2.86 RR): 23 improved (20 h3, 21 scaffolds; 8 truths new to the list),
**26 losses**, 24 of them non-h3 (nphard, e180, npref0: truths at ranks 2-6 pushed down), −3.89 RR. Calibrated net
**−2.23** (gate +1.0); losses 26 > 23 / 3. In vh3's stratum the answer is not "rank 1 or absent": the tail still carries
the non-h3 answers that five inserts push down. Not built, no board probe.

**Lead (12-12): keep probing.** Three one-change probes on COSU, all on cell 39 (ranks 2-25, KEEP1 kept, so rank 1 is
never moved; the only mechanism that gained on this board since 0.531):
- **LIBX** (`ilkeryasin8/casmi26-sub-libx`): cell 39's library shield off (`NEON17_LIB_SHIELD_TAU` 0.80 → 9.0): ranks 2-25
  of library-matched lists are re-fused too (self8 only there: e160 skips library_max ≥ 0.825, so no jn4 scores). New
  population for a mechanism that gained on the unmatched one.
- **WLOG** (`casmi26-sub-wlog`): `NEON17_W_LOG` 0.31 → 0.62, twice the twelve-scorer weight against the rank prior.
- **SIMX** (`casmi26-sub-simx`): ICEBERG and GLACIER join cell 39 on covered lists, z-scored within each formula group
  (0 elsewhere), 20 % of the linear signal: `lin = 0.8·z(lin) + 0.2·mean(sim z)`. Unit-checked on a synthetic list.
Builders: `submit/build_swap.py --patch` (LIBX, WLOG); SIMX via the same `build()` with two patches (bridge exports
`_ice_out`/`_gl_out`; the fusion line before `z_lin`). Reading each vs COSU 0.534: ≥ 0.538 corroborates, ≤ 0.530 rejects,
between inconclusive; no repeats.

**Commit runs:** all three 0 errors. LIBX: shield off, 12/12 visible lists re-fused, top 5 changed on 8, rank 1 on none.
SIMX: simulator column active on all 4 self-test lists. **WLOG board 0.527** (59746445): −0.007 vs COSU, **rejected**. The
twelve scorers at double weight push answers down ranks 2-25: cell 39's 0.31 is at or above the useful weight, and the
incoming order (e160 fusion, ICE/GL, library evidence) carries information the neural columns lack.

**After WLOG's loss** (lead: one or two more submissions, then none): SIMX submitted (59780757); LIBX not submitted (it
widens the neural reorder that WLOG showed to over-reach, onto lists where only self8 scores). **WHALF**
(`casmi26-sub-whalf`): `NEON17_W_LOG` 0.31 → 0.155, the other side of the weight WLOG tested. Submitted only if its commit
run is clean (no Traceback, w_log 0.155 in the audit, rank 1 unmoved). Reading vs COSU 0.534 as above.

**Board:** SIMX **0.532** (59780757, −0.002) and WHALF **0.533** (59783117, −0.001): both inconclusive. With WLOG 0.527,
the weight curve on the public board is 0.155 → 0.533, 0.31 → 0.534, 0.62 → 0.527: cosmorin's published weight is at or
near the best, and adding the simulators to cell 39 brings nothing visible. Lead's submission budget for this line is
spent; COSU 0.534 stays the team's best public score.

**Round 15** (lead: can real recall still be built? `scratch/land1213/brief15.md`; answers `astra_r15.md`,
`gemini_r15.md`, `fable_r15.md`). Gemini and Fable: no — de novo models (DiffMS, FRIGID, MADGEN, MS-BART) have tiny
incremental recall without the true formula (our FRIGID pilot: 0-1 of 50 novel NPs) and do not fit the ~1 h spare T4
runtime; extra catalogues are already in the pool. Astra: one cheap check worth six hours — Tay et al.'s 67M generated
natural products (figshare 22639369, CC0, 59 GB, trained on COCONUT). Lead: try it. **Stage 1 gate**
(`harness/tay_oracle.py`): read only the file's InChIKey column (a byte range), count panel truths present by connectivity
key. Panels: NP (250 np-examples), NPX (NP without a catalogue row in the v2 pool: class-3-like), TRX (train structures
whose only pool row is their own, for scale). VT tier not excluded, so counts are upper bounds. **NPX in Tay < 8 % → stop.**
Pass → stage 2: exclude VT-tier members, then a mass index and a weak-group insert replay before any build.

**Tay stage 1** (`harness/tay_oracle.py`, `scratch/tay/tay_oracle.json`; presence by a streamed scan of the InChIKey
column that keeps only panel keys — a 67M-key Python set was too slow): NP 140 / 250 in Tay (56 %; most
np-examples are COCONUT structures the generator was trained on), **NPX 6 / 17 (35 %)**, TRX 9,913 / 248,440 (4.0 %).
The registered gate (NPX ≥ 8 %) passes on 17 molecules; the large class-3-like panel (TRX) is at half the gate.
**Ranking check before stage 2** (formula counts from a streamed pass over the InChI column, 67,064,204 rows, 1.70M
formulas, `scratch/tay/formula_counts.json`): a Tay hit shares its formula with a median **18,274** Tay structures for NPX
hits (none ≤ 100), 5,637 for NP hits, 1,082 for TRX hits (16 % ≤ 100). Placing one answer among thousands of same-formula
generated isomers needs a scorer far beyond what failed with fewer decoys (the VT tier's 47.7M one-step derivatives scored
0.000 in the weak group). **Stopped before stage 2**: presence is real, rankability is not; no build, no submission.

### 2026-12-07: e160own, the public 0.526 with our analog ranker — board 0.523 (−0.003 vs verbatim)

Round 9 (Astra, Gemini: `scratch/land1206/brief9.md`): control for any work on the 0.526 line. `submit/build_swap.py --own`
on jnliang's e160 (`scratch/land1206/nb/`). Commit run COMPLETE, `analog_audit.csv` present; the run log could not be
fetched (API 429 while paging the output listing), so the e160 cell's status is unverified. **Board 0.523** against the
verbatim e160 at 0.526 (teammate's 59466006, same day): about one public molecule. On the 0.521 line the same swap tied
(k521own = 0.521), so [INFERENCE] either our ranker's AN2 choice differs on one public molecule here, or the e160 cell did
not apply in our run. Provenance note: jnliang's v7/v9/v10/v11 scorer datasets ship weights and model code but no
training code; his public kernels include none.

### 2026-12-05: B1, BRICS recombination of analog parents for class 3 — FAIL (3 / 250 new truths)

Round 8 (Legends' `k3_fz3` C3 insertion seen in `scratch/land1205/r_forum.md`; Astra / Gemini r8 lever 4-5). Question
before any scoring work: do mass-matched BRICS recombinations of a molecule's spectral-analog parents contain the true
structure where the analog channel's own edits do not?

**Pre-registration** (before any product is generated): panels (a) the 250 enveda-np-examples structures (closest to
test; query = their own train spectra, `qspecs_of`), (b) vh3's 120 h3 molecules (query = vh3 test spectra; biased toward
VT by construction, reported only). Library = analog library minus every panel structure's raw InChIKey14 and minus any
structure with Morgan-2 Tanimoto >= 0.999 to that molecule's truth. Parents = V66AG `neighbours()` (edit-path mass
shifts, modcos >= 0.5, >= 4 peaks, top 8). Products = RDKit `BRICSBuild` over the union of the parents' `BRICSDecompose`
fragments (max depth 3, at most 200,000 products or 90 s per molecule), kept when the exact mass is within 10 ppm of a
query neutral mass. Analog reach = truth among V66AG `generate_candidates` of the same parents. Keys = tautomer-canonical
InChIKey14. Gate on panel (a): truth among BRICS products and not among analog candidates for >= 5% of the molecules
(>= 13), from >= 3 answer scaffolds, with median kept products per molecule <= 5,000 (scoreable in the notebook).
Fail → B1 stops here. Pass → a scoring stage is registered separately.

Result (`harness/brics_reach.py`, 68 min, 6 workers; `scratch/brics/`):

| panel | molecules | with parents | analog reach | BRICS reach | BRICS only | median / p90 kept products |
|---|---:|---:|---:|---:|---:|---:|
| np-examples (gated) | 250 | 244 | 166 | 33 | **3** (3 scaffolds) | 0 / 6 |
| vh3 h3 (reported) | 120 | 99 | 68 | 11 | 0 | 0 / 8 |

3 of 250 = 1.2% (gate 5%, 13): **FAIL**, B1 stops. Random fragment recombination of the parents almost never lands on the
query's neutral mass (median 0 kept products), and when it reaches the truth the analog channel's edits already hold it
in 30 of 33 cases. Note for the record: the 90 s alarm did not bound h3 (median 942 s; BRICSBuild spends the time inside
RDKit reaction calls, where Python signal handlers wait). Side fact: with the truth removed from the library, V66AG's
edit candidates contain it for 166/250 np-examples (66%), so the analog channel's limit there is ranking, not reach.

### 2026-12-05: G1, VT rank-1 guard (`c1 = inf`) at the deployed `kmax = 1` — offline pass, board 0.517: inconclusive, not adopted

Round 8 (Astra, Gemini, `scratch/land1205/brief8.md`): the vh3 study's rule C (`c1 = inf`: VT may not insert at rank 1)
gave +0.0123, 10 W / 0 L at `kmax = 10` but was kept off by its literal trigger; Astra re-read `own.json`: V0 had two H3
rank-1 *insertions* and zero correct rank-1 *wins*, so the recorded reason (line ~459) was wrong. Never on the board.
The public 0.521 line runs `kmax = 1`, so the effect was replayed at that setting (vh3, verbatim VT merge, OWN analog
agreement after VT, 420 molecules). Note: this replay ran in parallel with, not after, the gate below being written
(Astra's gate, set without seeing it).

| VT rule (then OWN agreement) | MRR | e180 | h3 | nphard | npref0 |
|---|---:|---:|---:|---:|---:|
| kmax 1, c1 1.5 (deployed) | 0.5584 | 0.8174 | 0.0496 | 0.7025 | 0.8349 |
| kmax 1, c1 inf | **0.5640** | 0.8246 | 0.0454 | 0.7125 | 0.8492 |

c1 inf vs deployed: **9 W / 1 L**, net +2.33 RR raw; non-h3 +2.83, h3 −0.50 (one simulated class-3 truth VT had put at
rank 1); calibrated +2.75 RR = **+0.0066**. Gate (Astra r8): calibrated ≥ +0.005 overall and no correct control leader
lost: **PASS**. Board probe: k521own + `'c1': 1.5` → `'c1': 1e9` in VT_RULE (the same rule object feeds V66AG's
re-merge), kernel `ilkeryasin8/casmi26-sub-k521c1`. Reading (Astra r8): Δ ≤ −0.006 veto; −0.005 … +0.003 inconclusive,
no retuning or repeat; ≥ +0.004 corroboration.

**Board: 0.517** (59367507) vs k521own 0.521: −0.004, inside the registered inconclusive band; not adopted, no retune or
repeat. Against the vh3 forecast (+0.0066) this is the second harness-positive change in two days that the board did not
confirm (WS5 −0.006, G1 −0.004). [INFERENCE] VT's rank-1 inserts are worth more on the public molecules than on vh3's
held-out train NPs, or one public molecule flipped; the board cannot tell which.

### 2026-12-04: WS5, analog ranker on the full hold pool — CV and vh3 gates pass, board 0.515: rejected

Board state: k521own (kozykappa's public 0.521 with our ranker) = **0.521**, team best; kou521as (koushikrudra's AN2
0.521 + AS355) = 0.521, so the two public 0.521 changes overlap. The ranker is the one component of the 0.521 line that
is ours; it was trained on 3,000 of the 18,541 eligible hold queries.

**Pre-registration** (before any new row or model): same recipe as WS1 (library, `exclude_struct`, fold0 FP logits,
published LightGBM parameters and 300 trees, 19 features), queries = the whole eligible pool (`train_rows.py --n 18541
--tag _full`). Gates, in order: (1) 5-fold query-grouped CV on the full rows: a model fit on the folds' WS1-sized subset
(the WS1 queries only) vs one fit on all training-fold queries, both scored on the same held-out queries; adopt only if
top-1 among queries with a positive rises by >= 1.0 point; (2) vh3 replay (`eval_vh3.py --own`): MRR >= OWN and wins >=
losses vs OWN; (3) board: k521own with the new ranker; >= 0.522 adopted, 0.521 overlap, <= 0.520 rejected.

Rows (`train_rows.py --n 18541 --tag _full`, batched after the first unbatched run swapped out at 3,750 queries):
2,095,644 rows in the 5,113 queries with a positive. Gate 1 (`cv_ranker.py`, 5 folds, same held-out queries): top-1
0.504 → **0.532 (+2.8 points, PASS)**, MRR@25 0.632 → 0.659. Gate 2 (`eval_vh3.py --own own_ranker_full.txt`): MRR 0.5523
vs OWN 0.5521, **4 wins / 2 losses vs OWN (PASS)**; the wins are h3 (3 rank gains, 1 new at rank 6), the losses nphard
(2 → 3, 16 → 18). Reproduction share vs PUB rises from 71% to 100% (7/7). Not gated but recorded: with h3 ÷ 6.32 the
vh3 difference is −0.13 RR, i.e. the harness cannot separate the two rankers. Board probe per the registration:
`submit/build_swap.py --own --ranker own_ranker_full.txt` on kozykappa's 0.521 (dataset version 2 of
`ilkeryasin8/casmi26-analog-own`), kernel `ilkeryasin8/casmi26-sub-k521full` v1.

**Board: 0.515** (59353420), −0.006 against k521own's 0.521 on the same notebook: rejected by the registered reading;
the 3,000-query ranker stays. Better held-out top-1 on library queries did not carry over: the ranker's job on the board
is the VT × analog agreement, which neither CV nor the harness (calibrated) could see, and one or two public molecules
moved the wrong way. Lesson recorded: CV on library self-retrieval is not a proxy for this component's board effect.

### 2026-12-04: RP, VT × analog agreement outside VT's stratum — FAIL (calibrated net −0.005 RR)

Round 7 (Gemini r7 step 1; `scratch/land1201/gemini_r7.md`): V66AG's agreement only acts where VT itself merges (vh3: the
210 molecules of `vt_strat.json`); for the other 210 VT is blocked and the final list equals the pre-VT list, although
vh3's VT records exist for all 420.

**Pre-registration** (before any replay): arm OWN-RP = OWN (WS1 ranker, the deployed one) plus, for every molecule
outside `vt_strat.json` with analog direct score < 0.80 and a VT record: keep only the VT candidates the analog dump
supports (V66AG's bonus > 0), add the bonus, re-order, and merge onto the pre-VT list with the deployed VT_RULE
(verbatim `merge`). Molecules inside the stratum are untouched. Gates vs OWN over 420: calibrated net RR (non-h3 ΔRR + h3
ΔRR / 6.32) >= +1.0 unit; >= 3 improved molecules from >= 2 answer scaffolds; losses <= improved / 3; no correct non-h3
leader lost. Pass → one board probe on k521own; the board reading as WS5's.

Result (`eval_vh3.py`, arm OWN-RP; `scratch/analog/eval_vh3_rp_ws1.json`): 122 eligible molecules, 24 lists changed, 4
leaders changed. MRR 0.5521 → 0.5620 raw (+4.13 RR): **14 improved, all h3** (12 enter at rank 3 through VT_RULE's
`fill` block, 1 at rank 1), **3 losses, all non-h3**: nphard m_eb022e rank 1 → 3 (rank-1 insert), nphard 5 → 6, e180
4 → 6. Calibrated net (h3 ÷ 6.32) **−0.005 RR** (gate +1.0), one correct non-h3 leader lost: **FAIL**. Without rank-1
inserts the arithmetic still stays below the gate (≈ +0.6 calibrated), so no variant is run. The raw h3 lift is the same
mechanism as koushikrudra's AN2 (analog structures at rank 2-3 where VT is blocked), which moved the board ~+0.001.

### 2026-12-04: diagnostic D, measured spectra of a candidate's structural neighbours as isomer evidence — FAIL (5 fixes / 8 breaks)

Round 6 (Astra #1, simplified; `scratch/land1201/brief6.md`, `astra_r6.md`): the dominant loss is a wrong same-formula
leader (64/73 in diagnostic B). Diagnostic C used simulated spectra and failed; D uses **measured** library spectra of
each candidate's closest library relatives: if X is right, X's near relatives should fragment like the query.

**Pre-registration** (before any score is computed): vh3 own run, final lists `sub_k_vt.csv`, all 420 molecules.
Library = analog library (train minus enveda-180) minus the 420 answers' raw InChIKey14 and minus any structure with
Morgan-2 (2048) Tanimoto >= 0.999 to that molecule's answer. For each of the top 5 candidates X: neighbours = the 5
library structures with highest Tanimoto >= 0.6 to X, X itself excluded; evidence ev(n) = best V66AG modified cosine
(`modcos`, FRAG_TOL 0.02, >= 4 matched peaks) between any of the molecule's query spectra (first 6, `qspecs_of`) and
any library spectrum of n with the same adduct; S(X) = max over n of Tanimoto(X, n) · ev(n), 0 without evidence.
Rule: among ranks 2-5 with the leader's molecular formula, the challenger with the highest S moves to rank 1 when S(c)
>= 0.5 and S(c) − S(leader) >= 0.15. Gates: net reciprocal rank >= +2.1 units over 420 (= +0.005 MRR), fixes from >= 3
answer Murcko scaffolds, breaks <= fixes / 3. Reported, not gated: pairwise accuracy S(truth) > S(wrong isomer) over
top-5 pairs where both have evidence. No threshold is changed after the first score.

Result (`harness/nbr_isomer.py`, 4 min): 1,925 candidates scored, 795 with neighbour evidence; 37 swaps, **5 fixes / 8
breaks, net −0.58 RR** (gate +2.1), fixes from 5 scaffolds, breaks > fixes / 3: **FAIL**. Pairwise, over the 247
truth-vs-wrong-isomer pairs where both have evidence, S puts the truth higher 68.8% of the time, but the list's own order
already does 85.0%; S is right where the list is wrong 20 times and wrong where the list is right 60 times. Measured
relatives carry signal, just less than the core engine already uses. Not adopted; not built as a feature.

### 2026-12-03: WS2, an375 = 0.517 analog line + exp375's four changes — board 0.517, overlap (not adopted)

exp375 (shalukumari456, public 0.516) differs from ishankarnick's 0.512 in exactly four code cells (cell-by-cell hash
diff, `scratch/land1201/nb/`): NPX_LAM 0.35 → 0.38; an NLC neutral-loss-consistency cell before VT (900 s cap); a
formula-consensus evidence overlay after VT; the guarded ICEBERG/GLACIER v2 re-rank last. `submit/build_an375.py`
adds those four, byte for byte, to an517own (dennis6886's 0.517 with our ranker): NPX weight as a global before the NPX
cell, NLC before the analog/VT block, V66AG's agreement kept immediately after VT (its exact-merge guard needs VT's own
output), dennis6886's tail restore, then exp375's two cells, then the proof cell; ICEBERG/GLACIER datasets attached.
Notebook 947,725 bytes. Kernel `ilkeryasin8/casmi26-sub-an375` v1.

Reading fixed before the score: the two parents scored 0.517 and 0.516 on 0.512 bases (+0.005, +0.004). an375 >= 0.519
is read as the two adding; 0.517-0.518 as overlap (keep the simpler an517own line); <= 0.516 as conflict. Differences
below 0.004 are one molecule and do not establish additivity on their own.

Commit run: 0 errors; NLC ran on 400 lists (no reorder on the visible placeholder), formula consensus changed 12 lists
/ 1 leader, ICE+GL v2 scored 11/12 (selftest ok). **Board: 0.517** (59298910) = an517own: by the fixed reading the two
gains overlap; the simpler an517own line stays.

### 2026-12-03: WS3a, external neighbour libraries for the analog channel — FAIL

**Pre-registration** (before the run): neighbour library = deployed (train minus enveda-180) + ExtLib GNPS-full without
NIST-named rows + MassBank harmonized without the CASMI subset (`analog/common.py` `load_extended_library`), raw
InChIKey14 keys, our ranker unchanged; vh3 replay as WS1. Kill unless >= 3 molecules improve over OWN from >= 2 Murcko
scaffolds with no loss.

Result (`eval_vh3.py --lib ext`): EXT MRR 0.5515 vs OWN 0.5521: **0 improved, 1 loss** (h3), agreement on 36 molecules
either way. External GNPS/MassBank spectra add no usable neighbour for these held-out molecules; 93% of their rows are
already train rows (extlib review 2026-10-09). Killed; the train-only library stays.

### 2026-12-02: WS1, reproducible V66AG analog ranker — MRR gate pass, retention gate FAIL (71% < 90%); board probe built

Plan of record: Astra + Gemini round 5 (IlkerOS `plan-2026-12-02.md`). V66AG's +0.005 (public 0.517) comes from its VT x
analog agreement (`ANALOG_MODE='dump'` + `_vt_agree`), not from inserted analogs; its ranker's training code is not
published. Code: `analog/` (V66AG's analog_core/gen/fpnet/frag_rescore unchanged + our `common.py`, `train_rows.py`,
`train_ranker.py`, `eval_vh3.py`).

**Pre-registration** (before any training row or evaluation): library = train minus enveda-180 (1,222,450 spectra,
94,550 structures); queries = 3,000 structures (seed 0) of the fold-safe split's `hold` fold in the library, minus the
420 vh3 answers and the 250 np-examples; each with its own spectra and `exclude_struct`; label = candidate with the query's
InChIKey14; FP features from `fpnet_fold0` in both slots (A+B saw all train); LightGBM with the published file's exact
parameters and 19 features. Evaluation on vh3's 420 molecules (library minus the answers, fold0 FP logits, V66AG's
agreement replayed with the verbatim VT merge and vh3's VT_RULE). Gates: OWN keeps >= 90% of the molecules PUB improves
and MRR(OWN) >= MRR(PUB) − 0.002; tautomer-keyed dump (OWN-T) adopted only with Δ >= 0 and no correct leader lost.

Training rows: 2,300 of 3,000 queries have candidates, 884 have the answer among them; 338,924 rows in those groups.

| arm (vh3, 420) | MRR | vs BASE |
|---|---:|---|
| BASE (vh3 final lists) | 0.5486 | |
| PUB (published analog_ranker3) | 0.5519 | +0.0033, 7 wins / 0 losses (all in h3) |
| OWN (ours) | 0.5521 | +0.0035, 9 / 0 |
| OWN-T (tautomer-keyed dump) | 0.5521 | = OWN (0 changes) |

Reproduction gate: PUB improves 7 molecules, OWN keeps 5 (71%, gate 90%: **FAIL**); MRR(OWN) − MRR(PUB) = +0.0002
(pass). OWN improves 4 molecules PUB does not. The harness confirms V66AG's mechanism (gains only on simulated class-3
h3 molecules, no loss anywhere). Tautomer join: no effect, not adopted. Agreement acted on 29 (PUB) / 36 (OWN) molecules;
122 molecules sit outside VT's stratum.

Board probe (decided by the lead's "go big", not by the gate): `submit/build_an517.py` = dennis6886's public 0.517 V66AG
reproduction (Apache 2.0) with one inserted cell copying our ranker from `ilkeryasin8/casmi26-analog-own` (ranker +
training code) and `ANALOG_MODEL` pointed at it; kernel `ilkeryasin8/casmi26-sub-an517own` v1. Commit run: 0 errors,
our ranker loaded (sha256 checked), analog candidates for 290 visible molecules in 424 s. **Board: 0.517** (submission
59273643), equal to the public model's notebook: the 0.517 line now has a ranker with published training code.

### 2026-12-02: diagnostic C, differential forward-model evidence between isomers — FAIL (3 wins / 31 losses)

**Stage trace first** (vh3 own run, 10 saved stage snapshots, the 185 nphard + npref0 molecules): of the 73 not at rank 1
at the end, 67 were never at rank 1 at any stage (core-engine ranks 2: 25, 3: 16, 4: 6, 5: 8, 6+: 11); rank 1 lost at VT 4,
UNIQ 1, ExtLib 1; gained at network 2, UNIQ 1, NPX 1. **64 of the 73 wrong leaders have the truth's molecular formula.**
The in-pool loss is same-formula isomer ranking inside the core engine; post-processing barely touches it. Both
advisors, independently, proposed scoring isomers on peaks predicted for one candidate and not the other.

**Pre-registration** (before any prediction; scripts `harness/isodiff_build.py`, `harness/isodiff_score.py`, kernel
`ilkeryasin8/casmi26-isodiff-dump` v3: the shipped ICEBERG 2.1 / GLACIER runners unchanged except one call that dumps
each prepared predicted spectrum). Panel: the 185 molecules' core-engine lists (`sub_a_pre_network.csv`); leader + same-
formula candidates at ranks 2-6; all 185 scored, correct leaders included. For a pair at one covered query spectrum,
exclusive peaks of A = predicted A peaks >= 5% with no B peak within 0.01 Da / 20 ppm; support = exclusive peaks found
in the query (>= 1%), summed over spectra and both models. A challenger beats the leader at support margin >= 2; the
largest margin takes rank 1. Gates: >= 12 callable molecules, >= 75% of decided truth comparisons favour the truth,
net corrected leaders >= 3 on the 185 core lists.

Kernel v1-v2 failed at setup (Kaggle image is Python 3.13, the package ships a cp312 RDKit 2025.3.6); v3 installs the
cp313 RDKit 2025.3.6 from `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` as the frozen 0.465 pipeline does
(`_claw_preseed_site`). ICEBERG and GLACIER each scored 829 candidates of 157 molecules (28 have no covered spectrum).

| | value |
|---|---:|
| callable molecules / decided truth comparisons | 98 / 270 |
| decided comparisons favouring the truth | 72.2% (gate 75%) |
| swaps the rule makes | 49 |
| core lists: correct leaders before → after | 114 → 86 (**3 wins / 31 losses**) |
| final lists (no gate) | 112 → 84 (3 / 31) |

**Verdict: FAIL.** Pairwise the exclusive-peak count leans to the truth (72%), but with up to five challengers per list
one false call is enough to swap, and the correct leaders lose far more often than wrong ones are fixed. Exclusive
positive-mode ICEBERG/GLACIER peaks do not separate same-formula natural-product isomers well enough to move rank 1;
consistent with ICE+GL adding +0.000 on the 0.512 base. Not revived by tuning the margin (that would be fitting on
these 185). The negative-mode ISDB/CFM-ID arm was not run.

### 2026-12-02: xr512 — ExtLib rescue cell on the public 0.512 notebook (submitted)

`submit/xadduct_cell.py` (diagnostic A's rule as the last notebook cell, deployed-overlay abstention recomputed, the
`library_max >= 0.90` shield honoured, no leak guard: copies of a query acquisition cannot exist in the hidden test),
builder `submit/build_xr512.py` (ishankarnick's public 0.512, Apache 2.0, unchanged + the cell). Offline replay on vh3:
3 rank-1 moves, exactly the three same-acquisition copies diagnostic A's leak guard removes; m_c63c70 not moved because
the deployed overlay already promotes it through such a copy. Kaggle commit run: 0 errors, 0 rescues on the visible
placeholder (every molecule shielded or promoted), 29 s. Submitted as 59246993.

### 2026-12-02: diagnostic B, where held-out NP answers are lost — in-pool recall is solved, the loss is ranking

Script `harness/loss_classes.py`. Data on disk: the vh3 own run (0.509 stack), nphard (150) + npref0 (35) held-out
natural products whose answer is in the pool and has no external reference (class 2), final lists `sub_k_vt.csv`.
**Pre-registration** (before the decomposition): classes R1 / R2 / R3 (ranks 3-25) / MISS-WIN (not in the 25, truth mass
within 10 ppm of a query's neutral mass) / MISS-MASS (outside every window). Rules: ISDB or discriminating-fragment work
only if MISS-WIN + R3 >= 19; mass/adduct repair only if MISS-MASS >= 3; R2 count = ceiling of any rank-2 → 1 adjudicator.
Limits stated in advance: answer in the pool by selection (true absence cannot occur), nphard queries selected within
5 ppm, vh3 lists optimistic (train-provenance leak). The 189 external NPs need a full-stack Kaggle run and are not used.

| group | R1 | R2 | R3 | MISS-WIN | MISS-MASS |
|---|---:|---:|---:|---:|---:|
| nphard | 87 | 22 | 40 | 1 | 0 |
| npref0 | 25 | 6 | 4 | 0 | 0 |
| **total (185)** | **112** | **28** | **44** | **1** | **0** |

Reading: when the answer is in the pool, the stack lists it in the 25 for 184 of 185 molecules; nothing is lost to mass or
adduct lookup. The in-pool loss is ranking: 72 molecules (39%) sit at ranks 2-25. The ISDB rule fires (R3 = 44), but on
the R3 half only: retrieval of in-pool answers beyond rank 25 has no headroom (1 molecule), so any ISDB work is a
re-ranking signal, the role ICEBERG/GLACIER already plays (+0.000 on the 0.512 base). Mass repair: no build (0).
[INFERENCE] With in-pool molecules near 0.70 here and 0.51 on the public board, the rest of the gap is answers outside
the pool and the harness's optimism; this run cannot separate the two.

### 2026-12-02: diagnostic A, cross-adduct ExtLib rescue — PASS (small), mechanism mostly precursor stripping

Script `harness/extlib_xadduct.py` (reuses `extlib_conflict.py`; output `scratch/extlib_conflict/xadduct.json`).
**Pre-registration** (before any count): only where the deployed 0.512 overlay promotes nothing, search ExtLib A+B by
neutral mass (query nm × 12e-6 + 0.002 Da), same polarity, deployed adduct compatibility plus `[M+Cl]-` in the negative
group; strip peaks within 0.02 Da of each side's precursor and nm ± 1.007276; deployed cosine, K = 4, TAU 0.80, 15 ppm
mass gate; promote the best to rank 1. Leak guard: references with raw cosine >= 0.995 to any panel query are removed.
Gain arm: 250 enveda-np-examples (R+ and truth references removed). Harm arm: vh3's 420 molecules with real final lists.
Kill unless: >= 3 correct rescues, correct − wrong >= 2, <= 1 rescue with truth removed, no net vh3 loss, no correct
nphard/npref0 leader demoted.

Implementation note: the first run applied the leak guard to precursor-window pairs only; three vh3 "wins" were the
same acquisition under another precursor label (raw cosine 1.0, [M+NH4]+ query vs [M+H]+ reference). The guard was then
applied to every neutral-mass-compatible pair, as pre-registered; the numbers below are from that run.

| arm | result |
|---|---|
| 250 NP panel, overlay abstains | 109 molecules |
| rescues R+ | 4: **3 correct, 1 wrong** (net +2) |
| mechanism | precursor stripping on the same adduct 3 (2 correct), formate vs [M-H]- 1 (correct) |
| truth references removed | 1 rescue (the same wrong one) |
| vh3 nphard / npref0 / e180 | 0 rescues, MRR unchanged, no leader demoted |
| vh3 h3 | 1 rescue, 1 win (precursor stripping) |

**Verdict: PASS** on every gate, at the minimum: 3 correct rescues in 250 molecules (1.2%) and one more in 420. Most of the
gain comes from removing precursor and protonated-ion peaks before the cosine, not from the cross-adduct index. Correct
rescues are an upper bound on wins: the panel has no baseline lists, and the frozen engine may already rank these
answers first. [INFERENCE] hidden-test effect of the order of 1-3 molecules (+0.002 to +0.007 at most).

### 2026-12-02: ExtLib rank-1 conflict rule — FAIL, not adopted

Offline study, no Kaggle run. Script `harness/extlib_conflict.py` (outputs in `scratch/extlib_conflict/`, not in git).

**Pre-registration (written before any count or label was read).** The 0.512 stack's external-library overlay
(`_apex_extlib_overlay`, ishankarnick 0.512) promotes the reference structure with the single highest cosine over all
(query spectrum, reference) pairs. Rule under test: when two or more structures each clear the rank-1 band (cosine >= 0.80,
>= 4 matched peaks, 15 ppm mass gate) and at least two query spectra support every one of them, promote the one with the
highest mean cosine over those shared spectra; otherwise keep the deployed pick. The rule never adds or removes a promotion.
Overlay replicated with the deployed defaults (Source A NIST rows dropped, Source B MassBank minus the CASMI subset, Source C off,
no cross-adduct matching, precursor window 10 ppm + 0.002 Da, deployed `calc_cosine`); the tier-2 band and the
`library_max >= 0.90` shield are out of scope. Panel: the 250 enveda-np-examples structures (1,184 timsTOF spectra), all
spectra per molecule; leak guard removes references with cosine >= 0.995 to any panel spectrum. Gates: step 1 (label-free)
stop if fewer than 3 picks change; step 2 PASS only if net corrected leaders >= 3, paired bootstrap 90% lower bound of the
mean rank-1 change > 0 (10,000 resamples, seed 0), and net >= 1 after deleting the largest win. Thinned view (<= 3 spectra,
5 seeds) and the truth-removed condition are report-only. Caveat stated in advance: yuna5577's benchmark used the same 250
queries (against train references), so the panel is not fully independent of the idea's source.

| | value |
|---|---:|
| references (A after NIST filter + B) | 322,624 (117 NIST rows dropped) |
| pairs with >= 4 matched peaks / leak-guard removals | 23,999 / 0 |
| molecules with a rank-1 promotion | 141 of 250 |
| molecules with >= 2 eligible structures | 23 |
| picks changed (step 1 gate >= 3) | 4, passes |
| deployed pick correct / new pick correct | 131 / 131 |
| wins / losses | 2 / 2, mean change 0.000, 90% lower bound −0.012 |
| truth removed: promotions / picks changed | 27 / 1 |
| thinned (<= 3 spectra), seeds 0-4: changed, wins / losses | 2, 2/0; 5, 4/1; 4, 2/1; 3, 2/1; 2, 2/0 |

**Verdict: FAIL** (net 0 < 3, lower bound < 0). The rule changes the pick on under 2% of the panel and splits evenly on the
primary view. The thinned view leans positive (12 wins / 3 losses over five seeds, the same few molecules resampled) but was
report-only, and is not used to revive the rule. Side result: the deployed overlay's rank-1 pick is right on 131 of 141
promotions here (93%), and with the truth's references removed it still promotes a wrong structure on 27 molecules.

### 2026-11-28: candidate D (wider VT + FRNet) — FAIL, not adopted

CPU kernels `ilkeryasin8/casmi26-vh3-vtonly-p1` and `ilkeryasin8/casmi26-vh3-vtonly-p2` v3
finished in 5,640 s and 5,394 s (94.0 and 89.9 min). Wide VT took 4,459 / 4,175 s; FRNet took
1,030 / 1,022 s and returned 116,375 finite logits across 420 queries with no feature errors.

**Parity: 418/420 lists match run 2; offline replay reproduces all 418 retained lists.** As specified in the
clarification, exclude `m_a33627` (nphard, first difference at rank 9) and `m_1595df` (e180, rank 6) from both sides
of every comparison, leaving H1+H2 n=298 and H3 n=120. Both mismatches had the same window size in both runs
(5,086 and 3,301 rows respectively), and both runs had all 40 logits finite for both scorers on both queries.
The differences are already present before neural scoring: each shares 49/50 pre-neural keys with run 2,
unchanged priors for those keys, but has different fingerprint scores. Maximum absolute changes in the shared
candidates' `fz` were 2.158 and 0.608, and in the identical tower candidates' `fz`, 3.194 and 0.737, respectively.
The diagnostics establish upstream fingerprint-score drift, not a neural skip; they do not identify its cause.
The expected p2 neural skip was `m_e89093`, whose window was empty in both runs.

**H3 truth rank by `s`:** 44/120 truths were at physical window ranks 41–300, of which 23 were in the
VT-enabled stratum. After pool exclusion and metric-key deduplication, 43/120 were at shortlist ranks 41–300
(22 in the VT-enabled stratum). A truth's presence in the shortlist does not imply a final top-25 insert.

| H3 subset | Rank source | 1–40 | 41–50 | 51–100 | 101–300 | >300 | Absent / not retained |
|---|---|---:|---:|---:|---:|---:|---:|
| All (120) | Full window | 54 | 8 | 18 | 18 | 13 | 9 |
| All (120) | Deduplicated top 300 | 55 | 7 | 18 | 18 | — | 22 |
| VT-enabled (63) | Full window | 27 | 5 | 6 | 12 | 8 | 5 |
| VT-enabled (63) | Deduplicated top 300 | 28 | 4 | 6 | 12 | — | 13 |

**Paired replay against V0.** H3 calibration divides the raw delta and its 90% bootstrap interval by 6.3192.
H1+H2 deltas are unscaled. V0 MRR@25 is 0.03781 on H3 and 0.75437 on H1+H2; it demotes four correct
H1+H2 leaders relative to the tower. The first demotion column is the rule's absolute count versus the
pre-VT tower; the second is diagnostic (relative to V0).

| Arm (K) | H3 MRR@25 | Raw H3 Δ [90% CI] | Calibrated H3 Δ [90% CI] | H3 W/L | H1+H2 Δ [90% CI] | H1+H2 W/L | Demoted vs tower | Demoted vs V0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D40 (50, V0) | 0.03781 | +0.00000 [0, 0] | +0.00000 [0, 0] | 0/0 | +0.00000 [0, 0] | 0/0 | 4 | 0 |
| D40+FR (50) | 0.04849 | +0.01068 [−0.00027, +0.02243] | +0.00169 [−0.00004, +0.00355] | 11/7 | +0.01169 [+0.00364, +0.02092] | 6/0 | 0 | 0 |
| D100 (100) | 0.03870 | +0.00089 [−0.00202, +0.00518] | +0.00014 [−0.00032, +0.00082] | 1/2 | −0.00028 [−0.00084, 0] | 0/1 | 4 | 0 |
| D100+FR (100) | 0.05275 | +0.01494 [+0.00284, +0.02778] | +0.00236 [+0.00045, +0.00440] | 15/7 | +0.01342 [+0.00425, +0.02369] | 11/1 | 1 | 1 |
| D300 (300) | 0.03579 | −0.00202 [−0.00549, +0.00181] | −0.00032 [−0.00087, +0.00029] | 1/7 | −0.00034 [−0.00067, 0] | 0/2 | 4 | 0 |
| D300+FR (300) | 0.05072 | +0.01292 [+0.00144, +0.02507] | +0.00204 [+0.00023, +0.00397] | 15/7 | +0.01333 [+0.00380, +0.02387] | 13/1 | 1 | 1 |

**Verdict: no D variant passes.** Every arm meets both H1+H2 harm limits (delta ≥ −0.001 and at most four
correct leaders demoted vs tower). D100+FR and D300+FR also have positive H3 90% lower bounds and at least twice
as many H3 wins as losses, but neither meets the calibrated point-estimate floor of +0.004. D100+FR is closest
at +0.00236. The other arms also fail the H3 interval condition. No smallest passing K exists; keep plain V0.

### 2026-11-26: candidate B v2 (corrected two-step) — FAIL, not adopted

`ilkeryasin8/casmi26-vh3-anchor` v2 removes the H3-extension exclusion from P2. Its plain-VT CSV is byte-identical to
run 2's (0 mismatched lists out of 420), and offline V0 replay reproduces all 420 lists. The anchor pass took 379.0 s
of its 900 s budget, scored 420/420 molecules and completed P1 for 417.

On H3, reach was E = 0, P1 = 0, P2 = 34 of 120. P2 exported 8,675 candidates across the panel, including 13 H3 truth
keys for their own queries. Seven were in the VT-enabled stratum, but none entered the final top 25. No saved tier
candidate was marked as P1-anchored, as in v1.

| Replay vs V0 | H3 MRR@25 | Raw H3 ΔMRR (90% CI) | Calibrated H3 ΔMRR (factor 6.3192) | H1+H2 correct leaders demoted vs V0 | vs tower (diagnostic) |
|---|---:|---:|---:|---:|---:|
| P2 only (`W_ANC = 0`) | 0.0378 | +0.0000 [0, 0] | +0.0000 | 0 | 4 |
| P2 + `W_ANC = 0.5`, `1.0`, or `1.5` (each) | 0.0378 | +0.0000 [0, 0] | +0.0000 | 0 | 4 |
| `W_ANC = 0.5`, `1.0`, or `1.5` without P2 (each) | 0.0378 | +0.0000 [0, 0] | +0.0000 | 0 | 4 |

**B, corrected two-step verdict: FAIL.** Against V0, the H1+H2 condition holds (zero correct leaders demoted), but
calibrated H3 ΔMRR is below +0.006 and the 90% lower bound is not positive. Do not adopt P2 or the anchor bonus.

### 2026-11-26: candidate B v1 — anchor half FAIL, two-step half INVALID (superseded by v2)

Kernel `ilkeryasin8/casmi26-vh3-anchor` v1 = run 2's config plus the replay-only anchor pass (`--vt-anchor`). Plain-VT determinism
check: its `sub_k_vt.csv` is **identical to run 2's on 420 / 420 lists** (mismatches 0), and its replay reproduces its own VT output
420 / 420. The anchor pass ran 366.2 s of the 900 s budget, scored 420 / 420 molecules (8 s cap each; P1 complete on 418),
inside VT's own budget. Full tables: `harness/results_vh3_v3.md`.

**Reach diagnostics (H3, 120 searched): E = 0, P1 = 0, P2 = 35.** No H3 truth's one-step transform set landed in the top-5 evidence
candidates' products (E = 0, P1 = 0: the truth is exactly one transform from a *pool* structure, not from the pipeline's remaining
candidates). 35 of 120 truths were reachable in the two-step mass window (P2), but none entered
the exported candidates: 20 of those 35 were already among the 50 saved tier candidates of plain VT (their key was in `keys`, so the
export excludes them as duplicates). The anchored flag was **never set**, and that half is a genuine result, not a defect: diagnosed
offline with `derive.py` on five molecules of the run — E parses cleanly (0 unparsed), P1 is populated (147-1,237 raw keys), and both
sides use the same key type (raw InChIKey-14 of non-isomeric SMILES, computed identically) — but the smallest |mass(P1 product) −
target| is 2.01-2.02 Da, the smallest transform delta in the table (dehydrogenate, H2), while every saved candidate sits inside the
query's ±3-4.6 ppm window. A one-step product of a pipeline candidate is ≥ 2 Da outside the window, so the anchor bonus has no legal
target on this panel **by construction**.

**Defect (two-step half): the run's `W_ANC`/P2 verdict is invalid.** The other 15 of the 35 reachable truths were blocked by the
anchor pass itself: `vt_anchor.worker_init` re-added the H3 extension keys to the P2 pool exclusion, so a two-step product whose
metric key equals a simulated truth could never be exported. A real class-3 truth is not a pool structure, so production would not
block those routes; 15/120 reachable truths (upper bound raw +0.125, calibrated +0.0198 if all landed at rank 1) were removed by the
harness, not by the mechanism. Fix: the P2 pool exclusion keeps the pool minus the H3 truth keys and no longer re-adds the extension
rows; regression test `test_two_step_keeps_h3_truths_proposable` (23 local tests pass). The corrected full run
(`casmi26-vh3-anchor` v2, same config) is pushed separately; the verdict below is superseded for the two-step half.

**B rule as measured in v1 (superseded): FAIL.** Comparator V0, calibration factor 6.3192 (run 2's reach). Every variant — `W_ANC =
0.5 / 1.0 / 1.5`, each with and without the P2 rows — has raw H3 delta +0.0000 and calibrated delta +0.0000 (rule needs >= +0.006
with 90% lower bound > 0). The harm side is trivially clean (0 correct leaders demoted on H1+H2 against the comparator; 4 against the
pre-VT tower, diagnostic only). This stands for the **anchor-bonus half** (structurally empty, see above); the **two-step half**
awaited the corrected run. The anchor half cannot become non-empty on this panel under any fix, so `W_ANC` alone is **not adopted**.

For the record: the anchor bonus could only fire if the evidence candidate and a saved tier row shared a one-step product, which the
mass window forbids; a future B design would need evidence from outside the window (e.g. the truth's pool parent) — but using pool
parents would leak the panel's construction, so no such fix is attempted.

### 2026-11-25: vh3 run 2 (H3 on, own tier + noH prior)

Kernel `ilkeryasin8/casmi26-vh3-own` v1: our merged tier (`casmi26-vt-merge` v1, 47,703,618 rows), our noH prior
(`vt_lp_noH.npy`, the 3,990 H-touching positive routes removed), `--h3-tier poolhit`, `--vt-fpnet fold0`. Replay assertion:
420 / 420 lists identical to the kernel's VT output; VT changed 209 lists. Full tables: `harness/results_vh3_v2.md`.
The stage snapshots up to the H3 removal are byte-for-byte run 1's scores (the panel, seeds and pipeline are identical), so
V0 comparisons across runs read the VT cell only.

**V0 levels.** vh2_300 0.7869 -> 0.7530 (run 1 with the reference tier + prior: 0.7373; leaders demoted 9 -> 4, losses 41 -> 35).
H3: 0 -> 0.0378 (19 truths found by the tier; inserts 2 / 8 / 532 at ranks 1 / 2 / 3+; no correct leader was ever at rank 1 on H3,
so "leaders demoted" is 0 by construction there). Reach calibration: V0 tier-only MRR on H3 within the `notrestpos` stratum
0.1517 (n = 63) > 3 x 0.024, so **the factor 6.3192 applies to every H3 gain below**; the all-H3-masked sensitivity is 0.0796
(factor 3.32). Caveat, not a verdict input: the author's 0.024 is a public-board number over classes 1-3, where the tier cannot
find class-1/2 answers; our all-class-3 H3 sits above it by construction, so the scaling is conservative toward rejecting gains.

**R1 panel half (with R2; the run swaps tier and prior together): PASS.** V0(own) - V0(reference) on H1+H2 = 0.7530 - 0.7373 =
+0.0157 >= -0.001. The overlap half passed separately (R1 step 4, 100% of reference keys in ours). This is R1 + R2 jointly, not
either alone; the prior's own contribution is +0.0157 at most and cannot be split on this run.

**R2 (our prior for `vt_lp_e1`): H1+H2 half PASS, H3 half NOT CLEANLY DECIDABLE; read jointly with R1.** H1+H2 delta +0.0157
>= -0.001 with **no extra correct leader demoted** (4 against V0-reference's 9): passes. The H3 half (+0.0378 run 2 with the H3
tier rows added, against +0.0040 run 1 without them: +0.0338 >= -0.002) is **not a like-for-like prior comparison** — it mixes the
prior with the H3 tier extension, so it does not decide R2's H3 condition; only its sign is consistent with it. The tier and the
prior changed together, so R2 alone is not isolated on either stratum (the H3 rows and their route-median prior also changed);
what this run decides is the R1 + R2 pair, as it was pre-declared to.

**A: FAIL as written, for every A variant.** On H3 (raw delta, before the 6.3192 factor): V1_b3 +0.0032 (CI lower -0.0014),
V1_b6 +0.0025 (-0.0042), V2_b6_n0.1 +0.0009, V2_b6_n0.25 +0.0071 (-0.0028), V3_wlp0 +0.0271 (+0.0131), V3_wlp0_n0.25 +0.0559
(+0.0307). None meets "delta >= +0.004 AND 90% lower bound > 0 AND wins >= 2x losses" together: V1 variants fail the delta and the
lower bound; V2_n0.25 fails the lower bound and the harm side (H1+H2 -0.0190, 6 leaders demoted > V0's 4); V3 variants pass the H3
numbers (V3_wlp0 17/2, V3_wlp0_n0.25 20/3, both lower bounds > 0) but fail the harm side outright (H1+H2 -0.0211 with 7 demotions,
-0.0789 with 21). Calibrated H3 gains (factor 6.3192) are all <= +0.0088, far under any reading. **No A variant is adopted.**
The H3 signal direction (prior off helps the simulated class 3) matches the pre-registration's mechanism, but every sizeable gain
carries harm the rule forbids.

**C: FAIL for `c1 = inf` on the literal trigger, so keep c1 = 1.5.** The rule flips to inf iff VT at c1 = 1.5 demotes >= 1 correct
leader per ~100 H1+H2 molecules with no matching H3 rank-1 win. V0 demotes 4 in 300 = 1.33 per 100 (trigger met) **but** H3 has 2
rank-1 wins at c1 = 1.5 (V0 vs tower inserts at rank 1: 2) and `C_c1_inf` has 0 H3 rank-1 wins and +0.0000 on H3, so the second
half of the condition is not met. c1 = inf also gives no H3 gain (+0.0000) while costing H3 rank-1 wins 2 -> 0; on H1+H2 alone it
would be +0.0172 [+0.0081, +0.0277], 0 extra demotions, consistent with run 1. The rule as written keeps 1.5.

`N0_neural_off` on H3: -0.0137 [-0.0209, -0.0071] (run 1: -0.0057 on H1+H2): the leaked scorers also help the tier find H3 truths.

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
