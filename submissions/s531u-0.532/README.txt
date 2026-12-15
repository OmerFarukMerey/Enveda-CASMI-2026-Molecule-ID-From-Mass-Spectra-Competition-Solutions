s531u: public LB 0.532 (team best, 2026-12-08), private LB 0.370
================================================================

Submission
----------
Public LB        0.532   (MRR@25; tautomer-canonical InChIKey first block)
Private LB       0.370   (the unchanged 0.531 copy, s531, scored 0.364 private)
Date             2026-12-08 18:15 UTC
Kaggle id        59560366
Kaggle notebook  omerfarukmerey/casmi26-om-s531u (private), version 1
Submitted by     Ömer
Log row          docs/experiments.md row 205
Run mode         the commit run is a smoke run on the visible placeholder test; the hidden test runs in the scoring rerun

What it is
----------
sanpier's public 0.531 notebook (CASMI26 LB 0.531 | Neural Rank-1 Swap) with one change inside its packed e160 cell, the
six-scorer isomer fusion (ICEBERG, GLACIER and the four public neural scorers V10, V9, V7 CrossPhys, V11):

  Outside STRAT's weak group, on lists that ICEBERG / GLACIER scored and that have no library match
  (library_max < 0.825), the fusion may now change rank 1 (FUSE_KEEP1 off there). Everywhere else it keeps rank 1 locked
  as before: weak lists are still restored by STRAT, ICE-blind lists (negative mode, unsimulable adduct, over budget) are
  still left to sanpier's swap cell, library-matched lists are untouched.

The full change is unlock.diff (37 lines of the decoded cell): it loads STRAT's weak group before the cell runs, and in
the fusion loop sends the qualifying lists through gl_fuse.rerank_multi over all 25 positions instead of positions 2-25.
In the commit run the unlocked call is also exercised on every fused visible list as a dry run (permutation asserted).

Why
---
Board attribution on the 0.521 / 0.524 / 0.526 line said the late stages' rank-1 moves help OUTSIDE the weak group and
hurt INSIDE it:
  u521tn0  late stages undone outside the weak group      0.515  (-0.006 vs 0.521)
  e160fl   formula-consensus overlay may not move rank 1  0.522  (-0.004 vs 0.526)
  u521tw0  late stages undone inside the weak group       0.524  (+0.003 vs 0.521)  = STRAT
The e160 fusion locks rank 1 everywhere; s531u unlocks it only where the evidence said rank-1 moves pay.

How the fusion moves rank 1 (gl_fuse.rerank_multi): inside each same-formula group of the top 25,
fused = z(1/(i+1)) + sum_k lam_k z(score_k) with sum lam_k = 1, so the current order weighs as much as all scorers
together. In a two-member group the scorers can at best tie the leader (ties keep the order); rank 1 moves only in
groups of three or more where the scorers agree strongly. The unlock is therefore conservative by construction.

Sibling arms (same builder, one change each, all private)
----------------------------------------------------------
  arm        change                                                                 public  private
  s531u      unlock (this folder)                                                    0.532   0.370
  s531bn     swap cell arm b (4/4 neural agree, fused margin > 0) outside weak only   0.531   0.372
  s531wb     the same arm b inside the weak group only (mirror of s531bn)             0.531   0.364
  s531ubn    s531u + s531bn                                                           0.532   0.377
  s531um2    s531u with the scorers weighted 2x against the rank prior                0.527   0.374
  s531u4     s531u + the unlock on ICE-blind non-weak lists (four neural scorers)     0.532   0.370
  s531u4m2   s531um2 + s531u4                                                         0.527   0.374
Reading: the unlock at default weights is the public gain; doubling the scorer weight loses 0.005 public; the swap arms
move nothing public but s531ubn has the best private score of the line (0.377).

What came after
---------------
İlker rebuilt the unlock inside cosmorin's public 0.532 notebook: cosu, public 0.534 / private 0.375, team best and one
of the two final picks (submissions/vt-tier-cosu-0.534/). Hemre's ALL3 (the other final pick, 0.534 / 0.373) stacks
three more changes on cosu.

Inputs and licences
-------------------
See kernel-metadata.json: 23 public datasets, the competition data and the kernel output popwenman/casmi26-scorer-train-v80.
Base notebook: sanpier/casmi26-lb-0-531-neural-rank-1-swap (Kaggle public notebook, Apache-2.0 by Kaggle's default), on
jnliang's e160, kozykappa / dennis6886's 12 analog neighbours, our STRAT and José Pedro Solano's V66AG. ishankarnick's
casmi26-vt0, casmi26-vtlp and casmi-scorer-x1full and taeyangg4's two datasets are CC BY-NC-SA 4.0; the other datasets
keep the licences on their pages. Datasets are not redistributed here.

Files in this folder
--------------------
README.txt
notebook.ipynb         the exact submitted notebook (the e160 cell is the packed payload)
kernel-metadata.json   Kaggle inputs and machine settings
unlock.diff            the change, as a diff of the decoded e160 cell (sanpier 0.531 -> s531u)
build_s531u.py         builder of s531u and the sibling arms (needs the pulled 0.531 notebook next to it)
