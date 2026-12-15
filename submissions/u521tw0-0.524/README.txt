u521tw0 (STRAT): public LB 0.524 (team best, 2026-12-04), private LB 0.364
==========================================================================

Submission
----------
Public LB        0.524   (MRR@25; tautomer-canonical InChIKey first block; the public top was 0.522 that day)
Private LB       0.364   (the 0.521 union without STRAT: 0.363)
Date             2026-12-04 08:51 UTC
Kaggle id        59340751
Kaggle notebook  omerfarukmerey/casmi26-om-u521tw0, version 1. Published on 2026-12-05 and later renamed: it is now the
                 public notebook omerfarukmerey/rerank-only-where-it-helps ("Rerank only where it helps", gold medal).
                 notebook.ipynb here is that public version: its code cells are byte-identical to the submitted
                 version 1, plus the write-up and three short markdown notes.
Submitted by     Ömer
Log row          docs/experiments.md row 199

What it is
----------
The union of the two public 0.521 notebooks (koushikrudra's V66AG reproduction + formula-consensus overlay + AN2 analog
rank-2 insert + guarded ICEBERG/GLACIER isomer fusion, with kozykappa's AS355 GLACIER policy) plus one last cell, STRAT:

  Molecules of the WEAK group take their whole list from the snapshot written right before the formula-consensus
  overlay (submission_pre_overlay.csv). Weak = best library match library_max < 0.825, the external-library overlay
  left rank 1 alone, positive-mode spectra only (270 of the 400 visible molecules). So the three late stages (overlay,
  AN2, ICE+GL) are undone there; every other molecule keeps the final list.

Why
---
On weak lists there is no reference spectrum behind the leader, and the true answer often sits at ranks 2-4; a late
consensus or forward-model promotion there more often displaces a right leader than finds one. Where a library match
or external-library evidence exists, the same stages help.

Evidence
--------
  u521     the 0.521 union                                  0.521 / 0.363 private
  u521tw0  + STRAT (late stages undone inside the weak group) 0.524 / 0.364
  u521tn0  mirror: late stages undone OUTSIDE the weak group  0.515 / 0.357
STRAT stayed in the public top notebooks that followed: jnliang's e160 (0.526 = STRAT + a rank-1-locked six-scorer
isomer fusion), sanpier's 0.531 swap and cosmorin's 0.532 all keep it, and our final picks run on it.

Inputs and licences
-------------------
See kernel-metadata.json: 18 public datasets, the competition data and the kernel output popwenman/casmi26-scorer-train-v80.
Base notebooks: koushikrudra's and kozykappa's public 0.521 notebooks (Kaggle public notebooks, Apache-2.0 by Kaggle's
default) on José Pedro Solano's V66AG and dennis6886's reproduction of it. ishankarnick's casmi26-vt0, casmi26-vtlp
and casmi-scorer-x1full and taeyangg4's two datasets are CC BY-NC-SA 4.0; the other datasets keep the licences on their
pages. Datasets are not redistributed here.

Files in this folder
--------------------
README.txt
notebook.ipynb         the public notebook (code cells = the submitted version 1)
kernel-metadata.json   Kaggle inputs and machine settings of the public notebook
