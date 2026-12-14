cosu: public LB 0.534 (team best, 2026-12-10)
=============================================

Submission
----------
Public LB        0.534   (MRR@25; tautomer-canonical InChIKey first block)
Date             2026-12-10 21:08 UTC
Kaggle id        59671341
Kaggle notebook  ilkeryasin8/casmi26-sub-cosu (private), version 1
Submitted by     İlker
Log row          docs/experiments.md row 188

What it is
----------
cosmorin's public 0.532 notebook (cosmorin/how-to-reach-silver-casmi26-0-532-reproduction) with one change of ours:
the rank-1 unlock of a teammate's s531u (0.532), rebuilt inside the e160 cell. On lists covered by ICEBERG / GLACIER
with library_max < 0.825 and outside STRAT's weak group, the six-scorer same-formula fusion may move rank 1
(FUSE_KEEP1 off there); weak lists are still restored by STRAT and ICE-blind lists still go to sanpier's swap cell.
cosmorin's own addition (cell 39) re-fuses ranks 2-25 with eight self-trained scorers and jnliang's four, rank 1 kept.
The two changes touch disjoint ranks, so they were stacked.

Stack order: V66AG (PubChem + VT tier + analog channel, TOP_NEIGHBOURS 12) -> VT x analog agreement -> AN2 analog
insert -> e160 six-scorer fusion of ranks 2-25 (+ our unlock) -> STRAT -> sanpier's neural rank-1 swap (ICE-blind,
4/4 agreement, cap 15) -> cosmorin cell 39.

How to rebuild
--------------
  kaggle kernels pull cosmorin/how-to-reach-silver-casmi26-0-532-reproduction -p <dir> -m
  cd solutions/vt-tier/submit && python build_an2v.py --base <dir> --unlock --no-vote --slug casmi26-sub-cosu
notebook.ipynb here is the exact pushed notebook (the e160 cell is a packed payload; build_swap.decoded unpacks it).

Evidence and caveats
--------------------
+0.002 over both parents (cosmorin 0.532, s531u 0.532); under the pre-registered +0.004 reading this is inconclusive
as proof that the two changes add. Commit run: 0 errors, 11 visible lists unlocked, cell 39 ran.
Probes on top of COSU, all at or below it: R2P 0.534, WHALF 0.533 (cell 39 weight 0.155), SIMX 0.532 (ICE/GL inside
cell 39), WLOG 0.527 (weight 0.62). Details: solutions/vt-tier/EXPERIMENTS.md.
Prize-eligibility note: jnliang's V7/V9/V10/V11 datasets ship weights and model code but no training code; cosmorin's
scorer dataset ships weights and fusion code. This applies to every notebook of the 0.526+ public line.

Inputs and licences
-------------------
Datasets as listed in kernel-metadata.json, read at run time and not redistributed; see THIRD_PARTY_NOTICES.md.
No NIST data added by us; library rows come from the public stack's datasets as they ship.
