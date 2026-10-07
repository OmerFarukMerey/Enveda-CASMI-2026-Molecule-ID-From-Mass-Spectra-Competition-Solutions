<!-- index: research-pipeline detailed experiment log (proxies and LB) -->
# research-pipeline experiment log

Proxies: class-1 (250), structure holdout (5,200), cross-instrument `xinst` (2,213); official metric, MRR@25.
LB rows are also in `../../docs/experiments.md`.

| # | Date | Change | class-1 | holdout | xinst | LB | Note |
|---|---|---|---:|---:|---:|---:|---|
| 1 | 2026-09-30 | Library search (cosine ≥ 0.7 first) + PubChem/COCONUT catalog | 0.911 | 0.145 | – | 0.193 | Stage F |
| 2 | 2026-09-30 | Train ∪ COCONUT pool instead of PubChem, no reranking | 0.927 | 0.036 | 0.611 | 0.163 | Pool alone hurts unseen structures |
| 3 | 2026-09-30 | Pool reranked: MetFrag-lite + 4·analog + 0.25·prior (Stage D) | 0.903 | 0.154 | 0.706 | **0.260** | Gain comes from cross-instrument structures (xinst no-strong-hit subset 0.126 → 0.373) |
| 4 | 2026-09-30 | + FPNet-lite f·z, w_fp 0.25, w_prior 0 | 0.887 | 0.178 | 0.698 | – | Not submitted: gains unseen structures, loses class-1/xinst |
| 5 | 2026-09-30 | + FPNet-lite f·z, w_fp 0.5, w_prior 0.25 | – | – | 0.696 | – | Not submitted |
| 6 | 2026-10-01 | fusion-v4n MetFrag-parsimony (DEFAULT cfg, commit 59cc995) vs our MetFrag-lite, same pool/PubChem candidate lists | – | 0.149 vs 0.147 (frag-only, pool) | – | – | Equal within 95% CI on every panel (fused GNPS +0.002 [−0.001, +0.005]); theirs 3–5× faster (0.45 vs 1.6–2.5 ms/candidate); rank-average of both loses after fusion (GNPS −0.014). BASELINE cfg −0.016..−0.023 on holdout |

FPNet-lite (4263-bit Morgan+MACCS target, sparse fragment/loss input, 2 h CPU): structure-disjoint validation top-1 32.9%,
top-10 56.1% among 1,001 candidates (proxy-rule model); the all-rows model reached 28.7% (trained with batch 512 under
memory pressure).

ChEBI + LIPID MAPS rebuild (`tools/build_bio_table.py`, ChEBI 255 + LMSD 2026-09-30, ~50 s): 62,743 of the original
62,744 keys reproduced; 62,739 with bit-identical fingerprints, masses within 1e-12 Da; 14 extra rows (newer records).
Original keys are plain InChIKey14 (not tautomer-canonical), like the COCONUT table.
