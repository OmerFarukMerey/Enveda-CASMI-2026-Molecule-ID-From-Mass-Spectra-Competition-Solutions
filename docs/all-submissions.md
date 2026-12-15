<!-- index: every team submission (250) with its final public and private score, generated from the Kaggle API after the close -->
# All team submissions with public and private scores

Generated from the Kaggle API on 2026-12-15, after the competition closed. One row per submission of team **Arsokan**,
oldest first. Scores are the ones Kaggle shows now: submissions made before 2026-10-07 were rescored by Kaggle after
its metric fix, so they differ from the numbers recorded at the time in [experiments.md](experiments.md), which
keeps the detailed write-up of most rows. The private part of the test decided the final ranking; the public part was
about one third of the molecules.

- Submissions: 250 (3 failed to score); by member: Hemre 117, Ömer 75, İlker 33, samiberkanakkaya 25.
- Final picks (★): **COSU** (public 0.534, private **0.375**) and **ALL3** (public 0.534, private 0.373). Final result:
  private 0.375, rank 719 of about 7,400 teams, bronze medal.
- Best private score of any submission: 0.383 (fusion-v4n v24b, 2026-10-06, public 0.426); it was not picked.

| # | Date (UTC) | By | Submission | Public | Private | What it was |
|---|---|---|---|---|---|---|
| 1 | 2026-09-30 08:50 | İlker | Baseline | 0.195 | 0.193 | exact-adduct library search (cosine>=0.7 first) + PubChem/COCONUT mass-window catalog fallback |
| 2 | 2026-09-30 10:33 | İlker | Pool | 0.163 | 0.179 | train structures + COCONUT (official-key dedup), library cosine>=0.7 first |
| 3 | 2026-09-30 14:39 | İlker | Stage D | 0.260 | 0.255 | pool reranked by MetFrag-lite + 4*analog propagation + 0.25*first-stage prior; strong library hits first |
| 4 | 2026-09-30 15:13 | Hemre | – | 0.398 | 0.333 | Notebook notebook095c91ef58 \| Version 3 |
| 5 | 2026-09-30 20:16 | Hemre | fusion-v4n v2 | 0.404 | 0.338 | 0.399 base + pool popularity prior mu=0.15 + MetFrag-parsimony re-score (gap mode, lam 0.5) |
| 6 | 2026-10-01 06:56 | Hemre | fusion-v4n v3b | 0.394 | 0.344 | v2 + MetFrag-parsimony re-score in all mode (lam 0.25) |
| 7 | 2026-10-01 12:34 | Hemre | fusion-v4n v4a | 0.404 | 0.334 | v2 + library gate (ICE/GL off when lib_max >= 0.9) |
| 8 | 2026-10-01 12:34 | Hemre | fusion-v4n v4b | 0.404 | 0.340 | v4a + popularity prior mu=0.25 |
| 9 | 2026-10-01 16:16 | Hemre | fusion-v4n v5a | 0.390 | 0.344 | reference + pool popularity 0.15 + PubChem-channel popularity 0.25/200 + GLACIER on [M+H]+ only (replica of wangpenghua v29) |
| 10 | 2026-10-01 16:16 | Hemre | fusion-v4n v5c | 0.395 | 0.338 | v4b (pop 0.25 + frag gap + library gate) + PubChem-channel popularity 0.25/200 + GLACIER on [M+H]+ only |
| 11 | 2026-10-02 06:09 | İlker | np1 | 0.410 | 0.342 | v4b (pop 0.25 + frag gap + library gate) + NP-tuned FPNet (goooman npx4 soup) averaged into engine-2 |
| 12 | 2026-10-02 10:30 | Hemre | fusion-v4n v7b | 0.395 | 0.345 | v4b + GLACIER on [M+H]+ only + engine-2 fused only when lib_max >= 0.5 |
| 13 | 2026-10-02 14:00 | İlker | v7a | 0.402 | 0.336 | fusion-v4n v4b + isomer-ranker channel (similar negatives + NP oversampling), CL_LAM 0.25 mode all |
| 14 | 2026-10-02 16:08 | Hemre | fusion-v4n v10a | 0.407 | 0.339 | v4b + public ranker with order-free ties below lib_max 0.7 (RANKER=public_free, RANKER_LIB_GATE=0.7) |
| 15 | 2026-10-02 20:12 | Hemre | fusion-v4n v11 | 0.407 | 0.334 | v4b + own ranker blend below lib_max 0.7 + PubChem slots 3-6-9-12-15 with forward-model tier + GLACIER on [M+H]+ only + NH4/water-loss surrogate for ICEBERG |
| 16 | 2026-10-03 00:02 | Hemre | fusion-v4n v12a | 0.415 | 0.364 | v4b + PubChem join (best 50 PubChem-only candidates ranked by the v1 engine when lib_max < 0.7; PC_JOIN_N=50, PC_JOIN_MAX_LIB=0.7) |
| 17 | 2026-10-03 08:35 | Hemre | fusion-v4n v13a | 0.424 | 0.366 | v12a (0.420) with 100 instead of 50 PubChem candidates in the join (PC_JOIN_N=100, PC_JOIN_MAX_LIB=0.7) |
| 18 | 2026-10-03 13:15 | Hemre | fusion-v4n v14a | 0.424 | 0.361 | v13a (0.431) with 200 instead of 100 PubChem candidates in the join (PC_JOIN_N=200, PC_JOIN_MAX_LIB=0.7) |
| 19 | 2026-10-03 22:00 | Hemre | fusion-v4n v14c | 0.421 | 0.366 | v13a (0.431) + GLACIER on [M+H]+ only (PC_JOIN_N=100, PC_JOIN_MAX_LIB=0.7, GL_MH_ONLY) |
| 20 | 2026-10-03 22:00 | Hemre | fusion-v4n v14b | 0.415 | 0.364 | v13a (0.431) with the join gate at lib_max < 0.8 instead of 0.7 (PC_JOIN_N=100, PC_JOIN_MAX_LIB=0.8) |
| 21 | 2026-10-04 00:02 | Hemre | fusion-v4n v15b | 0.424 | 0.366 | v13a (0.431) with the PubChem first-pass shortlist at 20000 instead of 5000 (PC_N1=20000, PC_JOIN_N=100, PC_JOIN_MAX_LIB=0.7) |
| 22 | 2026-10-04 15:39 | Hemre | fusion-v4n v15a | 0.429 | 0.357 | v13a (0.431) + own ranker blend below lib_max 0.7 (PC_JOIN_N=100, PC_JOIN_MAX_LIB=0.7, RANKER=blend, RANKER_LIB_GATE=0.7) |
| 23 | 2026-10-04 17:11 | Hemre | fusion-v4n v17b | 0.425 | 0.358 | v13a (0.431) + confidence gate for the join (join only when p_present < 0.7; PC_JOIN_N=100, PC_JOIN_MAX_LIB=0.7, PC_JOIN_CONF=0.7) |
| 24 | 2026-10-04 21:24 | Hemre | fusion-v4n v20a | 0.405 | 0.371 | v13a (0.431) with the fine-tuned ICEBERG intensity model (ahmedberatozer/casmi26-ice-ft); strict mode |
| 25 | 2026-10-04 21:24 | Hemre | fusion-v4n v19a | 0.419 | 0.360 | 200 PubChem candidates, joined only when the unjoined list looks wrong (PC_JOIN_N=200, PC_JOIN_MAX_LIB=0.7, PC_JOIN_CONF=0.5) |
| 26 | 2026-10-05 08:51 | Hemre | fusion-v4n v22a | 0.422 | 0.367 | v13a (0.431), the 100 joined PubChem candidates selected by the FPNet fine-tuned against PubChem-window negatives (PC_MODELS=hn) |
| 27 | 2026-10-05 17:35 | Hemre | fusion-v4n v24a | 0.427 | 0.373 | v13a (0.431) with ICEBERG / GLACIER weights 0.75 instead of 1.0 (ICE_LAM=0.75, GL_LAM=0.75) |
| 28 | 2026-10-05 18:42 | samiberkanakkaya | – | 0.065 | 0.063 | Notebook notebookd75a0a75b1 \| Version 2 |
| 29 | 2026-10-06 00:03 | Hemre | fusion-v4n v24b | 0.426 | 0.383 | v13a with ICEBERG / GLACIER weights 0.5 (v24a 0.437 used 0.75) |
| 30 | 2026-10-06 00:03 | Hemre | fusion-v4n v24c | 0.426 | 0.379 | v13a with ICEBERG / GLACIER weights 0.6 (v24a 0.437 used 0.75) |
| 31 | 2026-10-06 08:52 | İlker | – | error | error | v24a (0.437) + fm-adapt GLACIER weights (timsTOF/NP/neg fine-tune, GL_CKPT); one change |
| 32 | 2026-10-06 09:03 | İlker | – | error | error | v24a (0.437) + fm-adapt GLACIER weights (timsTOF/NP/neg fine-tune, GL_CKPT); one change; resubmit after Kaggle system error |
| 33 | 2026-10-06 09:16 | İlker | – | 0.410 | 0.373 | v24a (0.437) + fm-adapt GLACIER weights (GL_CKPT); one change; resubmit 2 (no concurrent GPU session) |
| 34 | 2026-10-06 15:08 | Hemre | fusion-v4n v33b | 0.432 | 0.365 | v24a (0.437) + below lib_max 0.7 the base list is the rank average of the public ranker and a ranker fitted to the fold-safe FPNet's features (RANKER=fs_avg … |
| 35 | 2026-10-06 17:28 | samiberkanakkaya | – | – | – |  |
| 36 | 2026-10-07 00:03 | Hemre | fusion-v4n v34a | 0.432 | 0.370 | v33b (0.442) with the forward-model terms switched off in the first re-rank of the base list (FWD_A_SCALE=[0,0]); the re-rank after the engine fusion keeps weight 0.75 |
| 37 | 2026-10-07 00:12 | samiberkanakkaya | – | 0.404 | 0.358 | v24a (0.437) with engine-2 fusion weight FUSE_ALPHA 0.6 -> 0.3 (fold-safe validation +0.10); one change |
| 38 | 2026-10-07 08:02 | samiberkanakkaya | 002 v3 hardened | 0.142 | 0.118 | PubChem window + FPNet ensemble + analog + LGBM ranker |
| 39 | 2026-10-07 09:01 | Hemre | fusion-v4n v33a | 0.427 | 0.369 | v33b (0.442) with our ranker alone below lib_max 0.7 instead of the rank average with the public ranker (RANKER=fs, RANKER_LIB_GATE=0.7) |
| 40 | 2026-10-07 11:22 | Hemre | fusion-v4n v40a | 0.432 | 0.362 | v33b (0.442) + wider library-hit protection: no engine-2 fusion at lib_max >= 0.97, no popularity / fragment term for library hits (FUSE_SKIP_LIB=0.97, POP_LIB_OFF … |
| 41 | 2026-10-08 00:03 | Hemre | fusion-v4n v44a | 0.432 | 0.367 | v33b (0.442) with the popularity prior at 0.35 instead of 0.25 (POP_MU=0.35); one change |
| 42 | 2026-10-08 00:04 | Hemre | fusion-v4n v46c | 0.426 | 0.363 | v44a (POP_MU 0.35) + popularity prior inside same-formula groups below lib_max 0.7 (POP_GROUP_MU=1.0, POP_GROUP_MAX_LIB=0.7) |
| 43 | 2026-10-08 18:57 | Hemre | fusion-v4n v35a | 0.437 | 0.373 | v33b (0.442) with the engine-2 rank fusion constant FUSE_KRR 3 -> 1; one change |
| 44 | 2026-10-08 22:01 | Hemre | fusion-v4n v47a | 0.426 | 0.365 | v33b (0.442) with the popularity prior at 0.15 instead of 0.25 (POP_MU=0.15); one change |
| 45 | 2026-10-08 22:01 | Hemre | fusion-v4n v48a | 0.436 | 0.368 | v33b (0.442) with our fitted ranker refitted with inverse-fame list weights (RANKER_FS_DS=casmi26-ours-ranker-obs); one change |
| 46 | 2026-10-09 17:54 | Hemre | – | 0.433 | 0.366 | fusion-v4n v33b resubmitted unchanged (same notebook version as 56884062, 0.442 before the 2026-10-07 scoring change): baseline in the new scoring regime |
| 47 | 2026-10-09 21:40 | Hemre | fusion-v4n v59a | 0.434 | 0.366 | v33b with the engine-2 ChEBI/LIPID MAPS structures taken from the CC BY 4.0 dataset sergiomalv/casmi-chebi-lmsd-structures instead of the CC BY-NC-SA one; licence-clean … |
| 48 | 2026-10-09 21:40 | Hemre | fusion-v4n v60a | 0.377 | 0.299 | v59a, first row only (OUT_TOPK=1); diagnostic probe of the rank-1 share |
| 49 | 2026-10-09 21:58 | Hemre | fusion-v4n v60b | 0.413 | 0.343 | v59a, first two rows only (OUT_TOPK=2); diagnostic probe of the rank-2 share |
| 50 | 2026-10-09 22:03 | Hemre | fusion-v4n v54a | 0.431 | 0.374 | v59a with FUSE_KRR 3 -> 1 and FRAG_LAM 0.5 -> 0.25 |
| 51 | 2026-10-10 09:01 | Hemre | fusion-v4n v62a | 0.433 | 0.362 | v59a + one-step rule-based analogs of the best fingerprint-ranked pool parents, at most 5 rows from position 6 (GEN_ANALOG=slots, POS 6, K 5) |
| 52 | 2026-10-10 09:24 | Hemre | fusion-v4n v62b | 0.434 | 0.365 | v59a + one-step rule-based analogs, at most 5 rows from position 11 (GEN_ANALOG=slots, POS 11, K 5) |
| 53 | 2026-10-10 16:57 | Hemre | fusion-v4n v65c | 0.430 | 0.370 | v59a fused with the public e006 pipeline (canqiang, Apache 2.0, CC BY ChEBI set) run in the same notebook; reciprocal-rank fusion k 3, second list at weight 0.3 |
| 54 | 2026-10-10 16:57 | Hemre | fusion-v4n v66a | 0.434 | 0.367 | v59a + e006's strong-branch promotion of a well-documented, well-fitting PubChem row to rank 1 after the fusion (PC_PROMOTE=e006, stage C, rel branch off) |
| 55 | 2026-10-10 16:57 | Hemre | fusion-v4n v66c | 0.428 | 0.365 | v66a + popularity term 0.10 on joined PubChem rows (JOIN_POP_MU=0.1) |
| 56 | 2026-10-11 06:48 | Hemre | e006r | 0.443 | 0.365 | public notebook canqiang/casmi26-e006-window-40-ice-fallback-true (Apache 2.0) rerun unchanged except the CC BY 4.0 ChEBI / LIPID MAPS set; anchor for the public 0.440 … |
| 57 | 2026-10-11 20:59 | Hemre | v67a | 0.411 | 0.371 | e006 pipeline (public, Apache 2.0, CC BY ChEBI set; 0.443 as e006r) fed with our base list (PubChem join + rank average with our fitted ranker below lib_max 0.7) … |
| 58 | 2026-10-11 20:59 | Hemre | v67b | 0.410 | 0.367 | v67a + the promoted popular PubChem row kept first in the final step (E006_PROM_FINAL) |
| 59 | 2026-10-11 21:31 | Hemre | v67d | 0.398 | 0.365 | e006 pipeline fed with our base list, PubChem join only (public ranker, no second pass); decomposition of v67a |
| 60 | 2026-10-11 21:32 | Hemre | v67e | 0.411 | 0.358 | e006 pipeline fed with our base list, rank average with our fitted ranker below lib_max 0.7, no PubChem join; decomposition of v67a |
| 61 | 2026-10-12 22:16 | Hemre | v69e | 0.440 | 0.364 | e006r (0.443) + v69a and v69b together (joint re-rank below LIB_TAU, library shield above) |
| 62 | 2026-10-12 22:33 | Hemre | v69c | 0.443 | 0.362 | e006r (0.443) with the fused shortlist before the last simulator re-rank at 80 rows instead of 40; one change |
| 63 | 2026-10-12 22:33 | Hemre | v69b | 0.443 | 0.361 | e006r (0.443) + library shield (at lib_max >= LIB_TAU the row leading before the engine fusion stays first); one change |
| 64 | 2026-10-12 22:34 | Hemre | v69d | 0.443 | 0.365 | e006r (0.443) + the PubChem row promoted by the popularity branch leads the final list too; one change |
| 65 | 2026-10-12 22:34 | Hemre | v69a | 0.440 | 0.369 | e006r (0.443) + joint ICEBERG + GLACIER re-rank in complete same-formula groups below LIB_TAU; one change |
| 66 | 2026-10-13 21:49 | Hemre | pub-p2 | 0.444 | 0.361 | public notebook nursrijan/casm26-e006-with-metfrag-lite-re-rank (Apache 2.0, 0.441 on its page) rerun unchanged except the CC BY 4.0 ChEBI / LIPID MAPS set |
| 67 | 2026-10-13 22:09 | Hemre | pub-p4 | 0.443 | 0.355 | public notebook rajrajak99/casmi26-apex-v360-grand-sovereign-meta-consensus (Apache 2.0, 0.441 on its page) rerun unchanged except the CC BY 4.0 ChEBI / LIPID MAPS set |
| 68 | 2026-10-13 22:11 | Hemre | v70a | 0.444 | 0.361 | e006 + fragment re-rank where no forward-model score exists (public v7c, our frag_rescore) + library shield + promoted PubChem row first (v69b + v69d switches); CC BY … |
| 69 | 2026-10-14 20:29 | Hemre | pub-p1 | 0.444 | 0.361 | public notebook flexonafft/casmi26-closing-the-evidence-gap (Apache 2.0, 0.441 on its page: e006 + fragment re-rank where no forward-model score exists, restructured) … |
| 70 | 2026-10-15 10:43 | Ömer | E2R2 | 0.445 | 0.363 | pub-p2 (0.444) + engine-2 rank-2 insert (idea: antriksharya, Apache 2.0) keyed on metric_identity (stereo-stripped tautomer IK14); CC BY ChEBI set; one change |
| 71 | 2026-10-15 13:17 | samiberkanakkaya | – | 0.425 | 0.351 |  |
| 72 | 2026-10-15 16:20 | samiberkanakkaya | iso005-pub446 v1 | 0.419 | 0.359 | public E006+PubChem promo (LB 0.446) + isomer-fragmentation top-25 rerank v2 (W=1.0; val B+C +0.034); gatekeeper-approved |
| 73 | 2026-10-15 18:19 | Ömer | stack1 | 0.451 | 0.358 | E2R2 (0.445: v7c + CC BY ChEBI + metric-keyed engine-2 rank-2 insert) + PubChem promotion rel>150 instead of 250 (seyitkaangunes/ahmedberatozer v11 public 0.446); one … |
| 74 | 2026-10-15 20:00 | Ömer | stack1-v71b | 0.439 | 0.344 | stack1 (E2R2 + PubChem promotion rel>150) + our retrained fold-safe multi-spectrum FPNet (cd_pairmulti, 2-seed mean) as the PubChem-channel network, rescaled per … |
| 75 | 2026-10-16 04:37 | samiberkanakkaya | – | 0.401 | 0.350 | A3 v24a+UNION_RK hybrid (PubChem join rows at slots 3,5,7,9,11 via LGB union ranker; fs_engine B+C hybrid vs engine-only +0.038, vs realistic join +0.022) … |
| 76 | 2026-10-16 18:00 | İlker | C0 clean anchor | 0.347 | 0.317 | MIT v1-engine code, fpnet_fold0 (published Apache training loop) as bank + model_views + PubChem channel, families model_views/analog_struct/frag2 with our regenerated … |
| 77 | 2026-10-16 18:52 | Ömer | stack1-v72a | 0.451 | 0.357 | stack1 (0.451) + PCF5: PubChem S-order leader floored at rank 5 in every list stack1 does not promote (gate-closed lists get it at rank 5, unpromoted gate-open lists … |
| 78 | 2026-10-16 21:46 | samiberkanakkaya | – | 0.035 | 0.031 | LB PROBE (not a candidate): AE analog-edit candidates only, measures hidden-test family structure |
| 79 | 2026-10-17 08:50 | Hemre | v72b (probe) | 0.451 | 0.357 | stack1 (0.451) + forward-model arbitration of the E2R2 slot: swap ranks 1-2 when ICEBERG and GLACIER both prefer engine 2's top (B1), undo the E2R2 insert when both … |
| 80 | 2026-10-17 10:04 | Hemre | comply-s1m | 0.444 | 0.347 | stack1 (0.451) with the PubChem channel on our own fingerprint networks (casmi26-ours-pcnets, trained by us on train.parquet, code delivered) instead of the third-party … |
| 81 | 2026-10-17 11:54 | Hemre | v73a | 0.439 | 0.343 | stack1 (0.451) + our multi-spectrum fingerprint net's PubChem order; rel/slot promotion decisions taken from stack1's own channel (fixes v71b's promotion inflation … |
| 82 | 2026-10-17 12:24 | Ömer | stack1-v74a | 0.451 | 0.356 | stack1-v72a (stack1 0.451 + our PCF5 rank-5 PubChem leader floor) + engine-2 HistGradientBoosting max_depth 6->7 in both rankers (public idea: ghazarosbarseghyan91 v7c … |
| 83 | 2026-10-17 21:49 | Hemre | comply-s2 | error | error | compliance step 2 on comply-s1m (0.444): engine 1 on our own network (bank + view slots), fragnet refit with our code, derivation family dropped, our LightGBM ranker on … |
| 84 | 2026-10-17 21:50 | Hemre | comply-s2 | 0.403 | 0.339 | compliance step 2 on s1m (0.444): engine 1 on our own network (bank + fe_A/B/D slots), fragnet refit by our code, derivation family dropped, ranker refit by our code on … |
| 85 | 2026-10-18 17:59 | Hemre | – | 0.000 | 0.000 | LB PROBE G-current (not a candidate): stack1 lists with only the frozen generated candidates kept at their current final rank (rule: best raw-ranked generated row in … |
| 86 | 2026-10-18 20:15 | Hemre | – | 0.000 | 0.000 | LB PROBE G-first (not a candidate): only the frozen generated candidates (same rule as G-current), each at rank 1, all other rows placeholders; measures their top-1 … |
| 87 | 2026-10-18 22:40 | Hemre | q1 | 0.456 | 0.352 | stack1 + PubChemLite structures in engine 2 + PubChem-only popularity 0.15 + N1A GLACIER proxies for [M+H]+-less molecules (copy, Apache-2.0 notice in notebook) |
| 88 | 2026-10-18 22:40 | Hemre | q1s | 0.456 | 0.354 | q1 + library shield (lib_max >= 0.9: engine-1 top row back to rank 1 after E2R2) |
| 89 | 2026-10-18 23:00 | Hemre | q1d | 0.450 | 0.349 | q1 + engine-2 GBM rankers max_depth 6 -> 7 (both rankers) |
| 90 | 2026-10-19 09:22 | İlker | C1a clean | 0.332 | 0.325 | C0 + dual chain. lib_max >= 0.7: our all-data FPNet (clean/train_fpnet.py, no hold-out) as bank + model_views with a ranker fitted on class-1 rows; below: C0 chain … |
| 91 | 2026-10-19 13:31 | Hemre | q1p | 0.452 | 0.350 | q1 + PE promotion (lib_max < LIB_TAU and the PubChem channel's first row = engine 2's first row by metric identity, not at rank 1 after E2R2 -> rank 1) |
| 92 | 2026-10-19 15:15 | Ömer | q1g | 0.456 | 0.351 | q1 (0.456) + dual-gate PubChem promotion (rel > 150 OR rel > 130 & pop >= 2.5; public idea saddamaditya apex-synthesis) + our PCF5 last cell (PubChem S-order leader … |
| 93 | 2026-10-21 01:25 | Ömer | S0 | 0.456 | 0.356 | q1 (0.456, guhongbin v465 code) + engine-1 adduct-tie determinism (first occurrence) + PYTHONHASHSEED=0 in all subprocesses + dataset receipt; two commit runs … |
| 94 | 2026-10-21 01:53 | Ömer | – | 0.007 | 0.000 | LB PROBE I2 (not a candidate): for lib_max < 0.5 only, the analog-edit generator's first product NOT among S0's final 25 (metric identity) at rank 1 + 24 sub-100-Da … |
| 95 | 2026-10-21 13:00 | Ömer | D0 | 0.464 | 0.356 | private byte-identical copy of dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures v16 (N1 challenger: N1_COMPLEMENT=False + joint ICE/proxy-GL E006; credits … |
| 96 | 2026-10-21 13:00 | Ömer | T1 | 0.455 | 0.351 | D0 (data-behind v16 copy) + engine-2 GBM max_depth 6 -> 5 in both rankers (single switch; author's v9 depth 7 -> 6 was +0.007) |
| 97 | 2026-10-21 22:17 | Hemre | r1 | 0.464 | 0.356 | copy of the latest public 'Data Behind Spectra to Structures' version (v19: v16 + five fold-safe FPNet models in the PubChem channel, spectral analogues 6) |
| 98 | 2026-10-22 12:41 | Ömer | T_A | 0.456 | 0.353 | D0 (data-behind v16 copy, 0.464) + engine-1 pool popularity re-rank POOLPOP_MU 0.15 -> 0.25 (one switch, cell 39; fusion-v4n LB pairs favoured 0.25 twice). Commit ACCEPT … |
| 99 | 2026-10-23 21:50 | Hemre | s1 | 0.465 | 0.356 | copy of sanpier candidate-aware PubChem promotion v2 (= Data Behind v16 + rank-1 PubChem promotion gate tested on the post-re-rank leader's own S / pop / raw fz) |
| 100 | 2026-10-23 22:15 | Hemre | s1r | 0.465 | 0.356 | s1 + the candidate-level rel (post-re-rank leader's raw fz minus best pool fz) also decides the PubChem interleave slots (REL_TH 600), not only the promotion |
| 101 | 2026-10-23 22:15 | Hemre | s1f | 0.465 | 0.356 | s1 + Data Behind v19's five fold-safe FPNet ensemble in the PubChem channel (z_AB + 0.5*mean(z_fold0..4)) |
| 102 | 2026-10-24 18:57 | Hemre | s1x | 0.465 | 0.357 | s1 + our isoxe isomer cross-encoder replaces MetFrag-lite in the frag-gap branch for simulator-blind molecules only (own code + weights, train.parquet only); replay on … |
| 103 | 2026-10-24 19:32 | Hemre | n1 | 0.466 | 0.355 | copy of sanpier v10 (s1 0.465 + sanpier's own spectrum model, public training code, re-ranks the final 25 by 1/(3+base rank) + 0.25/(3+neural rank)) |
| 104 | 2026-10-24 20:58 | Hemre | s1vg1 | 0.466 | 0.358 | s1 + engine-2 vote for the PubChem channel's interleave rows, only on the aggressive channel branch (rel > 600), vote-only; replay T2 pool answers -0.0029 (0/2), T3 … |
| 105 | 2026-10-24 21:07 | Hemre | n1x | 0.466 | 0.356 | n1 (s1 + sanpier neural 0.25) with our isoxe isomer cross-encoder inside the frozen s1 copy (simulator-blind molecules only) |
| 106 | 2026-10-25 07:28 | Hemre | n1g | 0.466 | 0.357 | n1 (s1 + sanpier neural 0.25, 0.466) with gate G1 inside the frozen s1 copy (engine-2 vote for PubChem rows on the aggressive branch; s1vg1 = 0.466 on s1) |
| 107 | 2026-10-25 08:09 | Hemre | s1vg2 | 0.457 | 0.352 | s1 + engine-2 vote for PubChem rows with gate channel rel > 300 (Ga; pre-registered section 7: T2 -0.0056, T3 +0.0405, break-even share 12%) |
| 108 | 2026-10-25 08:35 | Hemre | n1a | 0.457 | 0.351 | n1 (s1 + sanpier neural 0.25, 0.466) with the engine-2 vote gate rel > 300 (Ga) inside the frozen s1 copy |
| 109 | 2026-10-25 20:12 | Hemre | n1o | 0.467 | 0.355 | n1 (0.466) with the neural RRF offset 3.0 -> 1.0 (public alexchilton one-knob 0.467; the baseline top-1 can no longer move, the neural model reorders ranks 2-25 only) |
| 110 | 2026-10-26 14:50 | Ömer | B1 | 0.468 | 0.353 | copy of romanrozen/0-468-casmi-from-peaks-to-structures V2 (n1 + leader-safe neural consensus: ranks 2-25 by 1/(3+b)+0.50/(3+n)) with the baseline leader locked … |
| 111 | 2026-10-27 06:11 | Hemre | clean | 0.359 | 0.348 | s1 structure with our own weights only (FPNet bank/views/PubChem nets, engine-2 nets, engine-1 ranker, fragnet stage B; trained by our code on train.parquet minus a … |
| 112 | 2026-10-27 12:22 | Hemre | sp1 | 0.472 | 0.352 | copy of romantamrazov/casmi-2026-spectral-parallax v17 (0.472: V2 neural control + physical fragment-explanation overlay), at the user's request |
| 113 | 2026-10-27 12:22 | Hemre | sp2 | 0.467 | 0.353 | sp1 + our isoxe veto: every rank-1 or same-formula swap of the physical overlay needs isoxe to score the promoted candidate above the displaced one (can only block … |
| 114 | 2026-10-28 16:52 | Hemre | v2h | 0.467 | 0.352 | sp1 (0.472) + our isoxe v2 NP isomer model (own code/weights, train.parquet only; graph+transformer) as a last-stage re-order of same-formula non-training candidates … |
| 115 | 2026-10-28 16:53 | Hemre | v2f | 0.446 | 0.354 | as v2h with RRF a=1.0 (model weight equal to the list); clean replay -0.023, unseen-NP set +0.15 |
| 116 | 2026-10-28 17:21 | Hemre | bp1 | 0.477 | 0.348 | copy of busyaprime/lb-0-477-two-0-472-fixes-merged-the-right-way v2 (0.477: Spectral Parallax + leader-safe w_mid 0.75), at the user's request |
| 117 | 2026-10-28 17:21 | Hemre | bp2 | 0.471 | 0.351 | bp1 + our isoxe v2 NP isomer model as last-stage re-order (library>=0.9 skipped, training candidates frozen, a=0.5), same cell as v2h |
| 118 | 2026-10-28 20:28 | Hemre | px27 | 0.477 | 0.348 | copy of romantamrazov/casmi-2026-spectral-parallax v27 (0.477: exact 0.477 control + physical-disagreement ion-loss neural overlay), at the user's request |
| 119 | 2026-10-29 08:50 | Hemre | bpg | 0.477 | 0.351 | bp1 (0.477) + our isoxe v2 re-order behind our learned list-aware gate (isoxe3: logistic on 14 list/model features, trained on the clean instrument; moves ~21% of … |
| 120 | 2026-10-31 00:25 | Ömer | fzw2 | 0.470 | 0.350 | bp1 (busyaprime 0.477) + FREEZE overlay (heliosli rule): lists with library match < 0.9, training structures and the fragment check's leader moves frozen, other … |
| 121 | 2026-10-31 00:35 | Ömer | r25w | 0.465 | 0.356 | bp1 (busyaprime 0.477) with rank 1 kept (ranks 1-2 where the fragment check moved the leader); ranks 2-25 by 1/(3+pipeline rank) + 0.75/(3+neural rank), neural = 5 wide … |
| 122 | 2026-10-31 06:46 | Ömer | n3 | 0.461 | 0.346 | bp1 (busyaprime 0.477) with the neural scorer = mean of sanpier's final_model.pt and 4 new seeds of his exact recipe (16x500 steps, every identity; own training) … |
| 123 | 2026-10-31 18:24 | Ömer | lmg | 0.477 | 0.346 | bp1 (busyaprime 0.477) + leader-move gate: in lists with library match < 0.87 whose leader the fragment check did not move, swap ranks 1-2 when the rank-2 isomer is … |
| 124 | 2026-11-01 02:49 | Ömer | lmg05 | 0.473 | 0.338 | as lmg (bp1 + leader-move gate, ranks 1-2 only) with the neural ensemble margin 0.5 SD instead of 1.0 |
| 125 | 2026-11-01 03:15 | Ömer | lmg05r3 | 0.465 | 0.335 | as lmg05 (bp1 + leader-move gate, ensemble margin 0.5 SD) with contenders from ranks 2 and 3; the winner takes rank 1, the others shift down |
| 126 | 2026-11-01 18:24 | Ömer | fcm11 | 0.477 | 0.348 | bp1 (busyaprime 0.477) with the fragment check's leader rule tightened: new-config margin .095 -> .11 (busyaprime's loosening to .08 lost .004); nothing else changed |
| 127 | 2026-11-01 18:24 | Ömer | fcn35 | 0.477 | 0.348 | bp1 (busyaprime 0.477) with the fragment check's leader rule tightened: neural margin .23 -> .35 SD; nothing else changed |
| 128 | 2026-11-02 00:31 | Ömer | frrtop | 0.479 | 0.350 | MIDX (baidalinadilzhan 0.479) + own learned fragment-explanation isomer reranker, rank 1 only: same-formula non-training candidate takes rank 1 when its model score … |
| 129 | 2026-11-02 00:31 | Ömer | frrall | 0.478 | 0.350 | MIDX (baidalinadilzhan 0.479) + own learned fragment-explanation isomer reranker on every formula group: non-training members re-ordered among their slots by score - … |
| 130 | 2026-11-02 05:44 | Ömer | frr2t2 | 0.479 | 0.350 | MIDX (baidalinadilzhan 0.479) + own fragment-explanation isomer reranker v2 (more features), rank 1 only, looser rule: same-formula non-training candidate takes rank 1 … |
| 131 | 2026-11-02 11:12 | Ömer | frr2uf | 0.475 | 0.341 | as frr2t2 (MIDX 0.479 + own fragment-explanation isomer reranker v2, rank 1 only, margin >= 2.885 ln(rank)) but training structures NOT frozen: a train-structure leader … |
| 132 | 2026-11-03 08:14 | Ömer | ens3 | 0.469 | 0.354 | bgunshui 0.480 neural ensemble + 3 own seeds of the same 52-epoch kit recipe, weights 0.5 public / 0.25 retrained / 0.25 ours |
| 133 | 2026-11-03 08:19 | samiberkanakkaya | PROBE top1 | 0.440 | 0.299 | MIDX 0.479 base (verbatim) with every list cut to its rank-1 candidate; measures the value of ranks 2-25. Diagnostic, expected below 0.479. |
| 134 | 2026-11-03 08:19 | samiberkanakkaya | PROBE lib75 | 0.131 | 0.121 | MIDX 0.479 base (verbatim); lists kept only where library_max>=0.75, others replaced by 'C'; measures the library-matched (class-1) share. Diagnostic, expected below … |
| 135 | 2026-11-03 08:42 | Ömer | ens3e | 0.472 | 0.354 | bgunshui 0.480 neural ensemble + 3 own seeds of the same 52-epoch kit recipe, equal thirds: public / retrained / mean of our 3 seeds |
| 136 | 2026-11-04 10:49 | Ömer | ae1 | 0.480 | 0.356 | bgunshui 0.480 neural ensemble + own spectral analog-edit overlay (modified-cosine analog at a natural-product modification shift, best single-site edit by fragment … |
| 137 | 2026-11-04 10:49 | Ömer | ae2 | 0.480 | 0.356 | as ae1 (bgunshui 0.480 + own spectral analog-edit overlay at rank 2, lists with library match < 0.95) with a looser gate: p>=0.15 |
| 138 | 2026-11-04 11:16 | samiberkanakkaya | x5 | 0.460 | 0.337 | 0.479 pipeline + one-step PubChem analog generation inserted at ranks 2-4 for low-confidence molecules |
| 139 | 2026-11-05 10:22 | samiberkanakkaya | x6 pcgate | 0.467 | 0.350 | midx479 + PubChem-top gate (tau400 s2>=0.3 lib<0.8) |
| 140 | 2026-11-06 00:44 | İlker | R0a | 0.445 | 0.348 | MIDX 0.479 chain rebuilt by our in-git builder with a strict provenance guard. Every kept artifact from its author's dataset; engine-2 candidate tables and ranker rows … |
| 141 | 2026-11-06 07:23 | samiberkanakkaya | g1 | 0.458 | 0.350 | romanrozen 0.482 v9 (bgunshui scorer-v2 dataset in place of the deleted kernel source) + GEN: substituent-move isomers of top-5, scored by the v8 isomer reranker, best … |
| 142 | 2026-11-06 22:41 | samiberkanakkaya | g0 control | 0.461 | 0.356 | romanrozen 0.482 v9 fork, bgunshui scorer-v2 dataset in place of the deleted kernel source, no added cells. Identical to g1 minus GEN; g1-g0 = GEN effect (nplib val … |
| 143 | 2026-11-07 20:09 | Hemre | ax11 | 0.481 | 0.358 | copy of alexchilton/casmi26-lb-0-481-gold-apex-v22-mass-prior v11 (public 0.481, highest public notebook with all-public inputs), at the user's request |
| 144 | 2026-11-10 06:49 | samiberkanakkaya | h0 | 0.483 | 0.356 | unchanged copy of heon29 CASMI26 ZZ3 V42 0.487 repro (bgunshui scorer-v2, mass prior + mass lead, RR8 off, extlib overlay TAU 0.825 K4, dual-mode mass guard). … |
| 145 | 2026-11-10 06:49 | samiberkanakkaya | h1 | 0.478 | 0.356 | h0 with the external-library overlay cell removed and takumuhata/casmi26-extlib detached; nothing else changed. h0-h1 = extlib contribution. |
| 146 | 2026-11-12 11:25 | samiberkanakkaya | p0 | 0.487 | 0.358 | unchanged copy of ozertuu CASMI26 From Peaks to Structures (public 0.487): popwenman scorer v80, mass prior + mass lead, extlib TAU 0.80 K4, no LOTUS. Reproduction check … |
| 147 | 2026-11-13 10:53 | samiberkanakkaya | p1 | 0.472 | 0.351 | p0 (ozertuu From Peaks to Structures, 0.487) + nakhun/casmi26-extlib2 as third library source in the rank-1 overlay (TAU 0.80, K4). Nothing else changed. |
| 148 | 2026-11-13 10:58 | Hemre | ax13 | 0.487 | 0.358 | copy of alexchilton/casmi26-lb-0-487-peaks-to-structures-scorer v13 (public 0.487; highest public notebook with all-public inputs, heliosli 0.488 uses private datasets) … |
| 149 | 2026-11-13 12:37 | Hemre | ax13t | 0.481 | 0.358 | alexchilton 0.487 v13 + train-blind guard in the external-library overlay (promote only structures absent from train.parquet). Local: removes all overlay losses on the … |
| 150 | 2026-11-13 17:16 | Hemre | ax13n | 0.488 | 0.359 | copy of analyticaobscura/casmi-2026 (public 0.488 = alexchilton v13 + N-1c in-test molecular-network rerank, lam 0.25 tau 0.6). Local on 600 clean lists: N-1c +0.0006 … |
| 151 | 2026-11-13 21:50 | samiberkanakkaya | w0 | 0.485 | 0.350 | p0 (0.487) + PC-wide rerank stage: FPNet over the full PubChem window, top-200 rescored with both spectrum-candidate models, best 5 hedged into slots 2/4/6/8/10 (rank 1 … |
| 152 | 2026-11-14 05:04 | samiberkanakkaya | w1 | 0.485 | 0.353 | ablation of the PC-wide rerank stage on p0 (see notebook header) |
| 153 | 2026-11-14 05:05 | samiberkanakkaya | w2 | 0.487 | 0.358 | ablation of the PC-wide rerank stage on p0 (see notebook header) |
| 154 | 2026-11-14 05:47 | samiberkanakkaya | w3 | 0.486 | 0.353 | ablation of the PC-wide rerank stage on p0 (see notebook header) |
| 155 | 2026-11-14 12:03 | Hemre | ax13n2 | 0.486 | 0.358 | ax13n (0.488) + rank-2 tier in the external-library overlay: best match with cosine in [0.70, 0.80) goes to rank 2, leader kept. Local real cell on 600 clean lists … |
| 156 | 2026-11-14 22:10 | Hemre | ax13g | 0.487 | 0.359 | ax13n (0.488) + novelty gate: a logistic classifier (15 list/spectrum features) switches the ranks 2-25 PubChem popularity and NP terms off on lists it calls novel … |
| 157 | 2026-11-15 10:34 | İlker | R0b-s80x | 0.396 | 0.347 | compliant rebuild of the MIDX chain by our in-git builder (r0b preset, strict manifest: own FPNets fold0/A/B/full1, own engine-1 ranker #9, own engine-2 nets and rows … |
| 158 | 2026-11-16 05:24 | samiberkanakkaya | n0 | 0.492 | 0.359 | unchanged copy of mathleteutd CASMI26 0.492 Test-Set Network Rerank (analyticaobscura casmi-2026 + LAM 0.35), smoke commit mode |
| 159 | 2026-11-16 06:21 | samiberkanakkaya | t0 | 0.461 | 0.339 | n0 (public 0.492 network rerank, LAM 0.35) + train-analog evidence rerank (TA-1: lam 0.75, gate 0.6). Held-out class-2 harness lists: MRR 0.617 -> 0.660. |
| 160 | 2026-11-16 10:30 | İlker | R0a-xov | 0.450 | 0.349 | R0a (compliant MIDX rebuild, 0.445) + one change: in-train external-library overlay (xlib_promote=overlay) on our own GNPS + MassBank build: sqrt cosine >= 0.80, >= 4 … |
| 161 | 2026-11-16 13:04 | Ömer | vpd | 0.492 | 0.355 | public 0.492 line (mathleteutd = analyticaobscura + N-1c LAM 0.35) + self-reference contradiction veto after N-1c: a candidate that is a train structure whose own … |
| 162 | 2026-11-16 18:11 | Ömer | w30c | 0.484 | 0.357 | public 0.492 line + self-reference veto with 30 own references per adduct (best single-pair sqrt cosine < 0.40; NP panel: truth vetoed 2.2%, isomers 75/50/23%) + … |
| 163 | 2026-11-17 00:01 | İlker | R0a-xov-n35 | 0.449 | 0.353 | R0a-xov (0.450) + one change: in-test network rerank N-1c in our code (LAM 0.35, TAU 0.6, >= 6 pairs, neighbours top 5, Morgan Tanimoto), before the library overlay. … |
| 164 | 2026-11-18 04:43 | samiberkanakkaya | lmg1 | 0.492 | 0.359 | n0 + leader-move guard |
| 165 | 2026-11-18 12:07 | Ömer | nls | 0.487 | 0.360 | public 0.492 line (n0) with a leader-safe in-test network rerank: rank 1 chosen exactly as in n0 (N-1c LAM 0.35, verified identical on 400/400 local lists), ranks 2-25 … |
| 166 | 2026-11-18 12:55 | Ömer | tas | 0.487 | 0.357 | n0 (public 0.492) + the team's TA-1 train-analog evidence applied to ranks 2-25 only (rank 1 frozen; TA_LAM 0.75; same gate), + post-overlay metric dedup. t0 (TA-1 … |
| 167 | 2026-11-18 12:55 | Ömer | nlt | 0.483 | 0.357 | n0 (public 0.492) + leader-safe network (rank 1 at N-1c LAM 0.35 as n0, ranks 2-25 at LAM 0.70) + TA-1 train-analog evidence on ranks 2-25 only (rank 1 frozen) + … |
| 168 | 2026-11-19 21:59 | Hemre | tp5 | 0.495 | 0.367 | copy of taeyangg4/casmi26-lb-0-495-network-fr-p5-tail (public 0.495), only change: the 117 GNPS-NIST14-MATCHES rows dropped from the external-library overlay (team … |
| 169 | 2026-11-19 22:14 | Ömer | cf5 | 0.495 | 0.367 | taeyangg4 public 0.495 (GNPS extlib + FR 3-25 + P5 tail + N-1c D-L1), code unchanged, + own-spectrum CONFIRMATION only (veto off) after the network: in lists with … |
| 170 | 2026-11-19 22:17 | Ömer | g90 | 0.495 | 0.367 | taeyangg4 public 0.495 (GNPS extlib + FR 3-25 + P5 tail + N-1c D-L1), code unchanged, + library gate on the network's rank-1 change: lists with library_max >= 0.90 keep … |
| 171 | 2026-11-19 22:21 | Ömer | cg | 0.495 | 0.367 | cf5 + g90 together on taeyangg4 public 0.495 (code unchanged otherwise). The two rules act on disjoint lists: library_max < 0.90 (own-spectrum confirmation: weak known … |
| 172 | 2026-11-20 00:00 | Ömer | fp5 | 0.496 | 0.367 | taeyangg4 public 0.495, code unchanged except the FR 3-25 learned fragment re-ranker now runs after the P5 tail, so it also orders the generated candidates P5 inserts … |
| 173 | 2026-11-20 00:00 | Ömer | p12f | 0.496 | 0.367 | fp5 + P5 tail runner with up to 12 transformable-first analog parents and 300 products (P5: 6 / 150); only candidates from parents outside the original first 6 eligible … |
| 174 | 2026-11-20 00:00 | Ömer | n5f | 0.496 | 0.366 | fp5 + NetGen: in the P5 Engine-1 rerun the top-2 guesses of each molecule's N-1c network neighbours become extra generation parents when the mass gap is a <=2-step … |
| 175 | 2026-11-20 11:38 | Hemre | tp5x | 0.495 | 0.364 | tp5 (0.495, no NIST-matched rows) + mathleteutd network 20 known nodes per query + jtheyogi Variant M cell (LOTUS CC0 NP flags + two guarded leader promotions); each … |
| 176 | 2026-11-20 18:00 | Hemre | fpn | 0.496 | 0.366 | team merge of fp5 + p12f + n5f (each 0.496): FR 3-25 after the P5 tail, P5 runner with 12 parents / 300 products, NetGen network parents; external-library overlay … |
| 177 | 2026-11-21 00:00 | Ömer | fx | 0.495 | 0.367 | fp5 (0.496: FR 3-25 after the P5 tail) + FR over an extended pool: per list FR also scores up to 15 candidates P5 left outside the top 25 (parent guesses P5 pushed past … |
| 178 | 2026-11-21 00:00 | Ömer | fw5 | 0.496 | 0.369 | fp5 (0.496: FR 3-25 after the P5 tail) with FR weight W 5.0 instead of 3.0 (key = -rank + W z on ranks 3-25, ranks 1-2 locked); nothing else changed. |
| 179 | 2026-11-21 09:04 | Ömer | fw2d10 | 0.495 | 0.365 | fp5 (0.496: FR 3-25 after the P5 tail) with FR weight W 2.0 (was 3.0), FR re-orders ranks 3-10 only (11-25 keep their order); class-3 FR-validation harness +0.0016 MRR … |
| 180 | 2026-11-21 10:02 | Hemre | fpx | 0.496 | 0.364 | fpn (0.496, NIST-free) + network with 20 known-structure nodes per query (mathleteutd) + jtheyogi Variant M cell (LOTUS CC0 NP flags + two guarded leader promotions) … |
| 181 | 2026-11-21 11:37 | Hemre | fpg | 0.496 | 0.366 | fpn (0.496, NIST-free) + Omer's cg rules: g90 (library_max >= 0.90 keeps the pre-network leader; team harness +0.0007, 2W/0L) and cf5 (own-spectrum confirmation after … |
| 182 | 2026-11-22 00:00 | Ömer | ooff | 0.489 | 0.367 | fp5 (0.496: FR 3-25 after the P5 tail) with the extlib rank-1 overlay off; probe of the overlay's public effect (pairs with o95: stricter overlay gate). |
| 183 | 2026-11-22 00:02 | Ömer | o95 | 0.489 | 0.369 | fp5 (0.496: FR 3-25 after the P5 tail) + extlib overlay promotes to rank 1 only on near-identical spectra: cosine >= 0.95, or >= 0.90 with >= 8 matched peaks (was >= … |
| 184 | 2026-11-22 00:03 | Ömer | gfp5 | 0.500 | 0.367 | goodpjw2008's public 0.498 stack (taeyangg4 0.495 + overlay checks + APRIOR ranks 2-25 + UNIQ) with FR 3-25 moved after the P5 tail (P5 -> FR -> APRIOR -> UNIQ); FR … |
| 185 | 2026-11-22 00:04 | Ömer | gfp5a75 | 0.499 | 0.367 | gfp5 (goodpjw2008 0.498 stack + FR 3-25 after the P5 tail) with APRIOR weight 0.75 instead of 0.5 (re-order of ranks 2-25 by -1.5 ln(rank) + 0.75 loglik of the observed … |
| 186 | 2026-11-22 21:45 | Hemre | gfpe | 0.501 | 0.365 | gfp5 (0.500) + goodpjw2008 E180X cell (public 0.501; train-library non-NP structures demoted, run last) + fpn P5 cell (12 parents / 300 products + NetGen). Smoke: 0 … |
| 187 | 2026-11-23 00:00 | Ömer | xnabi | 0.500 | 0.367 | 0.501 stack (gfp5 + E180X) without the 117 NIST rows + APRIOR on all enveda-180 molecules, 600 trees + IPRIOR intensity prior (60k molecules) at weight 0.35 |
| 188 | 2026-11-23 00:01 | Hemre | gfpek | 0.501 | 0.364 | gfpe + E180X key fix (NP membership tested on the tautomer-canonical metric key, so NP structures listed under another tautomer are no longer demoted). Local: +0.0013 on … |
| 189 | 2026-11-23 00:01 | Ömer | xnab | 0.500 | 0.367 | 0.501 stack (gfp5 + E180X) without NIST rows + APRIOR trained on all enveda-180 molecules, 600 trees (was 60k, 300); NP-example harness +0.007 MRR over the deployed … |
| 190 | 2026-11-23 00:02 | Ömer | xnabs | 0.501 | 0.367 | xnab + APRIOR base rates re-centred on the 250 enveda-np-examples answers (per-adduct logit shift; NP harness +0.0035 +- 0.0011 over xnab) |
| 191 | 2026-11-23 04:37 | Hemre | gfpek25 | 0.499 | 0.363 | gfpek (gfpe 0.501 + E180X key fix) with APRIOR weight 0.25 instead of 0.5. Faithful hold-out run of gfpe (250 np + 150 enveda-180 controls): np +0.0028 (4 up / 1 down) … |
| 192 | 2026-11-24 05:56 | Hemre | gnx11 | 0.505 | 0.358 | public 0.505 stack (gfp5 + NPX + E180X) with our fpn P5 cell (12 parents / 300 products + NetGen) and E180X 1.1 in place of 1.0. Clean hold-out run: NPX off is -0.005 (2 … |
| 193 | 2026-11-24 05:56 | Hemre | gnxds | 0.478 | 0.362 | gnx11 + SAMEPROV duel as last cell: swap ranks 1-2 when rank 2 is the main-engine leader, same formula, library_max < 0.9, not E180X tier A, and both candidates have the … |
| 194 | 2026-11-24 14:03 | Hemre | gnxv2 | 0.509 | 0.357 | ishankarnick public 0.509 (0.505 stack + virtual natural-product tier, 47.7M one-step derivatives) with E180X 1.1 and our NP-extra block: 20,113 real natural products … |
| 195 | 2026-11-26 06:35 | İlker | vt9own | 0.507 | 0.361 | the public 0.509 stack (ishankarnick VT) with the VT tier and prior rebuilt by our own code (kernels casmi26-vt-merge, casmi26-vt-prior; tier matches vt0 on all … |
| 196 | 2026-11-28 18:40 | İlker | vt9d100 | 0.509 | 0.360 | vt9own (0.507; own VT tier + prior) with D100+FR in the VT cell: the two spectrum scorers re-score the window's top 100 (was 40) and the FR 3-25 FRNet z-score (W 3.0) is … |
| 197 | 2026-11-30 21:59 | Ömer | vtfr05 | 0.510 | 0.358 | public 0.512 (ishankarnick parent-spectrum evidence) + FR term in the virtual tier: the pipeline's FRNet fragment scorer (fr3to25) z-score, weight 0.5, added to the … |
| 198 | 2026-11-30 22:04 | Ömer | vtd100fr | 0.509 | 0.358 | public 0.512 (ishankarnick parent-spectrum evidence) + the virtual tier keeps and re-orders 100 candidates per molecule (was 50 kept / 40 re-ordered) and adds an FR … |
| 199 | 2026-11-30 22:42 | Ömer | vtfrg | 0.513 | 0.362 | vtfr05 (public 0.512 + FRNet fragment-scorer z-score, weight 0.5, in the virtual tier's re-order of 40 candidates) + the same FR evidence on both sides of the merge … |
| 200 | 2026-12-01 08:25 | Ömer | frgice | 0.513 | 0.367 | vtfrg (0.513; public 0.512 PS notebook + FRNet evidence in the tier re-order and on both sides of the merge comparison) + adityaraj0612's ICEBERG 2.1 + GLACIER … |
| 201 | 2026-12-01 08:25 | Ömer | frgicel | 0.513 | 0.366 | frgice with rank 1 locked in the ICEBERG+GLACIER re-rank (ranks 2-25 only, as in exp356). Commit run: 0 errors, ICE+GL reranked 11/12. |
| 202 | 2026-12-01 08:25 | Ömer | psice | 0.512 | 0.362 | public 0.512 PS notebook unchanged + adityaraj0612's ICEBERG 2.1 + GLACIER isomer re-rank of ranks 1-25 as the last cell (control for frgice, no FR term). Commit run: 0 … |
| 203 | 2026-12-02 09:17 | İlker | xr512 | 0.512 | 0.358 | public 0.512 PS notebook unchanged + own ExtLib rescue as last cell: where the deployed overlay abstains (and library_max < 0.90), neutral-mass reference search with … |
| 204 | 2026-12-02 13:46 | Ömer | x375 | 0.516 | 0.363 | unchanged copy of shalukumari456 casmi26-exp375-parent512-0516-h1n1 (public 0.516), the highest public notebook whose inputs are all public. Reference for x375frg / … |
| 205 | 2026-12-02 13:52 | Ömer | x375frg | 0.513 | 0.366 | exp375 (public 0.516, see x375) + FRNet fragment-scorer z-score in the virtual tier's re-order (w 0.5, k 40) and on both sides of the merge comparison (g 0.5, pipeline … |
| 206 | 2026-12-02 13:53 | Ömer | x375frg1 | 0.510 | 0.366 | x375frg with the merge-comparison weight g 1.0 instead of 0.5. Commit run: 0 errors, first candidate changed 7/12, ICE+GL reranked 11. |
| 207 | 2026-12-02 22:47 | İlker | an517own | 0.517 | 0.365 | dennis6886 public 0.517 (V66AG analog channel + VT agreement) with OUR analog ranker (own_ranker.txt, published training code in ilkeryasin8/casmi26-analog-own … |
| 208 | 2026-12-03 11:01 | İlker | an375 | 0.517 | 0.369 | an517own (0.517: V66AG analog line, our ranker) + exp375's four changes byte for byte (NPX 0.38, NLC before VT, formula-consensus overlay and guarded ICE+GL v2 after the … |
| 209 | 2026-12-03 22:31 | İlker | k521own | 0.521 | 0.363 | kozykappa public 0.521 (V66AG + formula consensus + ICE+GL AS355) with OUR analog ranker (ilkeryasin8/casmi26-analog-own, published training code). Commit run: 0 errors … |
| 210 | 2026-12-03 22:34 | İlker | kou521as | 0.521 | 0.363 | koushikrudra public 0.521 (V66AG + formula consensus + AN2 analog rank-2 insert + ICE+GL) with the ICE+GL GLACIER policy H1N1 -> AS355 (kozykappa's other 0.521 change) … |
| 211 | 2026-12-03 22:52 | Ömer | u521 | 0.521 | 0.363 | union of the two public 0.521 notebooks. koushikrudra lb-0-521-casmi-overlay-gli (V66AG reproduction + formula-consensus overlay + AN2 analog rank-2 insert + guarded … |
| 212 | 2026-12-03 23:45 | Ömer | u521d8 | 0.517 | 0.356 | the union (koushikrudra 0.521 + GLACIER policy AS355, = u521 / kou521as) + own last cell DOC2: in the weak group only (library_max < 0.825, ExtLib left rank 1, positive … |
| 213 | 2026-12-04 00:00 | Ömer | pa25 | 0.051 | 0.072 | PROBE, not a candidate (expect a very low score). The union pipeline runs, then the last cell replaces every answer list: molecules without a direct library match … |
| 214 | 2026-12-04 00:35 | Ömer | u521w | 0.518 | 0.353 | the union (= u521 / kou521as) + own last cell WFILL, weak group only (library_max < 0.825, ExtLib left rank 1, positive spectra only; their ranks 2-25 hold ~0.001 on the … |
| 215 | 2026-12-04 08:51 | Ömer | u521tw0 | 0.524 | 0.364 | attribution arm on the union (0.521). Last cell STRAT: molecules of the weak group (library_max < 0.825, ExtLib left rank 1, positive spectra only = where the virtual … |
| 216 | 2026-12-04 15:06 | Ömer | u521ar | 0.521 | 0.363 | the union (0.521) + own last cell AR1: when the structure the pipeline had at rank 1 before the virtual tier (submission_before_vt.csv) is also the analog channel's … |
| 217 | 2026-12-04 15:22 | İlker | k521full | 0.515 | 0.362 | kozykappa public 0.521 with OUR analog ranker retrained on all 18,541 eligible hold queries (own_ranker_full.txt, casmi26-analog-own v2; CV top-1 0.504 -> 0.532). Commit … |
| 218 | 2026-12-05 00:07 | İlker | k521c1 (G1) | 0.517 | 0.363 | k521own (kozykappa public 0.521 + our 3,000-query analog ranker) with VT_RULE c1 1.5 -> 1e9: the virtual NP tier may not insert at rank 1. vh3 replay at the deployed … |
| 219 | 2026-12-05 22:50 | Hemre | u521w65 | 0.519 | 0.361 | omerfarukmerey u521tw0 (public 0.524) with ICE+GL fusion weights 0.5 -> 0.65, nothing else changed. Local vh4 hold-out (300 mol, replay identical 300/300; STRAT itself … |
| 220 | 2026-12-06 08:18 | Hemre | u521glft | 0.522 | 0.361 | omerfarukmerey u521tw0 (public 0.524) with one change: GLACIER in the ICE+GL cell loads our fine-tuned checkpoint (hukumjailer timsTOF recipe on train.parquet non-NIST … |
| 221 | 2026-12-06 11:51 | Hemre | u521mpa | 0.493 | 0.359 | omerfarukmerey u521tw0 (public 0.524) with one input fix, MERGE_PER_ADDUCT: when a molecule has several adducts in one polarity the merged spectrum view (main engine, v6 … |
| 222 | 2026-12-06 19:16 | Ömer | e160fl | 0.522 | 0.366 | jnliang public 0.526 (e160 = our 0.524 STRAT + 6-scorer isomer fusion with rank 1 locked) with one change: the formula-consensus overlay may not change rank 1 either … |
| 223 | 2026-12-06 20:04 | Ömer | e160wf | 0.526 | 0.362 | jnliang public 0.526 (e160 = our 0.524 STRAT + 6-scorer isomer fusion, rank 1 locked) with one change: weak molecules skip the formula-consensus overlay and AN2 but get … |
| 224 | 2026-12-06 23:42 | Ömer | u521tn0 | 0.515 | 0.357 | mirror of u521tw0 (0.524). Molecules OUTSIDE the weak group (130/400: library match >= 0.825, or ExtLib changed rank 1, or negative spectra) get their list from before … |
| 225 | 2026-12-07 00:34 | Ömer | e160 | 0.526 | 0.362 | jnliang public 0.526 (casmi-e160-0524-strat-keep1-6p-h1n1) copied byte for byte (our 0.524 STRAT + 6-scorer isomer fusion with rank 1 locked). Control for the private … |
| 226 | 2026-12-07 01:09 | Hemre | e160rrfw | 0.501 | 0.338 | public jnliang e160 (0.526) + one new last cell after STRAT: for WEAK molecules only (STRAT's group, which otherwise keeps its pre-overlay list untouched by any forward … |
| 227 | 2026-12-07 01:26 | İlker | e160own | 0.523 | 0.362 | jnliang public 0.526 (e160) with OUR analog ranker (ilkeryasin8/casmi26-analog-own). Control for the 0.526 line. Commit run COMPLETE (log check: NOLOG). |
| 228 | 2026-12-07 02:42 | Hemre | e160e2na | 0.517 | 0.360 | public jnliang e160 (0.526) with one early-stage change E2_NA_W=0.3: in the two-engine fusion (frozen cells 45/49/52) engine 2's weight is 0.3 instead of 0.6 for … |
| 229 | 2026-12-07 10:35 | Hemre | s531 | 0.531 | 0.364 | exact copy of the public notebook sanpier/casmi26-lb-0-531-neural-rank-1-swap (public 0.531), submitted unchanged at the user's explicit request. = jnliang e160 (0.526) … |
| 230 | 2026-12-08 03:57 | İlker | c2ab | 0.531 | 0.370 | sanpier public 0.531 (neural rank-1 swap, arm a on ICE-blind lists) + arm b on ICEBERG/GLACIER-covered lists with a strict rule: all four neural scorers AND every … |
| 231 | 2026-12-08 18:15 | Ömer | s531u | 0.532 | 0.370 | the public 0.531 notebook (sanpier neural rank-1 swap) with one change in the six-scorer isomer fusion: outside STRAT's weak group, on lists ICEBERG/GLACIER scored and … |
| 232 | 2026-12-08 20:18 | Ömer | s531bn | 0.531 | 0.372 | the public 0.531 notebook (sanpier neural rank-1 swap, arm a on ICE-blind lists) with one change in the swap cell: arm b (ICEBERG/GLACIER-covered lists: all four neural … |
| 233 | 2026-12-08 20:54 | İlker | an2v | 0.531 | 0.364 | sanpier public 0.531 with AN2's analog chosen among the analog channel's top 5 by a unanimous vote of V10, V9, V7 CrossPhys and V11 (finite scores for all five; else the … |
| 234 | 2026-12-08 20:58 | Ömer | s531wb | 0.531 | 0.364 | mirror of s531bn. The public 0.531 notebook (sanpier neural rank-1 swap, arm a on ICE-blind lists) with one change in the swap cell: arm b (ICEBERG/GLACIER-covered … |
| 235 | 2026-12-09 14:55 | İlker | u2v | 0.532 | 0.370 | sanpier public 0.531 + our rebuild of a teammate's s531u rule (six-scorer fusion may move rank 1 on ICE/GL-covered lists with library_max < 0.825; weak lists still … |
| 236 | 2026-12-09 20:56 | Ömer | s531ubn | 0.532 | 0.377 | s531u (0.532: the six-scorer fusion may change rank 1 outside STRAT's weak group, on ICEBERG/GLACIER-scored lists with library_max < 0.825) + s531bn's swap change (arm … |
| 237 | 2026-12-09 21:45 | Ömer | s531um2 | 0.527 | 0.374 | s531u (0.532) with one change: on the lists s531u unlocks (outside STRAT's weak group, ICEBERG/GLACIER-scored, library_max < 0.825) the six scorers weigh 2x against the … |
| 238 | 2026-12-09 21:45 | Ömer | s531u4 | 0.532 | 0.370 | s531u (0.532) with one change: the rank-1 unlock also covers ICE-blind lists outside STRAT's weak group (negative mode, unsimulable adduct, over budget: the four-neural … |
| 239 | 2026-12-09 22:35 | Ömer | s531u4m2 | 0.527 | 0.374 | s531u (0.532) with both of today's changes: the rank-1 unlock covers every list outside STRAT's weak group without a library match (ICEBERG/GLACIER-scored and ICE-blind … |
| 240 | 2026-12-10 21:08 | İlker | ★ **COSU** | 0.534 | 0.375 | cosmorin 0.532 (r2-25 12-arch refusion) + s531u rank-1 unlock |
| 241 | 2026-12-10 21:08 | İlker | REV | 0.532 | 0.370 | u2v (s531u+AN2V) + arm r revert of agreement-changed leader on 4/4 neural, cap 15 |
| 242 | 2026-12-11 12:50 | İlker | R2P | 0.534 | 0.375 | COSU (0.534) + undo cell 39's same-formula rank-2 demotions (to ranks 3-5) that ICEBERG and GLACIER both reject; nonweak, lib<0.80, rank 1 untouched |
| 243 | 2026-12-12 10:02 | İlker | WLOG | 0.527 | 0.378 | COSU (0.534) with cosmorin cell 39 w_log 0.31 -> 0.62 (twice the twelve-scorer weight vs rank prior; KEEP1) |
| 244 | 2026-12-13 00:45 | İlker | SIMX | 0.532 | 0.374 | COSU (0.534) + ICEBERG/GLACIER as a formula-local 20% column in cosmorin cell 39 (ranks 2-25, KEEP1) |
| 245 | 2026-12-13 01:55 | İlker | WHALF | 0.533 | 0.371 | COSU (0.534) with cosmorin cell 39 w_log 0.31 -> 0.155 (half the twelve-scorer weight vs rank prior; KEEP1) |
| 246 | 2026-12-13 15:28 | Hemre | LSOF | 0.534 | 0.373 | COSU (0.534) with one change: cosmorin cell 39's twelve-scorer refusion of ranks 2-25 also runs on library-matched lists (library shield NEON17_LIB_SHIELD_TAU 0.80 -> … |
| 247 | 2026-12-13 16:24 | Hemre | U12S | 0.534 | 0.374 | COSU (0.534) + one new cell after cosmorin cell 39: a same-formula, other-key candidate takes rank 1 (old leader to rank 2) only when ALL 12 scorers of cell 39 (8 … |
| 248 | 2026-12-13 22:38 | Hemre | DG13 | 0.534 | 0.374 | COSU (0.534) with one more member in cosmorin cell 39's refusion of ranks 2-25 (rank 1 locked): hukumjailer's public DreaMS + GINE dual encoder (train.parquet only … |
| 249 | 2026-12-14 00:02 | Hemre | LSU | 0.534 | 0.373 | COSU (0.534) + LSOF + U12S together (each scored 0.534 alone on 12-13: public-neutral at three decimals). LSOF: cosmorin cell 39's twelve-scorer refusion of ranks 2-25 … |
| 250 | 2026-12-14 00:43 | Hemre | ★ **ALL3** | 0.534 | 0.373 | COSU (0.534) + LSOF + U12S + DG13 in one notebook. LSOF: twelve-scorer refusion of ranks 2-25 also on library-matched lists (rank 1 locked). DG13: hukumjailer's public … |
