<!-- index: one folder per notable Kaggle submission: exact notebook, config and a detailed README.txt -->
# Submissions

One folder per submission worth keeping, named `<solution>-<version>-<public LB>`. Each holds:

| File | What |
|---|---|
| `README.txt` | score, date, Kaggle ids, what changed, config, inputs, how to reproduce, the local evidence, what we learned |
| `notebook.ipynb` | the exact notebook that was submitted |
| `config.json` | the config overrides of that version |

| Folder | Public LB | Date | Change |
|---|---|---|---|
| [vt-tier-cosu-0.534](vt-tier-cosu-0.534/) | **0.534** | 2026-12-10 | cosmorin's public 0.532 (0.531 + ranks 2-25 twelve-scorer re-fusion) with s531u's rank-1 unlock rebuilt in the e160 cell; team best |
| [s531u-0.532](s531u-0.532/) | **0.532** | 2026-12-08 | sanpier's public 0.531 with our rank-1 unlock in the six-scorer isomer fusion (outside STRAT's weak group, ICE/GL-scored lists without a library match); private 0.370; team best |
| [u521tw0-0.524](u521tw0-0.524/) | **0.524** | 2026-12-04 | STRAT on the union of the two public 0.521 notebooks: weak-group molecules get their list from before the late stages back; published as "Rerank only where it helps"; team best |
| [gnxv2-0.509](gnxv2-0.509/) | **0.509** | 2026-11-24 | public 0.509 (0.505 stack + ishankarnick's virtual natural-product tier) with E180X 1.1 and our NP-extra rows (20,113 real natural products missing from the pool); team best |
| [gnx11-0.505](gnx11-0.505/) | **0.505** | 2026-11-24 | public 0.505 line (Ömer's gfp5 + E180X + kozykappa's NPX) with fpn's P5 cell and E180X 1.1; team best |
| [gfpe-0.501](gfpe-0.501/) | **0.501** | 2026-11-23 | Ömer's gfp5 (goodpjw2008 0.498 stack + FR after P5) + goodpjw2008's E180X cell + fpn's P5 cell; GNPS-NIST14-MATCHES rows kept (host-allowed); team best |
| [gfp5-0.500](gfp5-0.500/) | **0.500** | 2026-11-22 | goodpjw2008's 0.498 stack (APRIOR + UNIQ) with FR 3-25 after the P5 tail; GNPS-NIST14-MATCHES rows kept (host-allowed) |
| [fpn-0.496](fpn-0.496/) | **0.496** | 2026-11-21 | Ömer's fp5 + p12f + n5f merged on tp5 (FR after P5, 12-parent P5, NetGen), NIST-matched library rows dropped |
| [tp5-0.495](tp5-0.495/) | **0.495** | 2026-11-20 | public notebook taeyangg4 "0.495 Network + FR + P5 Tail" copied, 117 NIST-matched library rows dropped; team best |
| [n0-0.492](n0-0.492/) | **0.492** | 2026-11-16 | public notebook mathleteutd "0.492 Test-Set Network Rerank" copied (N-1c at LAM 0.35); team best |
| [ax13n-0.488](ax13n-0.488/) | **0.488** | 2026-11-13 | public notebook analyticaobscura/casmi-2026 (alexchilton v13 + N-1c in-test network rerank) copied unchanged; team best |
| [e006r-0.443](e006r-0.443/) | **0.443** (new scoring regime) | 2026-10-11 | public notebook canqiang e006 rerun unchanged with the CC BY ChEBI / LIPID MAPS set; baseline from here on |
| [fusion-v4n-v33b-0.442](fusion-v4n-v33b-0.442/) | **0.442** (old regime; 0.433 in the new one) | 2026-10-06 | v24a + a ranker fitted on unseen molecules, rank-averaged with the public one below the library gate |
| [fusion-v4n-v24a-0.437](fusion-v4n-v24a-0.437/) | 0.437 | 2026-10-05 | v13a with ICEBERG / GLACIER weights 0.75 instead of 1.0 |
| [fusion-v4n-v13a-0.431](fusion-v4n-v13a-0.431/) | 0.431 | 2026-10-03 | v12a with 100 PubChem candidates in the join |
| [fusion-v4n-v12a-0.420](fusion-v4n-v12a-0.420/) | 0.420 | 2026-10-03 | v4b + PubChem join (50 candidates, `lib_max` < 0.7) |

Every submission, including the ones without a folder, is in [../docs/all-submissions.md](../docs/all-submissions.md) with its
final public and private score; most also have a write-up row in [../docs/experiments.md](../docs/experiments.md). The
competition is closed: the folders are a record, not a queue.
