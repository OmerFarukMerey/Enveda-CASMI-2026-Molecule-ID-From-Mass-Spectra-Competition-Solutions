<!-- index: origin, version, sha256 and licence of the stored MIDX 0.479 notebook that r0/build_r0.py patches -->
# reference/midx: snapshot of a public notebook (Apache License 2.0)

| | |
|---|---|
| Notebook | [casmi26 midx exact dedup fill [0.479]](https://www.kaggle.com/code/baidalinadilzhan/casmi26-midx-exact-dedup-fill-0-479), `baidalinadilzhan/casmi26-midx-exact-dedup-fill-0-479`, public LB 0.479 |
| Version | latest version as returned by `kaggle kernels pull -m` on 2026-11-05 (kernel list: last run 2026-10-30 18:37:30 UTC; the CLI does not report the version number) |
| Files | `casmi26-midx-exact-dedup-fill-0-479.ipynb` and `kernel-metadata.json`, unchanged. The pulled notebook has no outputs (every code cell: `outputs: []`, `execution_count: null`) |
| sha256 | `.ipynb`: `e1a63709c2d39cf6024338898b39d1f0a0db25587142bb4f0a91192bd81b9b81`; `kernel-metadata.json`: `1be1e8cb52dbbe57e7c80dfa2fec6ef09c48d99c0b0a86b653f82d35d84b7819`; embedded 0.465 pipeline (`FROZEN_B64`, decoded): `d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88` (= its own `FROZEN_SHA256`) |
| Licence | Apache-2.0: Kaggle's licence for public notebooks; the embedded pipeline's credits (frozen cell 22) say "The public notebook declares Apache-2.0". Not re-read on the notebook page for this snapshot. Embedded modules and the datasets keep their own licences (outer cell 21 table, frozen section 6) |
| Its own credits | outer cell 21 (kept): Roman Tamrazov (Spectral Parallax v22, the notebook it runs: fragment check, provenance reranker), Roman Rozen (`consensus.py`, `outsiders.py`), alex chilton (weight 0.75 on ranks 2-25), Saner Turhaner (neural scorer, reciprocal-rank fusion, six helper modules), Dmitrii Gluzdov (data notebook and datasets), Huseyin Emre Aksoy (`frag_rescore.py`, Apache-2.0), Ahmed Berat Özer; the embedded 0.465 pipeline keeps its own credits (frozen cells 22-24, 58: canqiang E006, ahmedberatozer, prvsiyan, megayak, seyitkaangunes, flexonafft, hengck23, obstacledeveloper, bobthebot369 and others) |

Third-party code. Do not run it on a local machine and do not edit these files: `r0/build_r0.py` checks the sha256 above
and writes patched copies elsewhere. A newer upstream version goes into a new folder.
