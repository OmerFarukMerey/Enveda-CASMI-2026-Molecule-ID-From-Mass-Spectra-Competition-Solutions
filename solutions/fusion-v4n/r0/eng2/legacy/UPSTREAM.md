<!-- index: provenance of the vendored cubres legacy-v2 builders and trainers (repo, pinned commit, per-file sha256, Apache-2.0 scope) -->

# Vendored upstream: cubres/enveda-casmi-2026, reproduction/legacy-v2

- Repository: https://github.com/cubres/enveda-casmi-2026
- Commit: `242e4b3cfd2752d44742d57f11e42b3abba5eb1f` (2026-10-25, HEAD of `main` when cloned on 2026-11-05; last change
  under `reproduction/legacy-v2/`: `847efc1fdbb02c24d3ab25aed679afdc53a364dd`, 2026-10-20)
- Licence: Apache License 2.0, granted by the owner ("Copyright 2026 cubres") **only** for the 29 paths listed in
  [NOTICE](NOTICE). The full licence text is [LICENSE-SOURCE](LICENSE-SOURCE) (unmodified official text, sha256
  `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`). Every vendored `.py` file below is on that list,
  and its sha256 equals the one in the upstream `SOURCE_LICENSE_AUDIT.json` (`reviewed_files`).
- All files are byte-identical copies; the directory layout mirrors upstream so the scripts' sibling imports
  (`import speclib`, `import fpmodel`) resolve. Do not edit them; wrap them (see `../nets_cache.py`, `../nets_launch.py`).

| Vendored path | Upstream path (under reproduction/legacy-v2/) | sha256 | Use |
|---|---|---|---|
| public_source/prepare_legacy_exports.py | public_source/prepare_legacy_exports.py | `8ccce8764cbf58d0ced0a361d2212b134e5332db653000687bc1853a5c76b544` | `flat` and `selected` cache steps (a 2026-10-18 reconstruction by the author) |
| public_source/speclib.py | public_source/speclib.py | `27e149dd8f705389a969f1b9232b7b2451c7f3189f5586f5a42160864ff403eb` | `load_flat`, imported by the `flat` step |
| public_source/build_fps.py | public_source/build_fps.py | `6cd11e3910dc935ecda4a02f2f406c2bafb4c66e356f15dd88f635d5b993078c` | 10,407-bit structure fingerprints |
| public_source/build_coconut.py | public_source/build_coconut.py | `85ee0524d03fbd880e07a8637ea740fbb59c4cc280f9b56c2b633939c745b086` | cleaned COCONUT |
| public_source/build_dataset.py | public_source/build_dataset.py | `ec90d3d9ef3ec9b1e45d2dc9e2e766439ef7431cce8f8388ccb96b0be96a517b` | spec.npz + structure split |
| public_source/build_pool.py | public_source/build_pool.py | `3be89299396ea87c25e38c60665c6c165756cba083f98e3d52972d3eb0c627c4` | legacy candidate pool |
| public_source/fpmodel.py | public_source/fpmodel.py | `69f2656778a08233e22235bf4853f0b3d2420b431390a32d6c8ed453cde85c76` | `prep_peaks`, adduct / instrument maps (imported by build_dataset) |
| checkpoint_lineage/original_sources/train_fp3.py | checkpoint_lineage/original_sources/train_fp3.py | `43bb618dd512def4ccb1119f813aabce2b9f9bcbfa681c9d2db5adfa05e66840` | S2 trainer (`fp_single_s2.pt`) |
| checkpoint_lineage/original_sources/train_fp4.py | checkpoint_lineage/original_sources/train_fp4.py | `e2eaef630c5f09f157eea3652095b8b9780cbe7fdffa6f0652ae5845d7b18c8a` | M1 trainer (`fp_merged_m1.pt`) |
| checkpoint_lineage/original_sources/fpmodel.py | checkpoint_lineage/original_sources/fpmodel.py | `69f2656778a08233e22235bf4853f0b3d2420b431390a32d6c8ed453cde85c76` | FPNet (identical bytes to public_source/fpmodel.py) |
| LICENSE-SOURCE | LICENSE-SOURCE | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` | licence text |
| NOTICE | NOTICE | `87ae85db3f7f84ec295f4f8ccde252ae47af5dd724ce5cd7b2bf98db9082e26e` | grant scope (29 paths) |

Not vendored: `checkpoint_lineage/deterministic_training_launcher.py` (covered by NOTICE, but not used: it refuses any
machine where MPS exists, forces deterministic kernels, math-only attention and one CPU thread; we seed before init with
our own `../nets_launch.py` instead), `public_source/train_fp.py` (older trainer), the ranker lineage, and the 13
documentation/metadata files the NOTICE excludes from the grant (README.txt, PUBLIC_CHECKPOINT_BINDINGS.json,
OBSERVED_LEGACY_ARTIFACT_BINDINGS.json, ...). Their facts are cited in `../nets_cache.py` and the job builder, not copied.

Upstream caveats kept in mind: the trainers seed after building the model (fixed by `nets_launch.py`); the original
pickle reads are trusted-file reads, so they only ever read files our own builder wrote; the published recipe's
historical input versions are unknown (our inputs and hashes are in `data/r0/eng2/cache/BUILD.json`).
