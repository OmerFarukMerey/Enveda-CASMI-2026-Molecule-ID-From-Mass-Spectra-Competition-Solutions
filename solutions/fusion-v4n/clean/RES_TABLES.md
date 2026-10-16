<!-- index: fe_v4 res/analog_struct + res/frag2 tables: content, how clean/res_build.py regenerates them, parity with upstream -->
# fe_v4 `res/` tables regenerated for C0 (`analog_struct`, `frag2`)

Upstream `ahmedberatozer/casmi26-v4b-models` ships `code/fe_v4/res/{analog_struct,frag2}/*` with no builder
(`res_analog_struct.py` and `res_frag2.py` were never published). Every value in those tables is a deterministic function
of one SMILES or formula string. The family modules run the same functions on the fly for generated candidates. These
are precomputed data, not fitted weights. We regenerate them with `clean/res_build.py`, which imports the upstream MIT
functions and does not copy them. The output is published as dataset `ilkeryasin8/casmi26-clean-fe-res`. The C0 preset
points `CFG['FE_RES_DIR']` at that dataset.

## Tables
Row order: **pool** = rows of `casmi26-v2-pool/pool_meta.parquet` (row == `pid`, 710,701 rows).
**train** = rows of `train_structs.parquet` (row == `sid`, 275,810 rows). The builder asserts both orders.

| file | dtype / shape | function (upstream code) | read by |
|---|---|---|---|
| `analog_struct/{pool,train}_hash.npy` | int64 (n, 8) | `fams/analog_struct.graph_all(smiles)[0]`: blake2b-62 hashes of element-graph core, generic core, ≤ 6 ring-system types | `analog_struct.prepare` |
| `analog_struct/{pool,train}_num.npy` | int16 (n, 8) | `graph_all(smiles)[1]` (`NUM_FIELDS`) | same |
| `analog_struct/{pool,train}_fvec.npy` | int16 (n, 10) | `formula_vec(formula)` (`formula` column; −1 row on a bad formula) | same |
| `analog_struct/{pool,train}_{el,core}smi_{buf,off}.npy` | uint8 buf, int64 off (n+1) | `pack_strings` of `graph_strings(smiles)` (= `graph_all[3:5]`) | same |
| `frag2/pool_cap.npy` | uint8 (n, 22) | `fragcaps.caps_of_smiles(smiles)` | `frag2.prepare` |
| `frag2/pool_f1_{mass,off}.npy` | float32 CSR, int64 off (n+1) | depth-1 masses: `casmi.frag.mol_graph` + `frag2.frag_masses_fast(w, bonds, 1, 200000)` → float32. Same rule as `frag2._gen_frags(s)[1]`: no bonds → `[w.sum()]`, parse failure → empty | `frag2.prepare` |
| `frag2/caps.txt` | text | `'\n'.join(fragcaps.CAPS)`, no trailing newline (`frag2.prepare` asserts it) | `frag2.prepare` |

Module globals `fams.analog_struct.RES` and `fams.frag2.RES` hold the paths. Both are read only inside `prepare()`, so
`clean_engine.build(res_dir=...)` sets them to `<res_dir>/analog_struct` and `<res_dir>/frag2` before the first
`prepare`.

## Build
- Local sample parity: `python clean/res_build.py sample --v4code <v4b>/code --pool <v2-pool> --ref <upstream fe_v4/res> --out parity.json`
- Full build (2026-10-16, Mac, 4 workers, 186 s for 710,701 pool rows + train):
  `python clean/res_build.py build --v4code <v4b>/code --pool <v2-pool> --out casmi26-clean-fe-res --workers 4`.
  All 17 binary tables are byte-identical (sha256) to the upstream `fe_v4/res/{analog_struct,frag2}` files; `caps.txt`
  differs only in line endings (upstream CRLF, ours LF; same names in the same order). The output folder is the dataset
  `ilkeryasin8/casmi26-clean-fe-res` (259 MB).
- Workers use `multiprocessing` (spawn) `imap` over fixed 2,000-row chunks. Chunks are reassembled in order, so the
  output does not depend on the worker count. RDKit is asserted to be 2026.03.3.

## Parity (local, RDKit 2026.03.3, numba 0.68, 2026-10-16)
The upstream files were checked against the dataset `MANIFEST.json` sha256 (all 18 equal) before the comparison.

| sample | rows | mismatched rows (hash/num/fvec/elsmi/coresmi/cap/f1) | time |
|---|---|---|---|
| pool: first 2,000 + 2,000 random (seed 0) | 4,000 | 0 / 0 / 0 / 0 / 0 / 0 / 0, caps.txt equal | 6.8 s (1.7 ms/row incl. numba JIT) |
| train: 500 head + 500 random (seed 1) | 1,000 | 0 / 0 / 0 / 0 / 0 | 0.6 s |
| pool: 3,000 random (seed 0) | 3,000 | all 0 | 4.5 s (1.50 ms/row) |
| train: 1,000 head + 1,000 random | 2,000 | all 0 | 1.2 s (0.61 ms/row) |
| `build` path, 2 spawn workers, chunk 5, pool/train rows 0–19 | 20 + 20 | all 0 | — |

Comparison is exact: integer arrays equal, string bytes equal, float32 fragment lists byte-equal.

## Runtime estimate (full job)
Single core on the Mac: pool 710,701 × 1.5 ms ≈ 18 min, train 275,810 × 0.61 ms ≈ 3 min. Assuming a Kaggle CPU core is
about 2× slower, with 4 workers this is about 10 to 20 min. Add the parity sample (about 15 s), sha256 of about 280 MB,
and the wheel install. Expect **under 30 min** in total, well inside the 11 h limit. Peak RAM is a few GB (per-row
records of 710k structures).
