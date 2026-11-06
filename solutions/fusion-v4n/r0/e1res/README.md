<!-- index: rebuild of the engine-1 fe_v4 res tables (analog_struct, frag2, fragnet, derivation) with the author's published producers, and their acceptance -->
# e1res: engine-1 `fe_v4/res` tables rebuilt with the author's code

The r0b preset plans `#10-res-{analog_struct,frag2,fragnet,derivation}` as byte copies of
`ahmedberatozer/casmi26-v4b-models/code/fe_v4/res/<table>/`. Here we run the producers from
`ahmedberatozer/casmi26-training-code` (MIT) ourselves and accept each table against the published one. Outputs and
records are in `data/r0/e1res/<table>/` (`res/` = the table, `BUILD.json`, `ACCEPT.json`; not in git).

## Commands (Mac, 4 processes, 2026-11-06)
```
python solutions/fusion-v4n/r0/e1res/setup_root.py      # author layout in data/r0/e1res/_root (README section 4) + split.parquet
bash   solutions/fusion-v4n/r0/e1res/run_all.sh         # all 13 author steps, README order (2.4-2.6)
python solutions/fusion-v4n/r0/e1res/compare_local.py   # bytes vs MANIFEST.json, content vs upstream_res
python solutions/fusion-v4n/r0/e1res/kernel_job.py      # stage private dataset + private CPU kernel
kaggle datasets create -p data/r0/e1res/upload -r zip;  kaggle kernels push -p data/r0/e1res/kernel
kaggle kernels output ilkeryasin8/casmi26-e1res-compare-kernel -p data/r0/e1res/kernel-out
python solutions/fusion-v4n/r0/e1res/records.py         # BUILD.json + ACCEPT.json per table
```
Edits to the author's code (only in `class3_v2`, recorded in `_root/layout.json` and derivation `BUILD.json`): the
hard-coded `R`/`_R = 'C:/Users/omen/...'` path lines, and `MPool(6)` -> `MPool(4)` in `priors_build.py`.

## Results
| table | wall | result |
|---|---|---|
| analog_struct | 341 s | 14/14 files byte-identical; tree sha256 = r0b plan `7575abc1...` |
| frag2 | 86 s | 3/3 npy byte-identical; `caps.txt` LF vs published CRLF (same text). Tree `bce70e46...` vs plan `2b3aaead...` |
| fragnet | 158 s | `rec_*` 5/5 byte-identical; `sets.pkl` equal field by field; `countsA` keys equal, max abs diff 9.3e-10 (max count 1.2e7); `stageA` all arrays equal (LLR diff 0); `stageB` on the author's part V (3,103 groups): MRR 0.7704 vs published 0.7712, diff -0.0008, bootstrap 95 % [-0.0036, +0.0020], Pearson 0.9985, top-1 agreement 0.956. `featB` differs in 376 rows / 50 groups (training intermediate). Pass |
| derivation | 385 s | `prior_tables.pkl` tables identical (glob, 71 tf, env r1 7,038 / r2 149,028 / r3 472,204 entries, all counts equal); only `meta.built` differs. Published `parity_fixture.pkl` re-evaluated with our tables: 0/200 mismatches. `res_derivation.py` fails at its parity step (needs non-public simulation contexts), so `parity_fixture.pkl` is not rebuilt |

Inputs: v2 pool (`ahmedberatozer/casmi26-v2-pool`), spectrum cache `data/r0/kernel-out/r0a/work` (npy byte-identical to
`ahmedberatozer/casmi26-spec-cache`, `spec_meta.parquet` equal by content), `split.parquet` from the unchanged
`scripts/04_make_split.py` (content equal to the author's cache copy, bytes differ).
