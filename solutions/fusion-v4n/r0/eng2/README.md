# Engine-2 ranker rows: regeneration driver (`rows.py`) and equivalence checks (`equiv.py`)

Regenerates the two row files engine 2 fits its rankers on at run time, with the frozen engine code:

| File | Public original | Ours |
|---|---|---|
| `rank_train.npz` | prvsiyan, `X` 142,762 x 31, `Y` f8, `M` f8, `G` i8 | same keys, dtypes, column order; 250 A + 569 B query molecules x 2 regimes |
| `sim_rank_rows_nofp.npz` | megayak, `X` 399,790 x 51, `Y` i1, `S` i1, `G` i4, `Q` i1, `blocks`, `sets` | same keys, dtypes, column order; 2,250 molecules x 2 regimes |

Design: `scratch/r0/e2-design.md` sections 1, 2, 5.3, 5.5, 6.

## Files

| File | Role |
|---|---|
| `frozen/` | `casmi_engine.py`, `pv.py`, `pv_fp.py`, `eng_runner.py` byte for byte from the MIDX base notebook (`frozen/SOURCE.md`) |
| `rows_frozen.py` | extract / verify `frozen/` against the stored notebook |
| `rows_split.py` | recomputes the published VAL split (rule source below) |
| `rows_engine.py` | the only new logic: regime masks around the frozen channels; feature building as `score_molecules` does |
| `rows_cache.py` | frozen `load_library` / `build_pool` / `build_index` once, saved as memory-mapped arrays |
| `rows_select.py` | query sets A, B, EVAL and the seven #22 sets |
| `rows_checks.py` | the structural self-checks (design 5.3 step 6) |
| `rows.py` | CLI: `prepare`, `select`, `work` (one shard), `assemble`, `run` (all, resumable) |
| `equiv.py` | E6, E1, E4, E5 -> `data/r0/rows/EQUIV.md` |

## Commands

```bash
source .venv/bin/activate
python solutions/fusion-v4n/r0/eng2/rows_split.py --workers 3                      # data/r0/rows/split/
python solutions/fusion-v4n/r0/eng2/rows.py run --tables ours \
    --nets data/external/prvsiyan__casmi26-fp-models-v2 --workers 3                 # data/r0/rows/n80, n200, n80_c1q, n200_c1q
python solutions/fusion-v4n/r0/eng2/equiv.py                                        # data/r0/rows/EQUIV.md
python -m pytest solutions/fusion-v4n/tests/test_r0_rows.py
```

`run` is resumable: the cache (`data/r0/rows/_cache/<tables>/`), `queries.json` and every shard
(`data/r0/rows/_work/<tables>/shards/shard_NNNN.npz`, 20 molecules, written to a temp name and renamed) are kept;
rerunning skips what exists. A work dir refuses to resume with different tables, seed, N_ANALOG list, cache or nets.
When the retrained networks land in `data/r0/casmi26-fp-models-v2/`, rebuild with
`--nets data/r0/casmi26-fp-models-v2 --work data/r0/rows/_work/ours_netsR --out <dir>` (cache and query lists are reused
because they do not depend on the nets). `--variant-suffix S` names the outputs `n<N>S/` and `n<N>S_c1q/` (default empty),
so the own-net rows can sit beside the public-net ones:

```bash
python solutions/fusion-v4n/r0/eng2/rows.py run --tables ours --nets data/r0/casmi26-fp-models-v2 \
    --work data/r0/rows/_work/ours_netsR --n-analog 200 --variant-suffix _own --workers 3   # data/r0/rows/n200_own, n200_own_c1q
python solutions/fusion-v4n/r0/eng2/equiv.py --arms n200 n200_own@n200_own n200@n200_own \
    --pairs n200_own@n200_own:n200 --out data/r0/rows/EQUIV_own.md
```

Reproduction variants of `rank_train.npz` (#21), behind flags; the default build is unchanged:

```bash
# legacy row pool (training structures U COCONUT, 80-1400 Da): data/r0/rows/n80_lp, n200_lp (+ _c1q)
python solutions/fusion-v4n/r0/eng2/rows.py run --tables ours --nets data/external/prvsiyan__casmi26-fp-models-v2 \
    --work data/r0/rows/_work/ours_lp --pool-subset legacy --variant-suffix _lp --workers 3
# + class-1 = whole query library hidden: also n80_lpq_c1lib, n200_lpq_c1lib
python solutions/fusion-v4n/r0/eng2/rows.py run --tables ours --nets data/external/prvsiyan__casmi26-fp-models-v2 \
    --work data/r0/rows/_work/ours_lpq --pool-subset legacy --class1-lib --variant-suffix _lpq --workers 3
```

`--pool-subset legacy` computes only the 819 A/B molecules with the candidate windows masked to the pool the public
#21 was built on (`legacy/public_source/build_pool.py`), and copies `sim_rank_rows_nofp.npz` / `eval_rows.npz` from the
full-pool `n<N>[_c1q]/` (`--base-n-analog 200` takes them from `n200` for every N). `--class1-lib` adds class-1 =
the whole query library hidden (library rows and analog representatives, rebuilt by the frozen `_reps` per library,
cached in `<work>/libreps/`; ~2.5-3 min per library on this Mac). Evidence for both rules is in the diagnosis of
2026-11-06 (`scratch/r0/rows21/`, not tracked): with the legacy mask our A group sizes equal the public ones in 85 %
of groups (22,135 vs 22,156 rows); public B class-1 drops library hits of 1,340 negative rows in 336 groups, which
only hiding the whole query library produces (ours under `--class1-lib`: 1,539 rows in 357 groups). Neither
variant passes the reproduction gates of `scratch/r0/tstab/REPORT.md` (best, `n80_lpq_c1lib`: leader agreement
0.867 / 0.780, excess disagreement +0.038 / +0.063); the default rows stay the recommended ones. The public #21 also
carries channels the run-time engine cannot produce from any pool (analog/library index on precursor mass without
the timsTOF representative rule, FP logits from another producer, N_ANALOG 80), so the self-check
`negatives_lib_identical` is reported but not fatal only for `c1lib` outputs.

`equiv.py` arms are `ROWS` or `ROWS@EVAL`: fit on `ROWS/`, score on `EVAL/eval_rows.npz` (same molecules, candidates and
labels, checked; FP columns from the nets that built `EVAL`). The public rows are always scored on the default
`n<eval-n>/`. `--pairs Y:X` adds Y − X tables with the same pass rule; the JSON outputs go beside `--out`.

## Semantics

- **Query molecule** = spectra of one true structure from one library, run through the frozen `compute_channels`
  exactly as a test molecule (target = median adduct-based neutral mass; candidates = `pool_window` +-10 ppm,
  30 ppm fallback; FP logits = `pv_fp.molecule_logits` mixture of the single and merged nets).
- **Regimes** (a set of hidden library rows, always rows of the true structure; the truth stays in the candidate pool):
  - class-2 (`M`/`S` = 1): every row of the structure hidden; its analog representative dropped;
  - class-1 (`M`/`S` = 0), default `n<N>/`: the structure's rows in the query library hidden;
  - class-1 variant `n<N>_c1q/`: only the query spectra hidden.
  Hidden rows leave the +-10 ppm library rows and the analog representative sets; when the structure's
  representative is hidden and it has other rows in that set, the frozen `_reps` rule picks a new one from them.
  `tests/test_r0_rows.py` and a real-data spot check show this equals the frozen `molecule_channels` on an index rebuilt
  from scratch without the hidden rows.
- **Features**: `BLOCKS['base']` with the FP logits (31 columns) for `rank_train.npz`; base+libx+anapol+fragx with
  `zlog=None` (FP columns exactly zero) for `sim_rank_rows_nofp.npz`, as `score_molecules` builds them at run time.
- **Row order**: `rank_train.npz` = [A class-1, A class-2, B class-1, B class-2], `G` = 0..249 (A), 250..818 (B), the
  same `G` in both regimes (as the public file). `sim_rank_rows_nofp.npz` = sets in the order np, gnps, riken, mona,
  msdial, massbank, pluskal_ms2; molecule k gives `G` = 2k (class-1) and 2k + 1 (class-2).
- **Query sets** (`rows_select.py`, seed 0): A = the 250 enveda-np-examples structures, first 8 np-examples spectra;
  B = 569 of the published VAL extra structures in `default_rng(0).permutation` order, query = the published B writer's
  rule (`hard_logits_*.py`: library of the first train row, first 5 spectra there); EVAL = the next 600 of that order
  (no row file uses them); #22 = np 250 (the A molecules), gnps 400, riken 300, mona 300, msdial 300, massbank 300,
  pluskal_ms2 400, `default_rng([0, set])` order, first 5 spectra in that library, no EVAL structure, no structure twice.
  A structure is used only if its truth falls in its candidate window.
- **FP networks**: `--nets DIR`, all `fp_*.pt` there, loaded with `torch.load(weights_only=True)`, grouped by name
  (`merged` in the name = merged view) as `pv_fp.load_fp_models` does.

## Validation split

Rule source: `github.com/cubres/enveda-casmi-2026`, `reproduction/legacy-v2/public_source/build_dataset.py`
(Apache-2.0; vendored unchanged in `legacy/public_source/`; `rows_split.py` imports its `build_coconut.norm` and
`build_fps.one`). VAL = every enveda-np-examples structure (250) + 2,500 drawn with `np.random.default_rng(0).choice`
(no replacement) from the sorted keys of usable NP-library spectra (`NP_LIBS`, finite precursor, >= 3 peaks,
|ppm error| <= 20, fingerprinted structure) whose key is in cleaned COCONUT, minus the forced ones. Recomputed: 2,750
keys, sha256 `3f854ff6852b34e2b7015ef169c4fe0bd51b92e2618145173012bfff1522ff7d`; equal to the network agent's
`data/r0/eng2/val_keys.txt` (2,750, no difference).

## Inputs (sha256)

| Input | sha256 |
|---|---|
| `data/raw/train.parquet` | `9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98` |
| `data/external/coconut-2026-09/coconut_csv_lite-09-2026.zip` (split only) | `75ca12f57045c7be66d63f04238a673da1595d993e092c400bf23913ae09614e` |
| `prvsiyan/casmi26-fp-models-v2` `fp_single_s2.pt` | `c19aa29016ed4d7a67bac38105b8fa5076c696c29eb66a504558c9b2e52b614a` |
| `prvsiyan/casmi26-fp-models-v2` `fp_merged_m1.pt` | `261529c823825cbe2028684bbf7214a95a7e631ca9f656336d577c507cce8294` |
| public `rank_train.npz` (equiv only) | `41ccec87fba5f8ab255aaf5a723567f25bd766064265c5cc2b83ba2cf15f57f8` |
| public `sim_rank_rows_nofp.npz` (equiv only) | `c19ae76f69c7a3f23e67d2e27441830213eee941aa5658b47b1798872a61a7e9` |

Candidate tables: ours, `data/r0/{coconut-casmi26-candidates, casmi-chebi-lmsd-structures,
casmi26-pubchemlite-cc0-candidate-fingerprints}`; every file's sha256 is in each output's `BUILD.json`
(`inputs.tables`), together with the frozen modules, the driver files, the split lists and the nets.

## Measured runtimes (this Mac, 3 workers)

| Step | Time |
|---|---|
| `rows_split.py` (COCONUT `norm` over the lite CSV, 3 processes) | 573 s |
| `prepare` (frozen setup on our tables: library 2,539,608 spectra, pool 1,136,879 structures, 275,810 representatives) | 223 s |
| `select` | 6 s |
| `work`, 171 shards x 20 molecules, 3 workers (4 numba threads each, ~1.3 GB RSS each) | 2,683 s wall (7,236 s summed); ~2-5 s per molecule with FP logits, ~0.5-1 s without |
| `assemble` (4 variants) | 8-18 s each |
| `equiv.py` (5 arms x 12 HGB fits) | see `data/r0/rows/EQUIV.md` |

## Outputs (`data/r0/rows/`, not in git)

Each of `n80/`, `n200/`, `n80_c1q/`, `n200_c1q/` holds `rank_train.npz` (187,580 x 31; 819 groups x 2 regimes),
`sim_rank_rows_nofp.npz` (495,528 x 51; 2,250 molecules x 2 regimes), `eval_rows.npz` (600 evaluation molecules;
`X31_<regime>`, `X51_<regime>` for c1, c1q, c2; `Y`, `G`, `cand`, `truth_p`, `keys`) and `BUILD.json` (command, git
commit, seed, every input sha256, output sha256, self-check results, query lists by key / library / train rows, row
counts, runtimes). The groups are larger than in the public files because the pool now includes ChEBI/LMSD and
PubChemLite, as the runtime pool does.

## Decisions inferred rather than read in code

- class-1 = hide the truth's spectra in the query library (brief); `c1q` (hide only the query spectra) is built beside
  it because megayak's per-set rate of truth library hits in class-1 (np 1.00, gnps 0.58, riken 0.94, mona 1.00,
  msdial 0.91, massbank 0.87, pluskal 0.84) is far from what hiding the whole query library allows (pluskal 0.39,
  gnps 0.46) and close to hiding about 3-5 query spectra.
- Query caps (8 for A, 5 elsewhere), first spectra in train row order, first-row library for B / EVAL.
- Rows whose collision energy is null get 25 eV in the query frame (published trainer / writer convention); passed as
  null, the frozen engine turns them into NaN logits (515 of 569 B groups had degenerate FP columns before this).
- A structure whose truth is outside its candidate window is skipped (every public group contains its truth).
- #22 np set = the A molecules; #22 sets avoid EVAL structures and repeat no structure.

## Semantic fixes made after the first full build (with evidence)

1. **Null collision energy -> 25 eV in the query frame.** First build: `rank_train.npz` had 121,422 non-finite values,
   all in column 17, in 515 of 569 B groups, every one of them with null CE in all query spectra (0 of 250 A groups).
   B's FP columns had col-17 mean -54 (public -1,163) and FP-only MRR@25 0.129 (public 0.562). After the fix: no
   non-finite value, col-17 mean -929, FP-only MRR 0.512. Source of the convention: `train_fp3.py` line 65 and
   `score_model.py` line 27 (CE < 0 -> 25.0); the B logit writers pass CE -1 for missing values.
2. **Self-check tolerance for the library columns of negatives.** One negative row in 2,250 pairs differed between
   regimes in the last float32 bit of `lib_mean` (0.6827362 vs 0.68273616): the frozen `M.mean(0)` runs over a matrix
   whose width changes when the truth's column is hidden. The check now uses a 1e-6 relative tolerance.

## Results

`data/r0/rows/EQUIV.md` (E6, E1, E4, E5 tables), `EQUIV_E6.json` (every column, set and regime),
`EQUIV_verdict.json`.
