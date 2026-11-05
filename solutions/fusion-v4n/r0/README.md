<!-- index: R0 compliance rebuild of MIDX 0.479: how the builder, the patch table, the manifests and the provenance guard fit together -->
# r0: MIDX 0.479 rebuilt from reproducible artifacts

The base is the public notebook `baidalinadilzhan/casmi26-midx-exact-dedup-fill-0-479` (stored verbatim in
[`../reference/midx/`](../reference/midx/README.md)). Its inference code is kept byte for byte; artifacts are swapped by
mounting our own datasets with the folder and file names the notebook's globs look for. Map of what it loads and how
it finds it: `scratch/r0/chain-map.md` (A.4-A.6, B); verdict per artifact: `docs/competition/dep-audit-2026-11-05.md`.

| File | What |
|---|---|
| `build_r0.py` | CLI: stored base -> patched notebook + `kernel-metadata.json` (never pushes) |
| `patches.py` | patch table: every patch is derived from the manifest (code pins) or from `--set` (config constants) |
| `manifest.py` | manifest schema, `load`, `validate` (strict: no planned or unhashed artifact) |
| `guard_cell.py` | the guard pasted as the first code cell (standard library only) |
| `variants.py` | control variants: `v4g-bundle` (V4G layout of the 2026-11-05 parity runs), `keep-external-spectra` |
| `datasets.py` | assembles the upload-ready private engine-2 dataset folder from `data/r0/` (prints the commands, uploads nothing) |
| `manifest.r0a.json` | keep third-party artifacts with published code; replace engine-2 tables, nets and ranker rows (#17-#22); drop #14 |
| `manifest.r0b.json` | r0a plus our FPNets (#5, #6, #7), engine-1 ranker (#9) and neural scorer (#3) |

## Build

```bash
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --out <dir> [--slug ilkeryasin8/casmi26-r0a] [--strict] [--set COMMIT_MODE=smoke]
    [--switch growth_supplement=keep|neutralise] [--switch spectral_library_bit=keep|zero] [--variant v4g-bundle] [--variant keep-external-spectra]
# the 2026-11-05 parity layout again:
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --out <dir> --variant v4g-bundle --switch growth_supplement=keep --switch spectral_library_bit=keep
```
Non-strict builds work today: planned datasets are left out of `dataset_sources`, planned artifacts drive no patch, and the
guard reports them (`planned_not_mounted`, and `resolve_mismatch` while the third-party copy still wins). `--strict`
refuses a manifest with any planned or unhashed artifact and makes the guard raise before the first stage.
Settable constants: `patches.SETTABLE` (outer config cell). `--variant keep-external-spectra` is a control, not a
submission: it attaches the knowledge table at the base's place again (no inventory patch, `FROZEN_SHA256` stays the
base's), so the only difference to the preset is audit row #14.

Datasets (de-bundled, the default since 2026-11-06): every kept third-party file is mounted from its author's dataset
(ahmedberatozer v4b-models, v3-models, fpnet-full1, v2-pool, pubchem-tier, iceberg, glacier; dmitriigluzdov popularity
prior, panel, fold-safe FPNet; sanpier scorer; metric wheel). `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`
is not mounted; its folder layout survives only in the manifest's `bundle` section (`--variant v4g-bundle`). No discovery
code needs a patch for it: frozen cell 5 sets `V4G = None` and its one reader, the display of cell 9, sits in `try`.
The public originals of the planned engine-2 files (prvsiyan, sergiomalv, franciscoangulo, megayak) are attached as
`interim` datasets; they must go when ours are pinned (they would win the shortest-path match), and `--strict` refuses
them. r0b does not mount `ahmedberatozer/casmi26-v4b-models` (it would win `find('casmi26-v4b-models/**/MANIFEST.json')`
over our engine-1 copy); its code and res tables travel as byte copies inside ours.
Both presets also leave out `dmitriigluzdov/casmi26-natural-product-knowledge-table` (#14) and
`sanpier/catalogue-experiment-saner` (no reader in any cell or embedded module; it carries a decoy `test.parquet` and
`sample_submission.csv`, now a `forbidden` pattern). No assert counts all mounts, so dropping it needs no patch.

## Patches (all derived; none applies unless the manifest differs from the base)

| Site | Applied when | Why (evidence in the base) |
|---|---|---|
| frozen 54 `V43_DATASET_SOURCES` | attached frozen-inventory datasets differ from the base list | the receipt cell asserts that every listed slug is mounted; without the knowledge table it would fail (`assert len(dataset_roots) == len(V43_DATASET_SOURCES)`) |
| frozen 26 fold0 sha pin | `#5-fpnet-fold0` pinned with another sha256 | `assert sha256(FOLD0_PATH) == 'ddf6…'` |
| outer 8 `MODEL_PINS` (per file) | a `model_pins/*` artifact pinned with another sha256 | `bundle.find_bundle` takes the single directory whose four files match |
| frozen 26 v3 marker | `v3_marker` artifact pinned with another pattern | `V3MOD = dirname(find('casmi26-v3-models/**/ranker_0.pkl'))`: a folder marker, not a load |
| frozen 32 engine-2 FP filter | `e2_fp_filter` artifacts pinned with another `contains` | eng_runner uses every `**/fp_*.pt` whose path contains `casmi26-fp-models-v2`: with V4G still mounted its two files would join ours |
| frozen 37 FP-bank glob | `full1_glob` artifact pinned with another pattern | `glob(...casmi26-fpnet-full1/**/fpnet_full1.pt)[0]` is unsorted: with two copies mounted the winner is arbitrary |

Not needed (checked in the code): frozen cell 36 falls back to `Library('work')` when `TABLE` is `None`
(`_build_external_reference_cache` records the error, `_external_reference_engine` builds the plain engine); frozen
cells 16 and 18 read `PANEL` / `TABLE` inside `try`; nothing else reads the knowledge table.

## Switches (manifest `switches`; `--switch` overrides; defaults of r0a and r0b: `neutralise`, `zero`)

| Switch | Value | Patches (`patches.GROWTH_SITES`, `SRC_SITE`) | Why (`docs/competition/yellow-closure-2026-11-06.md`) |
|---|---|---|---|
| `growth_supplement` | `neutralise` | frozen 34 V17_PATCH store loop `('delta_pc', 'growth_pc')` -> `('delta_pc',)`; frozen 26 presence tuple without the two `growth_pc_*` names; printed growth length -> `0`. No `growth_pc_*` file is read; the guard marks them `unused` | section 1.4: no producer, its PubChem 2026-10-19 snapshot is gone |
| `spectral_library_bit` | `zero` | frozen 26 `SRC_BONUS, SRC_BITS = 0.5, 1` -> `0, 1`; outer config `SPEC_W = 0.0` | section 1.5: the bit counts the NIST Mass Spectrometry Data Center as a depositor |

`keep` is the base behaviour (no patch). `--set SPEC_W=...` together with `spectral_library_bit=zero` fails (two patches on
one anchor).

## Engine-2 dataset

```bash
python solutions/fusion-v4n/r0/datasets.py engine2 --rows-variant n80 --nets data/r0/casmi26-fp-models-v2   # -> data/r0/upload/casmi26-r0-engine2/
```
Refuses to assemble when an input folder has no `BUILD.json`. Prints `kaggle datasets create -p ... --dir-mode tar` and
the sha256 of every file for pinning #17-#22; `--dir-mode tar` keeps the subfolders (not tried on Kaggle yet).

## Pinning a replacement (no code edit)

1. Upload the dataset with the folder names the manifest gives (e.g. `casmi26-r0-engine2/coconut-casmi26-candidates/coco_fp.npy`),
   set the dataset's `planned` to false and remove the `interim` public originals it replaces.
2. For each artifact: `status: pinned`, `sha256`, `size`, and for `ours` the producer's `script`, `commit` and `command`.
3. Pins follow automatically: e.g. pinning both `#20` files applies the FP-filter patch with their `contains`
   (`/casmi26-r0-engine2/casmi26-fp-models-v2/`), and the guard then requires that exactly those two files match.
   Until then `patches.effective_manifest` gives the guard the base value, so it models the code as built.
4. Path pins (`e2_fp_filter`, `full1_glob`, `v3_marker`) of an artifact outside V4G must name its own dataset:
   `contains: '/<slug>/<folder>/'`, `pattern: '<slug>/...'`. `validate()` rejects anything else, because the patched
   code would otherwise still pick up V4G's copies (the filter keeps every match, the FP-bank glob takes an unsorted `[0]`).
5. Build with `--strict`; the guard must report no violation.

## Guard

Checks mounts against `datasets` by owner/slug (both mount layouts), sha256 and size of every artifact (directories by
tree digest), each `resolves` entry with the pipeline's own rule (`shortest` = frozen `find()` / `dataset_dir()`,
`sorted`, `unique`, `all`, `bundle`, see `guard_cell.py`), and `forbidden` patterns; writes
`/kaggle/working/provenance_report.json`. The C0 guard (`nb/embed/clean_guard.py`) denies by file name and cannot be
used here because our files keep the public names.

## Verified on Kaggle (2026-11-05, private kernels, smoke commit on the 12 visible molecules, no submission)

Compared: `submission.csv`, `submission_control_V2.csv`, `submission_baseline0465.csv` (frozen 0.465 output),
`submission_public0466.csv`, `eng_lists.json`, `pc_lists.json`, row by row against the public MIDX kernel's own output
(`kaggle kernels output baidalinadilzhan/casmi26-midx-exact-dedup-fill-0-479`, run 2026-10-30).

| Kernel (v1) | Build | Result |
|---|---|---|
| `ilkeryasin8/casmi26-r0-parity` | r0a non-strict (knowledge table and #14 dropped, catalogue still attached) | 399/400 rows identical in all four files; `m_02d188` reordered (same 25 candidates, same rank 1, first change at rank 15 in the frozen output); engine-2 and PubChem lists identical. Guard: 8 mounts, 17.5 GB hashed in 105 s; only planned #17-#22 flagged |
| `ilkeryasin8/casmi26-r0-parity-ctl` | same, `--variant keep-external-spectra` (frozen payload = base, `d1e757c2…`) | **400/400** identical to MIDX in all four files: the `m_02d188` difference is the external reference spectra (#14), not run-to-run noise or a builder change |
| `ilkeryasin8/casmi26-r0-parity-nodecoy` | r0a with `sanpier/catalogue-experiment-saner` removed, manifest sha256 filled | **400/400** identical to `casmi26-r0-parity` in all four files; guard: 7 mounts, every kept artifact's sha256 matched, only planned #17-#22 flagged |
| `ilkeryasin8/casmi26-r0-debundle-keep` (2026-11-05) | de-bundled r0a, `--switch growth_supplement=keep --switch spectral_library_bit=keep`; 18 datasets, no V4G | **400/400** identical to `casmi26-r0-parity-nodecoy` in all four files, engine-2 and PubChem lists identical. Guard: 19 mounts, 17.4 GB hashed in 86 s, no hash mismatch: every original file has the sha256 of its V4G copy |
| `ilkeryasin8/casmi26-r0-debundle` (2026-11-05) | de-bundled r0a with the defaults `neutralise` / `zero` | runs clean ("growth 0 rows"). Against debundle-keep: `submission.csv` 2 of 400 rows reordered (`m_01e922` ranks 9-18, `m_06e13d` ranks 5-13; same candidates), no rank-1 change; the frozen output, V2 control and public0466 identical; PubChem-channel lists of 9 of 12 molecules change score (top S by at most 0.002, one list reordered, no top-1 change) but none of it reaches the frozen output. On 12 visible molecules only |

The sha256/size of the kept artifacts in both manifests come from the parity run's `provenance_report.json` (the
fold0 and neural-bundle pins of the base code matched); every later run re-verified them, the de-bundled ones on the
authors' original files.

Tests: `tests/test_r0_build.py`, `tests/test_r0_guard.py`, `tests/test_r0_manifest.py`, `tests/test_r0_datasets.py` (no data, no network).
