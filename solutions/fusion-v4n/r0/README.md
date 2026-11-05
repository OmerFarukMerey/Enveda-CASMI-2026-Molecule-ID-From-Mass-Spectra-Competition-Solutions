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
| `manifest.r0a.json` | keep third-party artifacts with published code; replace engine-2 tables, nets and ranker rows (#17-#22); drop #14 |
| `manifest.r0b.json` | r0a plus our FPNets (#5, #6, #7), engine-1 ranker (#9) and neural scorer (#3) |

## Build

```bash
python solutions/fusion-v4n/r0/build_r0.py --preset r0a --out <dir> [--slug ilkeryasin8/casmi26-r0a] [--strict] [--set COMMIT_MODE=smoke]
```
Non-strict builds work today: planned datasets are left out of `dataset_sources`, planned artifacts drive no patch, and the
guard reports them (`planned_not_mounted`, and `resolve_mismatch` while the third-party copy still wins). `--strict`
refuses a manifest with any planned or unhashed artifact and makes the guard raise before the first stage.
Settable constants: `patches.SETTABLE` (outer config cell).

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

## Pinning a replacement (no code edit)

1. Upload the dataset with the folder names the manifest gives (e.g. `casmi26-r0-engine2/coconut-casmi26-candidates/coco_fp.npy`),
   set the dataset's `planned` to false.
2. For each artifact: `status: pinned`, `sha256`, `size`, and for `ours` the producer's `script`, `commit` and `command`.
3. Pins follow automatically: e.g. pinning both `#20` files applies the FP-filter patch with their `contains`
   (`/casmi26-r0-engine2/casmi26-fp-models-v2/`), and the guard then requires that exactly those two files match.
   Until then `patches.effective_manifest` gives the guard the base value, so it models the code as built.
4. Build with `--strict`; the guard must report no violation.

## Guard

Checks mounts against `datasets` by owner/slug (both mount layouts), sha256 and size of every artifact (directories by
tree digest), each `resolves` entry with the pipeline's own rule (`shortest` = frozen `find()` / `dataset_dir()`,
`sorted`, `unique`, `all`, `bundle`, see `guard_cell.py`), and `forbidden` patterns; writes
`/kaggle/working/provenance_report.json`. The C0 guard (`nb/embed/clean_guard.py`) denies by file name and cannot be
used here because our files keep the public names.

Tests: `tests/test_r0_build.py`, `tests/test_r0_guard.py`, `tests/test_r0_manifest.py` (no data, no network).
