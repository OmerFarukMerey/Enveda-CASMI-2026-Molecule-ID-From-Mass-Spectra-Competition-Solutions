# Frozen engine-2 modules (verbatim, do not edit)

These four files are byte-identical copies of the engine-2 code embedded in the MIDX base notebook. The rows driver
(`../rows.py`) imports them unchanged; nothing here is our code.

## Origin

- Notebook: `baidalinadilzhan/casmi26-midx-exact-dedup-fill-0-479` (Kaggle kernel id 141813065), stored at
  `solutions/fusion-v4n/reference/midx/casmi26-midx-exact-dedup-fill-0-479.ipynb`
  (sha256 `e1a63709c2d39cf6024338898b39d1f0a0db25587142bb4f0a91192bd81b9b81`).
- Path inside it: outer code cell 8 `FROZEN_B64` (base64 of the embedded 0.465 pipeline notebook) -> embedded code
  cell 32 (0-based, "cell 33" counting from 1): the `ENG_FILES = {...}` literal (`pv.py`, `pv_fp.py`,
  `casmi_engine.py`) and the string written to `eng_runner.py`. The pipeline writes each string with
  `open(path, 'w').write(src)`; the bytes here are `src.encode('utf-8')`.
- Lineage stated in the files: `pv.py` is prvsiyan's analog-propagation components (public notebook of 2026-09-16)
  with additions marked `# ADDED`; `pv_fp.py` is prvsiyan's FPNet; `casmi_engine.py` is megayak's engine
  (`casmi26-two-rankers-one-engine`) with ChEBI/LMSD, PubChemLite, formula mass and timsTOF-representative additions.

## Licence

The embedded notebook's credits cell (embedded cell 22) states: "The public notebook declares Apache-2.0; upstream
datasets/components retain their own licences. Substantial code, including embedded modules, is reused verbatim."
These modules are therefore used under Apache-2.0 with credit to prvsiyan, megayak and the MIDX authors. They need an
entry in `THIRD_PARTY_NOTICES.md`.

## Files

| File | sha256 |
|---|---|
| `casmi_engine.py` | `e461349b37f5097fa2c2e52cedc0716e6fa26567513bab0bb3841cc37e1d5b4f` |
| `pv.py` | `ac2e7c527f327cfe2acdef6c1a6128a0a360f1f91d5e3e0c8ade338a4a9078f6` |
| `pv_fp.py` | `86a760b10a75f3b527a75fca8533e030783c3fd542daaca4711e051734914bcd` |
| `eng_runner.py` | `35b5e8cc4bd05dfd46d21762bbecf717eddc86ba7f23de135cdb19a2f47dc9a2` |

Re-extract or check: `python solutions/fusion-v4n/r0/eng2/rows_frozen.py extract|verify`. The test
`tests/test_r0_rows.py::test_frozen_equals_payload` asserts equality whenever the reference notebook is present.

## How the driver uses them without editing them

- `casmi_engine.find` is replaced by a resolver over explicit table paths (as the frozen `eng_runner.py` itself replaces
  it for `fp_bits.npy`), and `CFG.N_ANALOG` / `RANK.*` are set from outside (as `eng_runner.py` does).
- `casmi_engine.analog_search` is wrapped during row building so the class-1 / class-2 masks apply to the analog
  representatives; the wrapped call itself is the frozen function.
- `pv_fp.load_fp_models` is not called: it uses `torch.load(weights_only=False)`. The driver loads the checkpoints with
  `weights_only=True` and builds `pv_fp.FPNet` the same way (same keys, same file-name grouping into single / merged).
