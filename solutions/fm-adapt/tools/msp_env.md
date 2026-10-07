<!-- index: ms-pred CPU labelling env on macOS arm64: uv venv, package pins, msp_shim import stand-ins, label.py runs -->
# ms-pred CPU env for labelling (macOS arm64)

`tools/label.py` runs ms-pred's three GLACIER labelling scripts (subformulae, MAGMa trees, tree intensities) in a
separate CPU env at `data/fm-adapt/ms-pred/.venv` (git-ignored), never in the repo `.venv` (rdkit 2026 vs ms-pred's
`rdkit==2025.03.*`). Training and prediction are not run here (they need dgl; see lane C's Kaggle kernels).

## Setup (from the repo root)
```bash
git clone https://github.com/coleygroup/ms-pred data/fm-adapt/ms-pred
git -C data/fm-adapt/ms-pred checkout 708148c2a8eb          # fmadapt.constants.MSPRED_COMMIT
uv venv --python 3.11 data/fm-adapt/ms-pred/.venv
uv pip install --python data/fm-adapt/ms-pred/.venv/bin/python \
  'rdkit==2025.03.*' 'numpy>=2' pandas h5py tqdm pathos scipy torch==2.6.0 platformdirs
uv pip install --python data/fm-adapt/ms-pred/.venv/bin/python --no-deps -e data/fm-adapt/ms-pred
```
Versions resolved on 2026-10-05 (uv 0.10.9, CPython 3.11.7): rdkit 2025.3.6, numpy 2.4.6, pandas 3.0.6,
h5py 3.16.0, torch 2.6.0, scipy 1.17.1, pathos 0.3.5, multiprocess 0.70.19, tqdm 4.70.1, platformdirs 4.12.3.

Optional, recommended when installs are allowed:
```bash
uv pip install --python data/fm-adapt/ms-pred/.venv/bin/python pytorch-lightning matplotlib seaborn
```
With these installed the shim below steps aside for them; labelling output does not change (labelling never calls
into either).

## Why the shim (`tools/msp_shim/sitecustomize.py`)
`import ms_pred.common` (needed by all three scripts) imports at module scope:
- `ms_pred.nn_utils` -> dgl, torch_scatter, einops. dgl ships no macOS arm64 build for torch 2.6 and the
  torch-scatter source build failed under uv's build isolation; neither is needed: the labelling scripts only reach
  `nn_utils.encode_bin_to_uint8` / `decode_bin_from_uint8` (fragment bitsets in `PredSpecDB`, `common/misc_utils.py`).
- `pytorch_lightning` (`Logger`, `rank_zero_experiment`, `rank_zero_only` to define `ConsoleLogger`).
- `matplotlib`, `seaborn` via `common/plot_utils.py`.

`label.py` sets `PYTHONPATH=tools/msp_shim` for its ms-pred subprocesses only (also `OMP_NUM_THREADS=1`,
`MPLBACKEND=Agg`), so `sitecustomize` runs in the driver and every spawn worker. Its meta-path finder serves:
- `ms_pred.nn_utils`, always: the two bit-packing functions only, bit-for-bit equal to ms-pred's
  `nn_utils/dgl_graph_ops.py` versions (checked on numpy and torch inputs of widths 1–77 against the upstream
  functions; `tests/test_label.py` pins the least-significant-bit-first order).
- `pytorch_lightning.{loggers.logger,utilities}`, only if PyTorch Lightning is not installed: `Logger` ABC,
  `rank_zero_only`, `rank_zero_experiment` with Lightning's rank-0 behaviour.
- `ms_pred.common.plot_utils`, only if matplotlib or seaborn is missing: the three re-exported plot functions raise
  `RuntimeError`.

Anything else on a served module raises `AttributeError` / `ModuleNotFoundError`, so code that needs the real packages
fails loudly. The shim is not installed into the venv; running ms-pred scripts by hand needs the same env:
```bash
PYTHONPATH=solutions/fm-adapt/tools/msp_shim MPLBACKEND=Agg data/fm-adapt/ms-pred/.venv/bin/python -c 'import ms_pred.common'
```

## Running
```bash
.venv/bin/python solutions/fm-adapt/tools/label.py --dataset-dir data/fm-adapt/msp-sample   # sample
.venv/bin/python solutions/fm-adapt/tools/label.py                                         # data/fm-adapt/msp
```
Flags: `--workers` (default 11), `--force`, `--mspred-python`. Step logs: `<dataset>/labels_logs/<step>.log`;
counts, drops, seconds and stamps: `<dataset>/labels.manifest.json`. A finished step is skipped on re-run unless its
inputs, params or output changed or its output fails validation; an interrupted step is re-run from scratch.

## Throughput (M2 Pro, 11 workers, 2026-10-05, `msp-sample/` 500 spectra)
subformulae 5 s, MAGMa 112 s, intensities 5 s wall (subformula / intensity time is mostly worker start-up).
MAGMa dominates and is heavy-tailed in molecule size: per-spectrum CPU mean 1.1 s, median 0.34 s, p99 14 s, max
76 s (136 heavy atoms); 0.12 s at ≤ 20 heavy atoms, 0.40 s at 21–30, 1.4 s at 31–40, 3.9 s at 41–50, 15 s at 61–80.
Weighting those bins by the heavy-atom counts of the 261,000-row `msp/` gives ≈ 3.0e5 CPU-s, i.e. ≈ 7.7 h of MAGMa
at 11 workers plus well under 1 h for the other two steps. ms-pred's ordered `imap` makes the sample's wall time track
its slowest molecule (112 s for 500), so do not extrapolate from the sample's wall time.
