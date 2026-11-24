<!-- index: vt-tier agent guide: tool entry points, invariants for the rebuilt virtual tier, what not to touch -->
# vt-tier: guide for agents

Read [README.md](README.md) (plan, provenance) and [EXPERIMENTS.md](EXPERIMENTS.md) (pre-registered rules, results) first.

## Entry points (`tools/`)

| File | Role |
|---|---|
| `tier.py` | pinned-RDKit identities (metric key, SMILES forms), `Tier` reader of the vt0 / PubChem-tier layout, transform loader |
| `probe.py` | Kaggle CPU job measuring vt0 semantics (layout, SMILES form, uniqueness, route caps, `vt_pc` matching) |
| `generate.py` | `routes` / `pc` / `merge` stages: pool × 45 transforms → mass-sorted tier + `vt_parent.npy`, `vt_poolhit_*`, `MANIFEST.json` |
| `compare.py` | `index` / `report` stages: our tier vs `ishankarnick/casmi26-vt0` by metric key |
| `build_kaggle.py` | writes private offline CPU kernels (code embedded, RDKit 2026.03.3 wheel installed) into `scratch/vt-tier/kaggle/` |
| `paths.py`, `shards.py` | dataset path resolution; hash-partitioned Parquet shards |

## Invariants

- RDKit must be 2026.03.3 (`require_rdkit` raises otherwise). Metric key = tautomer-canonical InChIKey14, same as `tools/metric.py` of fusion-v4n.
- The generation policy (`generate.Policy`) is explicit, JSON, and recorded in `MANIFEST.json`; it is set from the probe's measured evidence, never defaulted.
- `vt_*.npy` layout equals vt0's: `mass` f8 (sorted), `off` i8 (n+1), `smiles` u1, `npar` u2, `tfmask` u8, `pc` u1; plus `vt_parent.npy` i4 (first parent in pool order). `vt_poolhit_{prod,parent,tf}.npy` hold pool-rejected products as pool_meta row indices.
- The own tier is not a dataset: it is the output of kernel `ilkeryasin8/casmi26-vt-merge` (about 5.5 GB in `/kaggle/working`, merge temp files live in `/kaggle/temp` and are deleted). Attach it with `kernel_sources`; it mounts at `/kaggle/input/notebooks/ilkeryasin8/casmi26-vt-merge/` (`paths.dataset_file(paths.OWN, 'vt_mass.npy')` resolves it). At most 5 CPU kernels run at once.
- No data or Kaggle outputs in git. Kaggle datasets/kernels are private. Pushing kernels and creating dataset versions goes through the main agent; do not submit to the competition.
- Tests (`tests/`) run on tiny synthetic data with a stand-in transform table: `python -m pytest solutions/vt-tier/tests`.
- vt0 / vtlp are CC BY-NC-SA 4.0 and used for comparison only; not redistributed.
