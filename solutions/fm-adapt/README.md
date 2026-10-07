<!-- index: fm-adapt for humans: idea, results (Gate 1 pass, LB 0.414 not adopted), how to reproduce, provenance -->
# fm-adapt — GLACIER adapted to timsTOF

The team's GLACIER channel uses the public MassSpecGym checkpoint. That checkpoint was trained on Orbitrap/QTOF spectra
with only `[M+H]+` / `[M+Na]+` adducts. The hidden test is all Bruker timsTOF, with 10 adducts including negative
mode. This solution continues training that checkpoint on competition spectra and measures whether isomer ranking
improves on held-out natural-product timsTOF panels.

- Plan and pre-registered gate: IlkerOS `fm-adapt-plan.md` (summarised in [EXPERIMENTS.md](EXPERIMENTS.md))
- Agent contracts: [AGENTS.md](AGENTS.md)
- Log: [EXPERIMENTS.md](EXPERIMENTS.md)

## Results
Status: **Gate 1 passed; public LB 0.414 on top of v24a (0.437); not adopted.**

- Full-data fine-tune (Kaggle 2×T4, 10.7 h, 6 epochs) passed the pre-registered Gate 1 on held-out isomer panels:
  `np_b` positive mode 0.640 → 0.741 (+0.101 [+0.056, +0.148]); negative-mode spectra 0.363 → 0.692; `holdout_b`
  +0.091 [+0.037, +0.148]; spectrum-swap control at random level.
- The gain also holds in the team's GLACIER runner (`np_b` +0.046 [+0.007, +0.087], `holdout_b` +0.027
  [+0.008, +0.046]).
- Swapped into fusion-v4n v24a (only change: GLACIER weights), the leaderboard went down: **0.414** vs 0.437
  (submission 56876711). On external validation v2 the same swap was neutral (+0.007 [−0.004, +0.018]), with a small
  consistent loss on known molecules (0/6). The cause of the LB drop is not established.
- Extending GLACIER to molecules without `[M+H]+` / `[M+Na]+` spectra (`GL_EXTRA='gap'`) had no effect, because
  fusion stage A uses GLACIER only where ICEBERG scores exist.

The fusion-side flags used for these runs (`GL_CKPT`, `GL_EXTRA`, `VAL_EXT`) are not in `solutions/fusion-v4n` on
`main`. They live on branch `ideas/fusion-v4n-ilker-flags` for the fusion-v4n owner to take or leave.

## How to reproduce
Needs the isoranker data contract first (`data/isoranker/`, see [../isomer-ranker/README.md](../isomer-ranker/README.md)),
`data/fm-adapt/external/GNPS-NIST14-MATCHES.mgf`, the official `GLACIER_checkpoint.zip` in `data/fm-adapt/ckpt/`, and
the pinned ms-pred checkout with its CPU labelling env ([tools/msp_env.md](tools/msp_env.md)). Then, from the repo root:

```bash
P=solutions/fm-adapt/tools
.venv/bin/python $P/export_nist.py                 # external/nist14_rows.npy
.venv/bin/python $P/export_msp.py                  # msp/ (ms-pred dataset)
.venv/bin/python $P/export_panels.py               # panels/ (np_b, holdout_b, xinst_a)
.venv/bin/python $P/label.py                       # MAGMa labels (local CPU, ~7.5 h)
.venv/bin/python $P/package_data.py                # stage ilkeryasin8/casmi26-fmadapt-data, then upload
.venv/bin/python $P/build_kaggle.py smoke          # base scores; kaggle kernels push -p solutions/fm-adapt/kaggle/<slug>
.venv/bin/python $P/build_kaggle.py train          # fine-tune + score + Gate 1 (defaults = train v3)
.venv/bin/python $P/gate1.py --base RUN --ft RUN   # re-apply Gate 1 locally to downloaded runs
.venv/bin/python $P/package_glacier_weights.py --ckpt RUN/best.ckpt   # ilkeryasin8/casmi26-fmadapt-glacier
```

Data contracts, defaults and outputs: [AGENTS.md](AGENTS.md).

## Provenance
- Code: our own, plus coleygroup/ms-pred @ `708148c2a8eb` (MIT) with the patch in `patches/`.
- Starting weights: the official MassSpecGym GLACIER checkpoint.
- Data: `train.parquet` minus rows matching GNPS-NIST14-MATCHES.
- No NIST data or NIST-derived artefacts.
