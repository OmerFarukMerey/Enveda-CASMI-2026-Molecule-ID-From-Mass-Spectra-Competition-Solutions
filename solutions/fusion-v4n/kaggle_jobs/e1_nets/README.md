<!-- index: r0b retrains of the engine-1 / PubChem-channel FPNets (#5 fold0, #6 A/B, #7 full1) with the authors' published trainers on Kaggle T4: code dataset, kernels, smoke measurements, paired acceptance -->
# e1_nets: our retrains of the engine-1 / PubChem-channel FPNets (r0b #5-#7)

| File | What |
|---|---|
| `build_job.py` | writes the private code dataset `casmi26-r0-e1-train-code` (byte copies of the authors' code and the fold-0 split, no weight) and one T4 kernel per net, or the smoke kernel |
| `accept_job.py` | `kernel`: private CPU kernel ranking the authors' held-out validation queries with the public weight and ours; `summarize`: paired bootstrap and the pass rule |
| `../../tests/test_e1nets_jobs.py` | data-free tests |

Recipes, inputs and the acceptance rule: docstrings of the two files. Every kernel mounts only the competition,
`ahmedberatozer/casmi26-v2-pool` and the code dataset; it builds the spectrum cache with the author's
`03_build_spec_cache.py` (sha256 checked: byte-identical to the r0a runtime build and to `ahmedberatozer/casmi26-spec-cache`)
and the split with the unchanged `04_make_split.py` (content digest checked).

## T4 measurements (smoke kernel `ilkeryasin8/casmi26-r0-e1-smoke`, 300 steps per arm, 2026-11-06)

| Arm | Throughput | 40,000 / 82,855 steps would take |
|---|---|---|
| `06_train_fpnet.py` as published (bf16 autocast; the T4 has no bf16 units) | 83 spectra/s = 0.32 steps/s | 34 h: does not fit (12 h sessions, 30 h weekly quota) |
| `06_train_fpnet.py --precision fp16` (autocast float16 + GradScaler, nothing else changed) | 374 spectra/s = 1.46 steps/s; VAL at step 300 equal to the bf16 arm (np 0.1170 / 0.1168, nplib 0.2679 / 0.2681) | 40,000 steps = 7.6 h + validations: fits one session. **Used for A, B, full1** (deviation from the published bf16, recorded in each TRAINING.md / run.json) |
| fold-safe `train_fpnet.py` (fp16 by the author's own `autocast_dtype`, 4 workers) | 1.49 steps/s at step 200 | 82,855 steps = 15.4 h: the run uses the author's time budget (`--hours 11.0`) and stops on it |

## Commands

```bash
source .venv/bin/activate; J=solutions/fusion-v4n/kaggle_jobs/e1_nets
python $J/build_job.py --smoke [--smoke_arms a_fp16]                 # data/r0/e1nets/jobs/casmi26-r0-e1-smoke
python $J/build_job.py --nets fold0                                   # and --nets a,b,full1 --precision fp16
kaggle datasets create -p data/r0/e1nets/jobs/casmi26-r0-e1-train-code --dir-mode zip     # once (private)
kaggle kernels push -p data/r0/e1nets/jobs/casmi26-r0-e1-train-<net>
# a second session continues a killed first one from its resume/ output:
python $J/build_job.py --nets a --precision fp16 --resume_from ilkeryasin8/casmi26-r0-e1-train-a   # -> ...-train-a-s2
python $J/accept_job.py kernel --nets a,b,full1,fold0 && kaggle kernels push -p data/r0/e1nets/jobs/casmi26-r0-e1-accept
kaggle kernels output ilkeryasin8/casmi26-r0-e1-accept -p <dir>
python $J/accept_job.py summarize --ranks <dir>/ranks --out data/r0/e1nets/ACCEPT.json
```
The acceptance metric was checked on the public `fpnet_fold0.pt` locally: hold 0.7892 / np 0.5060 MRR@25 (CPU float32)
against the author's logged 0.7898 / 0.5058 (GPU).

## Runs (2026-11-06)

| Net | Kernel | Pushed (UTC) | Expected |
|---|---|---|---|
| fold0 | `ilkeryasin8/casmi26-r0-e1-train-fold0` v1 | 17:48 | ~11.3 h session, ~59,000 steps on the 11 h budget (author: 82,855 in 5 h on an RTX 6000) |
| a | `ilkeryasin8/casmi26-r0-e1-train-a` v1 (fp16) | 17:57 | ~8.2 h session |
| b, full1 | built (`data/r0/e1nets/jobs/`), not pushed: at most two GPU sessions at a time | | ~8.2 h each |

## Results (2026-11-08; `data/r0/e1nets/ACCEPT.json`, kernel `ilkeryasin8/casmi26-r0-e1-accept` v1, CPU float32)

| Net | Steps / budget | Trainer's own hold-out | Acceptance, ours - public RR@25 | Strata | Pass |
|---|---|---|---|---|---|
| fold0 | 65,539 of 82,855 (11.0 h budget) | hold 0.7910, np 0.5024 | all n 3,499: +0.0002 [-0.0066, +0.0077] | hold +0.0010 [-0.0058, +0.0084]; np -0.0046 [-0.0292, +0.0191] | PASS |
| a (fp16) | 40,000; checkpoint of step 38,000 | best 0.5951 | all n 6,564: +0.0006 [-0.0039, +0.0050] | np -0.0047 [-0.0152, +0.0065]; np_merged +0.0007; nplib +0.0025; plusk +0.0004; syn +0.0026 | PASS |

The traceback of `04_make_split.py` in the kernel log is the documented stop at its bit step (no `train_fp_raw.npy`);
`split.parquet` passed its content-digest assert before any query was ranked. b and full1 were pushed on 2026-11-08
20:40 UTC (`casmi26-r0-e1-train-b` v1, `casmi26-r0-e1-train-full1` v1); their acceptance follows the same kernel.
Nothing is pinned yet: the engine-1 dataset is assembled once all four nets and the #9 ranker exist.

### B and full1 (2026-11-09; `casmi26-r0-e1-accept` v2; `data/r0/e1nets/ACCEPT.json` summarises all four together)

| Net | Steps / checkpoint | Trainer's own best | Acceptance, ours - public RR@25 (n 6,564) | Worst stratum | Pass |
|---|---|---|---|---|---|
| b (fp16) | 40,000 / 32,000 | 0.5954 | -0.0023 [-0.0078, +0.0033] | plusk -0.0114 [-0.0249, +0.0004] | PASS |
| full1 (fp16) | 40,000 / 40,000 | 0.9172 (in-sample) | -0.0044 [-0.0088, +0.0001] (in-sample for both nets) | np -0.0110 [-0.0233, +0.0011] | PASS by the twin rule (a passed) |

All four nets are accepted. Pinned 2026-11-09 in `ilkeryasin8/casmi26-r0-engine1` v1 (`r0/datasets.py assemble --only engine1`; `r0/README.md`); the #9 ranker is retrained on them by `../e1_ranker/`. `summarize` must see `ranks_a.npz` beside `ranks_full1.npz`, or full1 is marked as failing
for lack of its twin (`data/r0/e1nets/out/ranks_all/`).
