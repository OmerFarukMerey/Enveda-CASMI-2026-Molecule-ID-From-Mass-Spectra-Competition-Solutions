<!-- index: r0b retrain of the engine-1 ranker ranker_v4b.pkl (#9) with the author's published pipeline on our FPNets: GPU simulation kernels, CPU feature/fit kernel, pre-registered paired acceptance, and what fe_D (#8) would need -->
# e1_ranker: our retrain of the engine-1 ranker `ranker_v4b.pkl` (r0b #9)

| File | What |
|---|---|
| `build_job.py` | writes the three T4 simulation kernels `casmi26-r0-e1-sim-k0..k2` and the CPU kernel `casmi26-r0-e1-ranker-fit` (features + fit); pushes nothing |
| `accept_job.py` | `kernel --arm public|ours`: CPU kernel running engine 1 as the chain does on held-out simulated queries; `summarize`: paired bootstrap and the pass rule |
| `runpod_job.py` | the simulation (and the feature build) on one rented RunPod GPU through the same generated kernel code; `stage`, `pod create|status|terminate`, `fit` |
| `fetch_result.sh` | Mac-side waiter: polls the pod every 5 min, fetches `result.tar` on DONE, verifies its sha256, terminates the pod |
| `../../tests/test_e1ranker_jobs.py` | data-free tests |

## Is the trainer public? Yes, and byte-copiable

Evidence: `ahmedberatozer/casmi26-training-code` README 2.3 (read 2026-11-09; local copy
`data/external/ahmedberatozer__casmi26-training-code`), `docs/competition/dep-audit-2026-11-05.md` row 9,
`docs/competition/yellow-closure-2026-11-06.md` section 3.

| Step | Author's script (unchanged in our kernels) | Inputs | Device |
|---|---|---|---|
| 1 simulation | `fe_v4/simulate_v1ctx.py` x 6 shards (`launch_sim1x.sh`), seed 21, folds np/nplib/syn/plusk (5,350 structures), regimes c1/c2/c3: 15,701 queries | spectrum cache (`scripts/03`), `split.parquet` (`scripts/04`), v2 pool incl. `pool_frag_*`, `train_structs`, `train_fp_sel`; engine bank FPNet A; model views FPNet A, B, fe_D; v1 engine code `v1fe_code_casmi/` (= v4b `code/casmi`) | **GPU**: `device='cuda'` hard-coded, `assert bank.dtype == torch.float16` |
| 2 features | `fe_v4/build_feats.py --fams ids,derivation,frag2,analog_struct,model_views,fragnet` (`build_sim1x_loop.sh`) | the contexts of step 1, `fe_v4/res/**` (byte-identical to the v4b copy) | CPU |
| 3 fit | `fe_v4/train_v4_ranker.py --no_lock --fams derivation,frag2,analog_struct,model_views,fragnet --only "$(cat fe_v4/v4b_only.txt)" --rounds 500 --lr 0.03 --seeds 0,1,2,3 --threads 12` (reconstructed by the author from `ranker_v4b.json`, the boosters' parameters and the v4d line of `after_sim1x_d2.sh`) | rows + features: 11,086 groups with a truth, 1,204,705 rows, 160 features | CPU (193 s on 12 threads) |

Every `fe_v4` and `casmi` file the v4b dataset ships is byte-identical to the training package's copy (checked file by
file 2026-11-09). The ranker depends on the FPNets: the model-view features (`fzABD_gap` is its top feature by gain) come
from A, B and fe_D, and the engine-bank scores from A. A ranker refitted on rows from the public nets would not be "ours on
our nets", so the rows are simulated again with our accepted A / B (`ilkeryasin8/casmi26-r0-engine1`, sha256 in
`build_job.OUR_NETS`) and the author's fe_D.

Gaps the author lists (README 5): the fit command is reconstructed, `simulate_v1ctx.py` gained `--engine_models` /
`--no_ctx` after the run (its own replay reproduced all 15,701 draws), `ctxlib.py` was edited minutes after the first
shards started, LightGBM is not deterministic. Bit-exactness is not expected; the acceptance compares rankings.

## Recipe as built (deviations marked)

- Simulation: 3 T4 kernels, kernel k runs shards k and k + 3 of 6 side by side (**deviation**: the author ran all six
  on one RTX 5090 laptop GPU). Each mounts only the competition, `ahmedberatozer/casmi26-v2-pool`, our code dataset
  `casmi26-r0-e1-train-code` (e1_nets, byte copies, sha256 checked), `ahmedberatozer/casmi26-v4b-models` (fe_D.pt and
  `fe_v4/res` only, checked against its MANIFEST.json), `ilkeryasin8/casmi26-r0-engine1` (our A / B) and the RDKit
  2026.03.3 wheel; the chain's docker image. Spectrum cache and split are rebuilt and checked against the e1_nets
  references. A session killed by the 11.3 h cap keeps its parts; `build_job.py --resume_from ilkeryasin8/casmi26-r0-e1-sim-k<k>`
  writes the `-s2` kernel that continues from them (the script resumes on its done-list).
- Features and fit: one CPU kernel mounting the three simulation outputs; refuses unless every shard finished, every
  shard was built with our A / B, and the 160 feature names equal the published `ranker_v4b.json`. `--threads 4`
  (**deviation**, Kaggle CPU). Output `/kaggle/working/casmi26-r0-e1-ranker/`: `ranker_v4b.pkl`, `ranker_v4b.json`,
  `TRAINING.md`, `run.json` (the fields `r0/datasets.py assemble --only engine1 --ranker` checks).

GPU estimate (not measured on a T4): the author's shards ran at 1.3-1.8 s per query each with six sharing one GPU, and
yellow-closure 3.4 puts the whole simulation at 10-16 T4 hours. With 2,617 queries per shard and two shards per session,
3 sessions of about 3.5-5.5 h each, so **about 10-16 GPU hours**, plus 1-2 CPU hours for the fit kernel. Context
pickles: about 0.75 MB per query (three model views of 10,226 bits per spectrum), about 4 GB per simulation kernel.

```bash
source .venv/bin/activate; J=solutions/fusion-v4n/kaggle_jobs/e1_ranker
python $J/build_job.py                                            # data/r0/e1ranker/jobs/: sim k0..k2 (T4), ranker-fit (CPU)
kaggle kernels push -p data/r0/e1ranker/jobs/casmi26-r0-e1-sim-k0      # k1, k2: GPU, pushed by the main session
python $J/build_job.py --resume_from ilkeryasin8/casmi26-r0-e1-sim-k0  # only if k0 hit the cap; then build again with
python $J/build_job.py --sim_sources ilkeryasin8/casmi26-r0-e1-sim-k0-s2,ilkeryasin8/casmi26-r0-e1-sim-k1,ilkeryasin8/casmi26-r0-e1-sim-k2
kaggle kernels push -p data/r0/e1ranker/jobs/casmi26-r0-e1-ranker-fit  # CPU, after all shards completed
kaggle kernels output ilkeryasin8/casmi26-r0-e1-ranker-fit -p data/r0/e1ranker/fit
python $J/accept_job.py kernel --arm ours && kaggle kernels push -p data/r0/e1ranker/jobs/casmi26-r0-e1-ranker-accept-ours
kaggle kernels output ilkeryasin8/casmi26-r0-e1-ranker-accept-<arm> -p data/r0/e1ranker/accept-<arm>
python $J/accept_job.py summarize --public data/r0/e1ranker/accept-public/ranks_public.npz \
    --ours data/r0/e1ranker/accept-ours/ranks_ours.npz --out data/r0/e1ranker/fit/casmi26-r0-e1-ranker/ACCEPT.json
python solutions/fusion-v4n/r0/datasets.py assemble --only engine1 --force --ranker data/r0/e1ranker/fit/casmi26-r0-e1-ranker
kaggle datasets version -p data/r0/upload/casmi26-r0-engine1 --dir-mode zip -m "our ranker_v4b.pkl and MANIFEST.json"
python solutions/fusion-v4n/r0/datasets.py pin --manifest solutions/fusion-v4n/r0/manifest.r0b.json   # then r0b is strict
```

## Acceptance (pre-registered 2026-11-09, before our ranker exists; `accept_job.py` docstring is the record)

Paired ours - public RR@25 per query, 95 % bootstrap over structures (2,000 resamples, seed 0). PASS iff in **each** of the
two sets the mean is >= -0.010 and no stratum is clearly worse (95 % interval entirely below 0).

- What runs: engine 1 exactly as frozen cell 27 builds it, on the CPU in float32 for both arms: FP bank full1, model
  views A, B, D, the five MANIFEST families, the ranker; candidates by ranker score (stable), one per metric key.
  Arm `public` = the author's five files; arm `ours` = our A, B, full1 (r0b #5-#7), the same fe_D, our ranker. So the
  test is the whole replacement of engine 1's learned parts, which is what r0b changes.
- H (held out): fold `twin`, 156 structures, seeds 21 / 22 / 23, strata regime c1 / c2 / c3. Never simulated for either
  ranker and held out from A and B; their keys equal keys of hold-out structures the rankers did see.
- S (in-sample by structure for both rankers): fold np (250) and 250 nplib structures (default_rng(0)), seed 22 (new
  spectra draws; the fits used seed 21), strata fold.
- Neither set is a chain or board estimate; the chain-level check is the r0 gate (full-size validation pair, items 1, 2
  and 4 with a mean not below -0.005 for an equal-quality replacement).

## Where it stands (2026-11-09; superseded by the RunPod run and the acceptance result below)

- `casmi26-r0-e1-sim-k0..k2` and `casmi26-r0-e1-ranker-fit`: built, **not pushed** (GPU quota until 2026-11-14).
- `casmi26-r0-e1-ranker-accept-public` v1: pushed 2026-11-09 (CPU) to record the public arm's ranks on the two sets now;
  the `ours` arm and `summarize` wait for the fit.
- r0b strict is blocked only by `#9-ranker-v4b` and `#2-v4b-manifest` (the MANIFEST.json that lists the ranker's hash).

## RunPod run (2026-11-11)

`job.sh` on the pod needs no agent: it starts `guard.sh` (7.75 h lifetime cap) if it is not running, then under `timeout 6h`
a smoke pass (2 structures per shard, simulation and features), the six shards, `build_feats.py --fams
ids,derivation,frag2,analog_struct,model_views,fragnet --procs 3` over all contexts (kernel `casmi26-r0-e1-feats-runpod`:
waits out the 60 s freshness skip, refuses a missing feature file, writes `out/features_run.json` with the sha256 of every
context pickle and feature file), packs `out/` without `sim/ctx` (rows, done-lists, `shard_<s>_run.json`, features, logs)
into `/root/e1r/result.tar` + `result.sha256` and touches `DONE`. The context pickles (about 14 GB) never leave the pod.
The EXIT trap terminates the pod once `FETCHED` exists, after 60 min without it, or 10 min after a failure (`FAILED`).
On this machine `fetch_result.sh <pod> <host:port> <dest>` waits for `DONE`, rsyncs and verifies, touches `FETCHED` and
terminates the pod (exit 0 only with `pods []` and spend 0 confirmed); 7 h without `DONE`, 30 min without SSH, `FAILED` or
a vanished pod terminate and exit 1 (`MAX_H=5.5` caps the wait at 5.5 h). `runpod_job.py fit --sim <dir>` takes the extracted
`result.tar` (`mkdir -p <dir> && tar -xf result.tar -C <dir>`): it builds no features; it checks every feature file's sha256
against `features_run.json`, each `shard_<s>_run.json` against the sha256 recorded there (complete, not smoke, our A / B and the
public fe_D) and the rows against the shard records, then runs `train_v4_ranker.py` as before; `run.json` / `TRAINING.md` name the
pod for simulation and features and this machine for the fit.

Results (2026-11-11):

| Attempt | What happened | Cost |
|---|---|---|
| 1 | the agent driving the pod handed back after 6 min; pod terminated, nothing usable | 0.45 USD |
| 2 | no pod created: the 2.50 USD cap was below the only in-stock GPU (secure A40 / RTX A6000 at 0.59 USD/h); budget raised to 3.50 USD | 0 |
| 3 | secure RTX A6000, 9 vCPU, pod `v7vmf6vvingy43`: 2.79 s per query per shard, 7,342 s for the six shards side by side, features 0.31 h, `result.tar` 1.6 GB, pod terminated by `fetch_result.sh` | about 1.77 USD (balance 5.87 -> 4.10 USD) |

Fit on this Mac (`runpod_job.py fit --threads 10`): 161 s, 11,086 groups of 15,701 queries, 1,204,719 rows (published:
1,204,705), 160 features equal to the published `ranker_v4b.json` set; top feature by gain `model_views__fzABD_gap`, as
published. Output `data/r0/e1ranker/fit/working/casmi26-r0-e1-ranker/ranker_v4b.pkl`, sha256 `8c5c255d6e01…`,
14,304,953 bytes. Staged for the acceptance as the private dataset `casmi26-r0-e1-ranker-candidate` (`accept_job.py`).

## Acceptance result (2026-11-11): PASS

The ours arm ran as three ranged CPU kernels (`casmi26-r0-e1-ranker-accept-ours-q0-719`, `-q719-1499`, `-q1499-3551`;
4.0 / 2.6 / 4.1 h; each `accept_ours.json` complete, ranker `8c5c255d…`, A `b72f49ed…`, B `5eaaa655…`, full1 `f6a73ccc…`,
fe_D `8ae5bee2…`), the public arm as two (queries 0-2833, 2833-3551). `accept_job.py summarize` over the five parts
(`ACCEPT.json` next to the ranker), RR@25 ours - public, 95 % bootstrap over structures:

| Set | Stratum | n | public | ours | diff | 95 % CI |
|---|---|---|---|---|---|---|
| H (twin, 156 structures) | all | 1,503 | 0.7018 | 0.7053 | +0.0035 | [-0.0044, +0.0121] |
| H | c1 | 378 | 0.8652 | 0.8577 | -0.0076 | [-0.0210, +0.0049] |
| H | c2 | 657 | 0.9108 | 0.9079 | -0.0030 | [-0.0126, +0.0062] |
| H | c3 | 468 | 0.2764 | 0.2980 | +0.0216 | [+0.0035, +0.0420] |
| S (np 250 + nplib 250) | all | 2,048 | 0.7644 | 0.7614 | -0.0030 | [-0.0072, +0.0014] |
| S | np | 1,248 | 0.7944 | 0.7900 | -0.0044 | [-0.0106, +0.0015] |
| S | nplib | 800 | 0.7175 | 0.7168 | -0.0007 | [-0.0057, +0.0046] |

Both means are above -0.010 and no stratum is clearly worse: **PASS** in H and S. The ranker and the MANIFEST.json that
lists it went into `ilkeryasin8/casmi26-r0-engine1` version 2 and are pinned in `manifest.r0b.json` (see `../../r0/README.md`). This is an engine-level test; the chain-level
check is still the r0 gate.

## fe_D (#8): what it is and what an own retrain would need (report only, nothing built)

- **What**: `casmi26-v4b-models/fe_D.pt` (486,278,727 bytes, sha256 `8ae5bee2…`) is "DreamsFP", a fine-tune of the official
  DreaMS self-supervised backbone (Bushuiev et al., Nat Biotechnol 2025; `ssl_model.ckpt`, Zenodo record 10997887,
  CC BY 4.0, also Hugging Face `roman-bushuiev/DreaMS` MIT; 1,392,710,212 bytes, sha256 `4b73da58…`, step 71,500) with
  adduct / CE / polarity conditioning and a 10,226-bit f.z head. It is model view D of engine 1 (`model_views__fzD_*`,
  `fzABD_*` features of the ranker). Trained by ahmedberatozer.
- **Code and data**: public. Trainer `dreams_ft/review_fixes/train_dreams_fp.py` (the README names this copy; it differs
  from `dreams_ft/train_dreams_fp.py` only in the kill-rule check), PyTorch port `dreams_ft/dreams_model.py` (MIT), the
  negative sampler and validation sets from `fpnet_v2/` (included), positives from `train.parquet` train folds only
  (hold-out np/nplib/syn/plusk/twin, as A/B). Run record: `dreams_ft/runs.jsonl` line 10 and `logs/pilot_d1*`:
  `--steps 20000 --bs 128 --n_peaks 60 --seed 11 --grad_ckpt --attn_bf16 --mem_cap_gb 9 --final_eval` (lr 3e-5 backbone /
  3e-4 head, warmup 1,000, EMA 0.999, K 63), 6,311 s at 405.6 spectra/s on an RTX 5090 laptop GPU, 4.6 GB peak memory.
  Gap: the published file is the EMA at step 20,000 taken from `ckpt/pilot_d1_last.pt` and re-wrapped interactively;
  `dreams_ft/extract_step20k_ema.py` writes that step down and was not re-run; the DreaMS download command was not recorded.
  The audit rates it GREEN (approved backbone, public fine-tune code); the host requires no retrain.
- **An own retrain would need**: (1) the DreaMS SSL checkpoint as an input dataset (1.39 GB, approved by the host, its
  licence allows redistribution with attribution; Kaggle kernels have no internet in our setup, so upload it privately
  with its sha256); (2) the trainer unchanged except precision: it hard-codes `torch.autocast(dtype=torch.bfloat16)`,
  which the T4 runs emulated (FPNet smoke: 83 vs 374 spectra/s), so an fp16 + GradScaler copy as for A/B (e1_nets
  `FP16_SUBS` pattern; the attention runs bf16 under `--attn_bf16`, which would also go to fp16 or fp32); (3) the e1_nets
  layout (spectrum cache, split, pool) plus `fpnet_v2/np_split.parquet` and `evalq.parquet`; (4) the extraction step
  (`extract_step20k_ema.py` on `pilot_d1_last.pt`, i.e. take the EMA at the last step, not the trainer's best); (5) an
  acceptance like e1_nets (the trainer's np-dev / nplib validation, paired against the public fe_D). GPU estimate: 2.56 M
  spectra; with the A/B ratio of RTX 5090 laptop to T4 fp16 (777 vs 374 spectra/s, about 2.1x) about 195 spectra/s, so
  **about 3.5-4 T4 hours** plus validations, one session; the DreaMS backbone at bs 128 fits the T4's 16 GB (4.6 GB peak
  with gradient checkpointing). A retrain of fe_D would also change the ranker's inputs, so #9 would have to be simulated
  again after it; the order fe_D -> #9 is the one that avoids doing #9 twice.
