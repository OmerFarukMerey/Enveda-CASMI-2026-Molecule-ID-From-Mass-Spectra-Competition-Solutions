"""Write the Kaggle T4 GPU kernel that trains our all-data fingerprint network and exports the dataset folder casmi26-clean-fpnet-all.

C1a item 1 (scratch/c0/CONTRACT_C1A.md). The kernel is ONE self-contained script: clean/train_fpnet.py, clean/fpnet.py,
clean/specdata.py, clean/chemcore.py, train/gpushare.py and nb/embed/clean_guard.py are embedded and written to
/kaggle/working/ours at run time, so the kernel runs exactly the code of this commit (and the dataset ships it under code/).
Private, GPU T4, internet off; inputs = the competition (train.parquet), ahmedberatozer/casmi26-v2-pool (pool tables and
the reference bit selection the engine's bank is scored against) and the RDKit 2026.03.3 wheel (clean/chemcore.py). No
split.parquet (no hold-out), no third-party weights. Steps of the kernel:
  1. spectrum cache from train.parquet (specdata.build_cache, ours) into /tmp      measured 8.6 s / row group on Apple silicon:
                                                                                  21 row groups, assumed 2-3x slower on Kaggle = 6-9 min
  2. train_fpnet.py --holdout none --max_steps STEPS --seed SEED (batch 256, the review's recipe), wall budget JOB_HOURS
  3. fpnet_own_all.pt (= own_all_final.pt, reference field layout; loads with clean/fpnet.load_ckpt and casmi.fpnet.ModelBank),
     TRAINING.md (command, steps, seed, sha256 of inputs / code / output, in-sample check, log tail), dataset-metadata.json
     (ilkeryasin8/casmi26-clean-fpnet-all, licence other), train.log, ledger.jsonl, own_all_eval.json, code/.
On a failed or incomplete training run the kernel writes fpnet_own_all_PARTIAL.pt (last 2,000-step state) and fails.

Runtime estimate. Measured (reviews/ownfp-2026-10-10.md): RTX 4070 Ti SUPER, batch 256, 4 buckets, fp16: 8.9 steps/s
unthrottled, 16,000 steps = 0.51 GPU h. Assumed T4 2.5 to 3x slower (65 fp16 tensor TFLOPS at 70 W, 320 GB/s against
~88 TFLOPS / 672 GB/s): 3.0 to 3.6 steps/s, 16,000 steps = 1.2 to 1.5 h (4x slower: 2.0 h). Data loading is not the
limit: one worker builds a batch of 256 in 43 ms on Apple silicon (measured, real v2-pool), 3 workers at 2.5x slower give
~28 batches/s. Total: setup + cache 10-15 min, training 1.2-2.0 h, in-sample check + hashes + export ~5 min = 1.5 to 2.5 h.
STEPS = 16,000: the length that beat 82,855 on the NP panel (+0.068 / +0.039 top-1, two seeds; same review, section 3.4).
JOB_HOURS = 6.5 caps the trainer (--max_hours = JOB_HOURS - setup time - 0.25 h): at the cap the loop stops and the final
checkpoint is still written (wall_stop=True in the checkpoint, the ledger and TRAINING.md).

    python solutions/fusion-v4n/kaggle_jobs/fpnet_all/build_job.py [--steps 16000] [--seed 0] [--job_hours 6.5]
    kaggle kernels push -p solutions/fusion-v4n/kaggle_jobs/fpnet_all                  # after approval
    kaggle kernels output ilkeryasin8/casmi26-clean-fpnet-all-train -p <dir>
    kaggle datasets create -p <dir>/casmi26-clean-fpnet-all                           # the dataset folder (after review)
Local smoke of the generated script (fake /kaggle/input of symlinks, few steps): CASMI_JOB_INPUT, CASMI_JOB_WORKING,
CASMI_JOB_TMP and CASMI_JOB_SMOKE='{"row_groups": [0], "steps": 20, "bs": 32, "device": "mps", "workers": 2, "eval_groups": 50}'.
"""
import argparse
import base64
import json
import os
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(os.path.dirname(HERE))
USER = 'ilkeryasin8'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
SLUG = 'casmi26-clean-fpnet-all-train'
DATASET = 'casmi26-clean-fpnet-all'
INPUTS = ['ahmedberatozer/casmi26-v2-pool', 'metric/rdkit-2026-3-3-wheel']
EMBED = {'clean/train_fpnet.py': 'clean/train_fpnet.py', 'clean/fpnet.py': 'clean/fpnet.py', 'clean/specdata.py': 'clean/specdata.py',
         'clean/chemcore.py': 'clean/chemcore.py', 'train/gpushare.py': 'train/gpushare.py', 'embed/clean_guard.py': 'nb/embed/clean_guard.py'}

BODY = r'''
import base64, glob, hashlib, json, os, shutil, subprocess, sys, time, zlib
T0 = time.time()
INPUT = os.environ.get('CASMI_JOB_INPUT', '/kaggle/input'); W = os.environ.get('CASMI_JOB_WORKING', '/kaggle/working')
TMP = os.environ.get('CASMI_JOB_TMP', '/tmp/fpnet_all'); SMOKE = json.loads(os.environ.get('CASMI_JOB_SMOKE', 'null') or 'null')
OURS = os.path.join(W, 'ours'); OUT = os.path.join(W, DATASET); RUN = os.path.join(TMP, 'run'); WORK = os.path.join(TMP, 'work')
for rel, b in EMBED.items():
    p = os.path.join(OURS, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'w').write(zlib.decompress(base64.b64decode(b)).decode('utf-8'))
sys.path.insert(0, os.path.join(OURS, 'embed')); sys.path.insert(0, os.path.join(OURS, 'clean'))
os.environ.update(PYTHONHASHSEED='0', PYTHONUNBUFFERED='1')


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def find(pattern):
    hits = sorted(glob.glob(f'{INPUT}/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()


import clean_guard
log('inputs:', clean_guard.check_inputs(INPUT, whitelist=tuple(WHITELIST)))
try:
    import rdkit
    have = rdkit.__version__
except ImportError:
    have = None
if have != '2026.03.3':
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    whl = [w for w in glob.glob(f'{INPUT}/**/rdkit-*.whl', recursive=True) if tag in w]
    log('rdkit wheel:', whl)
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)
    print(r.stdout[-500:], r.stderr[-500:])
    import importlib
    importlib.invalidate_caches(); import rdkit
log('rdkit', rdkit.__version__)
assert rdkit.__version__ == '2026.03.3', 'the cache is built with RDKit 2026.03.3 (the metric pin)'
import numpy as np
import torch
import fpnet
dev = (SMOKE or {}).get('device', 'cuda')
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
log('torch', torch.__version__, 'gpu', gpu)
if dev == 'cuda':
    assert gpu is not None, 'no CUDA device: attach a GPU (T4)'

POOL = os.path.dirname(find('casmi26-v2-pool/**/pool_meta.parquet'))
TRAIN = [p for p in sorted(glob.glob(f'{INPUT}/**/train.parquet', recursive=True), key=len)
         if os.path.exists(os.path.join(os.path.dirname(p), 'sample_submission.csv'))][0]
log('pool', POOL, 'train', TRAIN)
for d in (OUT, TMP):
    shutil.rmtree(d, ignore_errors=True)
os.makedirs(OUT); os.makedirs(RUN)

# ---- 1. spectrum cache (ours: specdata.build_cache on chemcore.clean_peaks)
import specdata
t = time.time()
specdata.build_cache(TRAIN, os.path.join(POOL, 'train_structs.parquet'), WORK, row_groups=(SMOKE or {}).get('row_groups'), log=log)
cache_min = (time.time() - t) / 60
log(f'cache built in {cache_min:.1f} min:', {f: os.path.getsize(os.path.join(WORK, f)) for f in sorted(os.listdir(WORK))})

# ---- 2. training, no hold-out, wall-clock capped
steps = (SMOKE or {}).get('steps', STEPS)
train_hours = round(JOB_HOURS - (time.time() - T0) / 3600 - 0.25, 3)
BS = (SMOKE or {}).get('bs', 256)
cmd = [sys.executable, os.path.join(OURS, 'clean', 'train_fpnet.py'), '--work', WORK, '--pool', POOL, '--out', RUN, '--tag', 'own_all',
       '--holdout', 'none', '--seed', str(SEED), '--bs', str(BS), '--max_steps', str(steps),
       '--device', dev, '--workers', str((SMOKE or {}).get('workers', 3)), '--eval_groups', str((SMOKE or {}).get('eval_groups', 3000)),
       '--duty', '1', '--game_duty', '1', '--yield_gb', '0', '--max_gb', '15', '--max_hours', str(train_hours)]
log('run:', ' '.join(cmd))
lines = []
with open(os.path.join(OUT, 'train.log'), 'w') as lf:
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in pr.stdout:
        sys.stdout.write(line); lf.write(line); lines.append(line.rstrip('\n'))
    rc = pr.wait()
log('trainer exit code', rc)

# ---- 3. export
final = os.path.join(RUN, 'own_all_final.pt'); resume = os.path.join(RUN, 'own_all_resume.pt')
for f in ('ledger.jsonl', 'own_all_eval.json'):
    if os.path.exists(os.path.join(RUN, f)):
        shutil.copy(os.path.join(RUN, f), os.path.join(OUT, f))
shutil.copytree(OURS, os.path.join(OUT, 'code'), ignore=shutil.ignore_patterns('__pycache__'))
ok = rc == 0 and os.path.exists(final)
if ok:
    ckpt = os.path.join(OUT, 'fpnet_own_all.pt'); shutil.copy(final, ckpt)
else:
    ckpt = os.path.join(OUT, 'fpnet_own_all_PARTIAL.pt')
    if os.path.exists(resume):
        rk = torch.load(resume, map_location='cpu', weights_only=False)
        sd = rk['model']; m = fpnet.FPNet(sd['head.3.weight'].shape[0]); m.load_state_dict(sd)
        fpnet.save_ckpt(ckpt, m, rk['step'], dict(partial=True, seed=SEED, holdout=[]))
    else:
        ckpt = None
check = {}
if ckpt:
    ck = torch.load(ckpt, map_location='cpu', weights_only=True)
    nbits = len(np.load(os.path.join(POOL, 'fp_bits.npy')))
    assert ck['nbits'] == nbits and ck['d'] == 512 and ck['layers'] == 8 and ck['heads'] == 8, {k: ck[k] for k in ('nbits', 'd', 'layers', 'heads')}
    net = fpnet.load_ckpt(ckpt)
    D = specdata.SpecData(WORK, POOL, (), log=lambda *a: None, need_fp=False)
    rng = np.random.default_rng(0); ids = rng.choice(D.tr, 8, replace=False)
    with torch.no_grad():
        z = net(*fpnet.collate([D.query([int(i)]) for i in ids]))[0].numpy()
    assert z.shape == (8, nbits) and np.isfinite(z).all()
    check = dict(step=int(ck['step']), nbits=nbits, wall_stop=ck.get('wall_stop'), holdout=ck.get('holdout'), logits_std=round(float(z.std()), 4))
    log('checkpoint check:', check)

ev = json.load(open(os.path.join(RUN, 'own_all_eval.json'))) if os.path.exists(os.path.join(RUN, 'own_all_eval.json')) else {}
inputs = {'train.parquet': sha256(TRAIN)}
inputs.update({f: sha256(os.path.join(POOL, f)) for f in ('pool_meta.parquet', 'pool_fp.npy', 'fp_bits.npy', 'train_structs.parquet')})
code = {rel: sha256(os.path.join(OURS, rel)) for rel in EMBED}
leak = next((l for l in lines if 'LEAK CHECK' in l), '')
speed = [l for l in lines if ' it/s ' in l]
status = 'complete' if ok and not check.get('wall_stop') else 'STOPPED AT THE WALL BUDGET (schedule not finished)' if ok else f'FAILED (exit code {rc})'
md = f"""# casmi26-clean-fpnet-all: our all-data fingerprint network

Status: **{status}**. Smoke run: {bool(SMOKE)}.

`fpnet_own_all.pt`: clean/fpnet.py network (d 512, 8 layers, 8 heads, {check.get('nbits')} bits = `fp_bits.npy` of
ahmedberatozer/casmi26-v2-pool), trained by clean/train_fpnet.py on **every** structure of the competition's train.parquet
(no hold-out, split.parquet not read), seed {SEED}, {check.get('step')} of {steps} steps, batch {BS}, AdamW lr 3e-4,
warm-up 2,000, cosine to 2%, fp16 autocast. Checkpoint fields: step, nbits, d, layers, heads, model (the layout of
`fpnet_fold0.pt`; loads with clean/fpnet.load_ckpt and the engine's casmi.fpnet.ModelBank) + args, seed, holdout,
wall_stop, leak_check, licence. Training code: `code/` (ours; the loop is derived from the Apache-2.0 loop of
dmitriigluzdov/casmi26-fold-safe-fpnet, see clean/train_fpnet.py). Data: competition train.parquet only (+ the pool tables
as negatives and bit targets). Generated by solutions/fusion-v4n/kaggle_jobs/fpnet_all/build_job.py.

## Command
```
{' '.join(cmd)}
```
GPU: {gpu}; torch {torch.__version__}; RDKit {rdkit.__version__}; cache build {cache_min:.1f} min; job wall {(time.time() - T0) / 3600:.2f} h.

{leak}

## In-sample check (training query groups; NOT a hold-out score)
```
{json.dumps(ev.get('eval', {}), indent=1)}
```
Checkpoint check in the kernel: {json.dumps(check)}

## sha256
| file | sha256 |
|---|---|
""" + ''.join(f'| input {k} | `{v}` |\n' for k, v in inputs.items()) + ''.join(f'| code {k} | `{v}` |\n' for k, v in code.items()) + \
    (f'| output {os.path.basename(ckpt)} | `{sha256(ckpt)}` |\n' if ckpt else '') + f"""
## Throughput (last lines)
```
{chr(10).join(speed[-3:])}
```

## Log tail
```
{chr(10).join(lines[-40:])}
```
"""
open(os.path.join(OUT, 'TRAINING.md'), 'w').write(md)
json.dump(dict(title=DATASET, id=f'{USER}/{DATASET}', licenses=[dict(name='other')],
               subtitle='All-data fingerprint network of the clean chain (C1a), reference layout',
               description='fpnet_own_all.pt: clean/fpnet.py network trained by clean/train_fpnet.py on all structures of the competition '
                           'train.parquet (no hold-out). Command, steps, seed, sha256 of inputs and code, log: TRAINING.md; code: code/.'),
          open(os.path.join(OUT, 'dataset-metadata.json'), 'w'), indent=1)
shutil.rmtree(TMP, ignore_errors=True); shutil.rmtree(OURS, ignore_errors=True)
log('done', status, sorted(os.listdir(OUT)))
if not ok:
    raise SystemExit(f'training failed or incomplete: {status}')
'''


def embed():
    return {rel: base64.b64encode(zlib.compress(open(os.path.join(SOL, src), 'rb').read(), 9)).decode('ascii') for rel, src in EMBED.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--steps', type=int, default=16000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--job_hours', type=float, default=6.5); ap.add_argument('--out', default=HERE)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    code = f'{SLUG}.py'
    hdr = (f'All-data fingerprint network (C1a): cache + train_fpnet.py --holdout none, {a.steps} steps, seed {a.seed}, T4, wall cap '
           f'{a.job_hours} h; writes /kaggle/working/{DATASET}/. Generated by solutions/fusion-v4n/kaggle_jobs/fpnet_all/build_job.py, do not edit.')
    consts = dict(STEPS=a.steps, SEED=a.seed, JOB_HOURS=a.job_hours, USER=USER, DATASET=DATASET, WHITELIST=INPUTS)
    body = [f'"""{hdr}"""'] + [f'{k} = {v!r}' for k, v in consts.items()] + [f'EMBED = {json.dumps(embed(), indent=0)}', BODY]
    open(os.path.join(a.out, code), 'w').write('\n'.join(body))
    meta = dict(id=f'{USER}/{SLUG}', title=SLUG, code_file=code, language='python', kernel_type='script', is_private=True,
                enable_gpu=True, enable_tpu=False, enable_internet=False, machine_shape='NvidiaTeslaT4', dataset_sources=INPUTS,
                competition_sources=[COMP], kernel_sources=[], model_sources=[])
    json.dump(meta, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    print('wrote', os.path.join(a.out, code), 'and kernel-metadata.json')


if __name__ == '__main__':
    main()
