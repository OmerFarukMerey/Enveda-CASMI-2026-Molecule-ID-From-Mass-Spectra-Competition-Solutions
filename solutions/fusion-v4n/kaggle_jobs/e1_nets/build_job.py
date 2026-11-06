"""Write the private code dataset and the private T4 kernels that retrain the engine-1 / PubChem-channel FPNets (r0b #5, #6, #7) with the authors' published trainers.

Nets (audit rows #5-#7, docs/competition/dep-audit-2026-11-05.md; recipes from the authors' records):
  a      FPNet A  = v4b fe_A.pt = v4b fpnet_0.pt = v3 fpnet_0.pt   ahmedberatozer scripts/06_train_fpnet.py, defaults (40,000 steps,
                                                                  holdout np,nplib,syn,plusk,twin), seed 7 (the script default the
                                                                  author's README names for A)
  b      FPNet B  = v4b fe_B.pt = v3 fpnet_1.pt                   same, seed 8 (B's seed was not recorded; the README only says it was not 7)
  full1  fpnet_full1.pt                                           same, --holdout '' --val_every 40000 (the README's reconstructed
                                                                  command), seed 7 (default; not recorded). No hold-out: accepted
                                                                  through its held-out twin = our A (identical recipe with the hold-out)
  fold0  fpnet_fold0.pt                                           dmitriigluzdov train_fpnet.py with the args stored in the public
                                                                  checkpoint (seed 0, bs 256, lr 3e-4, wd 0.01, warmup 2000, merge_p 0.3,
                                                                  holdout hold,np, eval every 5,000 on 3,000 groups) and its published
                                                                  split.parquet. The author's run stopped on its 5 h budget at 82,855
                                                                  steps; here the same schedule in steps: --max_steps 82855 --hours 11.0
                                                                  (a T4 is slower; the time term only binds if 82,855 steps do not fit),
                                                                  --workers 4 (Kaggle has 4 CPUs; the author ran 16)
Inputs of every kernel (checked at run time, nothing else may be mounted): the competition (train.parquet),
ahmedberatozer/casmi26-v2-pool (pool tables, kept third-party as in r0a), and our private dataset casmi26-r0-e1-train-code
(byte copies of the authors' code and of the fold-0 split, sha256 in SOURCES.json and pinned in each kernel). In the kernel:
the author's scripts/03_build_spec_cache.py builds the spectrum cache (sha256 checked against the build of the r0a run,
= ahmedberatozer/casmi26-spec-cache), the unchanged scripts/04_make_split.py writes split.parquet (it then stops at its bit
step for lack of train_fp_raw.npy, which is not needed: the bits are the v2 pool's) and its sha256 is checked, then the
trainer runs unchanged except for PRECISION (below). Output: /kaggle/working/<net dataset>/ with the selected checkpoint,
train.log, TRAINING.md, run.json, code/ and dataset-metadata.json (isPrivate); /kaggle/working/resume/ the trainer's
*_last.pt (A/B/full1) for a --resume in a second session if a hard cap stops the first one.

PRECISION: 'author' runs 06_train_fpnet.py as published (bf16 autocast, hard-coded). 'fp16' runs a copy with the
autocast dtype set to float16 and a GradScaler (the same mixed-precision handling as the fold-safe loop's
fpnet.autocast_dtype on pre-Ampere GPUs); the copy, its sha256 and the four replaced lines are recorded in TRAINING.md.
Chosen after the smoke kernel measured both on a T4.

    python solutions/fusion-v4n/kaggle_jobs/e1_nets/build_job.py [--out data/r0/e1nets/jobs] [--precision author|fp16] [--smoke]
Writes <out>/casmi26-r0-e1-train-code/ (dataset folder) and one kernel folder per net (or the smoke kernel). Pushes nothing.
Local check of a generated kernel without a GPU: CASMI_JOB_DRY=1 CASMI_JOB_INPUT=<mock /kaggle/input> CASMI_JOB_WORKING=<dir>
CASMI_JOB_TMP=<dir> python <kernel>.py (mounts, code hashes, spectrum cache and split, then stops).
"""
import argparse
import base64
import hashlib
import json
import os
import shutil
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(SOL))
USER = 'ilkeryasin8'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
POOL = 'ahmedberatozer/casmi26-v2-pool'
CODE_SLUG = 'casmi26-r0-e1-train-code'
AHMED_SRC = os.path.join(REPO, 'data', 'external', 'ahmedberatozer__casmi26-training-code')
DMITRI_SRC = os.path.join(REPO, 'data', 'input', 'datasets', 'dmitriigluzdov', 'casmi26-fold-safe-fpnet')
AHMED_DIR = 'ahmedberatozer-casmi26-training-code'
DMITRI_DIR = 'dmitriigluzdov-casmi26-fold-safe-fpnet'
DMITRI_FILES = ['train_fpnet.py', 'eval_ckpt.py', 'make_split.py', 'split.parquet', 'README.md']
# the cache the author's build_spec_cache writes from train.parquet (r0a runtime build, data/r0/kernel-out/r0a/work;
# spec_mz / spec_it / spec_off byte-identical to ahmedberatozer/casmi26-spec-cache, spec_meta equal as a DataFrame)
CACHE_SHA = {'spec_mz.npy': '482332fec3fabcc46e06ce1b23d79e633af7009b8190a3dcd0a675121b42342b',
             'spec_it.npy': '9e127f00eb9d4217403991304e69166adc9a36a5e624ce7fd1ddbf6b1417cc23',
             'spec_off.npy': 'af2be108a532a278ec4563c023808b7fa19e40fdf4ea7dc888e980bb6f618e6c',
             'spec_meta.parquet': '2c1046da0b9dd0adc77c664afc86b6d46566486f899d621013c7b18299def0e4'}
# 04_make_split.py, unchanged, rng 2026: content digest = sha256 of json {column: values as str} (parquet bytes depend on the
# pyarrow version: this Mac wrote 10c48290..., the Kaggle image 4893338f...)
SPLIT_A_SHA = 'd65685f0018898b7f11534df13f2a921cb932ecafbfc6332a2dac51ad2c3882a'
POOL_FILES = ['train_structs.parquet', 'pool_meta.parquet', 'pool_fp.npy', 'fp_bits.npy']
SESSION_H = 12.0
HARD_CAP_H = 11.5          # wall hours from kernel start after which the trainer is killed (best / last checkpoints are kept)
NETS = {
    'a': dict(kind='ahmed', seed=7, args=['--steps', '40000'], file='fpnet_a.pt', kernel='casmi26-r0-e1-train-a',
              dataset='casmi26-r0-e1-net-a', expect_train_spectra=2409534,
              replaces=['casmi26-v4b-models/fe_A.pt', 'casmi26-v4b-models/fpnet_0.pt', 'casmi26-v3-models/fpnet_0.pt']),
    'b': dict(kind='ahmed', seed=8, args=['--steps', '40000'], file='fpnet_b.pt', kernel='casmi26-r0-e1-train-b',
              dataset='casmi26-r0-e1-net-b', expect_train_spectra=2409534,
              replaces=['casmi26-v4b-models/fe_B.pt', 'casmi26-v3-models/fpnet_1.pt']),
    'full1': dict(kind='ahmed', seed=7, args=['--steps', '40000', '--holdout', '', '--val_every', '40000'], file='fpnet_full1.pt',
                  kernel='casmi26-r0-e1-train-full1', dataset='casmi26-r0-e1-net-full1', expect_train_spectra=2539608,
                  replaces=['casmi26-fpnet-full1/fpnet_full1.pt']),
    'fold0': dict(kind='dmitri', seed=0, args=['--hours', '11.0', '--max_steps', '82855', '--workers', '4', '--seed', '0', '--tag', 'fold0'],
                  file='fpnet_fold0.pt', kernel='casmi26-r0-e1-train-fold0', dataset='casmi26-r0-e1-net-fold0',
                  expect_train_spectra=1982405, replaces=['casmi26-fold-safe-fpnet/fpnet_fold0.pt']),
}
SMOKE = dict(kernel='casmi26-r0-e1-smoke', steps=300)
FP16_SUBS = [
    ("        with torch.autocast('cuda', dtype=torch.bfloat16):\n            z, el = model(*inp)",
     "        with torch.autocast('cuda', dtype=torch.float16):\n            z, el = model(*inp)"),
    ("    start = 0\n", "    start = 0\n    _scaler = torch.amp.GradScaler('cuda')\n"),
    ("        loss.backward()\n", "        _scaler.scale(loss).backward(); _scaler.unscale_(opt)\n"),
    ("        opt.step()\n", "        _scaler.step(opt); _scaler.update()\n"),
]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()


def fp16_copy(src_text):
    """The fp16 variant of 06_train_fpnet.py: each substitution must match exactly once."""
    out = src_text
    for old, new in FP16_SUBS:
        assert out.count(old) == 1, f'fp16 patch anchor not unique: {old!r}'
        out = out.replace(old, new)
    return out


def write_code_dataset(out, user):
    d = os.path.join(out, CODE_SLUG)
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d)
    shutil.copytree(AHMED_SRC, os.path.join(d, AHMED_DIR), ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    os.makedirs(os.path.join(d, DMITRI_DIR))
    for f in DMITRI_FILES:
        shutil.copy(os.path.join(DMITRI_SRC, f), os.path.join(d, DMITRI_DIR, f))
    files = {}
    for dp, _, fns in os.walk(d):
        for f in sorted(fns):
            p = os.path.join(dp, f)
            files[os.path.relpath(p, d)] = dict(sha256=sha256(p), size=os.path.getsize(p))
    src = dict(files=files, sources={
        AHMED_DIR: dict(dataset='ahmedberatozer/casmi26-training-code', licence='MIT (LICENSE; dreams_model.py MIT, THIRD_PARTY_NOTICES.txt)',
                        local_copy='data/external/ahmedberatozer__casmi26-training-code (downloaded 2026-11-05)'),
        DMITRI_DIR: dict(dataset='dmitriigluzdov/casmi26-fold-safe-fpnet', licence='scripts Apache-2.0 (dataset README); split.parquet is data',
                         local_copy='data/input/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet (2026-10-16); the weight fpnet_fold0.pt is NOT copied')})
    json.dump(src, open(os.path.join(d, 'SOURCES.json'), 'w'), indent=1)
    json.dump(dict(title=CODE_SLUG, id=f'{user}/{CODE_SLUG}', isPrivate=True, licenses=[dict(name='other')],
                   subtitle='Authors\' FPNet training code and fold-0 split, byte copies (R0b)',
                   description='Byte copies of ahmedberatozer/casmi26-training-code (MIT) and of the scripts and split.parquet of '
                               'dmitriigluzdov/casmi26-fold-safe-fpnet (Apache-2.0 scripts), without any weight. sha256 of every file '
                               'in SOURCES.json. Used by the r0b FPNet retraining kernels.'),
              open(os.path.join(d, 'dataset-metadata.json'), 'w'), indent=1)
    return d, files


BODY = r'''
import glob, hashlib, json, os, shutil, subprocess, sys, threading, time
T0 = time.time()
INPUT = os.environ.get('CASMI_JOB_INPUT', '/kaggle/input'); W = os.environ.get('CASMI_JOB_WORKING', '/kaggle/working')
TMP = os.environ.get('CASMI_JOB_TMP', '/kaggle/tmp/e1')


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()


def frame_digest(path):
    import pandas as pd
    d = pd.read_parquet(path)
    return hashlib.sha256(json.dumps({c: d[c].astype(str).tolist() for c in d.columns}).encode()).hexdigest()


def find(pattern):
    hits = sorted(glob.glob(f'{INPUT}/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


# ---- mounts: exactly the competition, the v2 pool and our code dataset
for p in glob.glob(f'{INPUT}/**/*', recursive=True):
    if os.path.isfile(p):
        rel = os.path.relpath(p, INPUT)
        assert any(k in rel.split(os.sep) for k in ALLOWED_MOUNTS), f'unexpected input {rel}'
CODE = os.path.dirname(find(f'{CODE_SLUG}/SOURCES.json')) if glob.glob(f'{INPUT}/**/{CODE_SLUG}/SOURCES.json', recursive=True) \
    else os.path.dirname(find('SOURCES.json'))
for rel, want in CODE_FILES.items():
    got = sha256(os.path.join(CODE, rel))
    assert got == want['sha256'], f'code file {rel}: {got} != {want["sha256"]}'
log('code dataset', CODE, 'verified', len(CODE_FILES), 'files')
POOLD = os.path.dirname(find('casmi26-v2-pool/pool_fp.npy'))
TRAIN = find('train.parquet')
inputs = {'train.parquet': dict(path=TRAIN, size=os.path.getsize(TRAIN))}
for f in POOL_FILES:
    inputs[f] = dict(path=os.path.join(POOLD, f), sha256=sha256(os.path.join(POOLD, f)))
log('inputs', json.dumps(inputs))

# ---- author layout: <R>/src/casmi, <R>/scripts, <R>/data/train.parquet, <R>/work/<pool tables + cache + split>
R = os.path.join(TMP, 'root'); shutil.rmtree(R, ignore_errors=True); shutil.rmtree(os.path.join(TMP, 'out'), ignore_errors=True)
shutil.rmtree(os.path.join(TMP, 'run_fold0'), ignore_errors=True)
CROOT = os.path.join(TMP, 'cache_root')       # the cache is built once per kernel (the smoke reuses it across its arms)
A = os.path.join(CODE, AHMED_DIR)
os.makedirs(os.path.join(R, 'src')); shutil.copytree(os.path.join(A, 'casmi'), os.path.join(R, 'src', 'casmi'))
shutil.copytree(os.path.join(A, 'scripts'), os.path.join(R, 'scripts'))
os.makedirs(os.path.join(R, 'data')); os.symlink(TRAIN, os.path.join(R, 'data', 'train.parquet'))
os.makedirs(os.path.join(R, 'work'))
for f in POOL_FILES:
    os.symlink(os.path.join(POOLD, f), os.path.join(R, 'work', f))
env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONHASHSEED=str(NET['seed']))


def run(cmd, cwd, logf=None, cap_s=None, check=True):
    log('run (cwd %s):' % cwd, ' '.join(repr(c) if c == '' else c for c in cmd))
    lines = []; killed = [False]
    pr = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    timer = None
    if cap_s:
        def _kill():
            killed[0] = True; pr.kill()
        timer = threading.Timer(cap_s, _kill); timer.start()
    lf = open(logf, 'a') if logf else None
    for line in pr.stdout:
        sys.stdout.write(line); lines.append(line.rstrip('\n'))
        if lf:
            lf.write(line); lf.flush()
    rc = pr.wait()
    if timer:
        timer.cancel()
    if check and rc != 0 and not killed[0]:
        raise SystemExit(f'command failed ({rc}): {cmd}')
    return rc, lines, killed[0]


import torch
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
log('torch', torch.__version__, 'gpu', gpu, 'bf16 supported', torch.cuda.is_bf16_supported() if gpu else None)
DRY = os.environ.get('CASMI_JOB_DRY') == '1'     # local check: layout, cache and split only, then stop
assert gpu is not None or DRY, 'no CUDA device: attach a T4'

t = time.time()
if not os.path.exists(os.path.join(CROOT, 'work', 'spec_meta.parquet')):
    shutil.rmtree(CROOT, ignore_errors=True)
    for sub in ('src', 'scripts', 'data'):
        shutil.copytree(os.path.join(R, sub), os.path.join(CROOT, sub), symlinks=True)
    os.makedirs(os.path.join(CROOT, 'work'))
    os.symlink(os.path.join(POOLD, 'train_structs.parquet'), os.path.join(CROOT, 'work', 'train_structs.parquet'))
    run([sys.executable, 'scripts/03_build_spec_cache.py'], CROOT)
for f in CACHE_SHA:
    os.symlink(os.path.join(CROOT, 'work', f), os.path.join(R, 'work', f))
cache = {f: sha256(os.path.join(R, 'work', f)) for f in CACHE_SHA}
log('spectrum cache %.0f s' % (time.time() - t), cache)
for f in ('spec_mz.npy', 'spec_it.npy', 'spec_off.npy'):
    assert cache[f] == CACHE_SHA[f], f'spectrum cache {f} differs from the reference build'
if cache['spec_meta.parquet'] != CACHE_SHA['spec_meta.parquet']:
    log('NOTE spec_meta.parquet bytes differ from the reference build (pandas/pyarrow version); recorded in run.json')
rc, _, _ = run([sys.executable, 'scripts/04_make_split.py'], R, check=False)
split_a = frame_digest(os.path.join(R, 'work', 'split.parquet'))
assert split_a == SPLIT_A_SHA, f'split.parquet {split_a} != {SPLIT_A_SHA}'
log('04_make_split.py exit', rc, '(expected non-zero: it stops at the bit step for lack of train_fp_raw.npy); split.parquet verified')

if DRY:
    raise SystemExit('dry run stopped after the cache and split checks')
OUT = os.path.join(W, NET['dataset']); RES = os.path.join(W, 'resume'); RUNO = os.path.join(TMP, 'out')
for d in (OUT, RES, RUNO):
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
trainlog = os.path.join(OUT, 'train.log')
cap = HARD_CAP_H * 3600 - (time.time() - T0)
if SMOKE_STEPS:
    cap = 3600
patched = None
if NET['kind'] == 'ahmed':
    script = os.path.join(R, 'scripts', '06_train_fpnet.py')
    if PRECISION == 'fp16':
        txt = FP16_COPY
        assert sha256(script) == CODE_FILES[f'{AHMED_DIR}/scripts/06_train_fpnet.py']['sha256'], 'published 06_train_fpnet.py changed'
        script = os.path.join(R, 'scripts', '06_train_fpnet_fp16.py'); open(script, 'w').write(txt)
        patched = dict(file='scripts/06_train_fpnet_fp16.py', sha256=hashlib.sha256(txt.encode()).hexdigest(), subs=FP16_SUBS)
    args = list(NET['args'])
    if SMOKE_STEPS:
        args = ['--steps', str(SMOKE_STEPS), '--val_every', str(SMOKE_STEPS)] + [a for i, a in enumerate(args) if a not in ('--steps', '--val_every')
                and (i == 0 or args[i - 1] not in ('--steps', '--val_every'))]
    out_pt = os.path.join(RUNO, NET['file'])
    if RESUME_FROM:
        last = find(f"resume/{NET['file'].replace('.pt', '_last.pt')}")
        shutil.copy(last, out_pt.replace('.pt', '_last.pt')); args += ['--resume', out_pt.replace('.pt', '_last.pt')]
        prev_best = find(f"{NET['dataset']}/{NET['file']}"); shutil.copy(prev_best, out_pt.replace('.pt', '_session1_best.pt'))
    cmd = [sys.executable, '-u', script] + args + ['--seed', str(NET['seed']), '--out', out_pt]
    t_train = time.time()
    rc, lines, killed = run(cmd, R, trainlog, cap_s=cap, check=False)
    sel = out_pt
else:
    RD = os.path.join(TMP, 'run_fold0'); os.makedirs(os.path.join(RD, 'work'))
    for f in POOL_FILES + list(CACHE_SHA):
        os.symlink(os.path.join(R, 'work', f), os.path.join(RD, 'work', f))
    shutil.copy(os.path.join(CODE, DMITRI_DIR, 'split.parquet'), os.path.join(RD, 'work', 'split.parquet'))
    args = list(NET['args'])
    if SMOKE_STEPS:
        args = ['--hours', '0.5', '--max_steps', str(SMOKE_STEPS), '--workers', '4', '--seed', '0', '--tag', 'fold0',
                '--eval_every', str(SMOKE_STEPS), '--eval_groups', '300']
    cmd = [sys.executable, '-u', os.path.join(CODE, DMITRI_DIR, 'train_fpnet.py'), '--code', os.path.join(R, 'src'), '--run', RD] + args
    t_train = time.time()
    rc, lines, killed = run(cmd, RD, trainlog, cap_s=cap, check=False)
    sel = os.path.join(RD, 'fold0_final.pt')
    for f in ('fold0_history.json',):
        if os.path.exists(os.path.join(RD, f)):
            shutil.copy(os.path.join(RD, f), os.path.join(OUT, f))
train_h = (time.time() - t_train) / 3600
log('trainer exit', rc, 'killed' if killed else '', f'{train_h:.2f} h')

spectra = [l for l in lines if 'train spectra' in l]
ok_spectra = any(f"{NET['expect_train_spectra']:,}" in l for l in spectra)
log('train spectra line', spectra[:1], 'expected', NET['expect_train_spectra'], 'ok' if ok_spectra else 'MISMATCH')
ok = os.path.exists(sel)
out_sha = None; meta = {}
if ok:
    shutil.copy(sel, os.path.join(OUT, NET['file'])); out_sha = sha256(os.path.join(OUT, NET['file']))
    ck = torch.load(os.path.join(OUT, NET['file']), map_location='cpu', weights_only=False)
    meta = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)[:300]) for k, v in ck.items() if k not in ('model', 'ema', 'opt')}
    sys.path.insert(0, os.path.join(R, 'src'))
    from casmi import fpnet
    m = fpnet.load_model(os.path.join(OUT, NET['file']), 'cpu')
    meta['params'] = int(sum(p.numel() for p in m.parameters()))
    log('selected checkpoint', meta)
for f in glob.glob(os.path.join(RUNO, '*_last.pt')) + glob.glob(os.path.join(RUNO, '*_session1_best.pt')):
    shutil.move(f, os.path.join(RES, os.path.basename(f)))
vals = [l.strip() for l in lines if 'VAL step' in l or ' EVAL ' in l]
speed = [l for l in lines if 'spec/s' in l or 'it/s' in l]
finished = any(l.startswith('done; best') or 'ALL_DONE' in l for l in lines)
status = 'complete' if ok and finished and rc == 0 and not killed else ('KILLED by the hard cap' if killed else f'FAILED (exit {rc})')
rec = dict(net=NET, precision=PRECISION, patched=patched, smoke_steps=SMOKE_STEPS, resume_from=RESUME_FROM, status=status,
           command=cmd, cwd=R if NET['kind'] == 'ahmed' else RD, gpu=gpu, torch=torch.__version__, python=sys.version.split()[0],
           train_hours=train_h, job_hours=(time.time() - T0) / 3600, inputs=inputs, cache=cache, split_a=split_a,
           code_files=CODE_FILES, output=dict(file=NET['file'], sha256=out_sha, size=os.path.getsize(os.path.join(OUT, NET['file'])) if ok else None,
           meta=meta), train_spectra_ok=ok_spectra, val_lines=vals, speed_tail=speed[-5:], speed_head=speed[:3])
json.dump(rec, open(os.path.join(OUT, 'run.json'), 'w'), indent=1)
md = f"""# {NET['dataset']}: `{NET['file']}` retrained by us with the author's published trainer (r0b)

Status: **{status}**{' (SMOKE, ' + str(SMOKE_STEPS) + ' steps)' if SMOKE_STEPS else ''}. Replaces: {', '.join(NET['replaces'])}.
Trainer: {'ahmedberatozer scripts/06_train_fpnet.py' if NET['kind'] == 'ahmed' else 'dmitriigluzdov train_fpnet.py'}, precision {PRECISION}{' (patched copy, see run.json)' if patched else ' (unchanged)'}.
Data: competition train.parquet only (spectrum cache by the author's scripts/03_build_spec_cache.py, sha256 in run.json) and the pool
tables of {POOL}; split {'scripts/04_make_split.py (unchanged), content digest ' + split_a if NET['kind'] == 'ahmed' else "the author's published fold-0 split.parquet"}.
No third-party weight is read; no NIST data. GPU {gpu}, torch {torch.__version__}; training {train_h:.2f} h, job {(time.time() - T0) / 3600:.2f} h.
Generated by solutions/fusion-v4n/kaggle_jobs/e1_nets/build_job.py.

## Command
```
PYTHONHASHSEED={NET['seed']} {' '.join(repr(c) if c == '' else c for c in cmd)}
```
## Output
`{NET['file']}` sha256 `{out_sha}`; checkpoint fields {json.dumps(meta)}

## Validation lines (trainer's own; the acceptance is a separate paired test)
```
{chr(10).join(vals)}
```
## Throughput
```
{chr(10).join(speed[:3] + ['...'] + speed[-3:])}
```
"""
open(os.path.join(OUT, 'TRAINING.md'), 'w').write(md)
os.makedirs(os.path.join(OUT, 'code'))
shutil.copy(os.path.abspath(__file__) if '__file__' in globals() else sys.argv[0], os.path.join(OUT, 'code', 'kernel.py'))
if patched:
    shutil.copy(script, os.path.join(OUT, 'code', os.path.basename(script)))
json.dump(dict(title=NET['dataset'], id=f"{USER}/{NET['dataset']}", isPrivate=True, licenses=[dict(name='other')],
               subtitle=f"r0b: {NET['file']} retrained by us with the author's published trainer",
               description=f"{NET['file']} trained on the competition train.parquet; command, inputs and hashes in TRAINING.md / run.json."),
          open(os.path.join(OUT, 'dataset-metadata.json'), 'w'), indent=1)
shutil.rmtree(R, ignore_errors=True); shutil.rmtree(RUNO, ignore_errors=True)
log('done', status, sorted(os.listdir(OUT)), sorted(os.listdir(RES)))
if status != 'complete':
    raise SystemExit(status)
'''

SMOKE_BODY = r'''
# smoke: run the A recipe both ways and the fold0 recipe for SMOKE_STEPS steps each, to measure T4 throughput
import copy, runpy
results = {}
base_net = NET
ARMS = {'a_author': (NETS_ALL['a'], 'author'), 'a_fp16': (NETS_ALL['a'], 'fp16'), 'fold0': (NETS_ALL['fold0'], 'author')}
for name, (net, prec) in ((n, ARMS[n]) for n in SMOKE_ARMS):
    g = dict(NET=dict(net, dataset='smoke-' + name), PRECISION=prec, SMOKE_STEPS=SMOKE_STEPS, RESUME_FROM=None, __name__='smoke')
    g.update({k: v for k, v in globals().items() if k in CONSTS})
    try:
        exec(compile(BODY_SRC, 'body', 'exec'), g)
        results[name] = 'complete'
    except SystemExit as e:
        results[name] = str(e)
    except Exception as e:
        results[name] = f'{type(e).__name__}: {e}'
    print('SMOKE', name, results[name], flush=True)
json.dump(results, open(os.path.join(W, 'smoke_results.json'), 'w'), indent=1)
'''


def kernel_text(net_key, precision, code_files, user, smoke=False, resume_from=None, smoke_arms=('a_author', 'a_fp16', 'fold0')):
    ahmed06 = open(os.path.join(AHMED_SRC, 'scripts', '06_train_fpnet.py')).read()
    consts = dict(USER=user, CODE_SLUG=CODE_SLUG, AHMED_DIR=AHMED_DIR, DMITRI_DIR=DMITRI_DIR, POOL=POOL, POOL_FILES=POOL_FILES,
                  CACHE_SHA=CACHE_SHA, SPLIT_A_SHA=SPLIT_A_SHA, HARD_CAP_H=HARD_CAP_H, CODE_FILES=code_files,
                  ALLOWED_MOUNTS=[COMP, 'casmi26-v2-pool', CODE_SLUG] + ([resume_from.split('/')[1]] if resume_from else []),
                  FP16_SUBS=FP16_SUBS, FP16_COPY=fp16_copy(ahmed06))
    if smoke:
        hdr = f'Smoke of the r0b FPNet kernels ({SMOKE["steps"]} steps each, arms {list(smoke_arms)}). Generated by solutions/fusion-v4n/kaggle_jobs/e1_nets/build_job.py, do not edit.'
        lines = [f'"""{hdr}"""', 'import json, os'] + [f'{k} = {v!r}' for k, v in consts.items()]
        lines += [f'CONSTS = {sorted(consts)!r}', f'NETS_ALL = {NETS!r}', f'NET = NETS_ALL["a"]', f'SMOKE_STEPS = {SMOKE["steps"]}', f'SMOKE_ARMS = {list(smoke_arms)!r}',
                  "W = os.environ.get('CASMI_JOB_WORKING', '/kaggle/working')", f'BODY_SRC = {BODY!r}', SMOKE_BODY]
        return '\n'.join(lines)
    net = NETS[net_key]
    hdr = (f"r0b FPNet {net['file']}: the author's published trainer on train.parquet, seed {net['seed']}, precision {precision}, T4; "
           f"writes /kaggle/working/{net['dataset']}/. Generated by solutions/fusion-v4n/kaggle_jobs/e1_nets/build_job.py, do not edit.")
    lines = [f'"""{hdr}"""'] + [f'{k} = {v!r}' for k, v in consts.items()]
    lines += [f'NET = {net!r}', f'PRECISION = {precision!r}', 'SMOKE_STEPS = 0', f'RESUME_FROM = {resume_from!r}', BODY]
    return '\n'.join(lines)


def write_kernel(out, slug, text, user, resume_from=None):
    kd = os.path.join(out, slug)
    os.makedirs(kd, exist_ok=True)
    code = f'{slug}.py'
    open(os.path.join(kd, code), 'w').write(text)
    meta = dict(id=f'{user}/{slug}', title=slug, code_file=code, language='python', kernel_type='script', is_private=True,
                enable_gpu=True, enable_tpu=False, enable_internet=False, machine_shape='NvidiaTeslaT4',
                dataset_sources=[POOL, f'{user}/{CODE_SLUG}'], competition_sources=[COMP],
                kernel_sources=[resume_from] if resume_from else [], model_sources=[])
    json.dump(meta, open(os.path.join(kd, 'kernel-metadata.json'), 'w'), indent=1)
    return kd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=os.path.join(REPO, 'data', 'r0', 'e1nets', 'jobs'))
    ap.add_argument('--user', default=USER)
    ap.add_argument('--precision', choices=['author', 'fp16'], default='author')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--smoke_arms', default='a_author,a_fp16,fold0')
    ap.add_argument('--nets', default=','.join(NETS))
    ap.add_argument('--resume_from', default=None, help='kernel slug of a first session whose resume/ output a second session continues')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    d, files = write_code_dataset(a.out, a.user)
    print('wrote', d, len(files), 'files')
    assert HARD_CAP_H + 0.3 < SESSION_H
    if a.smoke:
        print('wrote', write_kernel(a.out, SMOKE['kernel'], kernel_text('a', 'author', files, a.user, smoke=True, smoke_arms=a.smoke_arms.split(',')), a.user))
        return
    for k in a.nets.split(','):
        prec = a.precision if NETS[k]['kind'] == 'ahmed' else 'author'
        slug = NETS[k]['kernel'] + ('-s2' if a.resume_from else '')
        print('wrote', write_kernel(a.out, slug, kernel_text(k, prec, files, a.user, resume_from=a.resume_from), a.user, a.resume_from))


if __name__ == '__main__':
    main()
