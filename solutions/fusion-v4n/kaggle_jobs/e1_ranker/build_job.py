"""Write the private Kaggle kernels that retrain the engine-1 ranker ranker_v4b.pkl (r0b #9) with the author's published pipeline on our FPNets.

Recipe (ahmedberatozer/casmi26-training-code README 2.3, docs/competition/yellow-closure-2026-11-06.md section 3; nothing
of it is changed except where marked DEVIATION):
  1. simulation  fe_v4/simulate_v1ctx.py, unchanged, defaults: folds np,nplib,syn,plusk, regimes c1,c2,c3, seed 21, 6 shards
                 (fe_v4/launch_sim1x.sh). Engine bank FPNet A; model views FPNet A, FPNet B and fe_D. The script hard-codes
                 device 'cuda' and asserts fp16 ("Kaggle T4 precision"), so it needs a GPU: SIM_KERNELS T4 kernels, each
                 running two shards side by side as the author ran six on one GPU (DEVIATION: two per GPU instead of six).
                 Our A / B are the accepted r0b retrains (ilkeryasin8/casmi26-r0-engine1 casmi26-v4b-models/fe_A.pt,
                 fe_B.pt, sha256 checked); fe_D.pt is the author's (ahmedberatozer/casmi26-v4b-models, sha256 checked).
  2. features    fe_v4/build_feats.py --fams ids,derivation,frag2,analog_struct,model_views,fragnet (the final pass of
                 build_sim1x_loop.sh), CPU, on the six shards' contexts; the res tables are the author's fe_v4/res (every
                 file checked against the v4b MANIFEST.json).
  3. fit         fe_v4/train_v4_ranker.py --no_lock --fams derivation,frag2,analog_struct,model_views,fragnet
                 --only "$(cat fe_v4/v4b_only.txt)" --rounds 500 --lr 0.03 --seeds 0,1,2,3 --threads 4 (DEVIATION: 4
                 threads, the author 12; LightGBM is not deterministic across thread counts). Steps 2 and 3 run in one
                 CPU kernel (FIT_SLUG) that mounts the simulation kernels' outputs.
The fit refuses unless all six shards finished and the ranker's 160 feature names equal the published ranker_v4b.json.
Output of the fit kernel: /kaggle/working/casmi26-r0-e1-ranker/ with ranker_v4b.pkl, ranker_v4b.json, TRAINING.md and
run.json (script, commit, command, kernel, inputs incl. the sha256 of fpnet_a.pt / fpnet_b.pt the rows were built with,
output sha256); r0/datasets.py assemble --only engine1 --ranker <that folder> takes it once ACCEPT.json passes
(accept_job.py).

Inputs (checked at run time; nothing else may be mounted): the competition (train.parquet), ahmedberatozer/casmi26-v2-pool,
our code dataset casmi26-r0-e1-train-code (kaggle_jobs/e1_nets: byte copies of the author's code, sha256 in SOURCES.json),
ahmedberatozer/casmi26-v4b-models (fe_D.pt and fe_v4/res only), ilkeryasin8/casmi26-r0-engine1 (our A / B), the RDKit
2026.03.3 metric wheel (the derivation family's self-test needs that build), and for the fit the simulation kernels.
Spectrum cache and split are rebuilt in each kernel with the author's 03_build_spec_cache.py / 04_make_split.py and
checked against the e1_nets references. Docker image: the chain's (manifest docker_image), so torch and LightGBM match
the inference environment.

    python solutions/fusion-v4n/kaggle_jobs/e1_ranker/build_job.py [--out data/r0/e1ranker/jobs]      # writes, pushes nothing
    # GPU (the main session pushes GPU kernels): kaggle kernels push -p data/r0/e1ranker/jobs/casmi26-r0-e1-sim-k<k>, k = 0..2
    # a killed session continues from its output: build_job.py --resume_from ilkeryasin8/casmi26-r0-e1-sim-k<k>  -> ...-k<k>-s2
    # then (CPU): kaggle kernels push -p data/r0/e1ranker/jobs/casmi26-r0-e1-ranker-fit
Local check of a generated kernel without data or GPU: CASMI_JOB_DRY=1 ... stops after the mount and code checks.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(SOL))
_spec = importlib.util.spec_from_file_location('e1nets_build_job', os.path.join(SOL, 'kaggle_jobs', 'e1_nets', 'build_job.py'))
E1 = sys.modules.get('e1nets_build_job') or importlib.util.module_from_spec(_spec)
if 'e1nets_build_job' not in sys.modules:
    sys.modules['e1nets_build_job'] = E1; _spec.loader.exec_module(E1)

USER = E1.USER
COMP = E1.COMP
POOL = E1.POOL
V4B = 'ahmedberatozer/casmi26-v4b-models'
ENGINE1 = f'{USER}/casmi26-r0-engine1'
WHEEL = 'metric/rdkit-2026-3-3-wheel'
DOCKER = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
POOL_FILES = ['train_structs.parquet', 'pool_meta.parquet', 'pool_fp.npy', 'pool_frag_off.npy', 'pool_frag_mass.npy',
              'fp_bits.npy', 'train_fp_sel.npy']
# our accepted nets (data/r0/e1nets/ACCEPT.json; pinned in manifest.r0b.json #6) and the author's fe_D (#8)
OUR_NETS = {'fpnet_a.pt': ('casmi26-v4b-models/fe_A.pt', 'b72f49ed0445b02f7ce2684912decfd9f377fab2a362f589064560e678f1d98f'),
            'fpnet_b.pt': ('casmi26-v4b-models/fe_B.pt', '5eaaa6557b91a34f5f09e0927361dbc4caf04c45be9a73f2cb656e4960884876')}
FE_D = ('fe_D.pt', '8ae5bee2c978f4f01ea7cfe29b514cd3e9112006ab51aa8b13f20e26e9365362')
V4B_MANIFEST_SHA = 'e64b960037769971e146a35932e29ed3f042de1716e4dbe281ebd84a7cfc3b6a'
NSHARD = 6
SEED = 21
SIM_KERNELS = 3                           # kernel k runs shards k and k + SIM_KERNELS
SIM_SLUG = 'casmi26-r0-e1-sim-k{}'
FIT_SLUG = 'casmi26-r0-e1-ranker-fit'
OUT_DIR = 'casmi26-r0-e1-ranker'
HARD_CAP_H = 11.3
SESSION_H = 12.0
FAMS_BUILD = 'ids,derivation,frag2,analog_struct,model_views,fragnet'
FAMS_FIT = 'derivation,frag2,analog_struct,model_views,fragnet'
FEAT_PROCS = 3                            # build_feats.py caps --procs at 3 itself
FIT_ARGS = ['--rounds', '500', '--lr', '0.03', '--seeds', '0,1,2,3', '--threads', '4']
PUBLIC_RANKER = dict(n_groups=11086, n_rows=1204705, n_features=160, queries=15701)   # README 2.3, ranker_v4b.json


def git_commit():
    try:
        c = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', os.path.relpath(HERE, REPO)], cwd=REPO,
                               capture_output=True, text=True).stdout.strip()
        return c + (' (e1_ranker files modified at build time)' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return None


def shards_of(k):
    return [s for s in range(NSHARD) if s % SIM_KERNELS == k]


# --------------------------------------------------------------------------------------------- shared kernel prelude
COMMON = r'''
import glob, hashlib, json, os, shutil, subprocess, sys, threading, time
T0 = time.time()
INPUT = os.environ.get('CASMI_JOB_INPUT', '/kaggle/input'); W = os.environ.get('CASMI_JOB_WORKING', '/kaggle/working')
TMP = os.environ.get('CASMI_JOB_TMP', '/kaggle/tmp/e1r')
DRY = os.environ.get('CASMI_JOB_DRY') == '1'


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


def run(cmd, cwd, logf=None, cap_s=None, check=True, env=None):
    log('run (cwd %s):' % cwd, ' '.join(cmd))
    lines = []; killed = [False]
    pr = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env or ENV)
    timer = None
    if cap_s:
        def _kill():
            killed[0] = True; pr.kill()
        timer = threading.Timer(max(1.0, cap_s), _kill); timer.start()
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


# ---- mounts: exactly the allowed datasets / kernels and the competition
for p in glob.glob(f'{INPUT}/**/*', recursive=True):
    if os.path.isfile(p):
        rel = os.path.relpath(p, INPUT)
        assert any(k in rel.split(os.sep) for k in ALLOWED_MOUNTS), f'unexpected input {rel}'
CODE = os.path.dirname(find(f'{CODE_SLUG}/SOURCES.json'))
for rel, want in CODE_FILES.items():
    got = sha256(os.path.join(CODE, rel))
    assert got == want['sha256'], f'code file {rel}: {got} != {want["sha256"]}'
A = os.path.join(CODE, AHMED_DIR)
log('code dataset', CODE, 'verified', len(CODE_FILES), 'files')
POOLD = os.path.dirname(find('casmi26-v2-pool/pool_fp.npy'))
TRAIN = find('train.parquet')
V4B = os.path.dirname(find('casmi26-v4b-models/MANIFEST.json'))
assert sha256(os.path.join(V4B, 'MANIFEST.json')) == V4B_MANIFEST_SHA, 'not the public v4b MANIFEST.json'
MAN = json.load(open(os.path.join(V4B, 'MANIFEST.json')))
inputs = {'train.parquet': dict(path=TRAIN, size=os.path.getsize(TRAIN))}
for f in POOL_FILES:
    inputs[f] = dict(path=os.path.join(POOLD, f), sha256=sha256(os.path.join(POOLD, f)))
res_bad = [r for r, h in MAN['files'].items() if r.startswith('code/fe_v4/res/') and sha256(os.path.join(V4B, r)) != h]
assert not res_bad, f'fe_v4/res differs from the v4b MANIFEST.json: {res_bad}'
log('inputs', json.dumps(inputs))
if DRY:
    raise SystemExit('dry run stopped after the mount and code checks')

# ---- RDKit 2026.03.3 (the derivation family's self-test and its priors need this build)
tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
whl = [w for w in glob.glob(f'{INPUT}/**/rdkit-2026.3.3-*.whl', recursive=True) if f'-{tag}-' in w]
assert whl, f'no RDKit 2026.03.3 wheel for {tag}'
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-500:])
ENV = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8', NUMBA_NUM_THREADS='2', OMP_NUM_THREADS='2',
           MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
rd = subprocess.run([sys.executable, '-c', 'import rdkit; print(rdkit.__version__)'], capture_output=True, text=True, env=ENV).stdout.strip()
assert rd == '2026.03.3', f'RDKit {rd}'
log('rdkit', rd, 'python', sys.version.split()[0])

# ---- the author's layout (README section 4): <R>/src/casmi + <R>/scripts (cache, split), <R>/data/train.parquet,
#      <R>/work/<pool tables, cache, split, nets>, <R>/work/analysis/{fe_v4, v1fe/code/casmi, engine_v6/code/casmi}
R = os.path.join(TMP, 'root'); shutil.rmtree(R, ignore_errors=True)
os.makedirs(os.path.join(R, 'src')); shutil.copytree(os.path.join(A, 'casmi'), os.path.join(R, 'src', 'casmi'))
shutil.copytree(os.path.join(A, 'scripts'), os.path.join(R, 'scripts'))
os.makedirs(os.path.join(R, 'data')); os.symlink(TRAIN, os.path.join(R, 'data', 'train.parquet'))
WORK = os.path.join(R, 'work'); AN = os.path.join(WORK, 'analysis'); os.makedirs(AN)
for f in POOL_FILES:
    os.symlink(os.path.join(POOLD, f), os.path.join(WORK, f))
shutil.copytree(os.path.join(A, 'fe_v4'), os.path.join(AN, 'fe_v4'))
assert not os.path.exists(os.path.join(AN, 'fe_v4', 'res'))
os.symlink(os.path.join(V4B, 'code', 'fe_v4', 'res'), os.path.join(AN, 'fe_v4', 'res'))
os.makedirs(os.path.join(AN, 'v1fe', 'code')); shutil.copytree(os.path.join(A, 'v1fe_code_casmi'), os.path.join(AN, 'v1fe', 'code', 'casmi'))
os.makedirs(os.path.join(AN, 'engine_v6', 'code')); shutil.copytree(os.path.join(A, 'engine_v6_casmi'), os.path.join(AN, 'engine_v6', 'code', 'casmi'))
t = time.time()
run([sys.executable, 'scripts/03_build_spec_cache.py'], R)
cache = {f: sha256(os.path.join(WORK, f)) for f in CACHE_SHA}
for f in ('spec_mz.npy', 'spec_it.npy', 'spec_off.npy'):
    assert cache[f] == CACHE_SHA[f], f'spectrum cache {f} differs from the reference build'
log('spectrum cache %.0f s' % (time.time() - t), cache)
rc, _, _ = run([sys.executable, 'scripts/04_make_split.py'], R, check=False)
split_a = frame_digest(os.path.join(WORK, 'split.parquet'))
assert split_a == SPLIT_A_SHA, f'split.parquet {split_a} != {SPLIT_A_SHA}'
log('04_make_split.py exit', rc, '(expected non-zero: it stops at its bit step); split.parquet verified')
'''

NETS_LAYOUT = r'''
# ---- nets at the paths simulate_v1ctx.py names: work/fpnet_a.pt, work/fpnet_b.pt, work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt
E1D = os.path.dirname(os.path.dirname(find('casmi26-r0-engine1/casmi26-v4b-models/fe_A.pt')))
nets = {}
for name, (rel, want) in OUR_NETS.items():
    p = os.path.join(E1D, rel); got = sha256(p)
    assert got == want, f'{rel}: {got} is not our accepted net {want}'
    os.symlink(p, os.path.join(WORK, name)); nets[name] = got
os.makedirs(os.path.join(AN, 'dreams_ft', 's2'))
fed = os.path.join(V4B, FE_D[0]); assert sha256(fed) == FE_D[1], 'fe_D.pt is not the public file'
os.symlink(fed, os.path.join(AN, 'dreams_ft', 's2', 'pilot_d1_step20k_ema.pt')); nets['fe_D.pt'] = FE_D[1]
log('nets', nets)
'''

SIM_BODY = r'''
import torch
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
assert gpu is not None, 'no CUDA device: simulate_v1ctx.py needs a GPU (T4)'
HOST = json.loads(os.environ.get('CASMI_JOB_HOST') or 'null')          # off Kaggle: where it ran (runpod_job.py sets it)
MAX_STRUCTS = int(os.environ.get('CASMI_JOB_MAX_STRUCTS') or 0)        # smoke only (--max_structs); the fit refuses such a run
SIMD = os.path.join(W, 'sim'); os.makedirs(os.path.join(SIMD, 'ctx'), exist_ok=True)
if RESUME_FROM:                               # the parts and done-lists of the killed first session
    prev = os.path.dirname(find(f'sim/rows_{SHARDS[0]}_done_sids.txt'))
    for p in glob.glob(os.path.join(prev, '**', '*'), recursive=True):
        if os.path.isfile(p) and not os.path.basename(p).startswith('run_'):     # the first session's record stays its own
            d = os.path.join(SIMD, os.path.relpath(p, prev)); os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copy(p, d)
    log('resumed from', prev, len(os.listdir(SIMD)), 'entries')
script = os.path.join(AN, 'fe_v4', 'simulate_v1ctx.py')
procs = {}
for s in SHARDS:
    cmd = [sys.executable, '-u', script, '--out', os.path.join(SIMD, 'rows'), '--ctx', os.path.join(SIMD, 'ctx'),
           '--shard', str(s), '--nshard', str(NSHARD), '--seed', str(SEED)] + (['--max_structs', str(MAX_STRUCTS)] if MAX_STRUCTS else [])
    procs[s] = dict(cmd=cmd, thread=None, result=None)
    def _go(s=s, cmd=cmd):
        procs[s]['t0'] = time.time()
        procs[s]['result'] = run(cmd, R, os.path.join(SIMD, f'log_{s}.txt'), cap_s=HARD_CAP_H * 3600 - (time.time() - T0), check=False)
        procs[s]['t1'] = time.time()
    th = threading.Thread(target=_go); th.start(); procs[s]['thread'] = th
    time.sleep(15)
for s in SHARDS:
    procs[s]['thread'].join()
status = {}
for s in SHARDS:
    rc, lines, killed = procs[s]['result']
    done = any(l.startswith(f'[sim1x] done shard {s}') for l in lines)
    merged = os.path.exists(os.path.join(SIMD, f'rows_{s}.npz')) and os.path.exists(os.path.join(SIMD, f'rows_{s}_meta.parquet'))
    status[s] = 'complete' if done and merged and rc == 0 else ('KILLED by the hard cap' if killed else f'FAILED (exit {rc})')
    log('shard', s, status[s])
outs = {os.path.relpath(p, SIMD): dict(sha256=sha256(p), size=os.path.getsize(p)) for p in sorted(glob.glob(os.path.join(SIMD, 'rows_*')))}
nq = {}
import pandas as pd
for s in SHARDS:
    f = os.path.join(SIMD, f'rows_{s}_meta.parquet')
    nq[s] = int(len(pd.read_parquet(f))) if os.path.exists(f) else None
code_sha = hashlib.sha256(json.dumps(CODE_FILES, sort_keys=True).encode()).hexdigest()
secs = {s: procs[s]['t1'] - procs[s]['t0'] for s in SHARDS}
for s in SHARDS:                              # one record per shard: its command, times, inputs and outputs with sha256
    files = [f for f in (f'rows_{s}.npz', f'rows_{s}_meta.parquet', f'rows_{s}_done_sids.txt') if os.path.exists(os.path.join(SIMD, f))]
    files += sorted(os.path.relpath(p, SIMD) for p in glob.glob(os.path.join(SIMD, 'ctx', f'ctx_s{s}_c*.pkl')))
    json.dump(dict(kernel=f'{USER}/{SLUG}', shard=s, nshard=NSHARD, seed=SEED, status=status[s], queries=nq[s], max_structs=MAX_STRUCTS,
                   started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(procs[s]['t0'])), seconds=secs[s],
                   sec_per_query=secs[s] / nq[s] if nq[s] else None, gpu=gpu, host=HOST, torch=torch.__version__,
                   python=sys.version.split()[0], command=procs[s]['cmd'], inputs=inputs, nets=nets, cache=cache, split_a=split_a,
                   code_files_sha256=code_sha, build_commit=BUILD_COMMIT,
                   outputs={f: dict(sha256=sha256(os.path.join(SIMD, f)), size=os.path.getsize(os.path.join(SIMD, f))) for f in files}),
              open(os.path.join(SIMD, f'shard_{s}_run.json'), 'w'), indent=1)
rec = dict(kernel=f'{USER}/{SLUG}', shards=SHARDS, nshard=NSHARD, seed=SEED, status=status, queries=nq, gpu=gpu, host=HOST,
           max_structs=MAX_STRUCTS, shard_seconds=secs, torch=torch.__version__, python=sys.version.split()[0], resume_from=RESUME_FROM,
           commands={s: procs[s]['cmd'] for s in SHARDS}, inputs=inputs, nets=nets, cache=cache, split_a=split_a, code_files_sha256=code_sha,
           build_commit=BUILD_COMMIT, outputs=outs, job_hours=(time.time() - T0) / 3600)
json.dump(rec, open(os.path.join(SIMD, f'run_{SLUG}.json'), 'w'), indent=1)
shutil.rmtree(R, ignore_errors=True)
log('done', status, nq)
if any(v != 'complete' for v in status.values()):
    raise SystemExit(f'shards not complete: {status} (push the -s2 kernel with --resume_from)')
'''

FIT_CTX = r'''
# ---- the six shards' merged rows and contexts, from the simulation kernels' outputs
SIMD = os.path.join(TMP, 'sim'); os.makedirs(os.path.join(SIMD, 'ctx'))
runs, shard_files = [], {}
for s in range(NSHARD):
    m = find(f'sim/rows_{s}_meta.parquet'); z = os.path.join(os.path.dirname(m), f'rows_{s}.npz')
    assert os.path.exists(z), f'shard {s}: merged rows missing'
    os.symlink(m, os.path.join(SIMD, f'rows_{s}_meta.parquet')); os.symlink(z, os.path.join(SIMD, f'rows_{s}.npz'))
    shard_files[s] = dict(meta=sha256(m), rows=sha256(z))
    ctx = sorted(glob.glob(os.path.join(os.path.dirname(m), 'ctx', f'ctx_s{s}_c*.pkl')))
    assert ctx, f'shard {s}: no contexts'
    for c in ctx:
        os.symlink(c, os.path.join(SIMD, 'ctx', os.path.basename(c)))
for p in sorted(glob.glob(f'{INPUT}/**/sim/run_casmi26-r0-e1-sim-*.json', recursive=True)):
    runs.append(json.load(open(p)))
nets_used = {}
covered = sorted(s for rj in runs for s in rj['shards'])
assert covered == list(range(NSHARD)), f'mounted simulation runs cover shards {covered}, need each of 0..{NSHARD - 1} once'
for rj in runs:
    assert all(v == 'complete' for v in rj['status'].values()), (rj['kernel'], rj['status'])
    assert not rj.get('max_structs'), (rj['kernel'], 'a smoke run (--max_structs)')
    for k, v in rj['nets'].items():
        assert nets_used.setdefault(k, v) == v, f'shards built with different {k}'
assert nets_used.get('fpnet_a.pt') == OUR_NETS['fpnet_a.pt'][1] and nets_used.get('fpnet_b.pt') == OUR_NETS['fpnet_b.pt'][1], nets_used
import pandas as pd
meta = pd.concat([pd.read_parquet(os.path.join(SIMD, f'rows_{s}_meta.parquet')) for s in range(NSHARD)])
log('simulated queries', len(meta), 'with truth', int(meta.has_truth.sum()), '(public run:', PUBLIC_RANKER['queries'], ')')
FE = os.path.join(TMP, 'feats')
ENVF = dict(ENV, FE_SIM=os.path.join(SIMD, 'rows'), FE_CTX=os.path.join(SIMD, 'ctx'), FE_FEATS=FE, OMP_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
young = min(time.time() - os.path.getmtime(c) for c in glob.glob(os.path.join(SIMD, 'ctx', '*.pkl')))
if young < 65:                                # build_feats.py skips contexts modified in the last 60 s (files being written)
    time.sleep(65 - young)
t = time.time()
run([sys.executable, '-u', os.path.join(AN, 'fe_v4', 'build_feats.py'), '--fams', FAMS_BUILD, '--procs', '3'], R, env=ENVF)
n_ctx = len(glob.glob(os.path.join(SIMD, 'ctx', '*.pkl')))
for fam in FAMS_BUILD.split(','):
    n_f = len(glob.glob(os.path.join(FE, fam, '*.npz')))
    assert n_f == n_ctx, f'family {fam}: features for {n_f} of {n_ctx} context files'
feat_h = (time.time() - t) / 3600
FEATS_REC = None
'''

FIT_FEATS = r'''
# ---- RunPod route (runpod_job.py fit): the pod's result.tar, extracted and mounted as the simulation kernel. It carries the rows,
#      done-lists, shard run records and the features build_feats.py wrote on the pod (features_run.json), not the contexts. Every
#      feature file is checked against features_run.json, every shard record against its sha256 there; nothing is rebuilt here.
FR = find(f'{FEATS_FROM}/features_run.json'); D = os.path.dirname(FR)
FEATS_REC = json.load(open(FR))
assert FEATS_REC['status'] == 'complete' and not FEATS_REC.get('smoke'), ('features_run.json', FEATS_REC.get('status'), FEATS_REC.get('smoke'))
assert FEATS_REC['fams'] == FAMS_BUILD.split(','), ('features built for', FEATS_REC['fams'])
assert FEATS_REC['nets']['fpnet_a.pt'] == OUR_NETS['fpnet_a.pt'][1] and FEATS_REC['nets']['fpnet_b.pt'] == OUR_NETS['fpnet_b.pt'][1], FEATS_REC['nets']
assert FEATS_REC['nets'].get('fe_D.pt') == FE_D[1], FEATS_REC['nets']
SRC = os.path.join(D, 'sim')
SIMD = os.path.join(TMP, 'sim'); os.makedirs(SIMD)
runs, shard_files, nets_used = [], {}, {}
for s in range(NSHARD):
    p = os.path.join(SRC, f'shard_{s}_run.json')
    assert os.path.exists(p), f'shard {s}: shard_{s}_run.json missing'
    assert sha256(p) == FEATS_REC['shard_runs'][str(s)]['sha256'], f'shard {s}: shard_{s}_run.json is not the one the features were built on'
    rj = json.load(open(p))
    assert rj['status'] == 'complete', (s, rj['status'])
    assert not rj.get('max_structs'), (s, 'a smoke run (--max_structs)')
    for k, v in rj['nets'].items():
        assert nets_used.setdefault(k, v) == v, f'shards built with different {k}'
    assert rj['nets'] == FEATS_REC['nets'], (s, 'shard built with other nets than the features record', rj['nets'])
    for f in (f'rows_{s}.npz', f'rows_{s}_meta.parquet'):
        assert os.path.exists(os.path.join(SRC, f)), f'shard {s}: {f} missing'
        assert sha256(os.path.join(SRC, f)) == rj['outputs'][f]['sha256'], f'shard {s}: {f} differs from shard_{s}_run.json'
        os.symlink(os.path.join(SRC, f), os.path.join(SIMD, f))
    shard_files[s] = dict(meta=rj['outputs'][f'rows_{s}_meta.parquet']['sha256'], rows=rj['outputs'][f'rows_{s}.npz']['sha256'],
                          run_json=FEATS_REC['shard_runs'][str(s)]['sha256'])
for p in sorted(glob.glob(f'{INPUT}/**/sim/run_casmi26-r0-e1-sim-*.json', recursive=True)):
    runs.append(json.load(open(p)))
covered = sorted(s for rj in runs for s in rj['shards'])
assert covered == list(range(NSHARD)), f'mounted simulation runs cover shards {covered}, need each of 0..{NSHARD - 1} once'
for rj in runs:
    assert all(v == 'complete' for v in rj['status'].values()), (rj['kernel'], rj['status'])
    assert not rj.get('max_structs'), (rj['kernel'], 'a smoke run (--max_structs)')
    assert rj['nets'] == nets_used, (rj['kernel'], 'run record nets differ from the shard records')
assert nets_used.get('fpnet_a.pt') == OUR_NETS['fpnet_a.pt'][1] and nets_used.get('fpnet_b.pt') == OUR_NETS['fpnet_b.pt'][1], nets_used
FE = os.path.join(D, 'feats')
want = {f'feats/{fam}/' + os.path.basename(c)[:-4] + '.npz' for c in FEATS_REC['contexts'] for fam in FEATS_REC['fams']}
assert set(FEATS_REC['features']) == want, f'features_run.json: {len(FEATS_REC["features"])} feature files for {len(want)} (context, family) pairs'
assert sorted({int(os.path.basename(c)[5:].split('_')[0]) for c in FEATS_REC['contexts']}) == list(range(NSHARD)), 'contexts missing for some shard'
got = {os.path.relpath(p, D) for p in glob.glob(os.path.join(FE, '**', '*'), recursive=True) if os.path.isfile(p)}
assert got == want, f'feature folder: {len(got - want)} unexpected, {len(want - got)} missing files'
bad = [r for r, h in FEATS_REC['features'].items() if sha256(os.path.join(D, r)) != h['sha256']]
assert not bad, f'{len(bad)} feature files differ from features_run.json: {bad[:5]}'
log('features from', D, ':', len(want), 'files sha256-verified against features_run.json (', len(FEATS_REC['contexts']), 'contexts )')
import pandas as pd
meta = pd.concat([pd.read_parquet(os.path.join(SIMD, f'rows_{s}_meta.parquet')) for s in range(NSHARD)])
log('simulated queries', len(meta), 'with truth', int(meta.has_truth.sum()), '(public run:', PUBLIC_RANKER['queries'], ')')
ENVF = dict(ENV, FE_SIM=os.path.join(SIMD, 'rows'), FE_FEATS=FE, OMP_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
feat_h = FEATS_REC['seconds'] / 3600
'''

FIT_TRAIN = r'''
OUT = os.path.join(W, OUT_DIR); shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
only = open(os.path.join(AN, 'fe_v4', 'v4b_only.txt')).read().strip()
cmd = [sys.executable, '-u', os.path.join(AN, 'fe_v4', 'train_v4_ranker.py'), '--no_lock', '--fams', FAMS_FIT, '--only', only] + FIT_ARGS + [
       '--out', os.path.join(OUT, 'ranker_v4b.pkl')]
t = time.time()
rc, lines, _ = run(cmd, R, os.path.join(OUT, 'fit.log'), env=dict(ENVF, OMP_NUM_THREADS=str(FIT_THREADS)))
fit_h = (time.time() - t) / 3600
ours = json.load(open(os.path.join(OUT, 'ranker_v4b.json')))
pub = json.load(open(os.path.join(AN, 'fe_v4', 'ranker_v4b.json')))
assert ours['features'] == pub['features'], 'feature names differ from the published ranker_v4b.json'
import pickle
rk = pickle.load(open(os.path.join(OUT, 'ranker_v4b.pkl'), 'rb'))
assert list(rk['features']) == pub['features'] and len(rk['boosters']) == 4
out = dict(file='ranker_v4b.pkl', sha256=sha256(os.path.join(OUT, 'ranker_v4b.pkl')), size=os.path.getsize(os.path.join(OUT, 'ranker_v4b.pkl')))
FH = (FEATS_REC or {}).get('host') or {}
feats_where = (f"build_feats.py on the pod {FH.get('pod_id')} ({FH.get('provider')}, {FH.get('gpu')}, {FH.get('vcpu')} vCPU), {FEATS_REC['seconds'] / 3600:.2f} h"
               if FEATS_REC else 'build_feats.py in this job')
command = (LAUNCH + (f'; on the pod: {FEATS_REC["command"]}; in the fit job: ' if FEATS_REC else f'; in the fit job: build_feats.py --fams {FAMS_BUILD} --procs 3; ')
           + ' '.join(c if c != only else '"$(cat fe_v4/v4b_only.txt)"' for c in cmd[2:]))
HOST = json.loads(os.environ.get('CASMI_JOB_HOST') or 'null')
def _sim_where(r_):
    h = r_.get('host')
    return (f"six shards on one {r_['gpu']} on {h.get('provider')} (pod {h.get('pod_id')}, image {h.get('image')})" if h else
            f"shards {r_['shards']} on one {r_['gpu']} (Kaggle kernel {r_['kernel']})")
deviations = [f'simulation: {_sim_where(r_)} (the author: six on one RTX 5090 laptop GPU)' for r_ in runs]
deviations += [f'simulation environment: torch {r_.get("torch")}, python {r_.get("python")} (not the chain image)' for r_ in runs if r_.get('host')]
if FEATS_REC:
    deviations.append(f'features: {feats_where} (the author: on the simulation machine)')
deviations.append(f'fit: --threads {FIT_THREADS} (the author: 12)' + (f" on {HOST.get('machine')}" if HOST else ''))
rec = dict(status='complete', script='solutions/fusion-v4n/kaggle_jobs/e1_ranker/build_job.py', commit=BUILD_COMMIT, command=command,
           kernel=f'{USER}/{SLUG}', recipe='ahmedberatozer/casmi26-training-code README 2.3 (simulate_v1ctx.py seed 21 x 6 shards -> build_feats.py -> train_v4_ranker.py)',
           deviations=deviations, host=HOST,
           inputs=dict(nets_used, shards=shard_files, sim_runs=[dict(kernel=r_['kernel'], status=r_['status'], queries=r_['queries'], gpu=r_['gpu'],
                                                                     host=r_.get('host'), job_hours=r_.get('job_hours')) for r_ in runs],
                       cache=cache, split_a=split_a, pool=inputs,
                       features=(dict(record='features_run.json', sha256=sha256(FR), host=FEATS_REC.get('host'), kernel=FEATS_REC.get('kernel'),
                                      command=FEATS_REC.get('command'), seconds=FEATS_REC.get('seconds'), files=len(FEATS_REC['features']),
                                      contexts=len(FEATS_REC['contexts'])) if FEATS_REC else None)),
           n_groups=ours['n_groups'], n_rows=ours['n_rows'], public=PUBLIC_RANKER, queries=int(len(meta)), feature_hours=feat_h, fit_hours=fit_h,
           output=out, top_gain=ours.get('top_gain', [])[:15])
json.dump(rec, open(os.path.join(OUT, 'run.json'), 'w'), indent=1)
md = f"""# {OUT_DIR}: `ranker_v4b.pkl` retrained by us with the author's published pipeline on our FPNets (r0b #9)

Status: **complete**. Replaces: casmi26-v4b-models/ranker_v4b.pkl (audit row #9).
Recipe: ahmedberatozer/casmi26-training-code README 2.3, unchanged scripts: fe_v4/simulate_v1ctx.py (seed {SEED}, {NSHARD} shards, folds
np/nplib/syn/plusk, regimes c1/c2/c3): {'; '.join(_sim_where(r_) for r_ in runs)}; fe_v4/build_feats.py --fams {FAMS_BUILD} ({feats_where});
fe_v4/train_v4_ranker.py{(' on ' + HOST.get('machine', '?')) if HOST else (' in Kaggle kernel ' + USER + '/' + SLUG)}. Deviations: {'; '.join(rec['deviations'])}.
Nets the rows were built with: fpnet_a.pt `{nets_used['fpnet_a.pt']}`, fpnet_b.pt `{nets_used['fpnet_b.pt']}` (ours, ilkeryasin8/casmi26-r0-engine1),
fe_D.pt `{nets_used.get('fe_D.pt')}` (ahmedberatozer/casmi26-v4b-models). Data: competition train.parquet and the v2 pool only; no NIST data.
Rows: {ours['n_groups']:,} groups with a truth of {len(meta):,} queries, {ours['n_rows']:,} rows (public: {PUBLIC_RANKER['n_groups']:,} of
{PUBLIC_RANKER['queries']:,}, {PUBLIC_RANKER['n_rows']:,}). Feature build {feat_h:.2f} h, fit {fit_h:.2f} h.
Output: `ranker_v4b.pkl` sha256 `{out['sha256']}`. Acceptance: kaggle_jobs/e1_ranker/accept_job.py (separate paired test).
Generated by solutions/fusion-v4n/kaggle_jobs/e1_ranker/build_job.py at {BUILD_COMMIT}.

## Fit command
```
{command}
```
"""
open(os.path.join(OUT, 'TRAINING.md'), 'w').write(md)
shutil.rmtree(R, ignore_errors=True)
if not FEATS_REC:                              # the pod's features are an input here, never deleted
    shutil.rmtree(FE, ignore_errors=True)
log('done', out)
'''


FEATS_BODY = r"""
# ---- RunPod route only (runpod_job.py): build_feats.py on the pod over its own six shards, so the 14 GB of contexts never leave
#      the pod; the rows, done-lists and run records stay where the sim step wrote them (W/sim), the features go to W/feats
SIMD = os.path.join(W, 'sim'); CTXD = os.path.join(SIMD, 'ctx')
SMOKE_OK = os.environ.get('CASMI_JOB_SMOKE_OK') == '1'                # the pod's smoke pass only; never for the real run
shard_runs = {}
for s in range(NSHARD):
    p = os.path.join(SIMD, f'shard_{s}_run.json'); rj = json.load(open(p))
    assert rj['status'] == 'complete', (s, rj['status'])
    assert SMOKE_OK or not rj.get('max_structs'), (s, 'a smoke run (--max_structs)')
    shard_runs[s] = dict(file=os.path.basename(p), sha256=sha256(p), queries=rj['queries'], nets=rj['nets'])
    assert rj['nets'] == nets, (s, 'shard built with other nets', rj['nets'], nets)
ctx = sorted(glob.glob(os.path.join(CTXD, 'ctx_s*_c*.pkl')))
assert sorted({int(os.path.basename(c)[5:].split('_')[0]) for c in ctx}) == list(range(NSHARD)), 'contexts missing for some shard'
FE = os.path.join(W, 'feats'); shutil.rmtree(FE, ignore_errors=True)
ENVF = dict(ENV, FE_SIM=os.path.join(SIMD, 'rows'), FE_CTX=CTXD, FE_FEATS=FE, OMP_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
young = min(time.time() - os.path.getmtime(c) for c in ctx)
if young < 65:                                # build_feats.py skips contexts modified in the last 60 s (files being written)
    log('waiting %.0f s for the freshness window' % (65 - young)); time.sleep(65 - young)
cmd = [sys.executable, '-u', os.path.join(AN, 'fe_v4', 'build_feats.py'), '--fams', FAMS_BUILD, '--procs', str(FEAT_PROCS)]
t0 = time.time()
run(cmd, R, os.path.join(W, 'feats.log'), env=ENVF)
secs = time.time() - t0
missing = {fam: [os.path.basename(c) for c in ctx if not os.path.exists(os.path.join(FE, fam, os.path.basename(c)[:-4] + '.npz'))]
           for fam in FAMS_BUILD.split(',')}
assert not any(missing.values()), f'features missing: { {k: len(v) for k, v in missing.items()} } of {len(ctx)} context files'
extra = [p for p in glob.glob(os.path.join(FE, '**', '*'), recursive=True) if os.path.isfile(p) and not p.endswith('.npz')]
assert not extra, f'unexpected files in the feature folder: {extra}'
rd_ = lambda p: dict(sha256=sha256(p), size=os.path.getsize(p))
HOST = json.loads(os.environ.get('CASMI_JOB_HOST') or 'null')
rec = dict(status='complete', kernel=f'{USER}/{SLUG}', script='solutions/fusion-v4n/kaggle_jobs/e1_ranker/build_job.py (feats)',
           build_commit=BUILD_COMMIT, command=' '.join(cmd[2:]), fams=FAMS_BUILD.split(','), procs=FEAT_PROCS, smoke=SMOKE_OK,
           env={k: ENVF[k] for k in ('OMP_NUM_THREADS', 'NUMBA_NUM_THREADS')}, host=HOST, python=sys.version.split()[0],
           rdkit=rd, seconds=secs, nets=nets, cache=cache, split_a=split_a, inputs=inputs,
           code_files_sha256=hashlib.sha256(json.dumps(CODE_FILES, sort_keys=True).encode()).hexdigest(), shard_runs=shard_runs,
           contexts={os.path.relpath(c, W): rd_(c) for c in ctx},
           features={os.path.relpath(p, W): rd_(p) for p in sorted(glob.glob(os.path.join(FE, '*', '*.npz')))})
json.dump(rec, open(os.path.join(W, 'features_run.json'), 'w'), indent=1)
shutil.rmtree(R, ignore_errors=True)
log('done: features for', len(ctx), 'context files x', len(rec['fams']), 'families in %.0f s' % secs)
"""


KAGGLE_LAUNCH = ('python solutions/fusion-v4n/kaggle_jobs/e1_ranker/build_job.py && kaggle kernels push -p data/r0/e1ranker/jobs/<sim k0..k2> '
                 'then -p data/r0/e1ranker/jobs/' + FIT_SLUG)


def consts(kind, code_files, user, slug, build_commit, shards=None, resume_from=None, sim_sources=(), fit_threads=4, launch=KAGGLE_LAUNCH,
           feats_from=None):
    allowed = [COMP, 'casmi26-v2-pool', E1.CODE_SLUG, 'casmi26-v4b-models', 'casmi26-r0-engine1', 'rdkit-2026-3-3-wheel']
    if kind == 'sim' and resume_from:
        allowed.append(resume_from.split('/')[1])
    if kind == 'fit':
        allowed += [s.split('/')[1] for s in sim_sources]
    c = dict(USER=user, SLUG=slug, CODE_SLUG=E1.CODE_SLUG, AHMED_DIR=E1.AHMED_DIR, CODE_FILES=code_files, CACHE_SHA=E1.CACHE_SHA,
             SPLIT_A_SHA=E1.SPLIT_A_SHA, POOL_FILES=POOL_FILES, V4B_MANIFEST_SHA=V4B_MANIFEST_SHA, OUR_NETS=OUR_NETS, FE_D=FE_D,
             NSHARD=NSHARD, SEED=SEED, HARD_CAP_H=HARD_CAP_H, BUILD_COMMIT=build_commit, ALLOWED_MOUNTS=allowed)
    if kind == 'sim':
        c.update(SHARDS=list(shards), RESUME_FROM=resume_from)
    elif kind == 'feats':
        c.update(FAMS_BUILD=FAMS_BUILD, FEAT_PROCS=FEAT_PROCS)
    else:
        c.update(FAMS_BUILD=FAMS_BUILD, FAMS_FIT=FAMS_FIT, FIT_ARGS=FIT_ARGS[:-1] + [str(fit_threads)], FIT_THREADS=fit_threads, OUT_DIR=OUT_DIR,
                 PUBLIC_RANKER=PUBLIC_RANKER, LAUNCH=launch, FEATS_FROM=feats_from)
    return c


def kernel_text(kind, code_files, user, slug, build_commit, **kw):
    hdr = {'sim': f"r0b ranker #9, step 1: the author's simulate_v1ctx.py (seed {SEED}) for shards {list(kw.get('shards') or [])} of {NSHARD} on our FPNets A/B, GPU",
           'fit': ("r0b ranker #9, step 3: the author's train_v4_ranker.py on the rows and features the RunPod pod built (result.tar), CPU"
                   if kw.get('feats_from') else "r0b ranker #9, steps 2-3: the author's build_feats.py and train_v4_ranker.py on the six simulated shards, CPU"),
           'feats': "r0b ranker #9, step 2 on the RunPod pod: the author's build_feats.py over the six shards' contexts, CPU"}[kind]
    hdr += '. Generated by solutions/fusion-v4n/kaggle_jobs/e1_ranker/build_job.py, do not edit.'
    c = consts(kind, code_files, user, slug, build_commit, **kw)
    fit_body = (FIT_FEATS if kw.get('feats_from') else FIT_CTX) + FIT_TRAIN
    body = COMMON + NETS_LAYOUT + {'sim': SIM_BODY, 'fit': fit_body, 'feats': FEATS_BODY}[kind]
    return '\n'.join([f'"""{hdr}"""'] + [f'{k} = {v!r}' for k, v in c.items()] + [body])


def write_kernel(out, slug, text, user, gpu, datasets, kernel_sources=()):
    kd = os.path.join(out, slug)
    os.makedirs(kd, exist_ok=True)
    open(os.path.join(kd, f'{slug}.py'), 'w').write(text)
    meta = dict(id=f'{user}/{slug}', title=slug, code_file=f'{slug}.py', language='python', kernel_type='script', is_private=True,
                enable_gpu=gpu, enable_tpu=False, enable_internet=False, dataset_sources=list(datasets), competition_sources=[COMP],
                kernel_sources=list(kernel_sources), model_sources=[], docker_image=DOCKER)
    if gpu:
        meta['machine_shape'] = 'NvidiaTeslaT4'
    json.dump(meta, open(os.path.join(kd, 'kernel-metadata.json'), 'w'), indent=1)
    return kd


def datasets(user):
    return [POOL, f'{user}/{E1.CODE_SLUG}', V4B, f'{user}/casmi26-r0-engine1', WHEEL]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=os.path.join(REPO, 'data', 'r0', 'e1ranker', 'jobs'))
    ap.add_argument('--user', default=USER)
    ap.add_argument('--resume_from', default=None, help='ilkeryasin8/casmi26-r0-e1-sim-k<k>: write only its -s2 continuation')
    ap.add_argument('--sim_sources', default='', help='fit: comma list of the simulation kernels to mount (default k0..k2; '
                                                      'name a -s2 kernel instead of its first session when one was needed)')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    _, files = E1.write_code_dataset(a.out, a.user)       # the e1_nets code dataset, as uploaded (verified by sha256 in the kernel)
    commit = git_commit()
    assert HARD_CAP_H + 0.4 < SESSION_H
    if a.resume_from:
        k = int(a.resume_from.rsplit('-k', 1)[1].split('-')[0])
        slug = SIM_SLUG.format(k) + '-s2'
        print('wrote', write_kernel(a.out, slug, kernel_text('sim', files, a.user, slug, commit, shards=shards_of(k), resume_from=a.resume_from),
                                    a.user, True, datasets(a.user), [a.resume_from]))
        return
    for k in range(SIM_KERNELS):
        slug = SIM_SLUG.format(k)
        print('wrote', write_kernel(a.out, slug, kernel_text('sim', files, a.user, slug, commit, shards=shards_of(k)), a.user, True, datasets(a.user)))
    sims = [s for s in a.sim_sources.split(',') if s] or [f'{a.user}/{SIM_SLUG.format(k)}' for k in range(SIM_KERNELS)]
    print('wrote', write_kernel(a.out, FIT_SLUG, kernel_text('fit', files, a.user, FIT_SLUG, commit, sim_sources=sims), a.user, False,
                                datasets(a.user), sims))


if __name__ == '__main__':
    main()
