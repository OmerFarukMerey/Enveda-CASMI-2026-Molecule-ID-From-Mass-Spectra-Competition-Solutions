"""Write the private cache dataset folder and the two private T4 kernels that retrain engine 2's networks (pair R) with cubres' published trainers.

Pair R = fp_single_s2.pt (train_fp3.py) and fp_merged_m1.pt (train_fp4.py), trained with the published validation
hold-out (all enveda-np-examples structures + 2,500 seeded NP-library structures) baked into the cache's spec.npz
(is_val), as the public casmi26-fp-models-v2 networks were (scratch/r0/e2-design.md 4.1, 5.2). Published recipe:
batch 256, lr 2e-4, K 63, lam 1.0, d 512, 6 layers, val every 2,000 steps, augmentation on; S2 seed 202, 24,000 steps,
300 min cap; M1 seed 404, merge_p 0.60, 30,000 steps (decision; published 50,000), 420 min cap. The trainers keep the
best checkpoint by their own validation metric (sampled hard-negative top-1).

What this writes (nothing is pushed or uploaded):
  <out>/casmi26-r0-e2-legacy-cache/   the cache (hard links), flat as the historical prvsiyan/casmi26-spec-fp + casmi26-pool
                                      mounts (spec.npz, split.pkl, fp_bits.npy, fp_meta.pkl, pool_fp.npy packed,
                                      pool_mass.npy, pool_meta.pkl) + BUILD.json + dataset-metadata.json (isPrivate).
  <out>/casmi26-r0-e2-train-s2/, <out>/casmi26-r0-e2-train-m1/
                                      one self-contained script kernel each + kernel-metadata.json: private, T4,
                                      internet off, the cache dataset as the ONLY input (no competition data needed).
Each kernel embeds (zlib+base64, sha256-pinned) the vendored train_fp3.py / train_fp4.py / fpmodel.py, LICENSE-SOURCE and
NOTICE, our nets_launch.py (seeds before model init) and nets_export.py, and the runtime loader pv_fp.py. At run time it
checks that only the cache is mounted and that every cache file matches the sha256 recorded here, runs
  PYTHONHASHSEED=<seed> python -u nets_launch.py --trainer <t> --seed <seed> -- --spec <D>/spec.npz --fpdir <D> --pooldir <D> <args> --out ...
(a hard kill at max_minutes + 45 min backs up the trainer's own cap; total stays far below the 12 h session), exports the
selected checkpoint as {model, nbits=6930, d=512, layers=6, step}, loads it with pv_fp.load_fp_models, and writes
/kaggle/working/<net dataset>/ with the .pt, train.log, TRAINING.md (command, selection, sha256 of code, inputs, output),
code/ and dataset-metadata.json (isPrivate).

    python solutions/fusion-v4n/kaggle_jobs/e2_nets/build_job.py [--cache data/r0/eng2/cache] [--out data/r0/eng2/jobs]
Local smoke of a generated script: CASMI_JOB_INPUT, CASMI_JOB_WORKING and
CASMI_JOB_SMOKE='{"device": "cpu", "steps": 6, "bs": 16, "val_every": 3, "warm": 2, "max_minutes": 5}'.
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
ENG2 = os.path.join(SOL, 'r0', 'eng2')
USER = 'ilkeryasin8'
CACHE_SLUG = 'casmi26-r0-e2-legacy-cache'
CACHE_FLAT = {'spec.npz': 'ds/spec.npz', 'split.pkl': 'ds/split.pkl', 'fp_bits.npy': 'up_train/fp_bits.npy',
              'fp_meta.pkl': 'up_train/fp_meta.pkl', 'pool_fp.npy': 'pool_fp.npy', 'pool_mass.npy': 'pool_mass.npy',
              'pool_meta.pkl': 'pool_meta.pkl'}
COMMON = ['--bs', '256', '--lr', '2e-4', '--K', '63', '--lam', '1.0', '--d', '512', '--layers', '6', '--val_every', '2000']
NETS = {
    's2': dict(trainer='train_fp3.py', seed=202, file='fp_single_s2.pt', kernel='casmi26-r0-e2-train-s2', dataset='casmi26-r0-e2-net-s2',
               args=['--steps', '24000'] + COMMON + ['--max_minutes', '300']),
    'm1': dict(trainer='train_fp4.py', seed=404, file='fp_merged_m1.pt', kernel='casmi26-r0-e2-train-m1', dataset='casmi26-r0-e2-net-m1',
               args=['--steps', '30000'] + COMMON + ['--merge_p', '0.60', '--max_minutes', '420']),
}
KILL_MARGIN_MIN = 45
SESSION_H = 12.0


def pv_fp_source():
    frozen = os.path.join(ENG2, 'frozen', 'pv_fp.py')
    return frozen if os.path.exists(frozen) else os.path.join(SOL, 'nb', 'embed', 'eng', 'pv_fp.py')


def embed_map(trainer):
    src = os.path.join(ENG2, 'legacy', 'checkpoint_lineage', 'original_sources')
    return {f'legacy/{trainer}': os.path.join(src, trainer), 'legacy/fpmodel.py': os.path.join(src, 'fpmodel.py'),
            'legacy/LICENSE-SOURCE': os.path.join(ENG2, 'legacy', 'LICENSE-SOURCE'), 'legacy/NOTICE': os.path.join(ENG2, 'legacy', 'NOTICE'),
            'nets_launch.py': os.path.join(ENG2, 'nets_launch.py'), 'nets_export.py': os.path.join(ENG2, 'nets_export.py'),
            'pv_fp.py': pv_fp_source()}


def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()


BODY = r'''
import base64, glob, hashlib, json, os, shutil, subprocess, sys, time, zlib
T0 = time.time()
INPUT = os.environ.get('CASMI_JOB_INPUT', '/kaggle/input'); W = os.environ.get('CASMI_JOB_WORKING', '/kaggle/working')
SMOKE = json.loads(os.environ.get('CASMI_JOB_SMOKE', 'null') or 'null')
OURS = os.path.join(W, 'ours'); OUT = os.path.join(W, NET['dataset']); RUN = os.path.join(W, 'run')


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()


for rel, b in EMBED.items():
    p = os.path.join(OURS, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'wb').write(zlib.decompress(base64.b64decode(b)))
    assert sha256(p) == CODE_SHA[rel], f'embedded file changed: {rel}'
sys.path.insert(0, OURS)
import nets_export
log('mounts:', nets_export.check_mounts(INPUT, [CACHE_SLUG]))
hits = sorted(glob.glob(f'{INPUT}/**/spec.npz', recursive=True), key=len)
assert hits and CACHE_SLUG in hits[0].split(os.sep), hits
D = os.path.dirname(hits[0])
for f, want in CACHE_SHA.items():
    got = sha256(os.path.join(D, f))
    assert got == want, f'cache file {f}: sha256 {got} != {want} (BUILD.json of the cache this job was built for)'
log('cache', D, 'verified', len(CACHE_SHA), 'files')
for d in (OUT, RUN):
    shutil.rmtree(d, ignore_errors=True)
os.makedirs(OUT); os.makedirs(RUN)

import numpy as np
import torch
dev = (SMOKE or {}).get('device', 'cuda')
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
log('torch', torch.__version__, 'gpu', gpu)
if dev == 'cuda':
    assert gpu is not None, 'no CUDA device: attach a GPU (T4)'

args = list(NET['args'])
for k in ('steps', 'bs', 'val_every', 'warm', 'max_minutes'):
    if SMOKE and k in SMOKE:
        if f'--{k}' in args:
            args[args.index(f'--{k}') + 1] = str(SMOKE[k])
        else:
            args += [f'--{k}', str(SMOKE[k])]
max_min = float(args[args.index('--max_minutes') + 1])
ck_run = os.path.join(RUN, 'fp_model.pt')
cmd = [sys.executable, '-u', os.path.join(OURS, 'nets_launch.py'), '--trainer', NET['trainer'], '--seed', str(NET['seed']),
       '--sources', os.path.join(OURS, 'legacy')] + (['--cpu'] if dev == 'cpu' else []) + \
      ['--', '--spec', os.path.join(D, 'spec.npz'), '--fpdir', D, '--pooldir', D] + args + ['--seed', str(NET['seed']), '--out', ck_run]
env = dict(os.environ, PYTHONHASHSEED=str(NET['seed']), PYTHONUNBUFFERED='1')
log('run: PYTHONHASHSEED=%d %s' % (NET['seed'], ' '.join(cmd)))
lines = []; killed = False; t_train = time.time()
with open(os.path.join(OUT, 'train.log'), 'w') as lf:
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    import threading
    def _kill():
        global killed
        killed = True; pr.kill()
    timer = threading.Timer((max_min + KILL_MARGIN_MIN) * 60, _kill); timer.start()
    for line in pr.stdout:
        sys.stdout.write(line); lf.write(line); lines.append(line.rstrip('\n'))
    rc = pr.wait(); timer.cancel()
train_h = (time.time() - t_train) / 3600
log('trainer exit code', rc, 'killed by the hard cap' if killed else '', f'{train_h:.2f} h')
info = nets_export.parse_log(lines)

# ---- export the selected checkpoint in the runtime layout, then load it with the runtime loader
ok = os.path.exists(ck_run)
check, out_sha = {}, None
if ok:
    expect = (SMOKE or {}).get('layout', nets_export.LAYOUT)
    meta = nets_export.export_checkpoint(ck_run, os.path.join(OUT, NET['file']), expect=expect)
    out_sha = sha256(os.path.join(OUT, NET['file']))
    z = np.load(os.path.join(D, 'spec.npz'))
    import pv_fp
    va = np.where(z['is_val'])[0][:4]
    sp = []
    for i in va:
        a, b = int(z['off'][i]), int(z['off'][i + 1])
        sp.append((z['mz'][a:b], z['it'][a:b], float(z['prec'][i]), pv_fp.ADDUCT_LIST[int(z['ad'][i])],
                   pv_fp.INSTR_LIST[int(z['ins'][i])], float(z['ce'][i]) if z['ce'][i] >= 0 else 25.0, float(z['mode'][i])))
    check = nets_export.runtime_check(pv_fp, [os.path.join(OUT, NET['file'])], sp, 'cpu')
    want = (1, 0) if 'merged' not in NET['file'] else (0, 1)
    assert (check['n_single'], check['n_merged']) == want, check
    log('export', meta, 'runtime check', check)
shutil.copytree(OURS, os.path.join(OUT, 'code'), ignore=shutil.ignore_patterns('__pycache__'))
status = ('complete' if info['finished'] and not killed else 'KILLED BY THE HARD CAP (best checkpoint so far exported)' if killed
          else f'TRAINER FAILED (exit code {rc})') if ok else f'NO CHECKPOINT (exit code {rc})'
if ok and info['time_cap']:
    status += '; stopped by the trainer time cap (--max_minutes)'
vt = '\n'.join(f"| {v['step']} | {v['bce']:.4f} | {v['top1']:.3f} | {'best' if v['best'] else ''} |" for v in info['val'])
speed = [l for l in lines if ' spec/s' in l]
md = f"""# {NET['dataset']}: engine-2 network `{NET['file']}` retrained with the published legacy trainer (pair R)

Status: **{status}**. Smoke run: {bool(SMOKE)}.

`{NET['file']}`: FPNet (fpmodel.py, d 512, 6 layers, 8 heads, 6,930 bits = fp_bits.npy sha256 a61e372f...), trained by cubres'
published `{NET['trainer']}` (github.com/cubres/enveda-casmi-2026 @ {UPSTREAM_COMMIT[:7]}, reproduction/legacy-v2/checkpoint_lineage/
original_sources, Apache-2.0, LICENSE-SOURCE and NOTICE in code/legacy/), unchanged, launched by our nets_launch.py, which seeds
Python/NumPy/Torch with {NET['seed']} before the model is built (the trainer seeds only after init). Validation hold-out: the
cache's is_val (all enveda-np-examples structures + 2,500 NP-library structures, default_rng(0)), as the public
casmi26-fp-models-v2 networks. Checkpoint selection: the trainer's best validation hardneg-top1.
Layout: {{model, nbits, d, layers, step}} (optimizer dropped); loads with pv_fp.load_fp_models (checked in this kernel: {json.dumps(check)}).
Generated by solutions/fusion-v4n/kaggle_jobs/e2_nets/build_job.py.

## Command
```
PYTHONHASHSEED={NET['seed']} {' '.join(cmd)}
```
GPU: {gpu}; torch {torch.__version__}; numpy {np.__version__}; python {sys.version.split()[0]}; training wall {train_h:.2f} h; job wall {(time.time() - T0) / 3600:.2f} h.

## Selection (trainer validation, 2,048 sampled validation spectra, top-1 among 64)
Selected step: **{info['selected_step']}**, hardneg-top1 {info['best_top1']}; validations {info['n_val']}; time cap hit: {info['time_cap']};
non-finite skips: {info['nonfinite_skips']}.

| step | val bce | hardneg-top1 | |
|---|---|---|---|
{vt}

## sha256
| file | sha256 |
|---|---|
""" + ''.join(f'| input {k} | `{v}` |\n' for k, v in CACHE_SHA.items()) + ''.join(f'| code {k} | `{v}` |\n' for k, v in CODE_SHA.items()) + \
    (f"| output {NET['file']} | `{out_sha}` |\n" if out_sha else '') + f"""
## Throughput (last lines)
```
{chr(10).join(speed[-3:])}
```

## Log tail (full log: train.log)
```
{chr(10).join(lines[-30:])}
```
"""
open(os.path.join(OUT, 'TRAINING.md'), 'w').write(md)
json.dump(dict(title=NET['dataset'], id=f"{USER}/{NET['dataset']}", isPrivate=True, licenses=[dict(name='other')],
               subtitle=f"Engine-2 {NET['file']} retrained with the published legacy trainer (R0 pair R)",
               description=f"{NET['file']}: cubres legacy-v2 {NET['trainer']} (Apache-2.0) on our legacy cache {USER}/{CACHE_SLUG}. "
                           'Command, selection, sha256 of code, inputs and output: TRAINING.md; code: code/.'),
          open(os.path.join(OUT, 'dataset-metadata.json'), 'w'), indent=1)
shutil.rmtree(RUN, ignore_errors=True); shutil.rmtree(OURS, ignore_errors=True)
log('done', status, sorted(os.listdir(OUT)))
if not (ok and rc == 0 and not killed):
    raise SystemExit(f'training failed or incomplete: {status}')
'''


def write_dataset(cache, out, user):
    build = json.load(open(os.path.join(cache, 'BUILD.json')))
    d = os.path.join(out, CACHE_SLUG)
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d)
    for flat, rel in CACHE_FLAT.items():
        os.link(os.path.join(cache, rel), os.path.join(d, flat))
    shutil.copy(os.path.join(cache, 'BUILD.json'), os.path.join(d, 'BUILD.json'))
    shas = {flat: build['outputs'][rel]['sha256'] for flat, rel in CACHE_FLAT.items()}
    json.dump(dict(title=CACHE_SLUG, id=f'{user}/{CACHE_SLUG}', isPrivate=True, licenses=[dict(name='other')],
                   subtitle='Legacy 6,930-bit engine-2 training cache rebuilt with cubres legacy-v2 builders (R0)',
                   description='spec.npz (prepared peaks, published validation hold-out in is_val), split.pkl, fp_bits.npy '
                               '(published list), fp_meta.pkl, pool_fp.npy (packed), pool_mass.npy, pool_meta.pkl. Built from the '
                               'competition train.parquet and COCONUT 09-2026 by solutions/fusion-v4n/r0/eng2/nets_cache.py; '
                               'commands, hashes and gates in BUILD.json.'),
              open(os.path.join(d, 'dataset-metadata.json'), 'w'), indent=1)
    return d, shas, build


def write_kernel(key, out, user, cache_sha, upstream_commit):
    net = NETS[key]
    emb = embed_map(net['trainer'])
    raw = {rel: open(p, 'rb').read() for rel, p in emb.items()}
    code_sha = {rel: hashlib.sha256(b).hexdigest() for rel, b in raw.items()}
    enc = {rel: base64.b64encode(zlib.compress(b, 9)).decode('ascii') for rel, b in raw.items()}
    kd = os.path.join(out, net['kernel']); os.makedirs(kd, exist_ok=True)
    code = f"{net['kernel']}.py"
    hdr = (f"Engine-2 pair R network {net['file']}: cubres {net['trainer']} (published recipe) on {user}/{CACHE_SLUG}, seed {net['seed']}, T4; "
           f"writes /kaggle/working/{net['dataset']}/. Generated by solutions/fusion-v4n/kaggle_jobs/e2_nets/build_job.py, do not edit.")
    consts = dict(NET=net, USER=user, CACHE_SLUG=CACHE_SLUG, CACHE_SHA=cache_sha, CODE_SHA=code_sha, KILL_MARGIN_MIN=KILL_MARGIN_MIN,
                  UPSTREAM_COMMIT=upstream_commit)
    body = [f'"""{hdr}"""'] + [f'{k} = {v!r}' for k, v in consts.items()] + [f'EMBED = {json.dumps(enc, indent=0)}', BODY]
    open(os.path.join(kd, code), 'w').write('\n'.join(body))
    meta = dict(id=f"{user}/{net['kernel']}", title=net['kernel'], code_file=code, language='python', kernel_type='script', is_private=True,
                enable_gpu=True, enable_tpu=False, enable_internet=False, machine_shape='NvidiaTeslaT4',
                dataset_sources=[f'{user}/{CACHE_SLUG}'], competition_sources=[], kernel_sources=[], model_sources=[])
    json.dump(meta, open(os.path.join(kd, 'kernel-metadata.json'), 'w'), indent=1)
    return kd, code_sha


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cache', default=os.path.join(REPO, 'data', 'r0', 'eng2', 'cache'))
    ap.add_argument('--out', default=os.path.join(REPO, 'data', 'r0', 'eng2', 'jobs'))
    ap.add_argument('--user', default=USER)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    d, shas, build = write_dataset(a.cache, a.out, a.user)
    for k in NETS:
        mm = float(NETS[k]['args'][NETS[k]['args'].index('--max_minutes') + 1])
        assert (mm + KILL_MARGIN_MIN) / 60 + 0.5 < SESSION_H, 'time caps must leave the export inside one Kaggle session'
        kd, _ = write_kernel(k, a.out, a.user, shas, build['upstream']['commit'])
        print('wrote', kd)
    print('wrote', d, f"({sum(os.path.getsize(os.path.join(d, f)) for f in CACHE_FLAT) / 2**30:.2f} GiB)")
    print('\nLater step (needs approval; nothing here was run):')
    print(f'  kaggle datasets create -p {d} --dir-mode skip          # private (no --public); wait until it is ready')
    for k, n in NETS.items():
        print(f"  kaggle kernels push -p {os.path.join(a.out, n['kernel'])}")
    for k, n in NETS.items():
        print(f"  kaggle kernels status {a.user}/{n['kernel']}")
        print(f"  kaggle kernels output {a.user}/{n['kernel']} -p <dir>/{n['kernel']}")
    print('  then copy fp_single_s2.pt and fp_merged_m1.pt into ONE folder whose name contains casmi26-fp-models-v2 (runtime glob)')


if __name__ == '__main__':
    main()
