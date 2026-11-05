"""Local end-to-end smoke of the engine-2 network jobs: tiny subset cache -> generated Kaggle kernels on CPU -> runtime loader -> nets_eval.

1. A subset of the real legacy cache (same files and formats; a few hundred train and a few validation structures with
   all their spectra, their pool rows plus random pool rows, mass order kept) with its own BUILD.json.
2. kaggle_jobs/e2_nets/build_job.py writes the dataset folder and both kernels for that subset.
3. Each generated kernel script runs as is, against a fake /kaggle/input that holds only the dataset folder, with
   CASMI_JOB_SMOKE (CPU, a few steps, small batch, frequent validation): the vendored trainer, the launcher, the export
   and the in-kernel runtime check all run. Done twice with different step counts (run1, run2).
4. The exported files of each run are put in one folder named like the runtime's (casmi26-fp-models-v2-...), loaded with
   pv_fp.load_fp_models (one single and one merged net expected), and nets_eval compares run1 (A) with run2 (B) on a few
   real validation queries (pool and spectra of the FULL cache).

    python solutions/fusion-v4n/r0/eng2/nets_smoke.py [--dst <scratch dir>]
"""
import argparse
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(SOL))
DATA = os.environ.get('CASMI_DATA', os.path.join(REPO, 'data'))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(SOL, 'kaggle_jobs', 'e2_nets'))
import build_job  # noqa: E402
import nets_cache  # noqa: E402


def make_subset(cache, dst, n_train=300, n_val=20, n_pool_extra=20000, seed=0):
    rng = np.random.default_rng(seed)
    z = np.load(os.path.join(cache, 'ds', 'spec.npz'))
    six, is_val = z['six'], z['is_val']
    tr_s = np.unique(six[~is_val]); va_s = np.unique(six[is_val])
    pick = set(rng.choice(tr_s, n_train, replace=False).tolist()) | set(rng.choice(va_s, n_val, replace=False).tolist())
    rows = np.where(np.isin(six, np.array(sorted(pick))))[0]
    off = z['off']; lens = off[rows + 1] - off[rows]
    noff = np.zeros(len(rows) + 1, np.int64); np.cumsum(lens, out=noff[1:])
    take = np.concatenate([np.arange(off[r], off[r + 1]) for r in rows])
    arrs = dict(off=noff, mz=z['mz'][take], it=z['it'][take], **{k: z[k][rows] for k in ('prec', 'ad', 'ins', 'ce', 'mode', 'six', 'is_val', 'src')})
    meta = pickle.load(open(os.path.join(cache, 'up_train', 'fp_meta.pkl'), 'rb'))
    pm = pickle.load(open(os.path.join(cache, 'pool_meta.pkl'), 'rb'))
    k2p = {k: i for i, k in enumerate(pm['keys'])}
    need = {k2p[meta['keys'][s]] for s in pick if meta['keys'][s] in k2p}
    prow = np.array(sorted(need | set(rng.choice(len(pm['keys']), n_pool_extra, replace=False).tolist())))
    os.makedirs(os.path.join(dst, 'ds')); os.makedirs(os.path.join(dst, 'up_train'))
    np.savez(os.path.join(dst, 'ds', 'spec.npz'), **arrs)
    shutil.copy(os.path.join(cache, 'ds', 'split.pkl'), os.path.join(dst, 'ds', 'split.pkl'))
    for f in ('fp_bits.npy', 'fp_meta.pkl'):
        shutil.copy(os.path.join(cache, 'up_train', f), os.path.join(dst, 'up_train', f))
    np.save(os.path.join(dst, 'pool_fp.npy'), np.load(os.path.join(cache, 'pool_fp.npy'), mmap_mode='r')[prow])
    np.save(os.path.join(dst, 'pool_mass.npy'), np.load(os.path.join(cache, 'pool_mass.npy'))[prow])
    pickle.dump({k: (v[prow] if isinstance(v, np.ndarray) else v) for k, v in pm.items()}, open(os.path.join(dst, 'pool_meta.pkl'), 'wb'), protocol=4)
    outputs = {rel: dict(bytes=os.path.getsize(os.path.join(dst, rel)), sha256=nets_cache.sha256(os.path.join(dst, rel))) for rel in nets_cache.CACHE_FILES}
    parent = json.load(open(os.path.join(cache, 'BUILD.json')))
    json.dump(dict(schema='r0-eng2-legacy-cache-smoke-subset/1', parent=os.path.abspath(cache), upstream=parent['upstream'],
                   structures=len(pick), spectra=int(len(rows)), val_spectra=int(arrs['is_val'].sum()), pool_rows=int(len(prow)), outputs=outputs),
              open(os.path.join(dst, 'BUILD.json'), 'w'), indent=1)
    return dict(structures=len(pick), spectra=int(len(rows)), val_spectra=int(arrs['is_val'].sum()), pool_rows=int(len(prow)))


def run_kernel(kdir, input_root, working, smoke):
    code = [f for f in os.listdir(kdir) if f.endswith('.py')][0]
    env = dict(os.environ, CASMI_JOB_INPUT=input_root, CASMI_JOB_WORKING=working, CASMI_JOB_SMOKE=json.dumps(smoke))
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(kdir, code)], env=env, capture_output=True, text=True)
    open(os.path.join(working, 'kernel_stdout.txt'), 'w').write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit(f'kernel {code} failed ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}')
    return round(time.time() - t, 1), r.stdout


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cache', default=os.path.join(DATA, 'r0', 'eng2', 'cache'))
    ap.add_argument('--work', default=os.path.join(DATA, 'r0', 'eng2', 'work'))
    ap.add_argument('--dst', required=True, help='new scratch directory')
    ap.add_argument('--eval_np', type=int, default=20); ap.add_argument('--eval_extra', type=int, default=20)
    a = ap.parse_args(argv)
    if os.path.exists(a.dst):
        raise SystemExit(f'{a.dst} exists')
    sub = os.path.join(a.dst, 'subset_cache'); report = dict(subset=make_subset(a.cache, sub))
    print('subset', report['subset'], flush=True)
    jobs = os.path.join(a.dst, 'jobs'); build_job.main(['--cache', sub, '--out', jobs])
    inp = os.path.join(a.dst, 'input'); os.makedirs(os.path.join(inp, 'datasets', build_job.USER))
    shutil.copytree(os.path.join(jobs, build_job.CACHE_SLUG), os.path.join(inp, 'datasets', build_job.USER, build_job.CACHE_SLUG), copy_function=os.link)
    for run, steps in (('run1', 6), ('run2', 4)):
        nets = os.path.join(a.dst, run, 'casmi26-fp-models-v2-smoke'); os.makedirs(nets)
        for k, n in build_job.NETS.items():
            w = os.path.join(a.dst, run, f'working_{k}'); os.makedirs(w)
            sec, out = run_kernel(os.path.join(jobs, n['kernel']), inp, w, dict(device='cpu', steps=steps, bs=16, val_every=3, warm=2, max_minutes=10))
            ds = os.path.join(w, n['dataset'])
            md = open(os.path.join(ds, 'TRAINING.md')).read()
            report[f'{run}/{k}'] = dict(seconds=sec, files=sorted(os.listdir(ds)), status=md.split('\n')[2],
                                        metadata=json.load(open(os.path.join(ds, 'dataset-metadata.json'))))
            print(run, k, report[f'{run}/{k}']['status'], sec, 's', flush=True)
            shutil.copy(os.path.join(ds, n['file']), nets)
            shutil.copy(os.path.join(ds, 'train.log'), os.path.join(nets, f'train_{k}.log'))
        import torch
        import nets_eval
        pv_fp, path = nets_eval.load_pv_fp()
        single, merged, nbits = pv_fp.load_fp_models(sorted(os.path.join(nets, f) for f in os.listdir(nets) if f.endswith('.pt')), 'cpu')
        for f in os.listdir(nets):
            if f.endswith('.pt'):
                ck = torch.load(os.path.join(nets, f), map_location='cpu', weights_only=True)
                report[f'{run}/layout/{f}'] = dict(keys=sorted(ck), nbits=ck['nbits'], d=ck['d'], layers=ck['layers'], step=ck['step'])
        report[f'{run}/runtime_load'] = dict(loader=path, n_single=len(single), n_merged=len(merged), nbits=nbits)
        assert (len(single), len(merged), nbits) == (1, 1, 6930), report[f'{run}/runtime_load']
    import nets_eval
    rep = nets_eval.evaluate(os.path.join(a.dst, 'run1', 'casmi26-fp-models-v2-smoke'), os.path.join(a.dst, 'run2', 'casmi26-fp-models-v2-smoke'),
                             a.cache, a.work, os.path.join(DATA, 'raw', 'train.parquet'), n_extra=a.eval_extra, n_np=a.eval_np, n_boot=500)
    report['eval'] = rep
    json.dump(report, open(os.path.join(a.dst, 'smoke_report.json'), 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in report.items() if k != 'eval'}, indent=1, default=str))
    print(json.dumps(rep['metric1_mrr25'], indent=1)); print(json.dumps(rep['metric3_logit_scale'])); print(json.dumps(rep['metric2_trainer_val'])[:1500])
    return report


if __name__ == '__main__':
    main()
