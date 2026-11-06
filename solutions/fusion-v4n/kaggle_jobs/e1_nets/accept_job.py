"""Paired acceptance of our retrained engine-1 / PubChem-channel FPNets against the public weights: a private CPU kernel that ranks held-out queries with both, and the local bootstrap summary.

Rule (fixed before any number was seen; the task's acceptance rule for an own retrain): on held-out queries, paired
difference ours - public of RR@25, 95 % bootstrap interval (2,000 resamples, seed 0, resampling STRUCTURES, i.e. all
queries of a structure together, percentile 2.5 / 97.5). PASS if the mean over all queries of the net is >= -0.010 and no
stratum is clearly worse; "clearly worse" = the stratum's 95 % interval lies entirely below 0. Numbers are reported whether
or not they pass; nothing is tuned to pass.

Query sets = the authors' own validation sets, rebuilt with their code and seeds (both the public and our net never saw them):
  a, b   (06_train_fpnet.py hold-out np,nplib,syn,plusk,twin)  `np` = every enveda-np-examples spectrum of an np-fold structure,
         `np_merged` = the same merged per (structure, polarity), `nplib` 2,000 and `syn` 1,500 spectra drawn with
         default_rng(123) exactly as the trainer draws them, `plusk` 1,500 spectra of plusk-fold structures (default_rng(124);
         the trainer does not validate on plusk). Rank of the truth by f.z in its +-10 ppm pool window as traindata.window_mrr.
  fold0  (dmitriigluzdov train_fpnet.py hold-out hold,np)    `hold` 3,000 and `np` 499 (structure, polarity) groups of at most
         8 spectra, default_rng(12345), merged, as eval_ckpt.py / train_fpnet.window_eval.
  full1  trained on everything: no hold-out exists. Accepted through its held-out twin, our A (identical recipe and seed with
         the hold-out). Reported here as an in-sample comparison on the A sets (both nets saw these structures).
Scoring is float32 on the CPU for both nets (the trainers' own evaluation runs bf16 / fp16 on a GPU).

    python solutions/fusion-v4n/kaggle_jobs/e1_nets/accept_job.py kernel --nets a,b,full1,fold0 [--sources <kernel slugs>]
    kaggle kernels push -p data/r0/e1nets/jobs/casmi26-r0-e1-accept
    python solutions/fusion-v4n/kaggle_jobs/e1_nets/accept_job.py summarize --ranks <dir with ranks_*.npz> [--out ACCEPT.json]
"""
import argparse
import json
import os
import sys

import numpy as np

import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('e1nets_build_job', os.path.join(HERE, 'build_job.py'))
B = sys.modules.get('e1nets_build_job') or importlib.util.module_from_spec(_spec)
if 'e1nets_build_job' not in sys.modules:
    sys.modules['e1nets_build_job'] = B; _spec.loader.exec_module(B)

SLUG = 'casmi26-r0-e1-accept'
PUBLIC = {
    'a': dict(dataset='ahmedberatozer/casmi26-v4b-models', file='fe_A.pt', sha256='edccf479a2a2e53461a06bc5e1aee4341b22abb32302c4f6d2c45281000d742a'),
    'b': dict(dataset='ahmedberatozer/casmi26-v4b-models', file='fe_B.pt', sha256='6f60a22b3c3b21aa48d47328bb9523bdf07cc004bfb72966e0f9713507c24f2e'),
    'full1': dict(dataset='ahmedberatozer/casmi26-fpnet-full1', file='fpnet_full1.pt', sha256='d13a3611e499d7783c4a6fce5b04363eb297dcf70f2d7d00bb66f9ff1f547123'),
    'fold0': dict(dataset='dmitriigluzdov/casmi26-fold-safe-fpnet', file='fpnet_fold0.pt', sha256=None),
}
LIMIT_MEAN = -0.010
N_BOOT = 2000

KBODY = r'''
import glob, hashlib, json, os, shutil, subprocess, sys, time
import numpy as np
T0 = time.time()
INPUT = os.environ.get('CASMI_JOB_INPUT', '/kaggle/input'); W = os.environ.get('CASMI_JOB_WORKING', '/kaggle/working')
TMP = os.environ.get('CASMI_JOB_TMP', '/kaggle/tmp/acc')
LIMIT = int(os.environ.get('CASMI_JOB_LIMIT', '0'))


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()


def find(pattern):
    hits = sorted(glob.glob(f'{INPUT}/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


CODE = os.path.dirname(find(f'{CODE_SLUG}/SOURCES.json'))
for rel, want in CODE_FILES.items():
    assert sha256(os.path.join(CODE, rel)) == want['sha256'], rel
POOLD = os.path.dirname(find('casmi26-v2-pool/pool_fp.npy')); TRAIN = find('train.parquet')
R = os.path.join(TMP, 'root'); shutil.rmtree(TMP, ignore_errors=True)
A = os.path.join(CODE, AHMED_DIR)
os.makedirs(os.path.join(R, 'src')); shutil.copytree(os.path.join(A, 'casmi'), os.path.join(R, 'src', 'casmi'))
shutil.copytree(os.path.join(A, 'scripts'), os.path.join(R, 'scripts'))
os.makedirs(os.path.join(R, 'data')); os.symlink(TRAIN, os.path.join(R, 'data', 'train.parquet')); os.makedirs(os.path.join(R, 'work'))
for f in POOL_FILES:
    os.symlink(os.path.join(POOLD, f), os.path.join(R, 'work', f))
subprocess.run([sys.executable, 'scripts/03_build_spec_cache.py'], cwd=R, check=True)
for f in ('spec_mz.npy', 'spec_it.npy', 'spec_off.npy'):
    assert sha256(os.path.join(R, 'work', f)) == CACHE_SHA[f], f
subprocess.run([sys.executable, 'scripts/04_make_split.py'], cwd=R)
import pandas as pd
_d = pd.read_parquet(os.path.join(R, 'work', 'split.parquet'))
assert hashlib.sha256(json.dumps({c: _d[c].astype(str).tolist() for c in _d.columns}).encode()).hexdigest() == SPLIT_A_SHA
RD = os.path.join(TMP, 'run_fold0'); os.makedirs(os.path.join(RD, 'work'))
for f in POOL_FILES + list(CACHE_SHA):
    os.symlink(os.path.join(R, 'work', f), os.path.join(RD, 'work', f))
shutil.copy(os.path.join(CODE, DMITRI_DIR, 'split.parquet'), os.path.join(RD, 'work', 'split.parquet'))
sys.path.insert(0, os.path.join(R, 'src'))
import torch
torch.set_num_threads(os.cpu_count() or 4)
from casmi import fpnet, traindata
from casmi.spectra import merge_spectra
log('cpu threads', torch.get_num_threads(), 'torch', torch.__version__)


def ranks(model, D, entries, bs=64, K=25):
    """entries: lists of spectrum ids (one = single spectrum, several = merged as traindata.window_mrr / window_eval)."""
    out = np.zeros(len(entries), np.int64)
    with torch.no_grad():
        for s in range(0, len(entries), bs):
            chunk = entries[s:s + bs]; items = []
            for idxs in chunk:
                i = idxs[0]
                if len(idxs) == 1:
                    mz = D.mz[D.off[i]:D.off[i + 1]]; it = D.it[D.off[i]:D.off[i + 1]]; ce = D.ce[i]; nm = max(1, D.ce_n[i])
                else:
                    mz, it = merge_spectra([(D.mz[D.off[j]:D.off[j + 1]], D.it[D.off[j]:D.off[j + 1]]) for j in idxs])
                    ces = D.ce[idxs]; ces = ces[~np.isnan(ces)]; ce = ces.mean() if len(ces) else np.nan
                    nm = int(sum(max(1, D.ce_n[j]) for j in idxs))
                pm, pi = fpnet.prep_peaks(mz, it, D.prec[i])
                items.append(dict(mz=pm, it=pi, prec=float(D.prec[i]), adduct_ix=int(D.adduct[i]),
                                  ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                                  n_merged=min(nm, 8), mode=float(D.mode[i])))
            z = model(*fpnet.collate(items, 'cpu'))[0].float()
            for r, idxs in enumerate(chunk):
                pid = D.sid2pid[D.sid[idxs[0]]]; m = D.pmass[pid]; tol = m * 10e-6
                lo = np.searchsorted(D.pmass, m - tol, 'left'); hi = np.searchsorted(D.pmass, m + tol, 'right')
                fp = fpnet.unpack_gpu(D.PFP[torch.arange(lo, hi)], D.nbits)
                sc = fp @ z[r]
                out[s + r] = int((sc > sc[pid - lo]).sum().item()) + 1
    return out


def load(path, want_sha):
    got = sha256(path)
    if want_sha:
        assert got == want_sha, f'{path}: {got} != {want_sha}'
    m = fpnet.load_model(path, 'cpu').float().eval()
    return m, got


results = {}
os.makedirs(os.path.join(W, 'ranks'), exist_ok=True)
ahmed_nets = [k for k in NETS if k != 'fold0']
if ahmed_nets:
    cwd = os.getcwd(); os.chdir(R)
    D = traindata.Data('cpu', K=63, seed=0)
    os.chdir(cwd)
    rng = np.random.default_rng(123)                               # = 06_train_fpnet.py's fixed validation sets
    np_ids = np.where((D.fold[D.sid] == 'np') & (D.lib == 9))[0]
    nplib_ids = np.where(D.fold[D.sid] == 'nplib')[0]; nplib_ids = rng.choice(nplib_ids, min(2000, len(nplib_ids)), replace=False)
    syn_ids = np.where(D.fold[D.sid] == 'syn')[0]; syn_ids = rng.choice(syn_ids, min(1500, len(syn_ids)), replace=False)
    pk = np.where((D.fold[D.sid] == 'plusk') & (D.sid2pid[D.sid] >= 0))[0]
    pk_ids = np.random.default_rng(124).choice(pk, min(1500, len(pk)), replace=False)
    groups = {}
    for i in np_ids:
        groups.setdefault((D.sid[i], D.mode[i]), []).append(i)
    sets = dict(np=[[int(i)] for i in np_ids], np_merged=[list(map(int, v)) for v in groups.values()],
                nplib=[[int(i)] for i in nplib_ids], syn=[[int(i)] for i in syn_ids], plusk=[[int(i)] for i in pk_ids])
    if LIMIT:
        sets = {k: v[:LIMIT] for k, v in sets.items()}
    log('A sets', {k: len(v) for k, v in sets.items()})
    for k in ahmed_nets:
        pub = find(f"{PUBLIC[k]['dataset'].split('/')[1]}/**/{PUBLIC[k]['file']}")
        ours = find(f"{OURS[k]['dir']}/{OURS[k]['file']}")
        mp, sp = load(pub, PUBLIC[k]['sha256']); mo, so = load(ours, None)
        rec = dict(public=dict(path=pub, sha256=sp), ours=dict(path=ours, sha256=so), sets={})
        arrs = {}
        for name, ent in sets.items():
            t = time.time(); rp = ranks(mp, D, ent); ro = ranks(mo, D, ent)
            sid = np.array([D.sid[e[0]] for e in ent])
            arrs[f'{name}_public'] = rp; arrs[f'{name}_ours'] = ro; arrs[f'{name}_sid'] = sid
            rr = lambda r: np.where(r <= 25, 1.0 / r, 0.0)
            rec['sets'][name] = dict(n=len(ent), public=float(rr(rp).mean()), ours=float(rr(ro).mean()), sec=time.time() - t)
            log(k, name, rec['sets'][name])
        np.savez(os.path.join(W, 'ranks', f'ranks_{k}.npz'), **arrs)
        results[k] = rec
        json.dump(results, open(os.path.join(W, 'accept_raw.json'), 'w'), indent=1)
if 'fold0' in NETS:
    cwd = os.getcwd(); os.chdir(RD)
    D = traindata.Data('cpu', seed=0, holdout_folds=('hold', 'np'))
    os.chdir(cwd)
    rng = np.random.default_rng(12345)                             # = train_fpnet.py / eval_ckpt.py

    def eval_groups(fold_names, n):
        ok = np.isin(D.fold[D.sid], fold_names) & (D.sid2pid[D.sid] >= 0)
        g = {}
        for i in np.where(ok)[0]:
            g.setdefault((int(D.sid[i]), int(D.mode[i])), []).append(int(i))
        keys = sorted(g)
        if len(keys) > n:
            keys = [keys[i] for i in sorted(rng.choice(len(keys), n, replace=False))]
        return [g[k][:8] for k in keys]
    sets = dict(hold=eval_groups(['hold'], 3000), np=eval_groups(['np'], 3000))
    if LIMIT:
        sets = {k: v[:LIMIT] for k, v in sets.items()}
    log('fold0 sets', {k: len(v) for k, v in sets.items()})
    pub = find(f"casmi26-fold-safe-fpnet/{PUBLIC['fold0']['file']}"); ours = find(f"{OURS['fold0']['dir']}/{OURS['fold0']['file']}")
    mp, sp = load(pub, PUBLIC['fold0']['sha256']); mo, so = load(ours, None)
    rec = dict(public=dict(path=pub, sha256=sp), ours=dict(path=ours, sha256=so), sets={}); arrs = {}
    for name, ent in sets.items():
        t = time.time(); rp = ranks(mp, D, ent); ro = ranks(mo, D, ent)
        arrs[f'{name}_public'] = rp; arrs[f'{name}_ours'] = ro; arrs[f'{name}_sid'] = np.array([D.sid[e[0]] for e in ent])
        rr = lambda r: np.where(r <= 25, 1.0 / r, 0.0)
        rec['sets'][name] = dict(n=len(ent), public=float(rr(rp).mean()), ours=float(rr(ro).mean()), sec=time.time() - t)
        log('fold0', name, rec['sets'][name])
    np.savez(os.path.join(W, 'ranks', 'ranks_fold0.npz'), **arrs)
    results['fold0'] = rec
    json.dump(results, open(os.path.join(W, 'accept_raw.json'), 'w'), indent=1)
shutil.rmtree(TMP, ignore_errors=True)
log('done', sorted(results))
'''


def write_kernel(nets, sources, out, user):
    """sources: {net: kernel slug or dataset slug holding our trained file under <net dataset>/<file>}."""
    _, files = B.write_code_dataset(out, user)
    ours = {k: dict(dir=B.NETS[k]['dataset'], file=B.NETS[k]['file']) for k in nets}
    consts = dict(CODE_SLUG=B.CODE_SLUG, AHMED_DIR=B.AHMED_DIR, DMITRI_DIR=B.DMITRI_DIR, POOL_FILES=B.POOL_FILES, CACHE_SHA=B.CACHE_SHA,
                  SPLIT_A_SHA=B.SPLIT_A_SHA, CODE_FILES=files, NETS=list(nets), PUBLIC={k: PUBLIC[k] for k in nets}, OURS=ours)
    hdr = 'r0b FPNet acceptance: our retrains vs the public weights on the authors\' held-out validation sets (CPU). Generated by solutions/fusion-v4n/kaggle_jobs/e1_nets/accept_job.py, do not edit.'
    text = '\n'.join([f'"""{hdr}"""'] + [f'{k} = {v!r}' for k, v in consts.items()] + [KBODY])
    kd = os.path.join(out, SLUG); os.makedirs(kd, exist_ok=True)
    open(os.path.join(kd, f'{SLUG}.py'), 'w').write(text)
    ds = sorted({B.POOL, f'{user}/{B.CODE_SLUG}'} | {PUBLIC[k]['dataset'] for k in nets} | {s for s in sources.values() if s.count('/') == 1 and not s.startswith('kernel:')})
    ks = sorted({s[len('kernel:'):] for s in sources.values() if s.startswith('kernel:')})
    meta = dict(id=f'{user}/{SLUG}', title=SLUG, code_file=f'{SLUG}.py', language='python', kernel_type='script', is_private=True,
                enable_gpu=False, enable_tpu=False, enable_internet=False, dataset_sources=ds, competition_sources=[B.COMP],
                kernel_sources=ks, model_sources=[])
    json.dump(meta, open(os.path.join(kd, 'kernel-metadata.json'), 'w'), indent=1)
    return kd


def boot_diff(d, sid, n_boot=N_BOOT, seed=0):
    """Mean of d and its 95 % percentile interval, resampling structures (clusters) with replacement."""
    d = np.asarray(d, float); sid = np.asarray(sid)
    u, inv = np.unique(sid, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(u)); c = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), size=(n_boot, len(u)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def rr25(r):
    r = np.asarray(r)
    return np.where(r <= 25, 1.0 / r, 0.0)


def summarize_net(z):
    names = sorted({k.rsplit('_', 1)[0] for k in z.files if k.endswith('_sid')})
    out = dict(strata={})
    alld, allsid = [], []
    for n in names:
        p, o, sid = rr25(z[f'{n}_public']), rr25(z[f'{n}_ours']), z[f'{n}_sid']
        m, lo, hi = boot_diff(o - p, sid)
        out['strata'][n] = dict(n=int(len(p)), public=float(p.mean()), ours=float(o.mean()), diff=m, ci95=[lo, hi],
                                top1_public=float((z[f'{n}_public'] == 1).mean()), top1_ours=float((z[f'{n}_ours'] == 1).mean()),
                                clearly_worse=bool(hi < 0))
        alld.append(o - p); allsid.append(sid)
    d = np.concatenate(alld); sid = np.concatenate(allsid)
    m, lo, hi = boot_diff(d, sid)
    out['all'] = dict(n=int(len(d)), diff=m, ci95=[lo, hi])
    out['pass'] = bool(m >= LIMIT_MEAN and not any(s['clearly_worse'] for s in out['strata'].values()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    k = sub.add_parser('kernel'); k.add_argument('--nets', default='a,b,full1,fold0')
    k.add_argument('--sources', default='', help='net=kernel:<user>/<slug> or net=<user>/<dataset>, comma separated (default: the training kernels)')
    k.add_argument('--out', default=os.path.join(B.REPO, 'data', 'r0', 'e1nets', 'jobs')); k.add_argument('--user', default=B.USER)
    s = sub.add_parser('summarize'); s.add_argument('--ranks', required=True); s.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    if a.cmd == 'kernel':
        nets = a.nets.split(',')
        src = {n: f"kernel:{a.user}/{B.NETS[n]['kernel']}" for n in nets}
        for kv in filter(None, a.sources.split(',')):
            n, v = kv.split('='); src[n] = v
        print('wrote', write_kernel(nets, src, a.out, a.user), src)
        return
    res = {}
    for f in sorted(os.listdir(a.ranks)):
        if f.startswith('ranks_') and f.endswith('.npz'):
            res[f[6:-4]] = summarize_net(np.load(os.path.join(a.ranks, f)))
    if 'full1' in res:
        res['full1']['note'] = 'in-sample (both nets trained on these structures); full1 is accepted through its held-out twin a'
        res['full1']['pass_rule'] = 'twin'
        res['full1']['pass'] = bool(res.get('a', {}).get('pass', False))
    rule = dict(limit_mean=LIMIT_MEAN, clearly_worse='stratum 95 % interval entirely below 0', n_boot=N_BOOT, resample='structures', seed=0)
    txt = json.dumps(dict(rule=rule, nets=res), indent=1)
    print(txt)
    if a.out:
        open(a.out, 'w').write(txt)


if __name__ == '__main__':
    main()
