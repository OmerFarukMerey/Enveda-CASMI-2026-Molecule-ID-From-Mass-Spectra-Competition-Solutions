"""Paired acceptance of our retrained engine-1 ranker (r0b #9) against the public ranker_v4b.pkl: private CPU kernels that rank held-out simulated queries with each arm's engine 1, and the local bootstrap summary.

Rule (fixed 2026-11-09, before any number of our ranker exists; the e1_nets rule): paired difference ours - public of RR@25
per query, 95 % bootstrap interval (2,000 resamples, seed 0, resampling STRUCTURES, percentile 2.5 / 97.5). PASS iff, in
each of the two query sets below, the mean is >= -0.010 and no stratum is clearly worse (its 95 % interval entirely
below 0). Numbers are reported whether or not they pass; nothing is tuned to pass.

What is compared: the whole engine-1 stage as the chain runs it (frozen cell 27), one arm per kernel, on the CPU in
float32 for both arms: Engine(EngineCfg(generate=True)) with the FP bank full1, V1FE model views A, B, D, the five
families of the v4b MANIFEST.json, and the ranker; candidates ordered by the ranker score (stable), one per metric key,
RR@25 of the answer's key (0 if absent).
  public  ahmedberatozer: fe_A.pt, fe_B.pt, fe_D.pt, ranker_v4b.pkl (casmi26-v4b-models), fpnet_full1.pt (casmi26-fpnet-full1)
  ours    ilkeryasin8/casmi26-r0-engine1: fe_A.pt, fe_B.pt, fpnet_full1.pt (accepted r0b retrains), fe_D.pt (byte copy); our
          ranker_v4b.pkl from the fit kernel (build_job.FIT_SLUG) or a dataset holding casmi26-r0-e1-ranker/ranker_v4b.pkl
Queries: drawn by the author's own Ctx of fe_v4/simulate_v1ctx.py (per-structure rng [seed, sid], regimes c1 / c2 / c3,
the c1 / c2 / c3 library masks and the c3 pool drop), identical for both arms (they do not depend on the nets):
  H  fold twin (156 structures sharing a score key with a hold-out structure; never simulated for either ranker, held out
     from FPNets A and B), seeds 21, 22, 23. Strata: regime. Not clean for the keys: the rankers saw queries of the same
     keys through their hold-out twins. full1 (both arms) trained on every structure.
  S  fold np (all 250) and 250 nplib structures (default_rng(0) draw), seed 22 (the rankers were fitted on seed-21 draws of
     these structures: in-sample by structure for both rankers, new spectra draws). Strata: fold.
Both arms are equally exposed in each set, so the paired difference is the replacement's effect; neither set is a board
estimate.

    python solutions/fusion-v4n/kaggle_jobs/e1_ranker/accept_job.py kernel --arm public          # -> casmi26-r0-e1-ranker-accept-public
    python solutions/fusion-v4n/kaggle_jobs/e1_ranker/accept_job.py kernel --arm ours [--ranker_source kernel:ilkeryasin8/casmi26-r0-e1-ranker-fit]
A ranker fitted off Kaggle (runpod_job.py fit) reaches the ours kernels as a private dataset: `stage --ranker <bundle dir>` writes
data/r0/e1ranker/candidate/casmi26-r0-e1-ranker-candidate/ (the bundle as casmi26-r0-e1-ranker/, NETS.json with the four FPNets the
ours arm pairs it with: A, B, full1 from ilkeryasin8/casmi26-r0-engine1 and the public fe_D, by path and sha256, and the ranker's
sha256), then `kaggle datasets create -p <it> --dir-mode zip` and kernel --arm ours --ranker_source ilkeryasin8/casmi26-r0-e1-ranker-candidate.
    kaggle kernels push -p data/r0/e1ranker/jobs/casmi26-r0-e1-ranker-accept-<arm>        # CPU
One kernel does not rank all 3,551 queries within the 11.3 h cap (public v1: 2,833, 14.3 s per query): kernel --range a:b
writes casmi26-r0-e1-ranker-accept-<arm>-q<a>-<b> for queries a..b-1 of the same fixed list, and summarize takes comma
lists of parts and refuses unless each arm covers the whole list exactly once. The rule and the query list do not change.
    python solutions/fusion-v4n/kaggle_jobs/e1_ranker/accept_job.py summarize --public <d1>/ranks_public.npz,<d2>/ranks_public.npz --ours <d3>/ranks_ours.npz,... \
        --out data/r0/e1ranker/ACCEPT.json      # copy it next to the ranker folder for r0/datasets.py assemble --ranker
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('e1ranker_build_job', os.path.join(HERE, 'build_job.py'))
B = sys.modules.get('e1ranker_build_job') or importlib.util.module_from_spec(_spec)
if 'e1ranker_build_job' not in sys.modules:
    sys.modules['e1ranker_build_job'] = B; _spec.loader.exec_module(B)
_spec2 = importlib.util.spec_from_file_location('e1nets_accept_job', os.path.join(B.SOL, 'kaggle_jobs', 'e1_nets', 'accept_job.py'))
NA = sys.modules.get('e1nets_accept_job') or importlib.util.module_from_spec(_spec2)
if 'e1nets_accept_job' not in sys.modules:
    sys.modules['e1nets_accept_job'] = NA; _spec2.loader.exec_module(NA)

SLUG = 'casmi26-r0-e1-ranker-accept-{}'
LIMIT_MEAN = -0.010
N_BOOT = 2000
FAMILIES = ['derivation', 'frag2', 'analog_struct', 'model_views', 'fragnet']      # v4b MANIFEST.json 'families'
SETS = {'H': dict(folds=['twin'], n=None, seeds=[21, 22, 23], strata='regime'),
        'S': dict(folds=['np', 'nplib'], n={'np': None, 'nplib': 250}, seeds=[22], strata='fold')}
REGIMES = ['c1', 'c2', 'c3']
HARD_CAP_H = 11.3
FULL1 = 'ahmedberatozer/casmi26-fpnet-full1'
ARMS = {
    'public': dict(A=('casmi26-v4b-models/fe_A.pt', 'edccf479a2a2e53461a06bc5e1aee4341b22abb32302c4f6d2c45281000d742a'),
                   B=('casmi26-v4b-models/fe_B.pt', '6f60a22b3c3b21aa48d47328bb9523bdf07cc004bfb72966e0f9713507c24f2e'),
                   D=('casmi26-v4b-models/fe_D.pt', B.FE_D[1]),
                   full1=('casmi26-fpnet-full1/fpnet_full1.pt', 'd13a3611e499d7783c4a6fce5b04363eb297dcf70f2d7d00bb66f9ff1f547123'),
                   ranker=('casmi26-v4b-models/ranker_v4b.pkl', '6172e926fb2de244f0b9189ed54e1ed8a15e76d166592b724129a4d6a34931da')),
    'ours': dict(A=('casmi26-r0-engine1/casmi26-v4b-models/fe_A.pt', B.OUR_NETS['fpnet_a.pt'][1]),
                 B=('casmi26-r0-engine1/casmi26-v4b-models/fe_B.pt', B.OUR_NETS['fpnet_b.pt'][1]),
                 D=('casmi26-r0-engine1/casmi26-v4b-models/fe_D.pt', B.FE_D[1]),
                 full1=('casmi26-r0-engine1/casmi26-fpnet-full1/fpnet_full1.pt', 'f6a73ccce76bb290e2972181318ffc37d7b892d81531127b98635fff390eb367'),
                 ranker=(f'{B.OUT_DIR}/ranker_v4b.pkl', None)),
}

KBODY = r'''
import pickle, gc
import numpy as np, pandas as pd, torch, lightgbm as lgb
torch.set_num_threads(4)
os.chdir(R)
sys.path.insert(0, os.path.join(AN, 'fe_v4'))
import simulate_v1ctx as S          # the author's query distribution; importing it runs no simulation (main() is not called)
from casmi.library import Library
from casmi.pool import Pool
from casmi.engine import Engine, EngineCfg, FEATURES
from casmi import fpnet
import v1engine
models = {}
for k, (pat, want) in MODELS.items():
    p = find(pat); got = sha256(p)
    assert want is None or got == want, f'{k}: {p} has {got}, expected {want}'
    models[k] = dict(path=p, sha256=got)
log('arm', ARM, json.dumps(models))
L = Library('work'); P = Pool('work'); tfp = np.load('work/train_fp_sel.npy')
ctx = S.Ctx(L, P)
split = pd.read_parquet('work/split.parquet')
queries = []
for name, spec in SETS.items():
    sids = []
    for fold in spec['folds']:
        s = np.sort(split[split.fold == fold].sid.values)
        n = (spec['n'] or {}).get(fold)
        if n:
            s = np.sort(np.random.default_rng(0).choice(s, n, replace=False))
        sids += [(fold, int(x)) for x in s]
    for seed in spec['seeds']:
        for fold, sid in sids:
            for q in ctx.draw(sid, seed, REGIMES):
                queries.append(dict(q, set=name, fold=fold))
log('queries', len(queries), {n: sum(q['set'] == n for q in queries) for n in SETS})
bank = fpnet.ModelBank([models['full1']['path']], device='cpu')
E = Engine(L, P, tfp, EngineCfg(generate=True), bank)
V = v1engine.V1FE(E, [models['A']['path'], models['B']['path'], models['D']['path']], FAMILIES, device='cpu')
n_bad = V.mods['derivation'].self_test()
assert n_bad == 0, f'derivation prior self-test: {n_bad} mismatches (RDKit build)'
RK = pickle.load(open(models['ranker']['path'], 'rb'))
RK_FEATS = list(RK['features']); RK_B = [lgb.Booster(model_str=s) for s in RK['boosters']]
log('engine ready; ranker features', len(RK_FEATS), 'boosters', len(RK_B))
cols = dict(qidx=[], set=[], fold=[], sid=[], regime=[], qlib=[], seed=[], rank=[], n_cand=[], sec=[])
lo, hi = QRANGE or (0, len(queries)); hi = min(hi, len(queries))
def save(final):
    np.savez(os.path.join(W, f'ranks_{ARM}.npz'), **{k: np.asarray(v) for k, v in cols.items()})
    json.dump(dict(arm=ARM, models=models, n=len(cols['sid']), of=len(queries), range=[lo, hi], complete=final, cache=cache, split_a=split_a,
                   inputs=inputs, build_commit=BUILD_COMMIT, hours=(time.time() - T0) / 3600),
              open(os.path.join(W, f'accept_{ARM}.json'), 'w'), indent=1)
for i in range(lo, hi):
    q = queries[i]
    if time.time() - T0 > HARD_CAP_H * 3600:
        log('hard cap: stopping at', i); break
    t = time.time()
    C, X, F, names, info = V.run(ctx.spectra(q['qidx']), q['target'], **ctx.args(q))
    rank = 0
    if len(C.pid):
        pos = {n: j for j, n in enumerate(list(FEATURES) + list(names))}
        Z = np.concatenate([X, F], 1)
        Xs = np.ascontiguousarray(Z[:, [pos[f] for f in RK_FEATS]], dtype=np.float32)
        score = np.mean([b.predict(Xs, num_threads=4) for b in RK_B], axis=0)
        seen = []
        for j in np.argsort(-score, kind='stable'):
            k = C.key[j]
            if k in seen:
                continue
            seen.append(k)
            if k == ctx.skey[q['sid']]:
                rank = len(seen); break
    for k, v in (('qidx', i), ('set', q['set']), ('fold', q['fold']), ('sid', q['sid']), ('regime', q['regime']), ('qlib', q['qlib']),
                 ('seed', q['seed']), ('rank', rank), ('n_cand', len(C.pid)), ('sec', time.time() - t)):
        cols[k].append(v)
    if (i + 1 - lo) % 100 == 0:
        save(False); log(f'{i + 1 - lo}/{hi - lo} queries of [{lo}, {hi}), mean RR@25 so far',
                         float(np.mean([1.0 / r if 0 < r <= 25 else 0.0 for r in cols['rank']])))
save(len(cols['sid']) == hi - lo)
shutil.rmtree(R, ignore_errors=True)
log('done', len(cols['sid']), 'of', hi - lo, 'in', [lo, hi])
'''


def part_slug(arm, qrange=None):
    return SLUG.format(arm) + (f'-q{qrange[0]}-{qrange[1]}' if qrange else '')


def kernel(arm, out, user, ranker_source=None, qrange=None):
    _, files = B.E1.write_code_dataset(out, user)
    models = dict(ARMS[arm])
    sources = []
    if arm == 'ours':
        src = ranker_source or f'kernel:{user}/{B.FIT_SLUG}'
        sources.append(src)
    slug = part_slug(arm, qrange)
    c = B.consts('fit', files, user, slug, B.git_commit())
    c['ALLOWED_MOUNTS'] = [B.COMP, 'casmi26-v2-pool', B.E1.CODE_SLUG, 'casmi26-v4b-models', 'rdkit-2026-3-3-wheel'] + (
        ['casmi26-fpnet-full1'] if arm == 'public' else ['casmi26-r0-engine1'] + [s.split('/')[-1] for s in sources])
    c.update(ARM=arm, MODELS=models, SETS=SETS, REGIMES=REGIMES, FAMILIES=FAMILIES, HARD_CAP_H=HARD_CAP_H, QRANGE=list(qrange) if qrange else None)
    hdr = (f'r0b ranker #9 acceptance, arm {arm}' + (f', queries [{qrange[0]}, {qrange[1]})' if qrange else '') +
           ': engine 1 as the chain runs it (CPU float32) on held-out simulated queries. '
           'Generated by solutions/fusion-v4n/kaggle_jobs/e1_ranker/accept_job.py, do not edit.')
    text = '\n'.join([f'"""{hdr}"""'] + [f'{k} = {v!r}' for k, v in c.items()] + [B.COMMON, KBODY])
    ds = [B.POOL, f'{user}/{B.E1.CODE_SLUG}', B.V4B, B.WHEEL] + ([FULL1] if arm == 'public' else [B.ENGINE1])
    ds += [s for s in sources if not s.startswith('kernel:')]
    ks = [s[len('kernel:'):] for s in sources if s.startswith('kernel:')]
    return B.write_kernel(out, slug, text, user, False, ds, ks)


CANDIDATE_SLUG = 'casmi26-r0-e1-ranker-candidate'
BUNDLE_FILES = ('ranker_v4b.pkl', 'ranker_v4b.json', 'TRAINING.md', 'run.json')


def _sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()


def stage(ranker, out, user):
    """The private dataset that carries a locally fitted ranker to the ours kernels: the fit's bundle (unchanged bytes) under
    B.OUT_DIR, where the kernel's find() looks, and NETS.json naming the four nets of the ours arm. Refused unless run.json is
    complete, its output sha256 is the pickle's and its rows were built with our A / B and the public fe_D."""
    for n in BUNDLE_FILES:
        if not os.path.isfile(os.path.join(ranker, n)):
            raise SystemExit(f'{ranker} lacks {n}')
    rr = json.load(open(os.path.join(ranker, 'run.json')))
    sha = _sha256(os.path.join(ranker, 'ranker_v4b.pkl'))
    if rr.get('status') != 'complete' or rr.get('output', {}).get('sha256') != sha:
        raise SystemExit(f'{ranker}/run.json: status {rr.get("status")!r} / output sha256 do not match ranker_v4b.pkl')
    used = {k: rr['inputs'].get(k) for k in ('fpnet_a.pt', 'fpnet_b.pt', 'fe_D.pt')}
    want = {'fpnet_a.pt': B.OUR_NETS['fpnet_a.pt'][1], 'fpnet_b.pt': B.OUR_NETS['fpnet_b.pt'][1], 'fe_D.pt': B.FE_D[1]}
    if used != want:
        raise SystemExit(f'{ranker}: rows built with {used}, not with our A / B and the public fe_D {want}')
    d = os.path.join(out, CANDIDATE_SLUG)
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(os.path.join(d, B.OUT_DIR))
    for n in BUNDLE_FILES:
        shutil.copyfile(os.path.join(ranker, n), os.path.join(d, B.OUT_DIR, n))
    nets = {k: dict(dataset=B.ENGINE1 if v[0].startswith('casmi26-r0-engine1/') else B.V4B, path=v[0], sha256=v[1])
            for k, v in ARMS['ours'].items() if k != 'ranker'}
    json.dump(dict(ranker=dict(path=f'{B.OUT_DIR}/ranker_v4b.pkl', sha256=sha, size=os.path.getsize(os.path.join(ranker, 'ranker_v4b.pkl'))),
                   nets=nets, rows_built_with=used, note='the ours arm of accept_job.py pairs this ranker with these nets'),
              open(os.path.join(d, 'NETS.json'), 'w'), indent=1)
    json.dump(dict(title=CANDIDATE_SLUG, id=f'{user}/{CANDIDATE_SLUG}', isPrivate=True, licenses=[dict(name='other')]),
              open(os.path.join(d, 'dataset-metadata.json'), 'w'), indent=1)
    return d


def merge(paths):
    """One arm's rows from one or more kernel outputs (ranks_<arm>.npz), in query order. A file without the qidx column is
    the whole-list kernel of v1 (queries 0..n-1). Refused unless the parts cover queries 0..of-1 exactly once."""
    parts, of = [], set()
    for p in paths:
        z = dict(np.load(p))
        rec = os.path.join(os.path.dirname(os.path.abspath(p)), os.path.basename(p).replace('ranks_', 'accept_').replace('.npz', '.json'))
        if os.path.isfile(rec):
            of.add(json.load(open(rec))['of'])
        if 'qidx' not in z:
            z['qidx'] = np.arange(len(z['sid']))
        parts.append(z)
    q = np.concatenate([z['qidx'] for z in parts])
    o = np.argsort(q, kind='stable')
    n = of.pop() if len(of) == 1 else None
    if len(of) or (n is not None and not np.array_equal(q[o], np.arange(n))) or not np.array_equal(q[o], np.arange(len(q))):
        raise SystemExit(f'the parts {paths} do not cover the query list exactly once (of {n}): run the missing range with kernel --range')
    return {k: np.concatenate([np.asarray(z[k]) for z in parts])[o] for k in parts[0]}


def align(pub, ours):
    """Paired arrays of the two arms on the same queries (refused if the query lists differ)."""
    key = lambda z: list(zip(*(np.asarray(z[k]).tolist() for k in ('set', 'sid', 'regime', 'qlib', 'seed'))))
    kp, ko = key(pub), key(ours)
    if kp != ko:
        raise SystemExit(f'the arms ranked different queries ({len(kp)} public, {len(ko)} ours): rerun the shorter arm')
    return kp


def summarize(pub, ours, ranker_sha256=None):
    align(pub, ours)
    rp, ro = NA.rr25(np.where(pub['rank'] > 0, pub['rank'], 10 ** 6)), NA.rr25(np.where(ours['rank'] > 0, ours['rank'], 10 ** 6))
    sets = np.asarray(pub['set'])
    out = dict(rule=dict(limit_mean=LIMIT_MEAN, clearly_worse='stratum 95 % interval entirely below 0', n_boot=N_BOOT,
                         resample='structures', seed=0, sets={k: v['strata'] for k, v in SETS.items()}),
               ranker_sha256=ranker_sha256, sets={})
    ok = True
    for name, spec in SETS.items():
        m = sets == name
        if not m.any():
            raise SystemExit(f'set {name} is empty')
        sid = np.asarray(pub['sid'])[m]; d = (ro - rp)[m]
        mean, lo, hi = NA.boot_diff(d, sid, N_BOOT)
        strata = {}
        lab = np.asarray(pub[spec['strata']])[m]
        for s in sorted(set(lab.tolist())):
            k = lab == s
            sm, slo, shi = NA.boot_diff(d[k], sid[k], N_BOOT)
            strata[s] = dict(n=int(k.sum()), public=float(rp[m][k].mean()), ours=float(ro[m][k].mean()), diff=sm, ci95=[slo, shi],
                             top1_public=float((np.asarray(pub['rank'])[m][k] == 1).mean()),
                             top1_ours=float((np.asarray(ours['rank'])[m][k] == 1).mean()), clearly_worse=bool(shi < 0))
        p = bool(mean >= LIMIT_MEAN and not any(v['clearly_worse'] for v in strata.values()))
        out['sets'][name] = dict(n=int(m.sum()), structures=int(len(set(sid.tolist()))), public=float(rp[m].mean()), ours=float(ro[m].mean()),
                                 diff=mean, ci95=[lo, hi], strata=strata, pass_=p)
        ok = ok and p
    out['pass'] = bool(ok)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    k = sub.add_parser('kernel'); k.add_argument('--arm', choices=sorted(ARMS), required=True)
    k.add_argument('--range', default=None, help='a:b: only queries a..b-1 of the fixed list (one kernel cannot rank all 3,551 within '
                                                  'the 11.3 h cap); summarize merges the parts')
    k.add_argument('--ranker_source', default=None, help='ours: kernel:<user>/<slug> or <user>/<dataset> holding '
                                                         f'{B.OUT_DIR}/ranker_v4b.pkl (default the fit kernel)')
    k.add_argument('--out', default=os.path.join(B.REPO, 'data', 'r0', 'e1ranker', 'jobs')); k.add_argument('--user', default=B.USER)
    g = sub.add_parser('stage', help='the private dataset carrying a locally fitted ranker to the ours kernels')
    g.add_argument('--ranker', required=True, help='the fit bundle (runpod_job.py fit: data/r0/e1ranker/fit/working/casmi26-r0-e1-ranker)')
    g.add_argument('--out', default=os.path.join(B.REPO, 'data', 'r0', 'e1ranker', 'candidate')); g.add_argument('--user', default=B.USER)
    s = sub.add_parser('summarize'); s.add_argument('--public', required=True, help='comma list of ranks_public.npz parts')
    s.add_argument('--ours', required=True, help='comma list of ranks_ours.npz parts')
    s.add_argument('--ranker_sha256', default=None, help="our ranker_v4b.pkl (default: from the ours arm's accept_ours.json)")
    s.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    if a.cmd == 'kernel':
        print('wrote', kernel(a.arm, a.out, a.user, a.ranker_source, tuple(int(x) for x in a.range.split(':')) if a.range else None))
        return 0
    if a.cmd == 'stage':
        print('wrote', stage(a.ranker, a.out, a.user))
        return 0
    pub, ours = merge(a.public.split(',')), merge(a.ours.split(','))
    sha = a.ranker_sha256
    if sha is None:
        shas = {json.load(open(r))['models']['ranker']['sha256'] for r in (os.path.join(os.path.dirname(os.path.abspath(p)), 'accept_ours.json')
                                                                            for p in a.ours.split(',')) if os.path.isfile(r)}
        if len(shas) > 1:
            raise SystemExit(f'the ours parts ranked with different rankers: {shas}')
        sha = shas.pop() if shas else None
    res = summarize(pub, ours, sha)
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        open(a.out, 'w').write(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
