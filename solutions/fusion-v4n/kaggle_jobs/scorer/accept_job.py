"""Paired acceptance of our retrained neural spectrum scorers against sanpier's public weights: a private CPU kernel that scores the trainer's held-out identities with every checkpoint, and the local bootstrap summary.

Rule (fixed 2026-11-08 before any number of our nets existed; README.md "Acceptance rule"):
  queries   all 27,383 `validation` identities of the prepared cache (split seed 20261023 = sanpier's holdout; neither the
            public holdout model nor ours saw them). One query per identity: mean spectrum embedding and mean fingerprint
            prediction over its competition spectra, against the trainer's own diagnostic candidates
            (train.candidate_sets with max_validation_molecules = all: truth + 255), score M.z / T + w * fp.p / bits, the
            trainer's pessimistic tie rule. The first 1,000 are the trainer's diagnostic set (candidate digest checked; the
            public holdout model must reproduce its logged 0.4844).
  paired    RR@25 ours - public, mean and 95 % bootstrap interval (2,000 resamples, seed 0, resampling structures,
            percentile 2.5 / 97.5). Decision pair: ours best_validation_model.pt vs public best_validation_model.pt
            (holdout twins). Reported without decision: ours best vs public final_model.pt (in-sample on the public side)
            and ours final vs public final (both in-sample).
  strata    mass < 300 / 300-500 / >= 500 Da; same-formula decoys 0 / 1-31 / >= 32; diag1000.
  PASS      mean >= -0.010 and no stratum clearly worse (95 % interval entirely below 0). Applied to s16 (decision) and
            reported for s80.
  blend     0.5 * z(public) + 0.5 * z(ours), z per query (ddof 0, clip +-5): (a) re-ranks ranks 2-25 of the public
            scorer's order (leader pinned, z over those 24), (b) over all 256 candidates; paired blend - public alone.
            Lever label (s80): `supports` if (a)'s interval lies entirely above 0, else `no evidence`.

    python solutions/fusion-v4n/kaggle_jobs/scorer/accept_job.py kernel --nets s16,s80 [--sources s16=<user>/<dataset>,...]
    kaggle kernels push -p data/r0/scorer/jobs/casmi26-r0-scorer-accept
    python solutions/fusion-v4n/kaggle_jobs/scorer/accept_job.py summarize --scores <dir with scores_*.npz> [--out ACCEPT.json]
Local check: CASMI_JOB_INPUT=<mock input> CASMI_JOB_WORKING=<dir> CASMI_JOB_TMP=<dir> CASMI_JOB_LIMIT=<n queries> python <kernel>.py
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('scorer_build_job', os.path.join(HERE, 'build_job.py'))
B = sys.modules.get('scorer_build_job') or importlib.util.module_from_spec(_spec)
if 'scorer_build_job' not in sys.modules:
    sys.modules['scorer_build_job'] = B; _spec.loader.exec_module(B)

SLUG = 'casmi26-r0-scorer-accept'
LIMIT_MEAN = -0.010
N_BOOT = 2000
PUBLIC_DIAG_MRR = 0.48440741342338733          # sanpier training_result.json best_diagnostic_mrr25 (epoch 16)
MASS_BINS = [('mass_lt300', 0, 300), ('mass_300_500', 300, 500), ('mass_ge500', 500, np.inf)]
ISO_BINS = [('isomers_0', 0, 1), ('isomers_1_31', 1, 32), ('isomers_ge32', 32, 10 ** 9)]
Z_CLIP = 5.0
# validation_candidates.npz of the published run with every set sorted (order-free digest)
VALCAND_SET_DIGEST = 'dcbf20b0b322e55236ebbaa9fba487b55cfaff5bd4d52611f9403de18781f22c'

KBODY = r'''
import numpy as np, pandas as pd, torch
torch.set_num_threads(os.cpu_count() or 4)
LIMIT = int(os.environ.get('CASMI_JOB_LIMIT', '0'))
sys.path.insert(0, KIT)
import train
from model import SpectrumCandidateModel
assert os.path.dirname(os.path.abspath(train.__file__)) == KIT
PREPD = os.path.dirname(find(f"{PREP['folder']}/run.json")); prep_run = json.load(open(os.path.join(PREPD, 'run.json')))
assert prep_run['status'] == 'complete' or prep_run.get('dry'), prep_run['status']
for f, want in prep_run['files'].items():
    assert sha256(os.path.join(PREPD, 'work', f)) == want['sha256'], f
cfg = dict(PUBLISHED_CFG, work=os.path.join(PREPD, 'work'))
data = train.Data(cfg)
t = time.time()
cand = train.candidate_sets(data, dict(cfg, max_validation_molecules=len(data.val)))
qids = np.array(list(cand), np.int64)
h = hashlib.sha256(); hs = hashlib.sha256()
for i in qids[:cfg['max_validation_molecules']]:
    h.update(str(int(i)).encode()); h.update(np.ascontiguousarray(cand[int(i)]).astype('<i8').tobytes())
    hs.update(str(int(i)).encode()); hs.update(np.sort(cand[int(i)]).astype('<i8').tobytes())
# the order inside a set follows last-ulp mass ties (this Mac's RDKit differs in 0.24 % of the masses: 26 of 1,000 sets reordered,
# none changed); the rank of the truth does not depend on that order, so the set digest is the one that matters
diag_digest_ok = h.hexdigest() == VALCAND_DIGEST; diag_set_ok = hs.hexdigest() == VALCAND_SET_DIGEST
log('candidate sets', len(qids), '%.0f s' % (time.time() - t), 'diag1000 digest', 'equals' if diag_digest_ok else 'DIFFERS from',
    'the published run; as sets', 'equal' if diag_set_ok else 'DIFFERENT')
if LIMIT:
    qids = qids[:LIMIT]
C = np.stack([cand[int(i)] for i in qids])
src = data.spec.source.values
rows, owner = [], []
for q, i in enumerate(qids):
    sr = data.by_mol[int(i)]; sr = sr[src[sr] == 0]
    rows.append(sr); owner.append(np.full(len(sr), q))
rows = np.concatenate(rows); owner = np.concatenate(owner); nspec = np.bincount(owner, minlength=len(qids))
keep = nspec > 0                                   # the trainer skips identities without a competition spectrum
formula = pd.factorize(data.mol.formula)[0]      # integer codes (the column may be Arrow-backed)
meta = dict(qid=qids, key=np.asarray(data.mol.key, dtype=str)[qids], mass=np.asarray(data.mol.mass, dtype=float)[qids],
            n_same=(formula[C[:, 1:]] == formula[qids][:, None]).sum(1), n_spec=nspec, diag=np.arange(len(qids)) < cfg['max_validation_molecules'])
log('queries', len(qids), 'with spectra', int(keep.sum()), 'spectra', len(rows))
fp_all = np.load(os.path.join(PREPD, 'work', 'fingerprints.npy'), mmap_mode='r')


@torch.inference_mode()
def score(path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    m = SpectrumCandidateModel(PUBLISHED_CFG); m.load_state_dict(ck['state_dict']); m.eval()
    M = torch.cat([m.encode_molecules(torch.tensor(np.asarray(fp_all[s:s + 16384]), dtype=torch.float32))
                   for s in range(0, len(fp_all), 16384)])
    zs = torch.zeros(len(qids), PUBLISHED_CFG['embedding'], dtype=torch.float64); ps = torch.zeros(len(qids), PUBLISHED_CFG['fp_bits'], dtype=torch.float64)
    for s in range(0, len(rows), 1024):
        z, p = m.encode_spectra(*data.batch(rows[s:s + 1024], 'cpu'))
        o = torch.as_tensor(owner[s:s + 1024]); zs.index_add_(0, o, z.double()); ps.index_add_(0, o, p.double())
    n = torch.as_tensor(np.maximum(nspec, 1), dtype=torch.float64)[:, None]
    zm = (zs / n).float(); pm = (ps / n).float()
    out = np.zeros(C.shape, np.float32)
    for s in range(0, len(qids), 64):
        c = C[s:s + 64]
        f = torch.tensor(np.asarray(fp_all[c.reshape(-1)]), dtype=torch.float32).reshape(len(c), c.shape[1], -1)
        sc = torch.einsum('bkd,bd->bk', M[torch.as_tensor(c)], zm[s:s + 64]) / PUBLISHED_CFG['temperature'] \
            + PUBLISHED_CFG['fp_score_weight'] * torch.einsum('bkf,bf->bk', f, pm[s:s + 64]) / PUBLISHED_CFG['fp_bits']
        out[s:s + 64] = sc.numpy()
    return out, dict(epoch=ck.get('epoch'), stage=ck.get('stage'))


def mrr(sc, mask):
    r = 1 + (sc[:, 1:] >= sc[:, :1]).sum(1)
    return float(np.where(r <= 25, 1.0 / r, 0.0)[mask].mean())


models = {'public_best': (find('casmi_spectrum_model_v1/best_validation_model.pt'), PUBLIC_WEIGHTS['best_validation_model.pt']),
          'public_final': (find('casmi_spectrum_model_v1/final_model.pt'), PUBLIC_WEIGHTS['final_model.pt'])}
for k in NETS:
    for tag, f in (('best', 'best_validation_model.pt'), ('final', 'final_model.pt')):
        models[f'{k}_{tag}'] = (find(f"{BUNDLES[k]}/{f}"), None)
    bcfg = json.load(open(os.path.join(os.path.dirname(models[f'{k}_best'][0]), 'config.json')))
    arch = ['fp_bits', 'max_peaks', 'width', 'heads', 'layers', 'embedding', 'dropout', 'temperature', 'fp_score_weight']
    assert all(bcfg[a] == PUBLISHED_CFG[a] for a in arch), f'{k}: architecture keys differ from the published config'
os.makedirs(os.path.join(W, 'scores'), exist_ok=True)
raw = dict(diag_digest_ok=diag_digest_ok, diag_set_digest_ok=diag_set_ok, n_queries=len(qids), n_with_spectra=int(keep.sum()), limit=LIMIT, models={},
           prep=dict(status=prep_run['status'], checks=prep_run['checks']), code_files=CODE_FILES, builder=BUILDER)
for name, (path, want) in models.items():
    got = sha256(path)
    assert want is None or got == want, f'{name}: {got} != {want}'
    t = time.time(); sc, info = score(path)
    np.savez_compressed(os.path.join(W, 'scores', f'scores_{name}.npz'), scores=sc, keep=keep, **meta)
    raw['models'][name] = dict(path=path, sha256=got, **info, seconds=time.time() - t, mrr25_all=mrr(sc, keep),
                               mrr25_diag1000=mrr(sc, keep & meta['diag']))
    log(name, raw['models'][name])
    json.dump(raw, open(os.path.join(W, 'accept_raw.json'), 'w'), indent=1)
pd_ = raw['models']['public_best']['mrr25_diag1000']
raw['public_best_reproduces_log'] = dict(ours=pd_, logged=PUBLIC_DIAG_MRR, ok=abs(pd_ - PUBLIC_DIAG_MRR) < 0.005)
json.dump(raw, open(os.path.join(W, 'accept_raw.json'), 'w'), indent=1)
shutil.rmtree(KIT, ignore_errors=True)
log('done', raw['public_best_reproduces_log'])
'''


def write_kernel(nets, sources, out, user):
    """sources: {net: 'kernel:<user>/<slug>' or '<user>/<dataset>'} holding <bundle>/best_validation_model.pt and final_model.pt."""
    _, files = B.write_code_dataset(out, user)
    mounts = [B.CODE_SLUG, B.SANPIER.split('/')[1], B.PREP['kernel']] + [s.split('/')[-1] for s in sources.values()]
    c = B.consts(files, user, mounts)
    c.update(VALCAND_SET_DIGEST=VALCAND_SET_DIGEST, NETS=list(nets), BUNDLES={k: B.NETS[k]['bundle'] for k in nets}, PUBLIC_WEIGHTS=B.PUBLIC_WEIGHTS, PUBLIC_DIAG_MRR=PUBLIC_DIAG_MRR)
    hdr = ("r0b scorer acceptance: sanpier's held-out identities scored with the public weights and ours (CPU). "
           "Generated by solutions/fusion-v4n/kaggle_jobs/scorer/accept_job.py, do not edit.")
    text = '\n'.join([f'"""{hdr}"""'] + [f'{k} = {v!r}' for k, v in c.items()] + [B.COMMON, KBODY])
    kd = os.path.join(out, SLUG); os.makedirs(kd, exist_ok=True)
    open(os.path.join(kd, f'{SLUG}.py'), 'w').write(text)
    ds = sorted({f'{user}/{B.CODE_SLUG}', B.SANPIER} | {s for s in sources.values() if not s.startswith('kernel:')})
    ks = sorted({f'{user}/{B.PREP["kernel"]}'} | {s[len('kernel:'):] for s in sources.values() if s.startswith('kernel:')})
    meta = dict(id=f'{user}/{SLUG}', title=SLUG, code_file=f'{SLUG}.py', language='python', kernel_type='script', is_private=True,
                enable_gpu=False, enable_tpu=False, enable_internet=False, dataset_sources=ds, competition_sources=[],
                kernel_sources=ks, model_sources=[])
    json.dump(meta, open(os.path.join(kd, 'kernel-metadata.json'), 'w'), indent=1)
    return kd


# ---------------------------------------------------------------------------------------------------- summary
def boot_diff(d, sid, n_boot=N_BOOT, seed=0):
    """Mean of d and its 95 % percentile interval, resampling structures (clusters) with replacement."""
    d = np.asarray(d, float); sid = np.asarray(sid)
    u, inv = np.unique(sid, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(u)); c = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), size=(n_boot, len(u)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def ranks(sc):
    """Rank of the truth (column 0) with the trainer's pessimistic ties."""
    sc = np.asarray(sc)
    return 1 + (sc[:, 1:] >= sc[:, :1]).sum(1)


def rr25(r):
    r = np.asarray(r)
    return np.where(r <= 25, 1.0 / r, 0.0)


def zrow(x):
    x = np.asarray(x, float)
    sd = np.clip(x.std(1, ddof=0, keepdims=True), 1e-6, None)
    return np.clip((x - x.mean(1, keepdims=True)) / sd, -Z_CLIP, Z_CLIP)


def order_pessimistic(sc):
    """Per-row candidate order by descending score; the truth (column 0) goes after the candidates it ties with."""
    sc = np.asarray(sc, float)
    g = np.zeros_like(sc); g[:, 0] = 1
    return np.lexsort((g, -sc), axis=1)


def rank_from_order(order):
    return 1 + np.argmax(order == 0, axis=1)


def blend_ranks_2_25(pub, ours, w=0.5):
    """Ranks 2-25 of the public scorer's order re-ordered by w*z(public) + (1-w)*z(ours) over those 24; the rest kept."""
    order = order_pessimistic(pub)
    mid = order[:, 1:25]
    rows = np.arange(len(pub))[:, None]
    b = w * zrow(pub[rows, mid]) + (1 - w) * zrow(ours[rows, mid])
    g = (mid == 0).astype(float)
    mid2 = np.take_along_axis(mid, np.lexsort((g, -b), axis=1), axis=1)
    return rank_from_order(np.concatenate([order[:, :1], mid2, order[:, 25:]], axis=1))


def blend_ranks_full(pub, ours, w=0.5):
    return ranks(w * zrow(pub) + (1 - w) * zrow(ours))


def strata_masks(meta):
    m = {'diag1000': np.asarray(meta['diag'], bool)}
    for name, lo, hi in MASS_BINS:
        m[name] = (meta['mass'] >= lo) & (meta['mass'] < hi)
    for name, lo, hi in ISO_BINS:
        m[name] = (meta['n_same'] >= lo) & (meta['n_same'] < hi)
    return m


def paired(r_ours, r_pub, meta, keep):
    """Paired RR@25 summary of two rank vectors over the kept queries, with the strata and the pass rule."""
    o, p = rr25(r_ours)[keep], rr25(r_pub)[keep]; sid = np.asarray(meta['qid'])[keep]
    out = dict(strata={})
    for name, mask in strata_masks(meta).items():
        mk = mask[keep]
        if not mk.any():
            continue
        m, lo, hi = boot_diff((o - p)[mk], sid[mk])
        out['strata'][name] = dict(n=int(mk.sum()), public=float(p[mk].mean()), ours=float(o[mk].mean()), diff=m, ci95=[lo, hi],
                                   clearly_worse=bool(hi < 0))
    m, lo, hi = boot_diff(o - p, sid)
    out['all'] = dict(n=int(len(o)), public=float(p.mean()), ours=float(o.mean()), diff=m, ci95=[lo, hi],
                      top1_public=float((np.asarray(r_pub)[keep] == 1).mean()), top1_ours=float((np.asarray(r_ours)[keep] == 1).mean()))
    out['pass'] = bool(m >= LIMIT_MEAN and not any(s['clearly_worse'] for s in out['strata'].values()))
    return out


def summarize(S):
    """S: {model name: npz-like with scores, keep, qid, mass, n_same, diag}. Returns the acceptance record."""
    base = S['public_best']
    keep = np.asarray(base['keep'], bool)
    meta = {k: np.asarray(base[k]) for k in ('qid', 'mass', 'n_same', 'diag')}
    for n, z in S.items():
        assert np.array_equal(np.asarray(z['qid']), meta['qid']), f'{n}: query order differs'
    R = {n: ranks(z['scores']) for n, z in S.items()}
    nets = sorted({n.rsplit('_', 1)[0] for n in S} - {'public'})
    res = dict(rule=dict(limit_mean=LIMIT_MEAN, clearly_worse='stratum 95 % interval entirely below 0', n_boot=N_BOOT,
                         resample='structures', seed=0, decision_pair='ours best_validation_model.pt vs public best_validation_model.pt',
                         blend='0.5 z(public) + 0.5 z(ours), per query, ddof 0, clip 5', lever='supports if ranks 2-25 blend interval > 0'),
               public=dict(best_mrr25=float(rr25(R['public_best'])[keep].mean()),
                           best_mrr25_diag1000=float(rr25(R['public_best'])[keep & meta['diag']].mean()), logged_diag1000=PUBLIC_DIAG_MRR),
               nets={})
    for k in nets:
        rec = {}
        if f'{k}_best' in R:
            rec['decision'] = paired(R[f'{k}_best'], R['public_best'], meta, keep)
            rec['pass'] = rec['decision']['pass']
            rec['info_best_vs_public_final'] = paired(R[f'{k}_best'], R['public_final'], meta, keep) if 'public_final' in R else None
            pub, ours = np.asarray(S['public_best']['scores'], float), np.asarray(S[f'{k}_best']['scores'], float)
            rec['blend_ranks_2_25'] = paired(blend_ranks_2_25(pub, ours), R['public_best'], meta, keep)
            rec['blend_full'] = paired(blend_ranks_full(pub, ours), R['public_best'], meta, keep)
            rec['lever'] = 'supports' if rec['blend_ranks_2_25']['all']['ci95'][0] > 0 else 'no evidence'
        if f'{k}_final' in R and 'public_final' in R:
            rec['info_final_vs_public_final_in_sample'] = paired(R[f'{k}_final'], R['public_final'], meta, keep)
        res['nets'][k] = rec
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    k = sub.add_parser('kernel'); k.add_argument('--nets', default='s16,s80')
    k.add_argument('--sources', default='', help='net=kernel:<user>/<slug> or net=<user>/<dataset>, comma separated (default: the training kernels)')
    k.add_argument('--out', default=os.path.join(B.REPO, 'data', 'r0', 'scorer', 'jobs')); k.add_argument('--user', default=B.USER)
    s = sub.add_parser('summarize'); s.add_argument('--scores', required=True); s.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    if a.cmd == 'kernel':
        nets = a.nets.split(',')
        src = {n: f"kernel:{a.user}/{B.NETS[n]['kernel']}" for n in nets}
        for kv in filter(None, a.sources.split(',')):
            n, v = kv.split('='); src[n] = v
        print('wrote', write_kernel(nets, src, a.out, a.user), src)
        return
    S = {f[7:-4]: np.load(os.path.join(a.scores, f)) for f in sorted(os.listdir(a.scores)) if f.startswith('scores_') and f.endswith('.npz')}
    txt = json.dumps(summarize(S), indent=1)
    print(txt)
    if a.out:
        open(a.out, 'w').write(txt)


if __name__ == '__main__':
    main()
