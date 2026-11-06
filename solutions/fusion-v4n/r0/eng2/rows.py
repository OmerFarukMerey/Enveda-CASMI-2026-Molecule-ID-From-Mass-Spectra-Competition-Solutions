"""Rows driver for engine 2: regenerates rank_train.npz (31 cols, FP logits) and sim_rank_rows_nofp.npz (51 cols, no FP) with the frozen engine.

Steps (each resumable; `run` chains them):
  prepare   frozen load_library / build_pool / build_index on train.parquet + the three candidate tables -> cache
  select    query sets A, B, EVAL and the seven #22 sets (rows_select.py) -> <work>/queries.json
  work      one shard of molecules: frozen compute_channels under the regime masks for every (regime, N_ANALOG),
            frozen compute_frag, frozen BLOCKS -> <work>/shards/shard_NNNN.npz (atomic; existing shards are skipped)
  assemble  per (N_ANALOG, class-1 rule): the two row files + eval_rows.npz, self-checks (a failure fails the build),
            BUILD.json next to each output

  python solutions/fusion-v4n/r0/eng2/rows.py run --nets DIR [--tables ours|public] [--seed 0] [--workers 3]
      [--n-analog 80 200] [--out data/r0/rows] [--work data/r0/rows/_work/<tables>] [--variant-suffix '']
      [--pool-subset full|legacy] [--base-out DIR]

Outputs: <out>/n<N>/ (class-1 = the truth's spectra in the query library hidden; the default) and <out>/n<N>_c1q/
(class-1 = only the query spectra hidden), each with rank_train.npz, sim_rank_rows_nofp.npz, eval_rows.npz, BUILD.json.
--variant-suffix S names them <out>/n<N>S/ and <out>/n<N>S_c1q/ instead (e.g. _own for rows built on other nets beside
the existing ones; datasets.py --rows-variant takes the folder name).

--pool-subset legacy (default full) rebuilds only rank_train.npz with the candidate windows restricted to the pool the
public rank_train.npz was built on: training structures U the COCONUT table, exact mass 80-1400 Da (no ChEBI/LMSD or
PubChemLite entries; rows_engine.legacy_pool_mask). Only the 819 A/B molecules are computed; the query lists, channels,
logits and regimes are those of the full-pool build. sim_rank_rows_nofp.npz and eval_rows.npz are copied unchanged
from the full-pool build of the same N_ANALOG and class-1 rule (<base-out>/n<N>[_c1q]/, default --base-out = --out;
--base-n-analog M takes them from n<M>[_c1q]/ instead, e.g. 200 = the run-time N_ANALOG), so evaluation stays on the
run-time pool. Use its own --work and a --variant-suffix (e.g. _lp).

--class1-lib adds a third class-1 rule, 'c1lib': the whole query library hidden (every structure's spectra in it, from
the library channel and from the analog representatives, which are rebuilt by the frozen _reps without that library;
cached in <work>/libreps/<lib>/). Output n<N><suffix>_c1lib/; under --pool-subset its #22 and eval rows come from
n<N>/ (the default class-1 build). This is the class-1 the public B rows show.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
DATA = os.environ.get('CASMI_DATA', os.path.join(REPO, 'data'))

TABLES = {
    'ours': dict(coco=os.path.join(DATA, 'r0', 'coconut-casmi26-candidates'),
                 bio=os.path.join(DATA, 'r0', 'casmi-chebi-lmsd-structures'),
                 pcl=os.path.join(DATA, 'r0', 'casmi26-pubchemlite-cc0-candidate-fingerprints')),
    'public': dict(coco=os.path.join(DATA, 'external', 'coconut-casmi26-prvsiyan'),
                   bio=os.path.join(DATA, 'external', 'sergiomalv__casmi-chebi-lmsd-structures'),
                   pcl=os.path.join(DATA, 'external', 'franciscoangulo__casmi26-pubchemlite-cc0-candidate-fingerprints')),
}
SHARD = 20
C1_RULES = (('c1', ''), ('c1q', '_c1q'))
C1LIB_RULE = ('c1lib', '_c1lib')        # --class1-lib: class-1 = the whole query library hidden
REP_KEYS = ('rep', 'rep_p', 'rep_nm', 'roff', 'rmz', 'rit')


def c1_rules(cfg):
    return C1_RULES + ((C1LIB_RULE,) if cfg.get('class1_lib') else ())


def libreps_dir(work, lib):
    return os.path.join(work, 'libreps', lib)


def build_libreps(a, cfg, Q):
    """Representative sets without each query library of the computed molecules (<work>/libreps/<lib>/, atomic)."""
    import rows_cache as C
    import rows_engine as R
    libs = sorted({m['qlib'] for m in Q['molecules'] if cfg['pool_subset'] == 'full' or is_rank_molecule(m)})
    todo = [lb for lb in libs if not os.path.exists(os.path.join(libreps_dir(a.work, lb), 'DONE'))]
    if not todo:
        return libs
    L, M, I, POOL, man = C.load(a.cache)
    for lb in todo:
        t0 = time.time()
        d = libreps_dir(a.work, lb)
        tmp = d + '.tmp'
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        reps = R.library_reps(L, np.asarray(M['lib']) != M['lib_names'].index(lb))
        for name, rr in reps.items():
            for k in REP_KEYS:
                np.save(os.path.join(tmp, f'{name}_{k}.npy'), np.asarray(rr[k]))
        open(os.path.join(tmp, 'DONE'), 'w').write(f'{len(reps["all"]["rep"])} representatives, {time.time() - t0:.0f}s\n')
        shutil.rmtree(d, ignore_errors=True)
        os.replace(tmp, d)
        print(f'library representatives without {lb}: {len(reps["all"]["rep"])}, {time.time() - t0:.0f}s', flush=True)
    return libs


def load_libreps(work, lib):
    d = libreps_dir(work, lib)
    if not os.path.exists(os.path.join(d, 'DONE')):
        raise SystemExit(f'{d} missing (run builds it)')
    return {name: {k: np.load(os.path.join(d, f'{name}_{k}.npy'), mmap_mode='r' if k in ('rmz', 'rit', 'roff') else None)
                   for k in REP_KEYS} for name in ('all', 'pos', 'neg')}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        c = subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        d = subprocess.run(['git', '-C', REPO, 'status', '--porcelain', '--', os.path.relpath(HERE, REPO)],
                           capture_output=True, text=True).stdout.strip()
        return dict(commit=c, driver_dirty=bool(d))
    except OSError:
        return dict(commit=None, driver_dirty=None)


def frozen_hashes():
    return {os.path.basename(p): sha256(p) for p in sorted(glob.glob(os.path.join(HERE, 'frozen', '*.py')))}


def code_hashes():
    return {os.path.basename(p): sha256(p) for p in sorted(glob.glob(os.path.join(HERE, 'rows*.py')))}


def net_paths(nets):
    paths = sorted(glob.glob(os.path.join(nets, 'fp_*.pt')))
    names = [os.path.basename(p) for p in paths]
    if not any('merged' in n for n in names) or not any('merged' not in n for n in names):
        raise SystemExit(f'{nets}: need at least one single and one merged fp_*.pt, found {names}')
    return paths


# ------------------------------------------------------------------------------------------------ prepare / select
def cmd_prepare(a):
    import rows_cache as C
    t = TABLES[a.tables]
    for d in t.values():
        if not os.path.isdir(d):
            raise SystemExit(f'table folder missing: {d}')
        if a.tables == 'ours' and not os.path.exists(os.path.join(d, 'BUILD.json')):
            raise SystemExit(f'{d} has no BUILD.json (table build not finished)')
    if os.path.exists(os.path.join(a.cache, 'MANIFEST.json')):
        print('cache present:', a.cache)
        return
    bits = os.path.join(t['coco'], 'fp_bits.npy')
    man = C.prepare(a.train, t['coco'], t['bio'], t['pcl'], bits, a.cache, a.workers)
    print('cache ready', json.dumps(man['counts']), f"{man['seconds']}s")


def cmd_select(a):
    import rows_cache as C
    import rows_select as S
    qp = os.path.join(a.work, 'queries.json')
    if os.path.exists(qp):
        print('queries present:', qp)
        return
    t0 = time.time()
    L, M, I, POOL, man = C.load(a.cache)
    ik = C.load_ik(a.cache)
    sel = S.Selector(L, M, POOL, ik)
    sp = a.split
    forced = open(os.path.join(sp, 'forced_keys.txt')).read().split()
    extra = open(os.path.join(sp, 'val_extra_keys.txt')).read().split()
    res = S.select(sel, forced, extra, a.seed)
    mols, by_key = [], {}

    def add(m, **flags):
        k = (m['key'], m['qlib'], tuple(m['rows']))
        if k not in by_key:
            by_key[k] = dict(m, qid=len(mols), need31=False, need51=False, member=[])
            mols.append(by_key[k])
        e = by_key[k]
        for f, v in flags.items():
            e[f] = e[f] or v
        return e

    for i, m in enumerate(res['A']):
        add(m, need31=True)['member'].append(['A', i])
    for i, m in enumerate(res['B']):
        add(m, need31=True)['member'].append(['B', i])
    for s, lst in res['S22'].items():
        for i, m in enumerate(lst):
            add(m, need51=True)['member'].append([s, i])
    for i, m in enumerate(res['EVAL']):
        add(m, need31=True, need51=True)['member'].append(['EVAL', i])
    os.makedirs(a.work, exist_ok=True)
    out = dict(seed=a.seed, cache=os.path.abspath(a.cache), cache_manifest_sha256=sha256(os.path.join(a.cache, 'MANIFEST.json')),
               split={n: sha256(os.path.join(sp, n)) for n in ('val_keys.txt', 'forced_keys.txt', 'val_extra_keys.txt')},
               report=res['report'], molecules=mols, seconds=round(time.time() - t0, 1))
    tmp = qp + '.tmp'
    json.dump(out, open(tmp, 'w'))
    os.replace(tmp, qp)
    print('queries', json.dumps(res['report']), f'{len(mols)} unique molecules')


# ------------------------------------------------------------------------------------------------ pool subset
def pool_subset_of(work):
    """The pool subset a work dir was started with (config.json; 'full' when absent)."""
    p = os.path.join(work, 'config.json')
    return json.load(open(p)).get('pool_subset', 'full') if os.path.exists(p) else 'full'


def subset_mask_path(work):
    return os.path.join(work, 'pool_subset.npy')


def is_rank_molecule(m):
    """A molecule of rank_train.npz (set A or B)."""
    return any(s in ('A', 'B') for s, _ in m['member'])


def make_subset_mask(a):
    """Write <work>/pool_subset.npy (bool per pool entry) for --pool-subset; returns its summary for config.json."""
    import pickle
    import rows_cache as C
    import rows_engine as R
    if a.pool_subset != 'legacy':
        raise SystemExit(f'unknown pool subset {a.pool_subset}')
    man = json.load(open(os.path.join(a.cache, 'MANIFEST.json')))
    coco_meta = man['tables']['coco_meta.pkl']['path']
    if sha256(coco_meta) != man['tables']['coco_meta.pkl']['sha256']:
        raise SystemExit(f'{coco_meta} changed since the cache was prepared')
    coco_keys = pickle.load(open(coco_meta, 'rb'))['keys']      # the table the frozen build_pool reads the same way
    pool_keys = C.load_strs(os.path.join(a.cache, 'P_keys'))
    mass = np.load(os.path.join(a.cache, 'P_mass.npy'))
    mask = R.legacy_pool_mask(pool_keys, mass, coco_keys, C.load_ik(a.cache))
    p = subset_mask_path(a.work)
    tmp = p[:-4] + '.tmp.npy'
    np.save(tmp, mask)
    os.replace(tmp, p)
    return dict(rule='legacy: training structures U COCONUT table, exact mass 80-1400 Da', n_pool=int(len(mask)),
                n_subset=int(mask.sum()), mask_sha256=sha256(p), coco_meta_sha256=man['tables']['coco_meta.pkl']['sha256'])


def shard_ids(Q, subset):
    """Shards to compute: all of them, or only those holding a rank_train.npz molecule under a pool subset."""
    n_sh = (len(Q['molecules']) + SHARD - 1) // SHARD
    if subset == 'full':
        return list(range(n_sh))
    return sorted({m['qid'] // SHARD for m in Q['molecules'] if is_rank_molecule(m)})


# ------------------------------------------------------------------------------------------------ work
def shard_path(work, k):
    return os.path.join(work, 'shards', f'shard_{k:04d}.npz')


def cmd_work(a):
    import torch
    import rows_cache as C
    import rows_engine as R
    torch.set_num_threads(max(1, a.torch_threads))
    Q = json.load(open(os.path.join(a.work, 'queries.json')))
    mols = Q['molecules'][a.shard * SHARD:(a.shard + 1) * SHARD]
    out = shard_path(a.work, a.shard)
    if os.path.exists(out):
        print('shard present', out)
        return
    subset = pool_subset_of(a.work)
    wcfg = json.load(open(os.path.join(a.work, 'config.json'))) if os.path.exists(os.path.join(a.work, 'config.json')) else {}
    lib_c1 = bool(wcfg.get('class1_lib'))
    libreps = {}
    mask = None
    if subset != 'full':
        mask = np.load(subset_mask_path(a.work))
        mols = [dict(m, need51=False) for m in mols if is_rank_molecule(m)]
    t0 = time.time()
    L, M, I, POOL, man = C.load(Q['cache'])
    R.E.POOL = POOL
    if mask is not None and len(mask) != len(POOL['mass']):
        raise SystemExit(f'{subset_mask_path(a.work)}: {len(mask)} entries, pool has {len(POOL["mass"])}')
    nets = R.load_fp_models(net_paths(a.nets)) if any(m['need31'] for m in mols) else ([], [], None)
    with_fp = (nets[0], nets[1], 'cpu')
    no_fp = ([], [], 'cpu')
    arrays, recs_all, info = {}, [], []
    for m in mols:
        te = R.query_frame(L, M, m['rows'], m['qid'])
        hidden = {reg: R.hidden_rows(reg, m['truth_rows'], m['qlib_rows'], m['rows']) for reg in R.REGIMES}
        lib_regimes = None
        if lib_c1:
            if m['qlib'] not in libreps:
                libreps[m['qlib']] = load_libreps(a.work, m['qlib'])
            lib_regimes = {C1LIB_RULE[0]: (libreps[m['qlib']], np.asarray(M['lib']) == M['lib_names'].index(m['qlib']))}
        t1 = time.time()
        with R.pool_subset(mask):
            recs = R.molecule_recs(L, I, with_fp if m['need31'] else no_fp, te, m['truth_p'], hidden, a.n_analog,
                                   lib_regimes)
        if m['need31'] and next(iter(recs.values()))['zlog'] is None:
            raise RuntimeError(f"molecule {m['qid']}: no FP logits")
        if m['truth_p'] not in set(np.asarray(next(iter(recs.values()))['cand']).tolist()):
            raise RuntimeError(f"molecule {m['qid']}: truth not in the candidate list (pool subset {subset})")
        recs_all.append((m, recs))
        info.append((m['qid'], round(time.time() - t1, 2)))
    R.E.compute_frag([r for _, recs in recs_all for r in recs.values()], 1)
    for m, recs in recs_all:
        q = m['qid']
        cand = next(iter(recs.values()))['cand']
        keys = POOL['keys'][cand]
        arrays[f'm{q}_cand'] = np.asarray(cand, np.int64)
        arrays[f'm{q}_y'] = (keys == m['key']).astype(np.int8)
        arrays[f'm{q}_target'] = np.array([next(iter(recs.values()))['target']])
        for (reg, n), r in recs.items():
            x31, x51 = R.rec_features(r, m['need31'], m['need51'])
            if x31 is not None:
                arrays[f'm{q}_{reg}_{n}_x31'] = x31
            if x51 is not None:
                arrays[f'm{q}_{reg}_{n}_x51'] = x51
            arrays[f'm{q}_{reg}_{n}_nana'] = np.array([len(r['ana']), len(r['anapol'])])
    arrays['qids'] = np.array([m['qid'] for m in mols], np.int64)
    arrays['pool_subset'] = np.array([subset])
    arrays['seconds'] = np.array([time.time() - t0])
    arrays['t_molecule'] = np.array([s for _, s in info])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + '.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, out)
    print(f'shard {a.shard}: {len(mols)} molecules, {time.time() - t0:.0f}s', flush=True)


# ------------------------------------------------------------------------------------------------ assemble
def variant_name(n, variant_suffix, c1_suffix):
    """Output folder name: n<N><variant suffix><class-1 suffix>, e.g. n200, n200_c1q, n200_own, n200_own_c1q."""
    return f'n{n}{variant_suffix}{c1_suffix}'


def load_shards(work, n_mol, ids=None):
    z = {}
    for k in (range((n_mol + SHARD - 1) // SHARD) if ids is None else ids):
        p = shard_path(work, k)
        if not os.path.exists(p):
            raise SystemExit(f'missing shard {p}')
        d = np.load(p, allow_pickle=False)
        z.update({f: d[f] for f in d.files if f.startswith('m')})
        z[f'seconds_{k}'] = float(d['seconds'][0])
    return z


def build_files(Q, Z, n, c1, rank_only=False):
    """Arrays of the three outputs for N_ANALOG n and class-1 regime c1 (rank_only: rank_train.npz only)."""
    mols = Q['molecules']
    member = {}
    for m in mols:
        for s, i in m['member']:
            member.setdefault(s, {})[i] = m
    order = lambda s: [member[s][i] for i in sorted(member.get(s, {}))]  # noqa: E731
    A, B = order('A'), order('B')
    X, Y, MM, G = [], [], [], []
    for gi0, lst in ((0, A), (len(A), B)):
        for reg, mval in ((c1, 0.0), ('c2', 1.0)):
            for i, m in enumerate(lst):
                x = Z[f"m{m['qid']}_{reg}_{n}_x31"]
                X.append(x)
                Y.append(Z[f"m{m['qid']}_y"].astype(np.float64))
                MM.append(np.full(len(x), mval))
                G.append(np.full(len(x), gi0 + i, np.int64))
    rank = dict(X=np.vstack(X).astype(np.float32), Y=np.concatenate(Y), M=np.concatenate(MM), G=np.concatenate(G))
    if rank_only:
        return rank, None, None, dict(A=A, B=B)
    import rows_select as S
    sets = [s for s, _, _ in S.SETS22]
    X, Y, SS, G, QQ, k = [], [], [], [], [], 0
    for qi, s in enumerate(sets):
        for m in order(s):
            for reg, sv in ((c1, 0), ('c2', 1)):
                x = Z[f"m{m['qid']}_{reg}_{n}_x51"]
                X.append(x)
                Y.append(Z[f"m{m['qid']}_y"])
                SS.append(np.full(len(x), sv, np.int8))
                G.append(np.full(len(x), 2 * k + sv, np.int32))
                QQ.append(np.full(len(x), qi, np.int8))
            k += 1
    sim = dict(X=np.vstack(X).astype(np.float32), Y=np.concatenate(Y).astype(np.int8), S=np.concatenate(SS),
               G=np.concatenate(G), Q=np.concatenate(QQ), blocks=np.array(['base', 'libx', 'anapol', 'fragx'], dtype='<U6'),
               sets=np.array(sets, dtype='<U11'))
    EV = order('EVAL')
    ev = dict(Y=np.concatenate([Z[f"m{m['qid']}_y"] for m in EV]),
              G=np.concatenate([np.full(len(Z[f"m{m['qid']}_y"]), i, np.int64) for i, m in enumerate(EV)]),
              cand=np.concatenate([Z[f"m{m['qid']}_cand"] for m in EV]),
              truth_p=np.array([m['truth_p'] for m in EV], np.int64),
              keys=np.array([m['key'] for m in EV], dtype='<U14'))
    for reg in ('c1', 'c1q', 'c2'):
        ev[f'X31_{reg}'] = np.vstack([Z[f"m{m['qid']}_{reg}_{n}_x31"] for m in EV]).astype(np.float32)
        ev[f'X51_{reg}'] = np.vstack([Z[f"m{m['qid']}_{reg}_{n}_x51"] for m in EV]).astype(np.float32)
    return rank, sim, ev, dict(A=A, B=B, EVAL=EV, **{s: order(s) for s in sets})


def save_npz(path, arrays):
    tmp = path[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def load_base(a, cfg, Q, lists, n, suffix):
    """The full-pool build a pool-subset build takes sim_rank_rows_nofp.npz and eval_rows.npz from, checked to share
    the cache, nets and query lists; returns (folder, its BUILD.json, {file: arrays})."""
    nb = getattr(a, 'base_n_analog', None) or n
    d = os.path.join(getattr(a, 'base_out', None) or a.out, variant_name(nb, '', suffix))
    bp = os.path.join(d, 'BUILD.json')
    if not os.path.exists(bp):
        raise SystemExit(f'pool subset {cfg["pool_subset"]}: base build {d} missing (build the full-pool rows first)')
    b = json.load(open(bp))
    if not b.get('passed') or b.get('n_analog') != nb:
        raise SystemExit(f'{d}: base build failed or has another N_ANALOG')
    if b['inputs']['cache_manifest_sha256'] != Q['cache_manifest_sha256']:
        raise SystemExit(f'{d}: base build used another engine cache')
    if {k: v['sha256'] for k, v in b['inputs']['nets'].items()} != {k: v['sha256'] for k, v in cfg['nets'].items()}:
        raise SystemExit(f'{d}: base build used other nets')
    ours = {s: [dict(key=m['key'], qlib=m['qlib'], rows=m['rows']) for m in lists[s]] for s in ('A', 'B')}
    if any(b['queries'][s] != ours[s] for s in ours):
        raise SystemExit(f'{d}: base build has other A/B query molecules')
    arrs = {}
    for f in ('sim_rank_rows_nofp.npz', 'eval_rows.npz'):
        p = os.path.join(d, f)
        if sha256(p) != b['outputs'][f]['sha256']:
            raise SystemExit(f'{p} differs from its BUILD.json')
        z = np.load(p, allow_pickle=False)
        arrs[f] = {k: z[k] for k in z.files}
    return d, b, arrs


def cmd_assemble(a):
    import rows_checks as K
    t0 = time.time()
    Q = json.load(open(os.path.join(a.work, 'queries.json')))
    cfg = json.load(open(os.path.join(a.work, 'config.json')))
    subset = cfg.get('pool_subset', 'full')
    if subset != 'full' and not a.variant_suffix:
        raise SystemExit('a pool-subset build needs a --variant-suffix (it must not overwrite the full-pool folders)')
    Z = load_shards(a.work, len(Q['molecules']), shard_ids(Q, subset))
    cman = json.load(open(os.path.join(Q['cache'], 'MANIFEST.json')))
    failed = []
    for n in a.n_analog:
        for c1, suffix in c1_rules(cfg):
            base = None
            if subset == 'full':
                rank, sim, ev, lists = build_files(Q, Z, n, c1)
            else:
                rank, _, _, lists = build_files(Q, Z, n, c1, rank_only=True)
                bdir, bbuild, barr = load_base(a, cfg, Q, lists, n, '' if suffix == C1LIB_RULE[1] else suffix)
                sim, ev = barr['sim_rank_rows_nofp.npz'], barr['eval_rows.npz']
                lists = dict(lists, **{s: v for s, v in bbuild['queries'].items() if s not in ('A', 'B')})
                base = dict(folder=os.path.abspath(bdir), n_analog=bbuild['n_analog'],
                            copied={f: bbuild['outputs'][f]['sha256'] for f in barr}, build_git=bbuild.get('git'))
            checks = {'rank_train.npz': K.check_rows('rank_train', rank), 'sim_rank_rows_nofp.npz': K.check_rows('sim', sim)}
            d = os.path.join(a.out, variant_name(n, a.variant_suffix, suffix))
            os.makedirs(d, exist_ok=True)
            allow = {'rank_train.npz': ('negatives_lib_identical',)} if c1 == C1LIB_RULE[0] else {}
            bad = {f: K.failures(c, allow.get(f, ())) for f, c in checks.items() if K.failures(c, allow.get(f, ()))}
            outs = {}
            if not bad:
                for f, arr in (('rank_train.npz', rank), ('sim_rank_rows_nofp.npz', sim), ('eval_rows.npz', ev)):
                    if base is not None and f in base['copied']:
                        src = os.path.join(base['folder'], f)
                        tmp = os.path.join(d, f)[:-4] + '.tmp.npz'
                        shutil.copyfile(src, tmp)
                        os.replace(tmp, os.path.join(d, f))
                    else:
                        save_npz(os.path.join(d, f), arr)
                    outs[f] = dict(sha256=sha256(os.path.join(d, f)), bytes=os.path.getsize(os.path.join(d, f)),
                                   shapes={k: list(v.shape) for k, v in arr.items()}, dtypes={k: str(v.dtype) for k, v in arr.items()})
                    if base is not None and f in base['copied'] and outs[f]['sha256'] != base['copied'][f]:
                        raise SystemExit(f'copy of {f} differs from the base')
            else:
                failed.append((d, bad))
            c1_truth = {}
            for name, z, kind in (('rank_train', rank, 'rank_train'), ('sim', sim, 'sim')):
                R = z['M'] if kind == 'rank_train' else z['S']
                pos = (np.asarray(z['Y']) == 1) & (R == 0)
                c1_truth[name] = float(np.mean(z['X'][pos, 0] > 0))
            build = dict(
                command=' '.join([os.path.basename(sys.executable)] + sys.argv), git=git_commit(), seed=Q['seed'],
                n_analog=n, class1=dict(c1='hide every spectrum of the true structure in the query library',
                                        c1q='hide only the query spectra',
                                        c1lib='hide the whole query library (every structure)')[c1],
                passed=not bad, failures=bad, allowed_check_failures={f: list(v) for f, v in allow.items()},
                self_checks={f: [dict(name=x, ok=bool(o), detail=dt) for x, o, dt in c] for f, c in checks.items()},
                class1_truth_library_sim_positive=c1_truth,
                inputs=dict(train=cman['train'], tables=cman['tables'], nets=cfg['nets'], frozen=frozen_hashes(),
                            driver=code_hashes(), split=Q['split'], split_compare=cfg.get('split_compare'),
                            cache=Q['cache'], cache_manifest_sha256=Q['cache_manifest_sha256']),
                pool_subset=dict(name=subset, **cfg.get('pool_subset_info', {})),
                base=base,
                outputs=outs,
                row_counts=dict(rank_train=int(len(rank['Y'])), sim=int(len(sim['Y'])), eval=int(len(ev['Y'])),
                                rank_train_groups=len(lists['A']) + len(lists['B']), sim_molecules=int(len(sim['Y']) and (sim['G'].max() + 1) // 2),
                                eval_molecules=len(lists['EVAL'])),
                selection=Q['report'],
                queries={s: [dict(key=m['key'], qlib=m['qlib'], rows=m['rows']) for m in lst] for s, lst in lists.items()},
                runtimes=dict(prepare_s=cman['seconds'], select_s=Q['seconds'],
                              work_s_sum=round(sum(v for k, v in Z.items() if k.startswith('seconds_')), 1),
                              work_wall_s=cfg.get('work_wall_s'), assemble_s=round(time.time() - t0, 1)))
            json.dump(build, open(os.path.join(d, 'BUILD.json'), 'w'), indent=1)
            print(d, 'PASS' if not bad else f'FAIL {bad}', json.dumps(build['row_counts']), flush=True)
    if failed:
        raise SystemExit(f'self-checks failed: {failed}')


# ------------------------------------------------------------------------------------------------ run
def cmd_run(a):
    os.makedirs(a.work, exist_ok=True)
    nets = net_paths(a.nets)
    cfg_p = os.path.join(a.work, 'config.json')
    cfg = dict(tables=a.tables, seed=a.seed, n_analog=a.n_analog, cache=os.path.abspath(a.cache),
               nets={os.path.basename(p): dict(path=os.path.abspath(p), sha256=sha256(p)) for p in nets},
               pool_subset=a.pool_subset, class1_lib=bool(a.class1_lib))
    if a.pool_subset != 'full' and not a.variant_suffix:
        raise SystemExit('--pool-subset needs a --variant-suffix (it must not overwrite the full-pool folders)')
    if os.path.exists(cfg_p):
        old = json.load(open(cfg_p))
        old.setdefault('pool_subset', 'full')
        old.setdefault('class1_lib', False)
        for k in ('tables', 'seed', 'n_analog', 'cache', 'nets', 'pool_subset', 'class1_lib'):
            if old.get(k) != cfg[k]:
                raise SystemExit(f'{a.work} was started with a different {k}: {old.get(k)} vs {cfg[k]}; use another --work')
        cfg = old
    split_cmp = None
    theirs = os.path.join(DATA, 'r0', 'eng2', 'val_keys.txt')
    if os.path.exists(theirs):
        import rows_split
        split_cmp = rows_split.compare(os.path.join(a.split, 'val_keys.txt'), theirs)
        if not split_cmp['equal']:
            print('WARNING: our VAL list differs from', theirs, json.dumps({k: v for k, v in split_cmp.items() if k.startswith('n_')}))
    cfg['split_compare'] = split_cmp
    json.dump(cfg, open(cfg_p, 'w'), indent=1)
    cmd_prepare(a)
    cmd_select(a)
    if a.pool_subset != 'full':
        info = make_subset_mask(a)
        if cfg.get('pool_subset_info', info) != info:
            raise SystemExit(f'{a.work}: pool subset mask differs from the one the shards were built with')
        cfg['pool_subset_info'] = info
        json.dump(cfg, open(cfg_p, 'w'), indent=1)
    Q = json.load(open(os.path.join(a.work, 'queries.json')))
    if cfg.get('class1_lib'):
        cfg['class1_lib_libraries'] = build_libreps(a, cfg, Q)
        json.dump(cfg, open(cfg_p, 'w'), indent=1)
    ids = shard_ids(Q, a.pool_subset)
    n_sh = len(ids)
    todo = [k for k in ids if not os.path.exists(shard_path(a.work, k))]
    print(f'{len(todo)}/{n_sh} shards to run with {a.workers} workers', flush=True)
    logs = os.path.join(a.work, 'logs')
    os.makedirs(logs, exist_ok=True)
    env = dict(os.environ, NUMBA_NUM_THREADS=str(a.numba_threads), OMP_NUM_THREADS='1', PYTHONHASHSEED='0')
    t0 = time.time()
    running, failed = {}, []
    while todo or running:
        while todo and len(running) < a.workers:
            k = todo.pop(0)
            cmd = [sys.executable, os.path.abspath(__file__), 'work', '--shard', str(k), '--work', a.work, '--nets', a.nets,
                   '--n-analog', *map(str, a.n_analog), '--torch-threads', str(a.torch_threads)]
            running[k] = subprocess.Popen(cmd, stdout=open(os.path.join(logs, f'shard_{k:04d}.log'), 'w'),
                                          stderr=subprocess.STDOUT, env=env)
        time.sleep(2)
        for k, p in list(running.items()):
            if p.poll() is not None:
                del running[k]
                if p.returncode != 0:
                    failed.append(k)
                    print(f'shard {k} FAILED (see logs/shard_{k:04d}.log)', flush=True)
                else:
                    done = n_sh - len(todo) - len(running) - len(failed)
                    print(f'shard {k} done; {done}/{n_sh}; {time.time() - t0:.0f}s', flush=True)
    if failed:
        raise SystemExit(f'failed shards {failed}; rerun to resume')
    cfg['work_wall_s'] = round((cfg.get('work_wall_s') or 0) + time.time() - t0, 1)
    json.dump(cfg, open(cfg_p, 'w'), indent=1)
    cmd_assemble(a)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=('prepare', 'select', 'work', 'assemble', 'run'))
    ap.add_argument('--tables', choices=tuple(TABLES), default='ours')
    ap.add_argument('--train', default=os.path.join(DATA, 'raw', 'train.parquet'))
    ap.add_argument('--nets', default=os.path.join(DATA, 'external', 'prvsiyan__casmi26-fp-models-v2'))
    ap.add_argument('--split', default=os.path.join(DATA, 'r0', 'rows', 'split'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-analog', type=int, nargs='+', default=[80, 200])
    ap.add_argument('--out', default=os.path.join(DATA, 'r0', 'rows'))
    ap.add_argument('--work', default=None)
    ap.add_argument('--variant-suffix', default='', help="inserted after n<N> in the output folder names (default '')")
    ap.add_argument('--pool-subset', choices=('full', 'legacy'), default='full',
                    help='candidate windows of rank_train.npz: the run-time pool (default) or the legacy row pool')
    ap.add_argument('--base-out', default=None, help='where a pool-subset build finds the full-pool n<N>[_c1q]/ (default --out)')
    ap.add_argument('--class1-lib', action='store_true',
                    help="also build class-1 = the whole query library hidden ('c1lib'), written to n<N><suffix>_c1lib/")
    ap.add_argument('--base-n-analog', type=int, default=None,
                    help='N_ANALOG of the full-pool build a pool-subset build copies #22 and eval rows from (default: its own N)')
    ap.add_argument('--cache', default=None)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--numba-threads', type=int, default=4)
    ap.add_argument('--torch-threads', type=int, default=2)
    ap.add_argument('--shard', type=int, default=0)
    a = ap.parse_args(argv)
    if os.sep in a.variant_suffix or '/' in a.variant_suffix or a.variant_suffix in ('.', '..'):
        raise SystemExit(f'--variant-suffix must be a plain name fragment, got {a.variant_suffix!r}')
    a.work = a.work or os.path.join(DATA, 'r0', 'rows', '_work', a.tables)
    a.cache = a.cache or os.path.join(DATA, 'r0', 'rows', '_cache', a.tables)
    {'prepare': cmd_prepare, 'select': cmd_select, 'work': cmd_work, 'assemble': cmd_assemble, 'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
