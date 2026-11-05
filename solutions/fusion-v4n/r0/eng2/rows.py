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

Outputs: <out>/n<N>/ (class-1 = the truth's spectra in the query library hidden; the default) and <out>/n<N>_c1q/
(class-1 = only the query spectra hidden), each with rank_train.npz, sim_rank_rows_nofp.npz, eval_rows.npz, BUILD.json.
--variant-suffix S names them <out>/n<N>S/ and <out>/n<N>S_c1q/ instead (e.g. _own for rows built on other nets beside
the existing ones; datasets.py --rows-variant takes the folder name).
"""
import argparse
import glob
import hashlib
import json
import os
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
    t0 = time.time()
    L, M, I, POOL, man = C.load(Q['cache'])
    R.E.POOL = POOL
    nets = R.load_fp_models(net_paths(a.nets)) if any(m['need31'] for m in mols) else ([], [], None)
    with_fp = (nets[0], nets[1], 'cpu')
    no_fp = ([], [], 'cpu')
    arrays, recs_all, info = {}, [], []
    for m in mols:
        te = R.query_frame(L, M, m['rows'], m['qid'])
        hidden = {reg: R.hidden_rows(reg, m['truth_rows'], m['qlib_rows'], m['rows']) for reg in R.REGIMES}
        t1 = time.time()
        recs = R.molecule_recs(L, I, with_fp if m['need31'] else no_fp, te, m['truth_p'], hidden, a.n_analog)
        if m['need31'] and next(iter(recs.values()))['zlog'] is None:
            raise RuntimeError(f"molecule {m['qid']}: no FP logits")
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


def load_shards(work, n_mol):
    z = {}
    for k in range((n_mol + SHARD - 1) // SHARD):
        p = shard_path(work, k)
        if not os.path.exists(p):
            raise SystemExit(f'missing shard {p}')
        d = np.load(p, allow_pickle=False)
        z.update({f: d[f] for f in d.files if f.startswith('m')})
        z[f'seconds_{k}'] = float(d['seconds'][0])
    return z


def build_files(Q, Z, n, c1):
    """Arrays of the three outputs for N_ANALOG n and class-1 regime c1."""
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


def cmd_assemble(a):
    import rows_checks as K
    t0 = time.time()
    Q = json.load(open(os.path.join(a.work, 'queries.json')))
    Z = load_shards(a.work, len(Q['molecules']))
    cfg = json.load(open(os.path.join(a.work, 'config.json')))
    cman = json.load(open(os.path.join(Q['cache'], 'MANIFEST.json')))
    failed = []
    for n in a.n_analog:
        for c1, suffix in C1_RULES:
            rank, sim, ev, lists = build_files(Q, Z, n, c1)
            checks = {'rank_train.npz': K.check_rows('rank_train', rank), 'sim_rank_rows_nofp.npz': K.check_rows('sim', sim)}
            d = os.path.join(a.out, variant_name(n, a.variant_suffix, suffix))
            os.makedirs(d, exist_ok=True)
            bad = {f: K.failures(c) for f, c in checks.items() if K.failures(c)}
            outs = {}
            if not bad:
                for f, arr in (('rank_train.npz', rank), ('sim_rank_rows_nofp.npz', sim), ('eval_rows.npz', ev)):
                    save_npz(os.path.join(d, f), arr)
                    outs[f] = dict(sha256=sha256(os.path.join(d, f)), bytes=os.path.getsize(os.path.join(d, f)),
                                   shapes={k: list(v.shape) for k, v in arr.items()}, dtypes={k: str(v.dtype) for k, v in arr.items()})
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
                                        c1q='hide only the query spectra')[c1],
                passed=not bad, failures=bad,
                self_checks={f: [dict(name=x, ok=bool(o), detail=dt) for x, o, dt in c] for f, c in checks.items()},
                class1_truth_library_sim_positive=c1_truth,
                inputs=dict(train=cman['train'], tables=cman['tables'], nets=cfg['nets'], frozen=frozen_hashes(),
                            driver=code_hashes(), split=Q['split'], split_compare=cfg.get('split_compare'),
                            cache=Q['cache'], cache_manifest_sha256=Q['cache_manifest_sha256']),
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
               nets={os.path.basename(p): dict(path=os.path.abspath(p), sha256=sha256(p)) for p in nets})
    if os.path.exists(cfg_p):
        old = json.load(open(cfg_p))
        for k in ('tables', 'seed', 'n_analog', 'cache', 'nets'):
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
    Q = json.load(open(os.path.join(a.work, 'queries.json')))
    n_sh = (len(Q['molecules']) + SHARD - 1) // SHARD
    todo = [k for k in range(n_sh) if not os.path.exists(shard_path(a.work, k))]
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
