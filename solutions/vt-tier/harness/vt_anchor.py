"""Bounded, replay-only parent anchoring and two-step candidates for VH3's own tier."""
import importlib.util
import time
from multiprocessing import TimeoutError as WorkerTimeout
from pathlib import Path

import numpy as np

P2_PARENTS = 128
P2_WINDOW = 128
P2_EXPORT = 32
ANCHOR_SECONDS = 900
MOLECULE_SECONDS = 8
DELTA_PAD_DA = 0.002  # overselect matching transforms before the exact mass check


class BudgetExpired(Exception):
    pass


def mass_range(target, cfg, vc):
    return (target / (1 + cfg.get('ERR_HI', vc.ERR_HI) * 1e-6),
            target / (1 + cfg.get('ERR_LO', vc.ERR_LO) * 1e-6))


def worker_init(vt_dir, pool_path, bits_path, cfg, truth, deadline):
    """Read the base tier and the exact v1 merge policy (not the engine's two-step derive helper)."""
    import json
    import pandas as pd
    import rdkit
    from rdkit import RDLogger
    from casmi import chem
    import vt_core as vc
    root = Path(vt_dir)
    policy = json.loads((root / 'MANIFEST.json').read_text())['policy']
    assert (policy['dedupe'], policy['parent_order'], policy['smiles_mode'], policy['max_products'], policy['mass']) == (
        'raw_key', 'stored', 'nonisomeric', 64, 'product'), policy
    assert rdkit.__version__ == '2026.03.3', rdkit.__version__
    RDLogger.DisableLog('rdApp.*')
    spec = importlib.util.spec_from_file_location('casmi.vh_derive', cfg['VH_ANCHOR']['derive'])
    derive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(derive)
    names = tuple(json.loads((root / 'vt_tf_names.json').read_text()))
    assert len(names) == 45 and set(derive._TRANSFORMS) == {*names, 'dehexose2'}
    pool_keys = pd.read_parquet(pool_path, columns=['key'])['key'].to_numpy()
    # A real class-3 truth is not a pool structure: keep the pool exclusion minus the H3 truth keys, but do NOT re-add
    # the H3 extension rows — a two-step product that reaches a simulated truth must stay proposable (v1 re-added them
    # and silently blocked 15 of the 35 reachable routes; caught in the 2026-11-26 diagnosis).
    pool = set(pool_keys) - {t[0] for t in truth.values()}
    _W.update(chem=chem, derive=derive, names=names, deltas=tuple(derive._delta_mass(derive._TRANSFORMS[n][1]) for n in names),
              pool=pool, bits=np.load(bits_path), tier=vc._tier(str(root), cfg['LP_PATH'], cfg),
              extra=[vc._tier(d, lp, cfg) for d, lp in cfg.get('EXTRA') or []], cfg=cfg, truth=truth, deadline=deadline)


_W = {}


def score(task, d):
    """Anchor surviving tier candidates; score the new candidates without changing V0's window mean or SD."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    import vt_core as vc
    mid, target, z, tower = task[:4]
    w = _W
    cfg, chem = w['cfg'], w['chem']
    assert not any(cfg.get(k) for k in ('W_TF', 'W_NP', 'W_NPL', 'TAX', 'NB'))
    lo, hi = mass_range(target, cfg, vc)
    start = time.monotonic()
    deadline = min(w['deadline'], start + MOLECULE_SECONDS)
    limits = dict(parents=0, window=0, timed_out=False)
    truth = w['truth'].get(mid)
    reach = dict(e=False, p1=False, p2=False) if truth else None
    p1, p2 = {}, {}
    p1_complete = False

    def check_time():
        if time.monotonic() >= deadline:
            raise BudgetExpired

    def hits_truth(smiles, mass, raw):
        return raw == truth[1] or (abs(mass - truth[2]) <= DELTA_PAD_DA and chem.score_key(smiles) == truth[0])

    try:
        for s in tower[:5]:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            if truth and not reach['e']:
                reach['e'] = chem.score_key(s) == truth[0]
            for name in w['names']:
                check_time()
                for product in w['derive'].apply_transform(m, name, max_products=64):
                    smi = Chem.MolToSmiles(product, isomericSmiles=False)
                    # Raw identity is calculated from serialized SMILES, as in the merge policy.
                    p = Chem.MolFromSmiles(smi)
                    if p is None:
                        continue
                    key = Chem.MolToInchiKey(p)[:14]
                    if not key or key in p1:
                        continue
                    p1[key] = p
                    if truth and not reach['p1']:
                        reach['p1'] = hits_truth(smi, CalcExactMolWt(product), key)
        p1_complete = True
        # Shortlist second-step transforms by expected mass, but enforce the actual VT interval below.
        for p in p1.values():
            check_time()
            base_mass = CalcExactMolWt(p)
            routes = [name for name, delta in zip(w['names'], w['deltas'])
                      if lo - DELTA_PAD_DA <= base_mass + delta <= hi + DELTA_PAD_DA]
            if not routes:
                continue
            if limits['parents'] == P2_PARENTS or limits['window'] == P2_WINDOW:
                break
            limits['parents'] += 1
            for name in routes:
                check_time()
                for product in w['derive'].apply_transform(p, name, max_products=64):
                    mass = CalcExactMolWt(product)
                    if not lo <= mass <= hi:
                        continue
                    smi = Chem.MolToSmiles(product, isomericSmiles=False)
                    m = Chem.MolFromSmiles(smi)
                    raw = Chem.MolToInchiKey(m)[:14] if m is not None else ''
                    if not raw or raw in p2:
                        continue
                    p2[raw] = smi
                    limits['window'] += 1
                    if truth and not reach['p2']:
                        reach['p2'] = hits_truth(smi, mass, raw)
                    if limits['window'] == P2_WINDOW:
                        break
                if limits['window'] == P2_WINDOW:
                    break
    except BudgetExpired:
        limits['timed_out'] = True

    # Only score novel candidates. The runner will exclude raw keys seen anywhere in the base tier.
    base = d.get('pre') or d
    have = set(base['keys']) | set(d['tower_keys']) if p2 else ()
    # Reuse the baseline window, including the H3 extension, for the prior median.
    priors = []
    if p2:
        for tier in (w['tier'], *w['extra']):
            a = tier['mass'].searchsorted(lo)
            b = tier['mass'].searchsorted(hi, side='right')
            if a < b:
                prior = tier['lp']
                priors.append(np.asarray(prior[a:b], dtype=np.float64) if prior is not None else np.zeros(b - a))
    median_lp = float(np.median(np.concatenate(priors))) if priors else 0.0
    prior = float(cfg['W_LP']) * median_lp
    extra = []
    seen = set()
    if not priors:
        p2.clear()  # no window median to assign
    for raw, smi in p2.items():
        if time.monotonic() >= deadline:
            limits['timed_out'] = True
            break
        k = chem.score_key(smi)
        if k is None or k in have or k in w['pool'] or k in seen:
            continue
        fp = chem.raw_fingerprint(smi)
        if fp is None:
            continue
        fz = float(fp[w['bits']].astype(np.float32) @ z)
        seen.add(k)
        extra.append(dict(smiles=smi, key=k, raw_key=raw, fz=fz, prior=prior, pc=0,
                          s=(fz - d['fz_mean']) / d['fz_sd'] + prior, two_step=True))
    def anchored(smi):
        m = Chem.MolFromSmiles(smi)
        return m is not None and Chem.MolToInchiKey(m)[:14] in p1

    return str(mid), dict(anchored=[anchored(s) for s in base['smiles']], two_step=extra,
                          reach=reach, p1_complete=p1_complete, n_p1=len(p1), caps=limits,
                          seconds=round(time.monotonic() - start, 4))


def _job(args):
    return score(*args)


def exclude_tier_rows(keys, path, deadline):
    """Exact raw-key membership across the whole mass-sorted tier, using a zero-copy Arrow view."""
    if not keys:
        return set()
    import pyarrow as pa
    import pyarrow.compute as pc
    keys = set(keys)
    key_type = pa.binary(14)
    values = np.load(path, mmap_mode='r')
    assert values.dtype == 'S14'
    lookup = pa.array(sorted(keys), type=key_type)
    for i in range(0, len(values), 1_000_000):
        if time.monotonic() >= deadline:
            raise BudgetExpired
        v = values[i:i + 1_000_000]
        arr = pa.Array.from_buffers(key_type, len(v), [None, pa.py_buffer(v)])
        keys.difference_update(pc.filter(arr, pc.is_in(arr, value_set=lookup)).to_pylist())
        if not keys:
            break
    return {k.decode('ascii') for k in keys}


def collect(ctx, n_workers, tasks, res, tier_dir, pool_path, bits_path, cfg, seconds):
    """Bounded second pass: never changes or takes work slots from the baseline scorer."""
    import json
    start = time.monotonic()
    budget = max(0, min(seconds, ANCHOR_SECONDS))
    deadline = start + budget
    settings = cfg['VH_ANCHOR']
    truth = json.loads(Path(settings['truth']).read_text())
    eligible = [(task, res[str(task[0])]) for task in tasks if str(task[0]) in res]
    out = {}
    # Keep part of the remaining time for membership over the entire tier (not just its shortlist).
    work_deadline = deadline - 20
    if time.monotonic() < work_deadline:
        assert ctx.get_start_method() == 'fork'
        worker_init(tier_dir, pool_path, bits_path, cfg, truth, work_deadline)
        with ctx.Pool(n_workers) as workers:
            work = workers.imap_unordered(_job, eligible)
            for _ in eligible:
                remain = work_deadline - time.monotonic()
                if remain <= 0:
                    break
                try:
                    mid, record = work.next(timeout=remain)
                except WorkerTimeout:
                    break
                out[mid] = record
    try:
        novel = exclude_tier_rows({p['raw_key'].encode('ascii') for d in out.values() for p in d['two_step']},
                                  Path(tier_dir) / 'vt_rawkey.npy', deadline)
    except BudgetExpired:
        # Do not admit any two-step product whose global membership was not verified.
        novel = ()
    for mid, anchor in out.items():
        anchor['two_step'] = sorted((p for p in anchor['two_step'] if p['raw_key'] in novel),
                                    key=lambda p: -p['s'])[:P2_EXPORT]
        res[mid]['anchor'] = anchor
    report = dict(scored=len(out), baseline_scored=len(eligible), seconds=round(time.monotonic() - start, 2),
                  budget_s=min(seconds, ANCHOR_SECONDS), p2_parent_cap=P2_PARENTS, p2_window_cap=P2_WINDOW,
                  p2_export_cap=P2_EXPORT, molecule_cap_s=MOLECULE_SECONDS,
                  p1_complete=sum(d['p1_complete'] for d in out.values()),
                  h3={mid: d['reach'] for mid, d in out.items() if d['reach'] is not None})
    Path(settings['report']).write_text(json.dumps(report, indent=1))
    print('VH anchor', {k: v for k, v in report.items() if k != 'h3'}, flush=True)
