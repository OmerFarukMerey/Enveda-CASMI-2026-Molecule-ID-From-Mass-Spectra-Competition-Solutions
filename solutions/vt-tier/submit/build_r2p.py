"""Build R2P on COSU (0.534): undo cell 39's rank-2 demotions that both physical simulators reject.

cosmorin's cell 39 re-fuses ranks 2-25 with twelve neural scorers (eight self-trained + jnliang's four) and keeps rank 1;
ICEBERG and GLACIER enter it only through the incoming rank prior. R2P (Astra's round-13 rule) tests that one
disagreement: on lists outside STRAT's weak group with library_max < 0.80, where cell 39 moved the incoming #2 down to
ranks 3-5 and put a same-formula structure with another metric key at #2, and ICEBERG and GLACIER both scored both
structures and both strictly prefer the incoming #2, the two swap places back. One pair per list, no cap, rank 1 never
touched. Scoring rerun: any error keeps cell 39's list. Commit run: the visible lists are library-shielded, so the rule is
exercised on a temporary copy of the e160-scored visible lists with the shield off (dry run, submission unchanged).
Plan and reading: ../EXPERIMENTS.md, "R2P".
Usage: python build_r2p.py   ->   scratch/probes/casmi26-sub-r2p/
"""
from __future__ import annotations

from build_swap import REPO, build

BASE = REPO / 'scratch/probes/casmi26-sub-cosu'
TAIL = '        print("[neon17_cell39] failed in scoring rerun: e160 submission.csv kept", flush=True)'
R2P = '''

# ===== Ours (R2P): restore cell 39's rank-2 demotions that ICEBERG and GLACIER both reject =====
R2P_ON = True
R2P_LIB_TAU = 0.80            # = cell 39's library shield
R2P_SNAPSHOT = '/kaggle/working/submission_pre_neon17.csv'


def _r2p_pick(pre, post, S, lib, weak, formula, key, use_lib=True):
    ice, gl = S.get('_ice_out') or {}, S.get('_gl_out') or {}
    st, picks = _c2c.Counter(), {}
    for mid, L in post.items():
        P = pre.get(mid)
        if not P or len(L) < 3 or len(P) < 3:
            continue
        st['lists'] += 1
        if use_lib and lib.get(mid, 0.0) >= R2P_LIB_TAU:
            st['lib_shielded'] += 1
            continue
        if mid in weak:
            st['weak'] += 1
            continue
        o2, n2 = P[1], L[1]
        if o2 == n2:
            st['same_second'] += 1
            continue
        if L[0] != P[0]:
            st['leader_moved'] += 1
            continue
        j = L.index(o2) if o2 in L else -1
        if j not in (2, 3, 4):
            st['old_second_not_3_5'] += 1
            continue
        fo, fn, ko, kn = formula(o2), formula(n2), key(o2), key(n2)
        if fo is None or fo != fn or ko is None or kn is None or ko == kn:
            st['not_same_formula_isomer'] += 1
            continue
        sims = [(_c2_f((d.get(mid) or {}).get(o2)), _c2_f((d.get(mid) or {}).get(n2))) for d in (ice, gl)]
        if not all(_c2m.isfinite(a) and _c2m.isfinite(b) for a, b in sims):
            st['simulator_unscored'] += 1
            continue
        if not all(a > b for a, b in sims):
            st['simulator_not_both'] += 1
            continue
        st['fired'] += 1
        picks[mid] = (o2, n2, j)
    return picks, st


def _r2p_apply(L, o2, n2, j):
    assert L[1] == n2 and L[j] == o2, (L[:6], o2, n2, j)
    L = list(L)
    L[1], L[j] = o2, n2
    return L


def _r2p_run(work='/kaggle/working'):
    import json as _j, tempfile as _tf
    from pathlib import Path as _P
    g = globals()
    rerun = bool(g.get('IS_RERUN'))
    S = g.get('_C2_E160_STATE')
    assert isinstance(S, dict), 'e160 state not exported'
    formula, key = _c2_chem()
    lib = _c2_libmax(work, g)
    weak = set(g['_weak_group'](work))
    audit = dict(rerun=rerun, weak=len(weak))
    sub_p = _c2o.path.join(work, 'submission.csv')
    if rerun:
        pre = _c2_lists(R2P_SNAPSHOT)
        assert pre, 'no pre-cell-39 snapshot'
        picks, st = _r2p_pick(pre, _c2_lists(sub_p), S, lib, weak, formula, key)
        audit.update(stats=dict(st), fired=[dict(mid=m, old2=o, new2=n, back_from=j + 1) for m, (o, n, j) in picks.items()])
        if picks:
            sub = _c2pd.read_csv(sub_p, dtype=str, keep_default_na=False)
            out = []
            for m, x in zip(sub.molecule_id.astype(str), sub.smiles):
                L = [t for t in x.split(';') if t]
                out.append(';'.join(_r2p_apply(L, *picks[m])) if m in picks else x)
            res = sub.assign(smiles=out)
            for a, b in zip(sub.smiles, res.smiles):
                assert _c2c.Counter(a.split(';')) == _c2c.Counter(b.split(';')) and a.split(';')[0] == b.split(';')[0]
            res.to_csv(sub_p, index=False)
        print('[r2p] applied:', _j.dumps(audit, default=str), flush=True)
        return
    # commit: the visible lists are library-shielded in cell 39; exercise the rule on a shield-off copy of the scored lists
    jn4 = g.get('_E160_JN4_CACHE') or {}
    scored = set((jn4.get('v10') or {}).keys())
    sub = _c2pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    part = sub[sub.molecule_id.astype(str).isin(scored)].copy()
    comp = g.get('COMP')
    test_p = _P(str(comp)) / 'test.parquet' if comp is not None else None
    with _tf.TemporaryDirectory(prefix='r2p_') as td:
        tp = _P(td) / 'submission.csv'
        part.to_csv(tp, index=False)
        pre = _c2_lists(str(tp))
        a = run_neon17_e160_12arch_fdb_fusion(work_dir=_P(td), sub_path=tp, jn4_cache=jn4, test_parquet=test_p,
                                              assets_root=_P('/kaggle/input'), alpha_jn=NEON17_ALPHA_JN, w_log=NEON17_W_LOG,
                                              rrf_alpha=NEON17_RRF_ALPHA, lib_shield_tau=NEON17_LIB_SHIELD_TAU,
                                              lib_shield_override={})
        post = _c2_lists(str(tp))
    picks, st = _r2p_pick(pre, post, S, lib, weak, formula, key, use_lib=False)
    for m, (o, n, j) in picks.items():
        _r2p_apply(post[m], o, n, j)
    audit.update(dry_lists=len(pre), cell39_status=a.get('status'), cell39_reranked=a.get('reranked'), stats=dict(st),
                 would_fire=len(picks))
    print('[r2p] commit dry run (submission.csv unchanged):', _j.dumps(audit, default=str), flush=True)


if R2P_ON:
    try:
        _r2p_run()
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[r2p] failed in scoring rerun: cell 39 list kept', flush=True)'''
PATCHES = [
    "if NEON17_ON:=>import shutil as _r2p_sh   # ours (R2P): cell 39's input list, for the rank-2 check after it\n"
    "_r2p_sh.copyfile('/kaggle/working/submission.csv', '/kaggle/working/submission_pre_neon17.csv')\n"
    "if NEON17_ON:",
    TAIL + '=>' + TAIL + R2P,
]


if __name__ == '__main__':
    build(BASE, 'casmi26-sub-r2p', own=False, patches=PATCHES, out=REPO / 'scratch/probes')
