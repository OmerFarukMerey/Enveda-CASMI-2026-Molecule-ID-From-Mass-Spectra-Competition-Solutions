"""Build REV on our 0.532 rebuild (u2v): undo VT × analog agreement leader changes that the four neural scorers reject.

The V66AG agreement stage (VT candidates the analog channel also proposes get a bonus, VT merge redone) can change rank 1,
also to a structure of another formula. Every later rank-1 rule on this line (arm a, C2AB arm b, s531u's unlock) only
compares same-formula candidates, so a wrong cross-formula agreement leader is never challenged. Arm r (added to the
swap cell): where the agreement changed the leader's metric key, that leader is still first in the final list, the old
leader is in ranks 2-25, library_max < 0.825, all four of V10 / V9 / V7 CrossPhys / V11 score both and rank the old
leader higher, and no simulator that scored both prefers the new one, the old leader returns to rank 1 and the current
one goes to rank 2; top 15 by the weakest of the four z margins. Arm a is unchanged; a list picked by arm a is not
picked again. Plan and reading: ../EXPERIMENTS.md, "REV".
Usage: python build_rev.py   ->   scratch/probes/casmi26-sub-rev/
"""
from __future__ import annotations

from build_swap import REPO, build

BASE = REPO / 'scratch/probes/casmi26-sub-u2v'
REVERT = '''

def _c2_revert(final, work, key, S, lib, guard, deadline):
    """ours (REV): undo a VT x analog agreement leader change that all four neural scorers reject."""
    pre = _c2_lists(_c2o.path.join(work, 'submission_before_agree.csv'))
    post = _c2_lists(_c2o.path.join(work, 'submission_pre_overlay.csv'))
    N = [S.get(n) or {} for n in _C2_NEURAL]
    ice, gl = S.get('_ice_out') or {}, S.get('_gl_out') or {}
    st, out = _c2c.Counter(pre_file=int(bool(pre)), post_file=int(bool(post))), []
    for mid, L0 in final.items():
        if _c2t.time() > deadline:
            raise _C2Abort('time guard in arm r')
        L = list(dict.fromkeys(L0[:25]))
        p, q = pre.get(mid), post.get(mid)
        if not p or not q or len(L) < 2 or p[0] == q[0]:
            continue
        kp, kq = key(p[0]), key(q[0])
        if kp is None or kq is None or kp == kq:
            continue
        st['agree_switched'] += 1
        if key(L[0]) != kq:
            st['final_not_agree'] += 1
            continue
        if guard is not None and lib.get(mid, 0.0) >= guard:
            st['lib_guarded'] += 1
            continue
        old = next((s for s in L[1:] if s not in _C2_BAD and key(s) == kp), None)
        if old is None:
            st['old_not_in_list'] += 1
            continue
        lead = L[0]
        pairs = [(_c2_f((d.get(mid) or {}).get(old)), _c2_f((d.get(mid) or {}).get(lead))) for d in N]
        if not all(_c2m.isfinite(a) and _c2m.isfinite(b) for a, b in pairs):
            st['neural_unscored'] += 1
            continue
        if not all(a > b for a, b in pairs):
            st['no_agreement'] += 1
            continue
        sims = [(_c2_f((d.get(mid) or {}).get(old)), _c2_f((d.get(mid) or {}).get(lead))) for d in (ice, gl)]
        if any(_c2m.isfinite(a) and _c2m.isfinite(b) and not a > b for a, b in sims):
            st['simulator_against'] += 1
            continue
        Z = [_c2_z(L, d.get(mid) or {}) for d in N]
        margin = min(z[old] - z[lead] for z in Z)
        st['eligible'] += 1
        out.append(dict(mid=mid, lead=lead, chal=old, rank=L.index(old) + 1,
                        metric=round(margin if _c2m.isfinite(margin) else 0.0, 6), second=0.0,
                        lib=round(lib.get(mid, 0.0), 4), branch='revert'))
    out.sort(key=lambda e: (-e['metric'], e['mid']))
    return out, st
'''
PATCHES = [
    "C2_ARM = 'a'=>C2_ARM = 'ar'   # ours (REV): arm a unchanged + arm r (agreement-leader revert)",
    "C2_CAP = {'a': 15, 'b': 15, 'c': 25}.get(C2_ARM, 25)=>C2_CAP = {'a': 15, 'b': 15, 'ar': 15, 'c': 25}.get(C2_ARM, 25)",
    "def _c2_run(work='/kaggle/working', g=None):=>" + REVERT.lstrip('\n') + "\n\ndef _c2_run(work='/kaggle/working', g=None):",
    "        assert C2_ARM in ('a', 'b', 'c'), C2_ARM=>        assert C2_ARM in ('a', 'b', 'c', 'ar'), C2_ARM",
    "        for arm in ('a', 'b', 'c'):=>        for arm in ('a', 'b', 'c', 'r'):",
    "                if arm == 'c':\n                    e, s = _c2_layer20(final, work, key, S, deadline)\n=>"
    "                if arm == 'c':\n                    e, s = _c2_layer20(final, work, key, S, deadline)\n"
    "                elif arm == 'r':   # ours (REV)\n                    e, s = _c2_revert(final, work, key, S, lib, guard, deadline)\n",
    "                if arm == C2_ARM or not rerun:=>                if arm in C2_ARM or not rerun:",
    "        sel = fires[C2_ARM]=>        _seen = set()   # ours (REV): arm a first, a list is changed once\n"
    "        sel = [e for a_ in C2_ARM for e in fires[a_] if not (e['mid'] in _seen or _seen.add(e['mid']))]",
]


def main() -> None:
    build(BASE, 'casmi26-sub-rev', own=False, patches=PATCHES, out=REPO / 'scratch/probes')


if __name__ == '__main__':
    main()
