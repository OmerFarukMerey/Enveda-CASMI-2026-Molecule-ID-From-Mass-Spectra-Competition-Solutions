"""Build the AN2-vote probe: AN2's analog is chosen among the analog channel's top 5 by a unanimous vote of four scorers.

On the 0.531 line (e160 cell) AN2 puts the analog ranker's single best structure at rank 2 for half of the molecules
without a direct library match; only that one structure is ever scored by jnliang's V10 / V9 / V7 CrossPhys / V11. Plan
step 2 (../EXPERIMENTS.md): on held-out np-examples the ranker's top 5 holds the truth for 17 more molecules than its top 1.
This build adds the chosen molecules' top-5 analog structures to the scoring pool and, at the AN2 step, replaces the
incumbent only when all four scorers put the same alternative first with finite scores for all five; otherwise nothing
changes. Eligibility, the 0.5 share, the insertion slot and every other stage are untouched. Side effect: V11 scores a slate
jointly, so the extra structures can shift its scores of the other candidates of those lists. `--unlock` adds our rebuild
of a teammate's s531u rule (see UNLOCK below).
Usage: python build_an2v.py [--base PULLED_DIR] [--slug SLUG] [--unlock]   ->   scratch/probes/<slug>/
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import zlib
from pathlib import Path

from build_swap import REPO, build, decoded

BASE = REPO / 'scratch/land1207/nb/casmi26-lb-0-531-neural-rank-1-swap'
PACKED = re.compile(r"_E160_CELL35_Z = '([^']+)'")

VOTE = '''        _an2_chosen = {}
        _an2_alts = {}   # ours (AN2V): the analog channel's top-5 structures per chosen molecule, scored by the four nets

        def _an2_vote(_mid_v, _ka_v, _sa_v):
            """ours (AN2V): the alternative all four scorers put first (finite scores for every alternative), else the incumbent."""
            _alts = _an2_alts.get(_mid_v) or []
            if len(_alts) < 2:
                _an2_audit['vote_no_alts'] = _an2_audit.get('vote_no_alts', 0) + 1
                return _ka_v, _sa_v
            _picks = set()
            for _o in (_v10_out.get(_mid_v) or {}, _v9_out.get(_mid_v) or {}, _cp_out.get(_mid_v) or {}, _v11_out.get(_mid_v) or {}):
                _sc = [(_o.get(_s), _s) for _, _s in _alts]
                if any(_v is None or not _ig_math.isfinite(float(_v)) for _v, _ in _sc):
                    _an2_audit['vote_unscored'] = _an2_audit.get('vote_unscored', 0) + 1
                    return _ka_v, _sa_v
                _picks.add(max(_sc, key=lambda _t: float(_t[0]))[1])
            if len(_picks) == 1 and next(iter(_picks)) != _sa_v:
                _p = next(iter(_picks))
                _an2_audit['vote_changed'] = _an2_audit.get('vote_changed', 0) + 1
                return dict((_s, _k) for _k, _s in _alts)[_p], _p
            _an2_audit['vote_kept'] = _an2_audit.get('vote_kept', 0) + 1
            return _ka_v, _sa_v
'''
ALTS = '''                    if float(_pra) >= -0.5:
                        _an2_elig.append((float(_pra), _mid_a, str(_ka), str(_sa)))
                        _sm = _a.get('smiles') or {}   # ours (AN2V): the dump keeps SMILES for the ranker's top 5
                        _an2_alts[_mid_a] = [(str(_k), str(_sm[_k])) for _k, _ in sorted(_a['cands'].items(), key=lambda kv: -kv[1])
                                             if _sm.get(_k) and ';' not in str(_sm[_k])][:5]
'''
POOL = '''                for _mid_a, (_ka, _sa, _pra) in _an2_chosen.items():   # ours (AN2V): all five alternatives join the scoring pool
                    if _mid_a in _top25_by_mid:
                        _extra = [s for _, s in _an2_alts.get(_mid_a, [(_ka, _sa)]) if s not in _top25_by_mid[_mid_a]]
                        if _sa not in _top25_by_mid[_mid_a] and _sa not in _extra:
                            _extra.append(_sa)
                        _top25_by_mid[_mid_a] = list(_top25_by_mid[_mid_a]) + _extra
'''
EDITS = [
    ("        _an2_chosen = {}\n        _an2_audit = ", VOTE + "        _an2_audit = "),
    ("                    if float(_pra) >= -0.5:\n"
     "                        _an2_elig.append((float(_pra), _mid_a, str(_ka), str(_sa)))\n", ALTS),
    ("                if _is_rerun:\n"
     "                    for _mid_a, (_ka, _sa, _pra) in _an2_chosen.items():\n"
     "                        if _mid_a in _top25_by_mid and _sa not in _top25_by_mid[_mid_a]:\n"
     "                            _top25_by_mid[_mid_a] = list(_top25_by_mid[_mid_a]) + [_sa]\n", POOL),
    ("                    _ka, _sa, _ = _an2_chosen[_mid]\n",
     "                    _ka, _sa, _ = _an2_chosen[_mid]\n"
     "                    _ka, _sa = _an2_vote(_mid, _ka, _sa)   # ours (AN2V)\n"),
]
# --unlock: our rebuild of a teammate's s531u (public 0.532): on lists ICEBERG/GLACIER scored and without a library match
# (library_max < 0.825) the six-scorer fusion may also move rank 1 (FUSE_KEEP1 off there). Weak-group lists are restored
# by STRAT afterwards and ICE-blind lists are left to the swap cell, as in s531u.
UNLOCK = [
    ("            if len(_top25) > 2:\n"
     "                _rest = _top25[1:]\n",
     "            _unlock = (_has_i or _has_g) and (_lm.get(_mid, 0.0) < _LIB_GUARD or not _is_rerun)   # ours (U, = s531u's rule;"
     " the commit's visible lists are all library-matched, so the guard is open there to exercise the call)\n"
     "            if len(_top25) > 2 and _unlock:\n"
     "                _order = _gl_fuse.rerank_multi(_top25, None, _bscores, _fms, _sdicts, _lams, top_n=len(_top25), min_covered=2)\n"
     "                _reord = [_top25[i] for i in _order]\n"
     "                _audit['n_unlocked'] = _audit.get('n_unlocked', 0) + 1\n"
     "            elif len(_top25) > 2:\n"
     "                _rest = _top25[1:]\n"),
]


def patched_cell(code: str, edits=EDITS) -> str:
    for old, new in edits:
        n = code.count(old)
        if n != 1:
            raise SystemExit(f'AN2V edit anchor occurs {n} times: {old[:70]!r}')
        code = code.replace(old, new)
    compile(code, 'e160_an2v.py', 'exec')
    return code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=Path, default=BASE)
    ap.add_argument('--slug', default='casmi26-sub-an2v')
    ap.add_argument('--unlock', action='store_true', help="also rebuild s531u's rank-1 unlock on covered, unmatched lists")
    ap.add_argument('--no-vote', action='store_true', help='skip the AN2V edits (with --unlock: the s531u rule alone)')
    a = ap.parse_args()
    meta = json.loads((a.base / 'kernel-metadata.json').read_text())
    nb = json.loads((a.base / meta['code_file']).read_text())
    hits = [c for c in nb['cells'] if c['cell_type'] == 'code' and PACKED.search(decoded(c)[0])]
    if len(hits) != 1:
        raise SystemExit(f'packed e160 cell: {len(hits)} matches')
    src = decoded(hits[0])[0]
    code = zlib.decompress(base64.b64decode(PACKED.search(src).group(1))).decode('utf-8')
    edits = ([] if a.no_vote else EDITS) + (UNLOCK if a.unlock else [])
    new = base64.b64encode(zlib.compress(patched_cell(code, edits).encode('utf-8'), 9)).decode('ascii')
    old_payload = PACKED.search(src).group(1)
    pulled = a.base.parent / f'_an2v_{a.base.name}'
    pulled.mkdir(exist_ok=True)
    hits[0]['source'] = src.replace(old_payload, new).splitlines(keepends=True)
    (pulled / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False))
    (pulled / 'kernel-metadata.json').write_text(json.dumps(meta))
    build(pulled, a.slug, own=False, patches=[], out=REPO / 'scratch/probes')


if __name__ == '__main__':
    main()
