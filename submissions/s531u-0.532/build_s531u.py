"""Builder of s531u and its sibling arms on the public 0.531 notebook (sanpier neural rank-1 swap = e160 + analog N12 + swap cell).

Usage: python build_s531u.py <variant>...  (s531u, s531bn, s531wb, s531ubn, s531um2, s531u4, s531u4m2)
Base = a byte-identical private copy of sanpier/casmi26-lb-0-531-neural-rank-1-swap in kernels/casmi26-om-s531 next to this
script (pull it with `kaggle kernels pull sanpier/casmi26-lb-0-531-neural-rank-1-swap -p kernels/casmi26-om-s531 -m`).
The e160 cell is a zlib + base64 payload: the builder decodes it, applies exact string patches, re-packs it and checks the
round trip. Board lesson behind all arms (12-04..12-07): rank-1 changes by the late stages help OUTSIDE the weak group
(u521tn0 -0.006 when undone there, e160fl -0.004 when the overlay is locked; alexchilton C71: locking the ICE+GL fusion on
the STRAT code -0.001) and hurt INSIDE it (STRAT +0.003). Kept private during the competition (its run name was build7.py);
added to the repository after the competition closed. Public / private scores of every arm: README.txt next to this file."""
import json, os, glob, copy, sys, re, base64, zlib
S = os.path.dirname(os.path.abspath(__file__))
NL = chr(10)
BASE = os.path.join(S, 'kernels', 'casmi26-om-s531')
PACK_RE = r"_E160_CELL35_Z = '([^']+)'"

RUN_HEAD = "    _audit = {" + NL
WEAK_SET = ("    try:                                                     # ours: the weak group (STRAT's), for the rank-1 unlock" + NL +
            "        _E_WEAK = _weak_group(str(_root))" + NL +
            "    except Exception:" + NL +
            "        if not _is_rerun:" + NL +
            "            raise" + NL +
            "        _E_WEAK = None" + NL +
            "    print('[s531u] weak molecules:', -1 if _E_WEAK is None else len(_E_WEAK), flush=True)" + NL)
KEEP1_OLD = ("            if len(_top25) > 2:" + NL +
             "                _rest = _top25[1:]" + NL)
KEEP1_NEW = ("            if not _is_rerun and len(_top25) > 2:                 # ours: the commit exercises the unlocked call on every fused list" + NL +
             "                _dry = _gl_fuse.rerank_multi(_top25, None, _bscores, _fms, _sdicts, _lams, top_n=len(_top25), min_covered=2)" + NL +
             "                assert sorted(_dry) == list(range(len(_top25))), _dry" + NL +
             "                _audit['ours_dry'] = _audit.get('ours_dry', 0) + 1" + NL +
             "            if (_E_WEAK is not None and (_has_i or _has_g) and _mid not in _E_WEAK and _mid not in _lib_protected_mids" + NL +
             "                    and len(_top25) > 2):" + NL +
             "                # ours (s531u): outside the weak group, on ICE/GL-scored lists without a library match (< _LIB_GUARD), the" + NL +
             "                # six-scorer fusion may change rank 1 (FUSE_KEEP1 off there); ICE-blind lists stay locked (the swap cell acts there)" + NL +
             "                _order = _gl_fuse.rerank_multi(_top25, None, _bscores, _fms, _sdicts, _lams, top_n=len(_top25), min_covered=2)" + NL +
             "                _reord = [_top25[i] for i in _order]" + NL +
             "                _audit['ours_unlocked'] = _audit.get('ours_unlocked', 0) + 1" + NL +
             "                _audit['ours_r1_moved'] = _audit.get('ours_r1_moved', 0) + int(_reord[0] != _top25[0])" + NL +
             "            elif len(_top25) > 2:" + NL +
             "                _rest = _top25[1:]" + NL)

# swap cell: arm b (ICE/GL-covered lists) too, but only outside the weak group
C2_CAPLINE = "C2_CAP = {'a': 15, 'b': 15, 'c': 25}.get(C2_ARM, 25)"
C2_FIRES = "            fires[arm], stats[arm] = e[:C2_CAP], dict(s, eligible=len(e), fired=min(len(e), C2_CAP))" + NL
C2_SEL = "        sel = fires[C2_ARM]" + NL + "        audit['fired'] = [dict(e) for e in sel]" + NL
C2_LOOP = "        fires, stats = {}, {}" + NL


def bn_cell(cap, inside=False):
    tag, where = ('s531wb', 'inside') if inside else ('s531bn', 'outside')
    test = "x['mid'] in wk" if inside else "x['mid'] not in wk"
    return [
        (C2_CAPLINE, C2_CAPLINE + NL + f"C2_CAP_BN = {cap}                # ours ({tag}): arm-b lists {where} the weak group, at most"),
        (C2_LOOP, C2_LOOP + "        full_b = []" + NL),
        (C2_FIRES, "            if arm == 'b':" + NL + "                full_b = list(e)" + NL + C2_FIRES),
        (C2_SEL,
         "        sel = fires[C2_ARM]" + NL +
         f"        # ours ({tag}): add arm-b swaps (ICE/GL-covered lists, ranked by the e160 fused margin) {where} the weak group only" + NL +
         f"        _bn = [dict(x, weak={inside}, vt_new=[t for t in (x['lead'], x['chal']) if bvt and t not in (bvt.get(x['mid']) or [])])" + NL +
         f"               for x in full_b if wk is not None and {test} and x['mid'] not in sets[C2_ARM]][:C2_CAP_BN]" + NL +
         "        audit['bn'] = dict(eligible_b=len(full_b), added=len(_bn), weak_known=wk is not None)" + NL +
         f"        print('[{tag}] arm b {where} the weak group:', audit['bn'], flush=True)" + NL +
         "        sel = sel + _bn" + NL +
         "        audit['fired'] = [dict(e) for e in sel]" + NL),
    ]


# 12-09: s531u = 0.532 (team best; s531bn / s531wb / c2ab / an2v all 0.531). Two extensions of the unlock, each one change on s531u:
#  m2: on the unlocked lists the six scorers weigh 2x against the rank prior z(1/(i+1)) (default: equal total weight, so in a
#      2-member formula group the leader can at best tie and stays; with 2x a challenger needs > 3/4 of the scorer weight)
#  4:  the unlock also on ICE-blind lists outside the weak group (4-neural fusion, negative mode etc.), library matches still locked
KEEP1_NEW_M2 = KEEP1_NEW.replace(
    "                _order = _gl_fuse.rerank_multi(_top25, None, _bscores, _fms, _sdicts, _lams, top_n=len(_top25), min_covered=2)" + NL +
    "                _reord",
    "                _order = _gl_fuse.rerank_multi(_top25, None, _bscores, _fms, _sdicts, [2.0 * _l for _l in _lams], top_n=len(_top25), min_covered=2)" + NL +
    "                _reord")
assert KEEP1_NEW_M2.count('2.0 * _l') == 1
KEEP1_NEW_4 = KEEP1_NEW.replace("if (_E_WEAK is not None and (_has_i or _has_g) and _mid not in _E_WEAK", "if (_E_WEAK is not None and _mid not in _E_WEAK")
assert KEEP1_NEW_4 != KEEP1_NEW

V = {
    's531u': dict(packed=[(RUN_HEAD, WEAK_SET + RUN_HEAD), (KEEP1_OLD, KEEP1_NEW)], weak_before_pack=True),
    's531um2': dict(packed=[(RUN_HEAD, WEAK_SET + RUN_HEAD), (KEEP1_OLD, KEEP1_NEW_M2)], weak_before_pack=True),
    's531u4': dict(packed=[(RUN_HEAD, WEAK_SET + RUN_HEAD), (KEEP1_OLD, KEEP1_NEW_4)], weak_before_pack=True),
    # both: unlock on every non-weak list without a library match, scorers x2
    's531u4m2': dict(packed=[(RUN_HEAD, WEAK_SET + RUN_HEAD), (KEEP1_OLD, KEEP1_NEW_4.replace(
        "_sdicts, _lams, top_n=len(_top25), min_covered=2)" + NL + "                _reord",
        "_sdicts, [2.0 * _l for _l in _lams], top_n=len(_top25), min_covered=2)" + NL + "                _reord"))], weak_before_pack=True),
    's531bn': dict(c2=bn_cell(15)),
    # mirror of s531bn: c2ab (arm b on all covered lists) = 0.531, so if arm b moves a public molecule one of bn / wb wins
    's531wb': dict(c2=bn_cell(15, inside=True)),
    # s531u + s531bn: every extra rank-1 change outside the weak group only
    's531ubn': dict(packed=[(RUN_HEAD, WEAK_SET + RUN_HEAD), (KEEP1_OLD, KEEP1_NEW)], weak_before_pack=True, c2=bn_cell(15)),
}


def build(name):
    cfg = V[name]
    nb = json.load(open(glob.glob(os.path.join(BASE, '*.ipynb'))[0], encoding='utf-8'))
    code = [c for c in nb['cells'] if c['cell_type'] == 'code']
    pk = [c for c in code if re.search(PACK_RE, ''.join(c['source']))]
    assert len(pk) == 1
    if cfg.get('packed'):
        src = ''.join(pk[0]['source'])
        body = zlib.decompress(base64.b64decode(re.search(PACK_RE, src).group(1))).decode('utf-8')
        for old, new in cfg['packed']:
            assert body.count(old) == 1, (name, old[:60], body.count(old))
            body = body.replace(old, new)
        compile(body, name, 'exec')
        z = base64.b64encode(zlib.compress(body.encode('utf-8'), 9)).decode('ascii')
        assert zlib.decompress(base64.b64decode(z)).decode('utf-8') == body
        src = re.sub(PACK_RE, lambda m: f"_E160_CELL35_Z = '{z}'", src, count=1)
        pk[0]['source'] = src.splitlines(keepends=True)
        os.makedirs(os.path.join(S, 'an'), exist_ok=True)
        open(os.path.join(S, 'an', f'{name}_packed.py'), 'w', encoding='utf-8').write(body)
    if cfg.get('c2'):
        c2 = [c for c in code if 'C2_ARM = ' in ''.join(c['source'])]
        assert len(c2) == 1
        s = ''.join(c2[0]['source'])
        for old, new in cfg['c2']:
            assert s.count(old) == 1, (name, old[:60], s.count(old))
            s = s.replace(old, new)
        compile(s, name + '_c2', 'exec')
        c2[0]['source'] = s.splitlines(keepends=True)
        os.makedirs(os.path.join(S, 'an'), exist_ok=True)
        open(os.path.join(S, 'an', f'{name}_c2.py'), 'w', encoding='utf-8').write(s)
    if cfg.get('weak_before_pack'):
        helper = [c for c in code if ''.join(c['source']).startswith('# ===== Ours: the weak group (helper)')]
        assert len(helper) == 1
        nb['cells'].insert(nb['cells'].index(pk[0]), copy.deepcopy(helper[0]))
    for c in nb['cells']:
        if c['cell_type'] == 'code': c['outputs'] = []; c['execution_count'] = None
    kid = f'casmi26-om-{name}'; out = os.path.join(S, 'kernels', kid); os.makedirs(out, exist_ok=True)
    json.dump(nb, open(os.path.join(out, kid + '.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False)
    m = json.load(open(os.path.join(BASE, 'kernel-metadata.json'), encoding='utf-8'))
    m.update(id=f'omerfarukmerey/{kid}', title=kid, code_file=kid + '.ipynb', is_private=True, keywords=[])
    json.dump(m, open(os.path.join(out, 'kernel-metadata.json'), 'w', encoding='utf-8'), indent=1)
    print(name, os.path.getsize(os.path.join(out, kid + '.ipynb')), 'bytes,', len(nb['cells']), 'cells, private')


if __name__ == '__main__':
    for n in sys.argv[1:]: build(n)
