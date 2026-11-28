"""Build a private D probe: re-score run 2's frozen pre-VT lists without running the pipeline."""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import sys

if sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_vh3 import HERE, REPO, patch_vt_cell, rep, src, mk

RUN = 'ilkeryasin8/casmi26-vh3-own'
TIER = 'ilkeryasin8/casmi26-vt-merge'
PRIOR = 'ilkeryasin8/casmi26-vt-prior'
LP = 'vt_lp_noH.npy'
HERE = Path(HERE)


def vt_probe(source):
    """Reuse VT's path discovery and runner with an optional, read-only truth-rank probe."""
    t = patch_vt_cell(source, LP)
    line, = (x for x in t.splitlines() if x.startswith('_VT_FILES = '))
    files = ast.literal_eval(line.split(' = ', 1)[1])
    core = base64.b64decode(files['vt_core.py']).decode()
    sort = "        for o in np.argsort(-s, kind='stable'):\n"
    core = rep(core, sort, "        order = np.argsort(-s, kind='stable')\n"
               "        key_start = time.monotonic()\n"
               "        for o in order:\n")
    anchor = "    nf = int(c.get('NFP', 0))\n"
    core = rep(core, anchor, """        probe_start = time.monotonic()
        truth = _W.get('d_truth', {}).get(str(mid))
        if truth is not None:
            from vt_diagnostic import truth_rank
            out['truth_window_rank'] = truth_rank(smis, s, order, truth, chem, checked)
        probe_end = time.monotonic()
        out['d_seconds'] = [key_start - parse_start, probe_start - key_start, probe_end - probe_start]
    else:
        probe_end = time.monotonic()
        out['d_seconds'] = [0.0, 0.0, 0.0]
    nf = int(c.get('NFP', 0))
""")
    core = rep(core, "    if n:\n        fz =", "    if n:\n        parse_start = time.monotonic()\n        checked = {}\n        fz =")
    core = rep(core, "            k = chem.score_key(smis[o])\n",
               "            k = chem.score_key(smis[o])\n            checked[int(o)] = k\n")
    anchor = "    out['tower_keys'] = [chem.score_key(x) for x in tower]; out['tower_fz'] = []\n"
    core = rep(core, anchor, "    out['d_seconds'].append(time.monotonic() - probe_end)\n" + anchor)
    anchor = "    _W['lo'] = np.asarray(tf_logodds, np.float64)\n"
    core = rep(core, anchor, anchor + "    if (cfg or {}).get('D_TRUTHS'):\n"
               "        import json\n"
               "        with open(cfg['D_TRUTHS']) as h:\n"
               "            _W['d_truth'] = json.load(h)\n")
    run = base64.b64decode(files['vt_runner.py']).decode()
    run = rep(run, '        for k in range(len(tasks)):\n', '        for k in range(len(tasks)):\n'
              "            if time.time() - T0 >= BUDGET:\n                raise TimeoutError('VT-only window scoring deadline')\n")
    run = rep(run, "            if MAXM:\n                raise\n            print('NEURAL RERANK FAILED: plain channel order kept', flush=True)\n",
              '            raise\n')
    run = rep(run, "                    if fpk is None or not recs or sum(okf) < 2:\n",
              "                    d['neural_features_40'] = sum(okf[:40]) if okf is not None else 0\n"
              "                    d['neural_spectra'] = len(recs)\n"
              "                    if fpk is None or not recs or sum(okf) < 1:\n")
    run = rep(run, '    res = {}; nfail = 0\n', '    logits_seconds = time.time() - T0\n    res = {}; nfail = 0\n')
    run = rep(run, '    if NEURAL and res:\n', """    window_seconds = time.time() - T0
    if NEURAL and res:
        dev = CFG.get('D_NEURAL_DEVICE', dev)
        assert dev != 'cuda' or torch.cuda.is_available(), 'VT-only neural scoring requires a GPU'
""")
    run = rep(run, "    json.dump(res, open(OUT, 'w'))\n",
              "    json.dump(res, open(OUT, 'w'))\n"
              "    if CFG.get('D_TRUTHS'):\n"
              "        with open(OUT + '.timing.json', 'w') as h:\n"
              "            phases = zip(*(r['d_seconds'] for r in res.values() if 'd_seconds' in r), strict=True)\n"
              "            sizes = ('fingerprints_and_s', 'shortlist_keys', 'truth_probe', 'neural_features')\n"
              "            json.dump(dict(fpnet=logits_seconds, windows=window_seconds-logits_seconds, neural=time.time()-tn,\n"
              "                           neural_device=dev, worker_seconds=dict(zip(sizes, map(sum, phases)))), h)\n")
    for name, text in [('vt_core.py', core), ('vt_runner.py', run), ('vt_diagnostic.py', (HERE / 'vt_diagnostic.py').read_text())]:
        compile(text, name, 'exec')
        files[name] = base64.b64encode(text.encode()).decode()
    t = rep(t, line, f'_VT_FILES = {files!r}')
    body, tail = t.split('    new, changed, firsts, bad = [], 0, [], 0\n', 1)
    assert 'vt_core.merge(L, d, VT_RULE)' in tail
    body = rep(body, "f'/kaggle/input/**/{pattern}'", "f'{INPUT}/**/{pattern}'")
    body = rep(body, 'def _vt_overlay(is_rerun):', 'def _vt_score(sub_path, out, overrides):')
    body = rep(body, "    sub_path = os.path.join(work, 'submission.csv'); out = os.path.join(work, 'vt_lists.json')\n", '')
    body = rep(body, "    cfg = dict(VT_CFG); cfg.pop('LOUD', None)", '    cfg = {**VT_CFG, **overrides}')
    body = rep(body, " + ([] if is_rerun else [str(VT_SMOKE_N)])", '')
    start, end = "    if cfg.get('NB'):", "    _t0 = globals().get('NB_T0')"
    body = body[:body.index(start)] + "    assert not cfg.get('NB') and not cfg.get('TAX')\n" + body[body.index(end):]
    body = rep(body, '''    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print('[vt]', line.rstrip(), flush=True)
    assert p.wait() == 0, f'vt_runner exit {p.returncode}'
''', "    subprocess.run(cmd, check=True, timeout=cfg['BUDGET_S'] + 600)\n")
    return body + '    return R\n'


def main():
    """Generate the four-cell VT-only harness with all dependencies pinned by the parent VT/FR cells."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src', type=Path, default=Path(REPO) / 'scratch/land1124/vt9/casmi26-sub-vt9.ipynb')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true', help='12 inputs selected from the full rebuilt test, retaining run-2 IDs')
    mode.add_argument('--part', type=int, choices=(1, 2), help='one 210-query, balanced half of the frozen panel')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu', help='device for VT neural scorers and FRNet')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    name = 'casmi26-vh3-vtonly' + ('-smoke' if a.smoke else f'-p{a.part}' if a.part else '')
    out = a.out or HERE / 'kernels' / name
    nb = json.loads(a.src.read_text())
    code = [src(c) for c in nb['cells'] if c['cell_type'] == 'code']
    assert 'Arsokan fp5' in code[18][:300] and 'VIRTUAL NATURAL-PRODUCT TIER' in code[23][:300]
    sel = (HERE / 'vh3_selection.json').read_bytes()
    selection = json.loads(sel)
    selection.pop('h3_meta')
    builder, _ = (HERE / 'vh3_cell_builder.py').read_text().split("\nif 'COMP' in globals()", 1)
    for token, value in {'__SEL_JSON__': json.dumps(selection, separators=(',', ':')), '__VT_FOLD0_ONLY__': 'True',
                         '__H3_TIER__': 'poolhit', '__LP_FILE__': LP}.items():
        builder = rep(builder, token, value)
    preflight, _ = (HERE / 'vh3_cell_preflight.py').read_text().split("\nif 'VH_COMP' in globals()", 1)
    setup = (HERE / 'vh3_vtonly_run.py').read_text()
    for tok, val in {'__RUN__': RUN, '__TIER__': TIER, '__PRIOR__': PRIOR, '__SELECTION_SHA__': hashlib.sha256(sel).hexdigest(),
                     '__SMOKE__': a.smoke, '__PART__': a.part, '__DEVICE__': a.device}.items():
        setup = rep(setup, tok, repr(val))
    fr, _ = code[18].split('# ---- run (everything above is definitions) ----', 1)
    nb['cells'] = [mk(builder + '\n' + preflight), mk(vt_probe(code[23])), mk(fr), mk(setup)]
    for cell in nb['cells']:
        compile(src(cell), name, 'exec')
    meta = json.loads(a.src.with_name('kernel-metadata.json').read_text())
    remove = {'ishankarnick/casmi26-vt0', 'ishankarnick/casmi26-vtlp'}
    accel = dict(enable_gpu=a.device == 'cuda')
    if a.device == 'cpu':
        meta.pop('machine_shape', None)
    meta.update(id=f'ilkeryasin8/{name}', title=name, code_file=f'{name}.ipynb', is_private=True, **accel,
                dataset_sources=[s for s in meta['dataset_sources'] if s not in remove],
                kernel_sources=[RUN, TIER, PRIOR])
    out.mkdir(parents=True, exist_ok=True)
    (out / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False, separators=(',', ':')))
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1) + '\n')
    print(out, name)


if __name__ == '__main__':
    main()
