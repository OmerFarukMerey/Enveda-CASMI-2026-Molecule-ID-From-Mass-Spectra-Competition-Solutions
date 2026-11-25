"""Builder for the vh3 harness kernels: vh2's method applied to the vt9 notebook (public 0.509 = 0.505 stack + virtual NP tier).

Reads the vt9 notebook (ishankarnick's 0.509, copied verbatim as our kernel vt9; Apache 2.0) and writes kernels/<name>/ (notebook +
kernel-metadata.json) for `kaggle kernels push`. Deterministic: the same arguments give the same bytes.

What is added or changed (everything else is byte-identical; the markdown cells are dropped to stay under Kaggle's 1 MiB limit):
  after the session cell   vh3_cell_builder.py (synthetic test + reduced train), vh3_cell_preflight.py
  frozen pipeline source   vh2's four patches (CASMI_VH_COMP x3, the main engine on fpnet_fold0)
  NPX cell                 one line keeps the trained NPX model in `VH_NPX` (its logit is exported for the tier candidates)
  before the VT cell       vh3_cell_h3.py (snapshots, H3 truth removal, H3 tier rows), plus snapshots after every stage
  VT cell                  hooks: extra tier from VH_VT_CFG, absolute EXTRA paths, the stratum flag dumped, and in its embedded modules
                           vt_core (H3 keys leave the pool-key exclusion) and vt_runner (fold-0-only FPNet logits; the neural scorers'
                           raw scores and the pre-re-order record kept for offline replay)
  after the VT cell        vh3_cell_export.py, vh3_cell_score.py, vh3_cell_cleanup.py
usage: python -I solutions/vt-tier/harness/build_vh3.py [--smoke] [--name N] [--h3-tier off|poolhit] [--vt-fpnet fold0|prod]
       [--tier-kernel owner/slug | --tier-ds owner/slug] [--lp-kernel owner/slug | --lp-ds owner/slug]
       [--lp-file vt_lp_e1.npy] [--src notebook.ipynb] [--selection vh3_selection.json]
"""
import argparse, ast, base64, copy, hashlib, json, os, sys
sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
VH2 = os.path.join(REPO, 'solutions', 'fusion-v4n', 'kaggle', 'vh2')
OWNER = 'ilkeryasin8'
REFERENCE_TIER = 'ishankarnick/casmi26-vt0'
REFERENCE_PRIOR = 'ishankarnick/casmi26-vtlp'
SMOKE_N = {True: {'nphard': 3, 'npref0': 1, 'e180': 3, 'h3': 5}, False: {'nphard': 5, 'npref0': 2, 'e180': 5}}   # by "h3 present"; 12 molecules
src = lambda c: c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
lines = lambda s: s.splitlines(keepends=True)
mk = lambda s: dict(cell_type='code', metadata={}, source=lines(s), outputs=[], execution_count=None)
rd = lambda *p: open(os.path.join(*p), encoding='utf-8').read()


def rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:90])
    return s.replace(old, new)


def patch_vt_modules(files, fold0_only_default=True):
    """files: {name: base64} of the VT cell -> (patched files, which names changed). Each anchor must occur exactly once."""
    core = base64.b64decode(files['vt_core.py']).decode('utf-8')
    run = base64.b64decode(files['vt_runner.py']).decode('utf-8')
    vm = rd(HERE, 'vt_merge.py')
    for n in ast.parse(vm).body:                       # the replay's merge must be the kernel's merge, byte for byte
        if isinstance(n, ast.FunctionDef):
            rep(core, ast.get_source_segment(vm, n), ast.get_source_segment(vm, n))
    core = rep(core, "    _W['pool_keys'] = set(pd.read_parquet(pool_meta_path, columns=['key']).key.values.tolist())\n",
               "    _W['pool_keys'] = set(pd.read_parquet(pool_meta_path, columns=['key']).key.values.tolist())\n"
               "    _hk = os.environ.get('VH_H3_KEYS')   # VH: the H3 truths may be proposed (they are pool structures only because the harness cannot remove them)\n"
               "    if _hk:\n        _W['pool_keys'] -= set(__import__('json').load(open(_hk)))\n")
    run = rep(run, "    assert len(models) == 2, models\n",
              "    assert len(models) == 2, models\n"
              "    if os.environ.get('VH_VT_FOLD0_ONLY') == '1':   # VH: FPNets A and B saw every held-out molecule; the logits come from fold 0 alone\n"
              "        models = []\n")
    run = rep(run, "                    vc.neural_rerank(d, scores, wts, NEURAL_K)\n",
              "                    d['pre'] = {k: list(d[k]) for k in ('smiles', 'keys', 'fz', 'prior', 's', 'pc', 'nb')}   # VH: state before the neural re-order\n"
              "                    d['nz'] = [[float(x) if np.isfinite(x) else None for x in np.asarray(sc, np.float64)[:min(NEURAL_K, len(d['smiles']))]] for sc in scores]\n"
              "                    d['nw'] = [float(w) for w in wts]\n"
              "                    vc.neural_rerank(d, scores, wts, NEURAL_K)\n")
    out = dict(files)
    out['vt_core.py'] = base64.b64encode(core.encode('utf-8')).decode()
    out['vt_runner.py'] = base64.b64encode(run.encode('utf-8')).decode()
    return out


def patch_vt_cell(t, lp_file):
    line = [l for l in t.split('\n') if l.startswith('_VT_FILES = ')]
    assert len(line) == 1
    files = ast.literal_eval(line[0][len('_VT_FILES = '):])
    new = patch_vt_modules(files)
    for k in files:                                    # only the two patched modules change; the others stay byte-identical
        if new[k] != files[k]:
            t = rep(t, f"'{k}': '{files[k]}'", f"'{k}': '{new[k]}'")
    t = rep(t, "VT_SMOKE_N = 12\n", "VT_SMOKE_N = 12\nVT_CFG.update(globals().get('VH_VT_CFG', {}))   # VH: the H3 truths' extra tier rows (cell vh3_cell_h3.py)\n")
    t = rep(t, "cfg['EXTRA'] = [[_vt_find(pat), _vt_find(lp) if lp else None] for pat, lp in cfg['EXTRA']]",
            "cfg['EXTRA'] = [[pat if os.path.isabs(pat) else _vt_find(pat), (lp if os.path.isabs(lp) else _vt_find(lp)) if lp else None] for pat, lp in cfg['EXTRA']]")
    t = rep(t, """            print(f"[vt] stratum {VT_RULE['strat']}: {len(strat)} of {len(sub)} molecules", flush=True)\n""",
            """            print(f"[vt] stratum {VT_RULE['strat']}: {len(strat)} of {len(sub)} molecules", flush=True)\n"""
            """            json.dump(sorted(strat), open('/kaggle/working/vh/vt_strat.json', 'w'))   # VH: the stratum flag for the offline replay\n""")
    t = rep(t, "vt = os.path.dirname(_vt_find('vt_tfmask.npy'))", "vt = str(VH_VT_DIR)")
    t = rep(t, "cfg['LP_PATH'] = _vt_find(cfg.pop('LP'));", "cfg.pop('LP'); cfg['LP_PATH'] = str(VH_LP_PATH);")
    if lp_file != 'vt_lp_e1.npy':
        t = rep(t, "'LP': 'vt_lp_e1.npy'", f"'LP': '{lp_file}'")
    return t

def patch_anchor_cell(t):
    """Add replay-only anchor collection to the runner without touching its baseline merge."""
    import zlib
    line, = (line for line in t.splitlines() if line.startswith('_VT_FILES = '))
    files = ast.literal_eval(line.removeprefix('_VT_FILES = '))
    run = base64.b64decode(files['vt_runner.py']).decode()
    run = rep(run, "    json.dump(res, open(OUT, 'w'))\n",
              "    import vt_anchor\n"
              "    vt_anchor.collect(ctx, NW, tasks, res, VT_DIR, os.path.join(POOL_DIR, 'pool_meta.parquet'),\n"
              "                      os.path.join(POOL_DIR, 'fp_bits.npy'), CFG, BUDGET - (time.time() - T0))\n"
              "    json.dump(res, open(OUT, 'w'))\n")
    compile(run, 'vt_runner.py', 'exec')
    files['vt_runner.py'] = base64.b64encode(run.encode()).decode()
    module = rd(HERE, 'vt_anchor.py')
    compile(module, 'vt_anchor.py', 'exec')
    packed = base64.b64encode(zlib.compress(module.encode(), 9)).decode()
    t = rep(t, line, f'_VT_FILES = {files!r}\n_VH_ANCHOR_B64 = {packed!r}')
    entry = "    sys.path.insert(0, vdir)\n"
    return rep(t, entry, "    import zlib\n"
               "    with open(os.path.join(vdir, 'vt_anchor.py'), 'wb') as h:\n"
               "        h.write(zlib.decompress(base64.b64decode(_VH_ANCHOR_B64)))\n" + entry)



def build_select_kernel(a):
    """kernels/casmi26-vh3-select/: the CPU script kernel that picks the H3 truths against train.parquet (vh3_select_h3.py)."""
    name = 'casmi26-vh3-select'
    sl = rd(a.shortlist)
    vh2 = rd(VH2, 'vh2_selection.json')
    json.loads(sl), json.loads(vh2)
    body = rd(HERE, 'vh3_select_kernel.py')
    body = rep(rep(body, '__SHORTLIST_JSON__', sl), '__VH2_SEL_JSON__', vh2)
    mod = rd(HERE, 'vh3_select_h3.py')
    assert mod.count("\n\nif __name__ == '__main__':") == 1
    code = mod.split("\n\nif __name__ == '__main__':")[0] + '\n\n' + body       # a Kaggle script runs as __main__: the module's CLI must not
    compile(code, name, 'exec')
    meta = json.load(open(os.path.join(os.path.dirname(a.src), 'kernel-metadata.json'), encoding='utf-8'))
    ds = [x for x in meta['dataset_sources'] if x not in ('ishankarnick/casmi26-vt0', 'ishankarnick/casmi26-vtlp')]
    meta = dict(id=f'{OWNER}/{name}', title=name, code_file=name + '.py', language='python', kernel_type='script', is_private=True, enable_gpu=False,
                enable_tpu=False, enable_internet=False, keywords=[], dataset_sources=ds, kernel_sources=[], competition_sources=meta['competition_sources'],
                model_sources=[], docker_image=meta['docker_image'])
    d = os.path.abspath(a.out or os.path.join(HERE, 'kernels', name)); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, name + '.py'), 'w', encoding='utf-8', newline='\n').write(code)
    json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w', encoding='utf-8', newline='\n'), indent=1)
    print(os.path.join(d, name + '.py'), len(code), 'bytes', hashlib.sha256(code.encode()).hexdigest()[:16])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--selection-kernel', action='store_true', help='build the H3 pick kernel (needs --shortlist) instead of the harness')
    ap.add_argument('--shortlist', default=os.path.join(HERE, 'h3_shortlist.json'))
    ap.add_argument('--src', default=os.path.join(REPO, 'scratch', 'land1124', 'vt9', 'casmi26-sub-vt9.ipynb'))
    ap.add_argument('--selection', default=os.path.join(HERE, 'vh3_selection.json'))
    ap.add_argument('--smoke', action='store_true', help='12 molecules in the test (train removal stays complete)')
    ap.add_argument('--name', default=None)
    ap.add_argument('--cap', action='append', default=[], metavar='GROUP=N', help='test molecules of a group: its first N keys (e.g. h3=90 to shorten the run)')
    ap.add_argument('--h3-tier', choices=('off', 'poolhit'), default='off')
    ap.add_argument('--vt-fpnet', choices=('fold0', 'prod'), default='fold0', help="fold0: the tier's logits from fpnet_fold0 alone (clean); prod: A + B + fold 0 as shipped")
    ap.add_argument('--vt-anchor', action='store_true', help='export parent-anchor and two-step candidates for offline B replay')
    tier_source = ap.add_mutually_exclusive_group()
    tier_source.add_argument('--tier-ds', default=REFERENCE_TIER)
    tier_source.add_argument('--tier-kernel', help='use a tier from kernel output (e.g. ilkeryasin8/casmi26-vt-merge)')
    lp_source = ap.add_mutually_exclusive_group()
    lp_source.add_argument('--lp-ds', default=REFERENCE_PRIOR)
    lp_source.add_argument('--lp-kernel', help='use a row-aligned prior from kernel output (e.g. ilkeryasin8/casmi26-vt-prior)')
    ap.add_argument('--lp-file', default='vt_lp_e1.npy')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.selection_kernel:
        return build_select_kernel(a)
    if a.h3_tier == 'poolhit' and not a.tier_kernel:
        ap.error('poolhit needs --tier-kernel ilkeryasin8/casmi26-vt-merge')
    if (a.tier_kernel or a.tier_ds != REFERENCE_TIER) and not a.lp_kernel and a.lp_ds == REFERENCE_PRIOR:
        ap.error('the reference prior is indexed by reference-tier rows; a different tier needs a row-aligned prior')
    if a.lp_kernel and not a.tier_kernel:
        ap.error('--lp-kernel needs the merge manifest from --tier-kernel')
    if a.vt_anchor and a.h3_tier != 'poolhit':
        ap.error('--vt-anchor needs --h3-tier poolhit and the rebuilt tier raw-key index')
    name = a.name or ('casmi26-vh3-smoke' if a.smoke else 'casmi26-vh3-vt9')
    SRC = os.path.dirname(a.src)
    nb0 = json.load(open(a.src, encoding='utf-8'))
    G = [c for c in nb0['cells'] if c['cell_type'] == 'code']
    marks = {1: 'Session: paths, run mode', 3: 'FIELD = {}', 4: 'Pinned sources', 14: '_NNET_NOTEBOOK = True', 15: '0.500 APEX OVERLAY', 17: 'H-A-130 s5',
             18: 'Arsokan fp5', 19: 'Ours: APRIOR', 20: '_UNIQ_NOTEBOOK = True', 21: 'ours: NPX', 22: 'Ours: E180X', 23: 'VIRTUAL NATURAL-PRODUCT TIER'}
    assert len(G) == 24 and all(p in src(G[i])[:300] for i, p in marks.items()), [i for i, p in marks.items() if p not in src(G[i])[:300]]
    assert 'FROZEN_B64 = ' in src(G[4]) and "COMP = next((p for p in" in src(G[1]) and '654e030e4173780e945252b4a5adf70b' in src(G[1])
    nb = copy.deepcopy(nb0)
    C = [c for c in nb['cells'] if c['cell_type'] == 'code']
    # frozen pipeline: vh2's four patches (cell 4 is byte-identical to gnx11's)
    s4 = src(C[4]); b64 = s4.split("FROZEN_B64 = '", 1)[1].split("'", 1)[0]; sha0 = s4.split("FROZEN_SHA256 = '", 1)[1].split("'", 1)[0]
    raw = base64.b64decode(b64); assert hashlib.sha256(raw).hexdigest() == sha0
    fz = json.loads(raw); FC = fz['cells']; fs = lambda i: src(FC[i])

    def fset(i, t):
        FC[i]['source'] = lines(t) if isinstance(FC[i]['source'], list) else t
    fset(4, rep(fs(4), 'DATA = locate_data_dir()\n', 'DATA = (Path(os.environ["CASMI_VH_COMP"]).resolve() if os.environ.get("CASMI_VH_COMP") else locate_data_dir())  # VH\n'))
    fset(26, rep(fs(26), "COMP = os.path.dirname(find('test.parquet'))\n", "COMP = os.path.dirname(find('test.parquet'))\nCOMP = os.environ.get('CASMI_VH_COMP') or COMP  # VH\n"))
    fset(28, rep(fs(28), "    assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}\n",
                 "    assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'} or comp == os.path.realpath(os.environ.get('CASMI_VH_COMP', '-')), comp  # VH\n"))
    full = "_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v4m\n"
    fset(37, rep(fs(37), full, full.replace("_FULL = glob.glob(", "_FULL = [os.environ['CASMI_FPNET_FOLD0']] if os.environ.get('VH_CLEAN_MAIN') == '1' else glob.glob(", 1).rstrip('\n') + '  # VH clean main engine\n'))
    for i in (4, 26, 28, 37):
        compile(fs(i), f'frozen{i}', 'exec')
    raw2 = json.dumps(fz, ensure_ascii=False, separators=(',', ':')).encode('utf-8'); sha2 = hashlib.sha256(raw2).hexdigest()
    s4 = rep(s4, b64, base64.b64encode(raw2).decode()); s4 = rep(s4, f"FROZEN_SHA256 = '{sha0}'", f"FROZEN_SHA256 = '{sha2}'")
    C[4]['source'] = lines(s4)
    # NPX: keep the trained model for the tier candidates' logit
    anchor = "            model, feats, table, info = npx_train(train, inp, deadline=started + 0.7 * float(cap_s))\n"
    C[21]['source'] = lines(rep(src(C[21]), anchor, anchor + "            globals()['VH_NPX'] = (model, feats, table)   # VH: exported for the tier candidates (vh3_cell_export.py)\n"))
    # VT cell
    vt = patch_vt_cell(src(C[23]), a.lp_file)
    C[23]['source'] = lines(patch_anchor_cell(vt) if a.vt_anchor else vt)
    # selection
    sel_path = a.selection if os.path.isfile(a.selection) else os.path.join(VH2, 'vh2_selection.json')
    sel = json.load(open(sel_path, encoding='utf-8'))
    has_h3 = any(g['name'] == 'h3' for g in sel['groups'])
    sel.pop('h3_meta', None)                           # report-only; keeps the notebook under 1 MiB
    sel['mkey'] = {k: v for k, v in sel['mkey'].items() if v != k}      # the cells read mkey.get(ik, ik)
    caps = dict(x.split('=') for x in a.cap)
    if a.smoke or caps:                                # test molecules: first n keys of a group (the train removal stays complete)
        sel['smoke'] = dict(SMOKE_N[has_h3] if a.smoke else {}, **{k: int(v) for k, v in caps.items()})
    # cells
    sub = lambda s: s.replace('__VT_FOLD0_ONLY__', str(a.vt_fpnet == 'fold0')).replace('__H3_TIER__', a.h3_tier).replace('__LP_FILE__', a.lp_file)
    builder = rep(sub(rd(HERE, 'vh3_cell_builder.py')), '__SEL_JSON__', json.dumps(sel, separators=(',', ':'), ensure_ascii=False))
    preflight = sub(rd(HERE, 'vh3_cell_preflight.py'))
    for token, value in {
        '__TIER_SOURCE__': ('notebooks', a.tier_kernel) if a.tier_kernel else ('datasets', a.tier_ds),
        '__LP_SOURCE__': ('notebooks', a.lp_kernel) if a.lp_kernel else ('datasets', a.lp_ds),
        '__SELECTION_SHA256__': hashlib.sha256(open(sel_path, 'rb').read()).hexdigest(),
    }.items():
        preflight = rep(preflight, token, repr(value))
    module = rd(HERE, 'vh3_h3_tier.py').split('\nfrom __future__ import annotations\n', 1)[1]
    h3cell = rep(rd(HERE, 'vh3_cell_h3.py'), '# __H3_TIER_MODULE__\n', module)
    export, scorer, cleanup = rd(HERE, 'vh3_cell_export.py'), rd(HERE, 'vh3_cell_score.py'), rd(HERE, 'vh3_cell_cleanup.py')
    if a.vt_anchor:
        preflight += """
assert (VH_VT_DIR / 'vt_rawkey.npy').is_file(), 'VT anchor needs the rebuilt raw-key index'
_derive_hits = sorted(INPUT.rglob('casmi26-v4b-models/**/casmi/derive.py'), key=lambda p: (len(str(p)), str(p)))
assert _derive_hits, 'VT anchor needs casmi26-v4b-models derive.py'
"""
        h3cell += """
_anchor_truth_path = VH_OUT.parent / 'h3_anchor_truth.json'
_anchor_truth = {r.molecule_id: [_h3_truth[r.molecule_id],
                 _H3C.MolToInchiKey(_H3C.MolFromSmiles(r.smiles))[:14], VH_SEL['mass'][r.inchikey14]]
                 for r in _h3_ans.itertuples() if r.group == 'h3'}
_anchor_truth_path.write_text(_h3j.dumps(_anchor_truth))
VH_VT_CFG['VH_ANCHOR'] = dict(derive=str(_derive_hits[0]), truth=str(_anchor_truth_path),
                              report=str(VH_OUT / 'vt_anchor_report.json'))
"""
        export = rep(export, "_smi = sorted({s for d in _R.values() for s in d['smiles']})",
                     "_smi = sorted({s for d in _R.values() for s in d['smiles']} | "
                     "{p['smiles'] for d in _R.values() for p in d.get('anchor', {}).get('two_step', [])})")
    snap = lambda tag: mk(f"vh_snap('{tag}')  # VH: copy of submission.csv at this stage boundary\n")
    after = {14: 'b_network', 15: 'c_extlib', 17: 'd_p5', 18: 'e_fr', 19: 'f_aprior', 20: 'g_uniq', 21: 'h_npx', 22: 'i_e180x11'}
    plan = []
    for i, c in enumerate(C):
        if i == 3:
            continue                                   # FIELD = {} (display only)
        if i == 14:
            plan.append(snap('a_pre_network'))
        if i == 23:
            plan.append(mk(h3cell))
        plan.append(c)
        if i == 1:
            plan += [mk(builder), mk(preflight)]
        if i in after:
            plan.append(snap(after[i]))
    plan += [mk(export), mk(scorer), mk(cleanup)]
    md = dict(cell_type='markdown', metadata={}, source=lines(
        f'# {name}: private validation harness vh3 (never submitted)\n\n'
        'The public 0.509 stack (0.505 pipeline + virtual natural-product tier VT) run in full mode on held-out training molecules: vh2\'s 300 '
        '(nphard / npref0 / e180) and an H3 group of simulated class-3 answers (pool structures that are one tier-transform away from another '
        'pool structure; removed from the lists before VT). Main engine on the fold-safe FPNet fold 0. Snapshots and VT\'s per-molecule records in '
        '/kaggle/working/vh/. Source: github.com team repo, solutions/vt-tier/harness/. Markdown cells of the source notebook are dropped (size limit).'
        + (' SMOKE: 12 molecules.' if a.smoke else '')))
    nb['cells'] = [md] + plan
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            compile(src(c), name, 'exec'); c['outputs'] = []; c['execution_count'] = None
    patched = {21, 23, 4}
    orig = {src(c) for i, c in enumerate(G) if i not in patched | {3}}
    assert orig <= {src(c) for c in nb['cells'] if c['cell_type'] == 'code'}, 'a stage cell changed'
    meta = json.load(open(os.path.join(SRC, 'kernel-metadata.json'), encoding='utf-8'))
    replacements = {REFERENCE_TIER: None if a.tier_kernel else a.tier_ds,
                    REFERENCE_PRIOR: None if a.lp_kernel else a.lp_ds}
    ds = [replacement for x in meta['dataset_sources'] if (replacement := replacements.get(x, x)) is not None]
    meta['kernel_sources'] = list(dict.fromkeys(meta['kernel_sources'] + [k for k in (a.tier_kernel, a.lp_kernel) if k]))
    meta.update(id=f'{OWNER}/{name}', title=name, code_file=name + '.ipynb', is_private=True, dataset_sources=list(dict.fromkeys(ds)))
    assert meta['enable_internet'] is False and meta['enable_gpu'] is True
    d = os.path.abspath(a.out or os.path.join(HERE, 'kernels', name)); os.makedirs(d, exist_ok=True); out = os.path.join(d, name + '.ipynb')
    json.dump(nb, open(out, 'w', encoding='utf-8', newline='\n'), ensure_ascii=False, separators=(',', ':'))
    json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w', encoding='utf-8', newline='\n'), indent=1)
    size = os.path.getsize(out); assert size < 1_048_576, size
    for c in json.load(open(out, encoding='utf-8'))['cells']:
        if c['cell_type'] == 'code':
            compile(src(c), name, 'exec')
    print(out, 'code cells', sum(c['cell_type'] == 'code' for c in nb['cells']), 'bytes', size, 'sha256', hashlib.sha256(open(out, 'rb').read()).hexdigest()[:16],
          '| selection', os.path.basename(sel_path), 'h3', has_h3, '| h3-tier', a.h3_tier, '| vt-fpnet', a.vt_fpnet)


if __name__ == '__main__':
    main()
