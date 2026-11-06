"""Write BUILD.json and ACCEPT.json for each rebuilt engine-1 res table and copy its files to data/r0/e1res/<table>/res/.

  python solutions/fusion-v4n/r0/e1res/records.py [--kernel-json data/r0/e1res/kernel-out/compare.json]

BUILD.json: commands (from ROOT/steps/*.json), cwd layout (ROOT/layout.json), sha256 of every input and every script
the steps import, edits, output sha256/size, tree digest, wall time, machine, python and library versions, deviations.
ACCEPT.json: comparison numbers (compare_local.py byte level; the Kaggle compare kernel for contents) and pass/fail
against the criteria in CRITERIA below. Nothing is tuned: the numbers are recorded as they come.
"""
import argparse, datetime, hashlib, json, os, platform, shutil, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_local  # noqa: E402

REPO = compare_local.REPO
E1 = os.path.join(REPO, 'data', 'r0', 'e1res')
ROOT = compare_local.ROOT
FE = 'work/analysis/fe_v4'; V6 = 'work/analysis/engine_v6/code/casmi'; C3 = 'work/analysis/class3_v2'
T = {
    'analog_struct': dict(steps=['analog_struct.rec', 'analog_struct.str'],
                          inputs=['work/pool_meta.parquet', 'work/train_structs.parquet'],
                          scripts=[f'{FE}/res_analog_struct.py', f'{FE}/fams/analog_struct.py', f'{FE}/fams/__init__.py',
                                   f'{FE}/ctxlib.py', f'{V6}/chem.py']),
    'frag2': dict(steps=['frag2.caps', 'frag2.f1'], inputs=['work/pool_meta.parquet'],
                  scripts=[f'{FE}/res_frag2.py', f'{FE}/fragcaps.py', f'{V6}/frag.py', f'{V6}/chem.py', f'{V6}/__init__.py']),
    'fragnet': dict(steps=['fragnet.rec', 'fragnet.sets', 'fragnet.countA', 'fragnet.featB', 'fragnet.fitA', 'fragnet.fitB'],
                    inputs=['work/pool_meta.parquet', 'work/train_structs.parquet', 'work/split.parquet',
                            'work/spec_mz.npy', 'work/spec_it.npy', 'work/spec_off.npy', 'work/spec_meta.parquet',
                            'work/pool_frag_off.npy', 'work/pool_frag_mass.npy',
                            f'{FE}/res/frag2/pool_f1_off.npy', f'{FE}/res/frag2/pool_f1_mass.npy'],
                    scripts=[f'{FE}/res_fragnet.py', f'{FE}/fams/fragnet.py', f'{FE}/fams/frag2.py', f'{FE}/fragcaps.py',
                             f'{FE}/ctxlib.py', f'{V6}/library.py', f'{V6}/pipeline.py', f'{V6}/spectra.py',
                             f'{V6}/engine.py', f'{V6}/frag.py', f'{V6}/chem.py']),
    'derivation': dict(steps=['derivation.build', 'derivation.tables', 'derivation.res'],
                       inputs=['work/pool_meta.parquet', 'work/split.parquet'],
                       scripts=[f'{C3}/priors_build.py', f'{C3}/priors.py', 'src/casmi/derive.py', 'src/casmi/chem.py',
                                'src/casmi/__init__.py', f'{FE}/res_derivation.py', f'{FE}/fams/derivation.py',
                                f'{FE}/derive6.py', f'{FE}/ctxlib.py'],
                       extra_outputs=[f'{C3}/prior_rows.parquet', f'{C3}/prior_tables.pkl', f'{C3}/transform_found_rates.csv',
                                      f'{C3}/site_env_table.parquet', f'{C3}/prior_scaffold_check.csv']),
}
CRITERIA = {
    'analog_struct': 'every file byte-identical to MANIFEST.json (sha256)',
    'frag2': 'every binary file byte-identical (sha256); text file identical or identical after newline normalisation '
             '(recorded as a deviation, not a pass of the byte criterion)',
    'fragnet': 'rec_* exact; sets.pkl exact; countsA keys exact and counts max abs diff <= 1e-6 x max count; stageA keys '
               'exact and LLR max abs diff <= 1e-4; stageB: within-formula MRR on the author part V, ours - published, '
               'bootstrap 95 % interval lower bound >= -0.010 (equivalent quality)',
    'derivation': 'prior_tables.pkl tables (glob, tf, env r=1..3) identical, meta.built differs by design; '
                  'published parity_fixture re-evaluated with our tables: 0 mismatches',
}


def sha256(p):
    return compare_local.sha256(p)


def versions():
    v = dict(python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine())
    try:
        v['cpu'] = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip()
        v['ncpu'] = int(subprocess.run(['sysctl', '-n', 'hw.ncpu'], capture_output=True, text=True).stdout)
        v['mem_gb'] = int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True).stdout) / 2 ** 30
    except Exception:
        pass
    for m in ('numpy', 'pandas', 'pyarrow', 'rdkit', 'numba', 'lightgbm', 'scipy'):
        try:
            v[m] = __import__(m).__version__
        except Exception as e:
            v[m] = repr(e)
    return v


def build(table, local, kernel, layout, vers):
    t = T[table]
    steps = []
    for s in t['steps']:
        p = os.path.join(ROOT, 'steps', f'{s}.json')
        steps.append(json.load(open(p)) if os.path.exists(p) else dict(name=s, missing=True))
    inputs = {}
    for rel in t['inputs']:
        p = os.path.join(ROOT, rel)
        src = layout['inputs'].get(rel, {}).get('source') or ('our rebuild: data/r0/e1res/frag2/res/' + os.path.basename(rel)
                                                              if '/res/frag2/' in rel else rel)
        inputs[rel] = dict(source=src, sha256=sha256(p), size=os.path.getsize(p))
    scripts = {rel: dict(sha256=sha256(os.path.join(ROOT, rel)),
                         sha256_package=sha256(os.path.join(compare_local.REPO, 'data', 'external',
                                                            'ahmedberatozer__casmi26-training-code', pkg_rel(rel))))
               for rel in t['scripts']}
    outdir = os.path.join(E1, table, 'res')
    if os.path.isdir(outdir):
        shutil.rmtree(outdir)
    shutil.copytree(os.path.join(compare_local.OUTRES, table), outdir)
    outs = {f: dict(sha256=sha256(os.path.join(outdir, f)), size=os.path.getsize(os.path.join(outdir, f)))
            for f in sorted(os.listdir(outdir))}
    extra = {rel: dict(sha256=sha256(os.path.join(ROOT, rel)), size=os.path.getsize(os.path.join(ROOT, rel)))
             for rel in t.get('extra_outputs', []) if os.path.exists(os.path.join(ROOT, rel))}
    dev = deviations(table, steps, local, kernel, layout)
    return dict(table=table, built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                producer='ahmedberatozer/casmi26-training-code (MIT), run unchanged except the edits listed',
                commands=[dict(name=s.get('name'), command=s.get('command'), wall_s=s.get('wall_s'),
                               returncode=s.get('returncode'), start_utc=s.get('start_utc'), child_cpu_s=s.get('child_cpu_s'),
                               log=s.get('log')) for s in steps],
                wall_s_total=round(sum(s.get('wall_s') or 0 for s in steps), 1),
                cwd=ROOT, cwd_layout=dict(code={k: v for k, v in setup_code_map().items()},
                                          note='code folders copied from the package; inputs symlinked into work/'),
                inputs=inputs, scripts=scripts, edits=[e for e in layout['edits'] if table == 'derivation'],
                outputs=dict(dir=os.path.relpath(outdir, REPO), files=outs, tree_sha256=local['tree_sha256_ours'],
                             tree_size=sum(v['size'] for v in outs.values()),
                             tree_sha256_published=local['tree_sha256_pub'], tree_sha256_r0b_plan=local['tree_sha256_r0b']),
                intermediate_outputs=extra, machine=vers, deviations=dev)


def pkg_rel(rel):
    for pk, lay in setup_code_map().items():
        if rel.startswith(lay + '/'):
            return pk + rel[len(lay):]
    return rel


def setup_code_map():
    import setup_root
    return setup_root.CODE


def deviations(table, steps, local, kernel, layout):
    d = ['python 3.12.9 on macOS arm64 (author: python 3.14.5 on Windows); library versions in machine']
    if table == 'derivation':
        d.append('class3_v2/priors_build.py and priors.py: the hard-coded ROOT path line points at our ROOT; '
                 'priors_build.py MPool(6) -> MPool(4) (4-process cap); see edits')
        st = [s for s in steps if s.get('name') == 'derivation.res']
        if st and st[0].get('returncode') not in (0, None):
            d.append('res_derivation.py copied prior_tables.pkl into res/derivation (md5-checked) and then failed in its '
                     'parity step: it replays the simulation contexts (fe_v4/ctx/ctx_*.pkl, engine_v6/sim10_s2 rows), '
                     'which are not public; parity_fixture.pkl is therefore NOT rebuilt (published fixture re-checked '
                     'with our tables instead)')
    if table == 'frag2':
        c = local['files'].get('caps.txt', {})
        if not c.get('identical'):
            d.append('caps.txt written by open(..., "w") on macOS has LF line endings; the published file (Windows) '
                     'has CRLF; content equal after newline normalisation; frag2.prepare reads it in text mode')
    if table == 'fragnet':
        d.append('featB uses our rebuilt res/frag2/pool_f1_* (byte-identical to the published files)')
        d.append('stageB.txt: LightGBM 4.7.0 here (author 4.7.0), deterministic, num_threads 4 as recorded; not byte-identical')
        d.append('sets.pkl is equal field by field but not byte-identical (pickle of numpy objects, numpy 2.5.4 here)')
        d.append('featB.npz: 376 of 383,923 rows (50 of 15,846 groups) have different stage-A aggregates from the '
                 'published file although stageA tables, sets, records and spectra are equal; README section 5 notes '
                 'res_fragnet.py and fams/fragnet.py were edited after the fits, which is the likely cause (not proven)')
    d.append('spectrum cache: data/r0/kernel-out/r0a/work (runtime build with casmi.build.build_spec_cache); npy files '
             'byte-identical to ahmedberatozer/casmi26-spec-cache, spec_meta.parquet equal by content (DataFrame.equals) '
             'in the kernel, not byte-identical; work/split.parquet rebuilt with scripts/04_make_split.py, sha256 10c48290 '
             'vs the author cache d05a2f9f, equal by content (DataFrame.equals) in the kernel')
    return d


def accept(table, local, kernel):
    a = dict(table=table, criterion=CRITERIA[table], byte_level=dict(
        n_files_published=local['n_files_pub'], n_files_ours=local['n_files_ours'], n_byte_identical=local['n_identical'],
        tree_sha256_ours=local['tree_sha256_ours'], tree_sha256_published=local['tree_sha256_pub'],
        not_identical={f: {k: v for k, v in r.items() if k not in ('sha256_pub',)} for f, r in local['files'].items()
                       if not r['identical']}))
    if table == 'analog_struct':
        a['pass'] = local['all_identical']
    elif table == 'frag2':
        bad = [f for f, r in local['files'].items() if not r['identical']]
        ok = all(f.endswith('.txt') and r.get('content', {}).get('text_equal_after_newline_normalisation')
                 for f, r in local['files'].items() if f in bad)
        a['pass'] = bool(ok); a['pass_note'] = 'byte-identical' if not bad else f'byte-identical except {bad} (newline only)'
    elif table == 'fragnet':
        k = (kernel or {}).get('fragnet')
        if not k:
            a['pass'] = None; a['pass_note'] = 'kernel comparison missing'
            return a
        rec_ok = all(local['files'][f'rec_{n}.npy']['identical'] or
                     (isinstance(k['rec'], dict) and k['rec'].get(n, {}).get('values_equal'))
                     for n in ('ok', 'aoff', 'atom', 'boff', 'bond'))
        cA = k['countsA']; mx = max([v.get('max_abs_pub', 0) for v in cA['arrays'].values()] or [1])
        keys_exact = lambda c: not c['only_pub'] and not c['only_ours'] and all(
            v['equal'] for kk, v in c['arrays'].items() if 'max_abs_diff' not in v)
        cnt_ok = keys_exact(cA) and cA['max_abs_diff_float'] <= 1e-6 * mx
        sA = k['stageA']; sA_ok = keys_exact(sA) and sA['max_abs_diff_float'] <= 1e-4
        eB = k['stageB']['eval_on_author_partV']; b_ok = eB['mrr_diff_ci95'][0] >= -0.010
        a['content'] = dict(rec_exact=rec_ok, sets=k['sets'], countsA=dict(keys_exact=keys_exact(cA),
                            max_abs_diff=cA['max_abs_diff_float'], max_count=mx, all_exact=cA['all_exact']),
                            stageA=dict(keys_exact=keys_exact(sA), max_abs_diff=sA['max_abs_diff_float'],
                                        llr_random5000_max_abs_diff=sA.get('llr_random5000_max_abs_diff'), all_exact=sA['all_exact']),
                            featB=dict(all_exact=k['featB']['all_exact'], max_abs_diff_float=k['featB']['max_abs_diff_float'],
                                       only_pub=k['featB']['only_pub'], only_ours=k['featB']['only_ours'],
                                       not_equal=[kk for kk, v in k['featB']['arrays'].items() if not v['equal']],
                                       detail=k.get('featB_detail'),
                                       note='featB is a training intermediate (not read at inference); not part of the pass rule'),
                            stageB=k['stageB'])
        a['checks'] = dict(rec=rec_ok, sets=k['sets']['identical'], countsA=cnt_ok, stageA=sA_ok, stageB=b_ok)
        a['pass'] = bool(all(a['checks'].values()))
    elif table == 'derivation':
        k = (kernel or {}).get('derivation')
        if not k:
            a['pass'] = None; a['pass_note'] = 'kernel comparison missing'
            return a
        a['content'] = k
        fx = k.get('fixture', {})
        a['checks'] = dict(tables=k['tables']['tables_identical'], fixture=fx.get('mismatch_ours') == 0)
        a['pass'] = bool(all(a['checks'].values()))
        a['pass_note'] = 'parity_fixture.pkl itself not rebuilt (needs non-public simulation contexts); see BUILD.json deviations'
    return a


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--kernel-json', default=os.path.join(E1, 'kernel-out', 'compare.json'))
    ap.add_argument('--table', nargs='+', default=list(T)); a = ap.parse_args()
    kernel = json.load(open(a.kernel_json)) if os.path.exists(a.kernel_json) else None
    layout = json.load(open(os.path.join(ROOT, 'layout.json'))); vers = versions()
    for t in a.table:
        local = compare_local.compare(t)
        b = build(t, local, kernel, layout, vers); ac = accept(t, local, kernel)
        if kernel and t in ('fragnet', 'derivation'):
            ac['kernel'] = dict(id='ilkeryasin8/casmi26-e1res-compare-kernel (version 3, CPU, internet off)', dataset='ilkeryasin8/casmi26-e1res-compare (private)', json=os.path.relpath(a.kernel_json, REPO),
                                upload=kernel.get('upload'))
        if kernel and kernel.get('spec_cache'):
            ac['spec_cache_vs_author'] = kernel['spec_cache'] if t == 'fragnet' else 'see fragnet/ACCEPT.json'
        json.dump(b, open(os.path.join(E1, t, 'BUILD.json'), 'w'), indent=1, default=str)
        json.dump(ac, open(os.path.join(E1, t, 'ACCEPT.json'), 'w'), indent=1, default=str)
        print(f'{t}: pass={ac["pass"]} wall {b["wall_s_total"]} s tree {b["outputs"]["tree_sha256"]} '
              f'{b["outputs"]["tree_size"]} bytes')


if __name__ == '__main__':
    main()
