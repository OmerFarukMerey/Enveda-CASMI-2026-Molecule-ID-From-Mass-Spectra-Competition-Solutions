"""R0 engine-2 networks: vendored legacy code, cache gates, launcher, export layout and the Kaggle job builder, without competition data.

Pinned: the vendored cubres files are byte-identical to UPSTREAM.md; the bit and split gates pass on a consistent tiny
synthetic input and fail on a structure in both roles, a missing VAL key or a wrong extra size; the job builder writes
a private dataset folder and two private T4 kernels with internet off whose only mount is the cache dataset and whose
recipes are the published ones; the mount guard rejects extra or missing inputs; the vendored trainers run end to end on
a tiny synthetic cache through nets_launch.py (CPU), and two runs with the same seed give identical weights; the export
has exactly {model, nbits, d, layers, step} and loads with the runtime pv_fp.load_fp_models into the right group with
the same logits; parse_log reads the trainers' validation lines; the nets_eval ranking and bootstrap helpers.
usage: python solutions/fusion-v4n/tests/test_r0_e2_nets.py   (or pytest)
"""
import ast
import hashlib
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile

import numpy as np

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENG2 = os.path.join(SOL, 'r0', 'eng2')
LEGACY = os.path.join(ENG2, 'legacy')
sys.path.insert(0, ENG2); sys.path.insert(0, os.path.join(SOL, 'kaggle_jobs', 'e2_nets'))
import build_job  # noqa: E402
import nets_cache  # noqa: E402
import nets_eval  # noqa: E402
import nets_export  # noqa: E402
import nets_launch  # noqa: E402


def _sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def test_vendored_files_match_upstream_md():
    md = open(os.path.join(LEGACY, 'UPSTREAM.md')).read()
    rows = re.findall(r'^\| ([\w/.-]+) \| [\w/.-]+ \| `([0-9a-f]{64})` \|', md, re.M)
    assert len(rows) == 12
    for rel, h in rows:
        assert _sha(os.path.join(LEGACY, rel)) == h, rel
    notice = open(os.path.join(LEGACY, 'NOTICE')).read()
    for rel, _ in rows:
        if rel.endswith('.py'):
            assert f'  {rel}\n' in notice, f'{rel} is not covered by the Apache grant'
    on_disk = {os.path.relpath(os.path.join(dp, f), LEGACY) for dp, _, fs in os.walk(LEGACY) for f in fs if '__pycache__' not in dp}
    assert on_disk == {r for r, _ in rows} | {'UPSTREAM.md'}
    for name, h in nets_launch.PINS.items():
        assert _sha(os.path.join(nets_launch.DEFAULT_SOURCES, name)) == h


def test_bits_gate_and_published_selection():
    g = nets_cache.bits_gate(np.array([1, 3, 5]), np.array([1, 3, 5]))
    assert g['equal'] and g['sha_built'] == g['sha_published']
    g = nets_cache.bits_gate(np.array([1, 3, 6]), np.array([1, 3, 5]))
    assert not g['equal'] and g['only_built'] == [6] and g['only_published'] == [5]
    full = (np.random.default_rng(0).random((7, 20)) > 0.5).astype(np.uint8)
    sel = nets_cache.select_with_bits(np.packbits(full, axis=1), 20, [2, 9, 19])
    assert (np.unpackbits(sel, axis=1)[:, :3] == full[:, [2, 9, 19]]).all()


def _split_toy():
    """30 structures with 2-3 spectra each over three libraries; structure 0-3 are enveda-np-examples."""
    keys = [f'K{i:02d}' for i in range(30)]
    ik, lib, six = [], [], []
    for s in range(30):
        for j in range(2 + s % 2):
            ik.append(keys[s]); six.append(s)
            lib.append('enveda-np-examples' if s < 4 else ('gnps' if s % 3 else 'other_lib'))
    ik = np.array(ik, object); lib = np.array(lib, object); six = np.array(six); idx = np.arange(len(ik))
    coco = set(keys[::2]) | set(keys[:4])
    return keys, ik, lib, six, idx, coco


def test_split_recompute_and_gate():
    keys, ik, lib, six, idx, coco = _split_toy()
    val, forced = nets_cache.recompute_split(ik, lib, idx, coco, n_extra=3)
    assert forced == set(keys[:4]) and len(val) == 7 and val >= forced
    assert (val, forced) == nets_cache.recompute_split(ik, lib, idx, coco, n_extra=3)          # reproducible
    assert all(k in coco and lib[list(ik).index(k)] == 'gnps' for k in val - forced)            # NP library and in COCONUT
    is_val = np.array([k in val for k in ik])
    g = nets_cache.split_gate(six, is_val, keys, val, forced, recomputed=(val, forced), n_extra=3)
    assert g['pass'] and g['structures_in_both_roles'] == 0 and g['val_structures'] == 7 and g['val_extra'] == 3
    bad = is_val.copy(); bad[np.where(~is_val)[0][0]] = True                                   # one spectrum leaks
    g = nets_cache.split_gate(six, bad, keys, val, forced, n_extra=3)
    assert not g['pass'] and g['structures_in_both_roles'] == 1
    g = nets_cache.split_gate(six, is_val, keys, val | {'NOPE'}, forced, n_extra=4)
    assert not g['pass'] and g['val_keys_without_spectra'] == 1
    assert not nets_cache.split_gate(six, is_val, keys, val, forced, n_extra=4)['pass']
    assert not nets_cache.split_gate(six, is_val, keys, val, forced, recomputed=(val - {sorted(val - forced)[0]}, forced), n_extra=3)['pass']


def _fake_cache(d):
    os.makedirs(os.path.join(d, 'ds')); os.makedirs(os.path.join(d, 'up_train'))
    outputs = {}
    for rel in nets_cache.CACHE_FILES:
        open(os.path.join(d, rel), 'wb').write(rel.encode())
        outputs[rel] = dict(bytes=len(rel), sha256=_sha(os.path.join(d, rel)))
    json.dump(dict(outputs=outputs, upstream=dict(commit=nets_cache.UPSTREAM_COMMIT)), open(os.path.join(d, 'BUILD.json'), 'w'))


def test_job_builder_private_offline_only_cache_mount():
    with tempfile.TemporaryDirectory() as t:
        cache, out = os.path.join(t, 'cache'), os.path.join(t, 'jobs'); _fake_cache(cache)
        build_job.main(['--cache', cache, '--out', out])
        ds = os.path.join(out, build_job.CACHE_SLUG)
        m = json.load(open(os.path.join(ds, 'dataset-metadata.json')))
        assert m['isPrivate'] is True and m['id'] == f'{build_job.USER}/{build_job.CACHE_SLUG}'
        assert sorted(os.listdir(ds)) == sorted(list(build_job.CACHE_FLAT) + ['BUILD.json', 'dataset-metadata.json'])
        assert os.path.samefile(os.path.join(ds, 'spec.npz'), os.path.join(cache, 'ds', 'spec.npz'))   # hard link, no copy
        recipes = {}
        for k, net in build_job.NETS.items():
            kd = os.path.join(out, net['kernel'])
            km = json.load(open(os.path.join(kd, 'kernel-metadata.json')))
            assert km['is_private'] is True and km['enable_internet'] is False and km['enable_gpu'] is True
            assert km['machine_shape'] == 'NvidiaTeslaT4' and km['kernel_type'] == 'script'
            assert km['dataset_sources'] == [f'{build_job.USER}/{build_job.CACHE_SLUG}']
            assert km['competition_sources'] == [] and km['kernel_sources'] == [] and km['model_sources'] == []
            src = open(os.path.join(kd, km['code_file'])).read(); tree = ast.parse(src)
            consts = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                      and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ('NET', 'CACHE_SHA', 'CODE_SHA', 'CACHE_SLUG')}
            assert consts['CACHE_SHA'] == {f: json.load(open(os.path.join(cache, 'BUILD.json')))['outputs'][r]['sha256']
                                           for f, r in build_job.CACHE_FLAT.items()}
            for rel, p in build_job.embed_map(net['trainer']).items():
                assert consts['CODE_SHA'][rel] == _sha(p)
            recipes[k] = consts['NET']
    s2, m1 = recipes['s2'], recipes['m1']
    for r, steps, seed, mm in ((s2, '24000', 202, '300'), (m1, '30000', 404, '420')):
        a = r['args']; kv = dict(zip(a[::2], a[1::2]))
        assert kv == {**dict(zip(build_job.COMMON[::2], build_job.COMMON[1::2])), '--steps': steps, '--max_minutes': mm,
                      **({'--merge_p': '0.60'} if r is m1 else {})}
        assert r['seed'] == seed and (float(mm) + build_job.KILL_MARGIN_MIN) / 60 < build_job.SESSION_H - 0.5
    assert kv['--bs'] == '256' and kv['--lr'] == '2e-4' and kv['--K'] == '63' and kv['--lam'] == '1.0' and kv['--d'] == '512' and kv['--layers'] == '6'
    assert s2['trainer'] == 'train_fp3.py' and s2['file'] == 'fp_single_s2.pt' and m1['trainer'] == 'train_fp4.py' and 'merged' in m1['file']


def test_mount_guard():
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, 'datasets', 'u', 'slug'); os.makedirs(p); open(os.path.join(p, 'a.npy'), 'w').write('x')
        assert nets_export.check_mounts(t, ['slug']) == ['slug']
        for bad in (['slug', 'other'], ['other']):
            try:
                nets_export.check_mounts(t, bad); raise AssertionError('missing mount accepted')
            except SystemExit:
                pass
        q = os.path.join(t, 'competitions', 'comp'); os.makedirs(q); open(os.path.join(q, 'train.parquet'), 'w').write('x')
        try:
            nets_export.check_mounts(t, ['slug']); raise AssertionError('extra mount accepted')
        except SystemExit as e:
            assert 'train.parquet' in str(e)


def _tiny_cache(d, nbits=16, n_struct=12, seed=0):
    """Legacy cache format with toy values: spec.npz, fp_meta.pkl, pool_{fp,mass,meta}."""
    rng = np.random.default_rng(seed)
    keys = [f'S{i:03d}' for i in range(n_struct)]
    off, mz, it, six = [0], [], [], []
    for s in range(n_struct):
        for _ in range(3):
            n = int(rng.integers(4, 9)); m = np.sort(rng.uniform(50, 300, n)).astype(np.float32)
            mz.append(m); it.append(rng.uniform(0.1, 1, n).astype(np.float32)); off.append(off[-1] + n); six.append(s)
    six = np.array(six, np.int32); ns = len(six)
    np.savez(os.path.join(d, 'spec.npz'), off=np.array(off, np.int64), mz=np.concatenate(mz), it=np.concatenate(it),
             prec=rng.uniform(300, 400, ns).astype(np.float32), ad=np.zeros(ns, np.int16), ins=np.ones(ns, np.int8),
             ce=np.full(ns, -1.0, np.float32), mode=np.ones(ns, np.float32), six=six, is_val=six >= n_struct - 3, src=np.arange(ns))
    pickle.dump({'keys': keys, 'smiles': ['C'] * n_struct, 'nbits': nbits}, open(os.path.join(d, 'fp_meta.pkl'), 'wb'))
    pkeys = keys + [f'C{i:03d}' for i in range(20)]
    mass = np.sort(rng.uniform(300, 300.002, len(pkeys)))           # one +-10 ppm window: real hard negatives
    np.save(os.path.join(d, 'pool_fp.npy'), np.packbits((rng.random((len(pkeys), nbits)) > 0.5).astype(np.uint8), axis=1))
    np.save(os.path.join(d, 'pool_mass.npy'), mass)
    pickle.dump({'keys': np.array(pkeys, object), 'smiles': np.array(['C'] * len(pkeys), object), 'src': np.zeros(len(pkeys), np.int8),
                 'npl': np.zeros(len(pkeys)), 'nbits': nbits}, open(os.path.join(d, 'pool_meta.pkl'), 'wb'), protocol=4)


def _launch(d, trainer, seed, out, extra=()):
    cmd = [sys.executable, os.path.join(ENG2, 'nets_launch.py'), '--trainer', trainer, '--seed', str(seed), '--cpu', '--',
           '--spec', os.path.join(d, 'spec.npz'), '--fpdir', d, '--pooldir', d, '--steps', '4', '--bs', '4', '--lr', '2e-4', '--K', '5',
           '--lam', '1.0', '--d', '32', '--layers', '1', '--val_every', '2', '--warm', '1', '--max_minutes', '5', *extra,
           '--seed', str(seed), '--out', out]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=dict(os.environ, PYTHONHASHSEED=str(seed)))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def test_trainers_launch_export_and_runtime_load():
    import torch
    pv_fp, _ = nets_eval.load_pv_fp()
    with tempfile.TemporaryDirectory() as t:
        _tiny_cache(t)
        logs = {}
        for name, trainer, extra in (('a', 'train_fp3.py', ()), ('b', 'train_fp3.py', ()), ('m', 'train_fp4.py', ('--merge_p', '0.60'))):
            logs[name] = _launch(t, trainer, 7, os.path.join(t, f'{name}.pt'), extra)
            assert 'seeded before init' in logs[name] and 'device cpu' in logs[name]
        ca, cb = (torch.load(os.path.join(t, f'{n}.pt'), map_location='cpu', weights_only=True) for n in 'ab')
        assert set(ca) == {'model', 'opt', 'step', 'nbits', 'd', 'layers'}
        assert all(torch.equal(ca['model'][k], cb['model'][k]) for k in ca['model'])               # same seed -> same weights
        info = nets_export.parse_log(logs['a'].split('\n'))
        assert info['n_val'] == 2 and info['finished'] and info['selected_step'] == ca['step']
        lay = dict(nbits=16, d=32, layers=1)
        for name, dst in (('a', 'fp_single_s2.pt'), ('m', 'fp_merged_m1.pt')):
            meta = nets_export.export_checkpoint(os.path.join(t, f'{name}.pt'), os.path.join(t, 'nets', dst), expect=lay)
            assert meta == dict(nbits=16, d=32, layers=1, step=meta['step'])
            ck = torch.load(os.path.join(t, 'nets', dst), map_location='cpu', weights_only=True)
            assert sorted(ck) == sorted(nets_export.RUNTIME_KEYS)
        try:
            nets_export.export_checkpoint(os.path.join(t, 'a.pt'), os.path.join(t, 'x.pt'))          # runtime layout 6930/512/6
            raise AssertionError('wrong layout exported')
        except SystemExit:
            pass
        paths = sorted(os.path.join(t, 'nets', f) for f in os.listdir(os.path.join(t, 'nets')))
        single, merged, nbits = pv_fp.load_fp_models(paths, 'cpu')
        assert (len(single), len(merged), nbits) == (1, 1, 16)
        sys.path.insert(0, nets_launch.DEFAULT_SOURCES)
        import fpmodel
        ref = fpmodel.FPNet(16, d=32, layers=1).eval(); ref.load_state_dict(ca['model'])
        z = np.load(os.path.join(t, 'spec.npz')); a, b = int(z['off'][0]), int(z['off'][1])
        x = (torch.tensor(z['mz'][a:b])[None], torch.tensor(z['it'][a:b])[None], torch.zeros(1, b - a, dtype=torch.bool),
             torch.tensor(z['prec'][:1]), torch.zeros(1, dtype=torch.long), torch.ones(1, dtype=torch.long), torch.tensor([25.0]), torch.tensor([1.0]))
        with torch.no_grad():
            assert torch.allclose(ref(*x), single[0](*x))
        chk = nets_export.runtime_check(pv_fp, paths, [(z['mz'][a:b], z['it'][a:b], float(z['prec'][0]), '[M+H]+', 'QTOF', 25.0, 1.0)])
        assert chk['n_single'] == 1 and chk['n_merged'] == 1 and {'single', 'merged', 'mean'} <= set(chk)


def test_launcher_argument_checks():
    for argv in (['--trainer', 'train_fp3.py', '--seed', '1', '--', '--seed', '2', '--out', 'x'],
                 ['--trainer', 'train_fp3.py', '--seed', '1', '--', '--out', 'x'],
                 ['--trainer', 'train_fp3.py', '--seed', '1', '--', '--seed', '1'],
                 ['--trainer', 'train_fp3.py', '--seed', '1', '--seed', '1', '--out', 'x']):
        try:
            nets_launch.parse(argv); raise AssertionError(argv)
        except SystemExit:
            pass
    with tempfile.NamedTemporaryFile() as f:
        try:
            nets_launch.parse(['--trainer', 'train_fp3.py', '--seed', '1', '--', '--seed', '1', '--out', f.name])
            raise AssertionError('existing --out accepted (the trainer would resume from it)')
        except SystemExit:
            pass


def test_parse_log_and_eval_helpers():
    lines = ['step 0 bce 0.69', '  VAL step 1999 bce 0.1000 hardneg-top1 0.300  <- best', '  VAL step 3999 bce 0.0900 hardneg-top1 0.250',
             '  VAL step 5999 bce 0.0800 hardneg-top1 0.410  <- best', 'time budget reached; keeping best-val checkpoint', 'done. best hardneg-top1 = 0.410']
    p = nets_export.parse_log(lines)
    assert p['selected_step'] == 6000 and p['best_top1'] == 0.41 and p['time_cap'] and p['finished'] and p['n_val'] == 3
    s = np.array([0.1, 0.5, 0.3, 0.5])
    assert nets_eval.rank_of_truth(s, 2) == 3 and nets_eval.rank_of_truth(s, 1) == 2 and nets_eval.rank_of_truth(s, 0) == 4
    assert nets_eval.rank_of_truth(np.array([0.1, np.nan, 0.2]), 1) == 4                         # NaN truth score = miss
    assert nets_eval.rr_at(3) == 1 / 3 and nets_eval.rr_at(26) == 0.0
    a = np.full(50, 0.5); r = nets_eval.paired_bootstrap(a, a, 200)
    assert r['diff'] == 0 and r['pass_'] and r['ci95'] == [0.0, 0.0]
    assert not nets_eval.paired_bootstrap(a, a - 0.1, 200)['pass_']
    assert np.isnan(nets_eval.parse_ce(None)) and nets_eval.parse_ce([]) == 25.0 and nets_eval.parse_ce([-20.0, 40.0]) == 30.0
    keys = ['A', 'B', 'C', 'D']; six = np.array([0, 0, 1, 2, 2, 3]); src = np.array([5, 1, 2, 3, 4, 0])
    is_val = np.array([True, True, True, True, True, False]); lib = {1: 'enveda-np-examples', 5: 'gnps', 2: 'gnps', 3: 'riken', 4: 'gnps', 0: 'x'}
    q = nets_eval.select_queries(keys, six, is_val, src, lib, {'A', 'B', 'C'}, {'A'}, 5, 0, 8)
    assert q['np'] == [('A', [1])] and q['extra'] == [('B', [2]), ('C', [3])]
    assert nets_eval.select_queries(keys, six, is_val, src, lib, {'A', 'B', 'C'}, {'A'}, 5, 0, 8, exclude=['B'])['extra'] == [('C', [3])]


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for f in fns:
        f(); print('ok', f.__name__, flush=True)
    print(f'{len(fns)} tests passed')
