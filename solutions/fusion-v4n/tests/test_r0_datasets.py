"""R0 dataset assembler (r0/datasets.py) on a synthetic data/r0 tree: layout, metadata, BUILD.json, refusals.

Pinned without data: (1) the engine-2 folder has exactly the folder names engine 2's lookups need and that
the manifests use for #17-#22 (same dataset id, same relative paths), with the input BUILD.json / VERIFY.json next to
the files; with --nets the rows go to casmi26-r0-e2own and the nets (with ACCEPTANCE.md and logs/TRAINING_*.md, not the
raw training logs) to casmi26-r0-e2nets; (2) dataset-metadata.json is private; the root BUILD.json carries the sha256
and size of every included file and the sha256 and content of every input BUILD.json; (3) it refuses when an input
folder lacks its BUILD.json, a file is missing, the networks are not one single + one merged, the rows were built with
other nets than the ones given (or, without --nets, than the public pair), or the output exists without --force;
(4) pin fills the own-engine2 variant data: nets producers from the nets BUILD.json, #21's net inputs from the rows'.
usage: python tests/test_r0_datasets.py   (or pytest)
"""
import hashlib, json, os, sys, tempfile

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SOL)
from r0 import datasets as D  # noqa: E402
from r0 import manifest as M  # noqa: E402


def touch(path, data=b'x'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def tree(d, nets=('fp_single_a.pt', 'fp_merged_b.pt'), rows_built_with='own'):
    """Synthetic data/r0 and nets folder; the rows' BUILD.json names the nets in `nets` ('own') or the public pair."""
    data = os.path.join(d, 'r0')
    for folder, names in D.PRIORS.items():
        for n in names:
            touch(os.path.join(data, folder, n), (folder + n).encode())
        touch(os.path.join(data, folder, 'BUILD.json'), json.dumps({'script': 'solutions/fusion-v4n/r0/priors/pop_sources_no_nist.py',
                                                                    'commit': 'abc', 'argv': ['x.py', '--out', 'y']}).encode())
    for folder, names in D.TABLES.items():
        for n in names:
            touch(os.path.join(data, folder, n), (folder + n).encode())
        touch(os.path.join(data, folder, 'BUILD.json'), json.dumps({'folder': folder, 'command': ['python', f'{folder}.py'],
                                                                    'git': {'commit': 'c0ffee'}}).encode())
        touch(os.path.join(data, folder, 'VERIFY.json'), b'{}')
        touch(os.path.join(data, folder, 'coco_sources.parquet'))               # side table: not included
    for n in D.ROWS.values():
        touch(os.path.join(data, 'rows', 'n80', n), n.encode())
    touch(os.path.join(data, 'rows', 'n80', 'eval_rows.npz'))
    built = ({n: {'path': n, 'sha256': sha(n.encode())} for n in nets} if rows_built_with == 'own' else
             {n: {'path': n, 'sha256': h} for n, h in D.PUBLIC_NETS.items()})
    touch(os.path.join(data, 'rows', 'n80', 'BUILD.json'), json.dumps({'rows': 1, 'command': 'python rows.py run', 'git': {'commit': 'c0ffee'},
                                                                        'inputs': {'nets': built}}).encode())
    nd = os.path.join(d, 'nets')
    for n in nets:
        touch(os.path.join(nd, n), n.encode())
    touch(os.path.join(nd, 'BUILD.json'), json.dumps({'schema': 'r0-eng2-nets/1', 'git': {'commit_at_placement': 'f00d'},
                                                     'files': {n: {'training': {'command_as_run': f'train {n}'}} for n in nets}}).encode())
    touch(os.path.join(nd, 'ACCEPTANCE.md'), b'PASS')
    touch(os.path.join(nd, 'logs', 'TRAINING_a.md'), b'training a')
    touch(os.path.join(nd, 'logs', 'train_a.log'), b'raw log')                  # not shipped
    touch(os.path.join(nd, 'eval_default.json'), b'{}')                         # not shipped
    return data, nd


def run(data, nets, out, *extra):
    return D.main(['assemble', '--only', 'engine2', '--data', data, '--rows-variant', 'n80', '--nets', nets, '--out', out, *extra])


def refused(*args):
    try:
        run(*args)
    except SystemExit as e:
        return str(e)
    raise AssertionError('not refused')


def test_engine2_layout_matches_the_manifest():
    with tempfile.TemporaryDirectory() as d:
        data, nets = tree(d)
        out = os.path.join(d, 'upload')
        assert run(data, nets, out) == 0
        assert sorted(os.listdir(out)) == sorted([D.ENGINE2_OWN_SLUG, D.NETS_SLUG])     # never casmi26-r0-engine2 with --nets
        root = os.path.join(out, D.ENGINE2_OWN_SLUG)
        meta = json.load(open(os.path.join(root, 'dataset-metadata.json')))
        assert meta['isPrivate'] is True and meta['id'] == f'ilkeryasin8/{D.ENGINE2_OWN_SLUG}'
        build = json.load(open(os.path.join(root, 'BUILD.json')))
        on_disk = sorted(os.path.relpath(os.path.join(p, n), root) for p, _, ns in os.walk(root) for n in ns)
        assert sorted(build['files']) == [f for f in on_disk if f not in ('BUILD.json', 'dataset-metadata.json')]
        for rel, f in build['files'].items():
            assert f['sha256'] == hashlib.sha256(open(os.path.join(root, rel), 'rb').read()).hexdigest()
        assert 'coconut-casmi26-candidates/coco_sources.parquet' not in build['files']
        assert 'casmi26-ranker-features/BUILD.json' in build['files'] and not any('.pt' in f for f in build['files'])
        assert build['notes']['rows_nets'] == {n: sha(n.encode()) for n in ('fp_merged_b.pt', 'fp_single_a.pt')}
        assert build['inputs']['casmi-chebi-lmsd-structures']['build_sha256'] == hashlib.sha256(
            open(os.path.join(data, 'casmi-chebi-lmsd-structures', 'BUILD.json'), 'rb').read()).hexdigest()
        nb = json.load(open(os.path.join(out, D.NETS_SLUG, 'BUILD.json')))
        assert sorted(nb['files']) == sorted(f'{D.NETS_FOLDER}/{n}' for n in ('fp_single_a.pt', 'fp_merged_b.pt', 'ACCEPTANCE.md',
                                                                              'BUILD.json', 'logs/TRAINING_a.md'))
        assert json.load(open(os.path.join(out, D.NETS_SLUG, 'dataset-metadata.json')))['isPrivate'] is True
        for name in ('manifest.r0b.json', 'variant.own-engine2.json'):
            man = M.load(os.path.join(SOL, 'r0', name))
            for a in man['artifacts']:
                if a['dataset'] == f'ilkeryasin8/{D.ENGINE2_OWN_SLUG}':
                    assert a['path'] in build['files'], (name, a['path'])
                elif a['dataset'] == f'ilkeryasin8/{D.NETS_SLUG}':      # same folder; names chosen at training
                    assert a['path'].startswith(D.NETS_FOLDER + '/fp_') and a['path'].endswith('.pt'), a['path']
        assert refused(data, nets, out).startswith('refused:') and run(data, nets, out, '--force') == 0


def test_nets_and_rows_go_together():
    with tempfile.TemporaryDirectory() as d:                                  # rows built with the public nets, our nets given
        data, nets = tree(d, rows_built_with='public')
        assert 'not with the nets in' in refused(data, nets, os.path.join(d, 'o'))
        out = os.path.join(d, 'o2')                                           # without --nets they go to casmi26-r0-engine2
        assert D.main(['assemble', '--only', 'engine2', '--data', data, '--rows-variant', 'n80', '--out', out]) == 0
        assert os.listdir(out) == [D.ENGINE2_SLUG]
    with tempfile.TemporaryDirectory() as d:                                  # rows built with our nets, no --nets
        data, nets = tree(d)
        try:
            D.main(['assemble', '--only', 'engine2', '--data', data, '--rows-variant', 'n80', '--out', os.path.join(d, 'o')])
        except SystemExit as e:
            assert 'not with the public prvsiyan nets' in str(e) and not os.path.exists(os.path.join(d, 'o'))
        else:
            raise AssertionError('not refused')
    with tempfile.TemporaryDirectory() as d:                                  # rows built with one net that differs
        data, nets = tree(d)
        touch(os.path.join(nets, 'fp_single_a.pt'), b'retrained again')
        assert 'were built with' in refused(data, nets, os.path.join(d, 'o'))
    with tempfile.TemporaryDirectory() as d:                                  # rows that do not say which nets built them
        data, nets = tree(d)
        touch(os.path.join(data, 'rows', 'n80', 'BUILD.json'), b'{"rows": 1}')
        assert 'names no nets' in refused(data, nets, os.path.join(d, 'o'))
    with tempfile.TemporaryDirectory() as d:
        data, nets = tree(d)
        os.remove(os.path.join(nets, 'logs', 'TRAINING_a.md'))
        assert 'no TRAINING_' in refused(data, nets, os.path.join(d, 'o'))


def test_pin_fills_the_own_engine2_data():
    import shutil
    with tempfile.TemporaryDirectory() as d:
        data, nets = tree(d, nets=('fp_single_s2.pt', 'fp_merged_m1.pt'))
        out = os.path.join(d, 'upload')
        assert run(data, nets, out) == 0
        var = os.path.join(d, 'variant.json')
        shutil.copy(os.path.join(SOL, 'r0', 'variant.own-engine2.json'), var)
        assert D.main(['pin', '--manifest', var, '--out', out]) == 0
        v = M.load(var)
        a = {x['id']: x for x in v['artifacts']}
        assert a['#20-fp-single-s2']['sha256'] == sha(b'fp_single_s2.pt')
        assert a['#20-fp-single-s2']['producer']['command'] == 'train fp_single_s2.pt'
        assert a['#20-fp-single-s2']['producer']['commit'] == 'f00d' and a['#20-fp-single-s2']['producer']['script'] == D.NETS_LAUNCHER
        assert {x['name']: x['sha256'] for x in a['#21-rank-train']['inputs'] if x['name'].startswith('#20')} == {
            '#20-fp-single-s2': sha(b'fp_single_s2.pt'), '#20-fp-merged-m1': sha(b'fp_merged_m1.pt')}
        assert set(v['assembled']) == {f'ilkeryasin8/{D.ENGINE2_OWN_SLUG}', f'ilkeryasin8/{D.NETS_SLUG}'}
        from r0 import variants as V
        assert M.problems(M.select(V.own_engine2(M.load(os.path.join(SOL, 'r0', 'manifest.r0a.json')), v))) == []


def test_refusals():
    with tempfile.TemporaryDirectory() as d:
        data, nets = tree(d)
        os.remove(os.path.join(data, 'casmi-chebi-lmsd-structures', 'BUILD.json'))
        assert 'has no BUILD.json' in refused(data, nets, os.path.join(d, 'o1'))
        assert not os.path.exists(os.path.join(d, 'o1'))
    with tempfile.TemporaryDirectory() as d:
        data, nets = tree(d)
        os.remove(os.path.join(nets, 'BUILD.json'))
        assert 'has no BUILD.json' in refused(data, nets, os.path.join(d, 'o'))
    with tempfile.TemporaryDirectory() as d:
        data, nets = tree(d)
        os.remove(os.path.join(data, 'rows', 'n80', 'rank_train.npz'))
        assert 'lacks' in refused(data, nets, os.path.join(d, 'o'))
    with tempfile.TemporaryDirectory() as d:
        data, nets = tree(d, nets=('fp_single_a.pt', 'fp_single_b.pt'))
        assert 'one single and one merged' in refused(data, nets, os.path.join(d, 'o'))


def test_priors_and_pin():
    import shutil
    with tempfile.TemporaryDirectory() as d:
        data, nets = tree(d, rows_built_with='public')
        out = os.path.join(d, 'upload')
        assert D.main(['assemble', '--data', data, '--rows-variant', 'n80', '--out', out]) == 0     # both datasets, no nets
        pri = json.load(open(os.path.join(out, D.PRIORS_SLUG, 'BUILD.json')))
        assert sorted(pri['files']) == sorted(f'casmi26-pubchem-popularity-prior/{n}' for n in
                                              D.PRIORS['casmi26-pubchem-popularity-prior'] + ('BUILD.json',))
        assert json.load(open(os.path.join(out, D.PRIORS_SLUG, 'dataset-metadata.json')))['isPrivate'] is True
        eng = json.load(open(os.path.join(out, D.ENGINE2_SLUG, 'BUILD.json')))
        assert not any(f.startswith(D.NETS_FOLDER) for f in eng['files']) and eng['notes']['rows_variant'] == 'n80'
        man = os.path.join(d, 'manifest.json')
        shutil.copy(os.path.join(SOL, 'r0', 'manifest.r0a.json'), man)
        assert D.main(['pin', '--manifest', man, '--out', out]) == 0
        m = M.load(man)
        a = {x['id']: x for x in m['artifacts']}
        assert a['#13-own-pc-src-mask']['sha256'] == pri['files']['casmi26-pubchem-popularity-prior/pc_src_mask.npy']['sha256']
        assert a['#13-own-pc-src-mask']['producer']['command'] == 'python x.py --out y'
        assert a['#21-rank-train']['size'] == eng['files']['casmi26-ranker-features/rank_train.npz']['bytes']
        assert a['#17-coco-fp-bits']['producer']['script'].endswith('select_bits.py')
        assert a['#20-fp-single-s2']['origin'] == 'author-code'                  # not in the assembly: untouched
        assert set(m['assembled']) == {f'ilkeryasin8/{D.ENGINE2_SLUG}', f'ilkeryasin8/{D.PRIORS_SLUG}'}
        assert M.problems(M.select(m), strict=False) == []


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
