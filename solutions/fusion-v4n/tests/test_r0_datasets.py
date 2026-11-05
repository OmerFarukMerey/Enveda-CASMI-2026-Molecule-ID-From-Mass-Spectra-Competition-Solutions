"""R0 dataset assembler (r0/datasets.py) on a synthetic data/r0 tree: layout, metadata, BUILD.json, refusals.

Pinned without data: (1) the engine-2 folder has exactly the folder names engine 2's lookups need and that
manifest.r0a.json plans for #17-#22 (same dataset id, same relative paths), with the input BUILD.json / VERIFY.json
next to the files; (2) dataset-metadata.json is private; the root BUILD.json carries the sha256 and size of every
included file and the sha256 and content of every input BUILD.json; (3) it refuses when an input folder lacks its
BUILD.json, a file is missing, the networks are not one single + one merged, or the output exists without --force.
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


def tree(d, nets=('fp_single_a.pt', 'fp_merged_b.pt')):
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
    touch(os.path.join(data, 'rows', 'n80', 'BUILD.json'), b'{"rows": 1, "command": "python rows.py run", "git": {"commit": "c0ffee"}}')
    nd = os.path.join(d, 'nets')
    for n in nets:
        touch(os.path.join(nd, n), n.encode())
    touch(os.path.join(nd, 'BUILD.json'), b'{"nets": 1}')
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
        root = os.path.join(out, D.ENGINE2_SLUG)
        meta = json.load(open(os.path.join(root, 'dataset-metadata.json')))
        assert meta['isPrivate'] is True and meta['id'] == f'ilkeryasin8/{D.ENGINE2_SLUG}'
        build = json.load(open(os.path.join(root, 'BUILD.json')))
        on_disk = sorted(os.path.relpath(os.path.join(p, n), root) for p, _, ns in os.walk(root) for n in ns)
        assert sorted(build['files']) == [f for f in on_disk if f not in ('BUILD.json', 'dataset-metadata.json')]
        for rel, f in build['files'].items():
            assert f['sha256'] == hashlib.sha256(open(os.path.join(root, rel), 'rb').read()).hexdigest()
        assert 'coconut-casmi26-candidates/coco_sources.parquet' not in build['files']
        assert 'casmi26-ranker-features/BUILD.json' in build['files'] and 'casmi26-fp-models-v2/fp_merged_b.pt' in build['files']
        assert build['inputs']['casmi26-fp-models-v2']['build'] == {'nets': 1}
        assert build['inputs']['casmi-chebi-lmsd-structures']['build_sha256'] == hashlib.sha256(
            open(os.path.join(data, 'casmi-chebi-lmsd-structures', 'BUILD.json'), 'rb').read()).hexdigest()
        man = M.load(os.path.join(SOL, 'r0', 'manifest.r0b.json'))
        planned = [a for a in man['artifacts'] if a['dataset'] == f'ilkeryasin8/{D.ENGINE2_SLUG}']
        assert len(planned) == 14                                 # r0b: tables, rows and our nets
        for a in planned:                                         # every planned path exists (nets: same folder, names chosen at training)
            if a['path'].startswith(D.NETS_FOLDER + '/'):
                assert any(f.startswith(D.NETS_FOLDER + '/fp_') for f in build['files'])
            else:
                assert a['path'] in build['files'], a['path']
        assert refused(data, nets, out).startswith('refused:') and run(data, nets, out, '--force') == 0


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
        data, nets = tree(d)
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
