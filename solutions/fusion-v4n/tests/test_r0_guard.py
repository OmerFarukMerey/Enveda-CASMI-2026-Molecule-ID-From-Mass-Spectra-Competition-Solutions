"""R0 provenance guard (r0/guard_cell.py) against temporary directory trees that simulate /kaggle/input mounts.

Pinned without data: (1) a clean tree passes in both mount layouts (datasets/<owner>/<slug> and legacy <slug>) and the
report carries resolved path, dataset, sha256, size and origin per artifact, with directory artifacts by tree digest;
(2) an extra mount, a missing mount, a wrong hash, a planned artifact that is absent and a forbidden file are each
reported, and strict mode raises before returning; (3) path resolution copies the pipeline: a stray dataset whose path
to the same file name is shorter wins the shortest-match rule and is flagged, equal-length winners are ambiguous, an
unsorted glob with two matches is not unique, an 'all' glob with an unlisted extra file fails, and the neural bundle
must be the only directory matching the pins; (4) the resolution helpers equal the frozen `find()` on the same tree;
(5) r0a --variant own-engine2 on a placeholder tree: the public nets dataset mounted beside ours (either layout), other
rows in our engine-2 dataset, or a net with another hash each fail the guard, and our folder takes no extra fp_*.pt.
usage: python tests/test_r0_guard.py   (or pytest)
"""
import copy, glob, hashlib, json, os, shutil, sys, tempfile

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SOL)
from r0 import guard_cell as G  # noqa: E402
from r0 import manifest as M  # noqa: E402

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
FILES = {
    'alice/assets': {'pkg-a/engine/code/casmi/engine.py': b'code', 'pkg-a/MANIFEST.json': b'{}', 'pkg-a/w.pt': b'weights-a',
                     'models-x/fp_one.pt': b'fp1', 'models-x/fp_two_merged.pt': b'fp2', 'full/sub/full.pt': b'full'},
    'bob/prior': {'marker.npy': b'm', 'pop.npy': b'pop', 'bundle/final_model.pt': b'net', 'bundle/config.json': b'{"a":1}'},
}
COMP_FILES = {'train.parquet': b'train', 'test.parquet': b'test-visible'}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def tree_digest(files):
    return sha(''.join(f'{r}\t{sha(files[r])}\n' for r in sorted(files)).encode())


def A(aid, ds, path, data, resolves, **kw):
    a = dict(id=aid, dataset=ds, path=path, sha256=sha(data) if data is not None else None, size=len(data) if data is not None else None,
             status='pinned', origin='author-code', producer={'code': 'x'}, inputs=[], licence='MIT', evidence='test', resolves=resolves)
    a.update(kw)
    return a


def manifest():
    code = {'casmi/engine.py': b'code'}
    return {
        'preset': 'test', 'kaggle_owner': 'me', 'competition': COMP,
        'base_notebook': {'slug': 'x/y', 'version': '1', 'sha256': '0' * 64, 'file': 'x.ipynb'}, 'docker_image': 'img',
        'datasets': [{'id': 'alice/assets', 'why': 'w', 'planned': False, 'frozen_inventory': True},
                     {'id': 'bob/prior', 'why': 'w', 'planned': False, 'frozen_inventory': True}],
        'forbidden': [{'pattern': 'external_delta.parquet', 'why': 'dropped'}],
        'artifacts': [
            A('#c-test', 'competitions/' + COMP, 'test.parquet', None, [{'pattern': 'test.parquet'}], origin='official', variable=True),
            A('#23-train', 'competitions/' + COMP, 'train.parquet', COMP_FILES['train.parquet'],
              [{'pattern': 'train.parquet', 'within': 'test.parquet'}], origin='official'),
            A('#2-code', 'alice/assets', 'pkg-a/engine/code/', None, [{'pattern': 'pkg-a/**/casmi/engine.py', 'up': 2}],
              sha256=tree_digest(code), size=4),
            A('#2-manifest', 'alice/assets', 'pkg-a/MANIFEST.json', b'{}', [{'pattern': 'pkg-a/**/MANIFEST.json'}]),
            A('#6-w', 'alice/assets', 'pkg-a/w.pt', b'weights-a', [{'pattern': 'w.pt', 'within': 'pkg-a/**/MANIFEST.json'}]),
            A('#20-one', 'alice/assets', 'models-x/fp_one.pt', b'fp1', [{'pattern': 'fp_*.pt', 'rule': 'all', 'contains': 'models-x'}]),
            A('#20-two', 'alice/assets', 'models-x/fp_two_merged.pt', b'fp2', [{'pattern': 'fp_*.pt', 'rule': 'all', 'contains': 'models-x'}]),
            A('#7-full', 'alice/assets', 'full/sub/full.pt', b'full', [{'pattern': 'full/**/full.pt', 'rule': 'unique'}]),
            A('#13-marker', 'bob/prior', 'marker.npy', b'm', [{'pattern': 'prior/marker.npy'}], role='marker'),
            A('#13-pop', 'bob/prior', 'pop.npy', b'pop', [{'pattern': 'pop.npy', 'within': 'prior/marker.npy'}, {'pattern': 'pop.npy'}]),
            A('#3-net', 'bob/prior', 'bundle/final_model.pt', b'net', [{'pattern': 'final_model.pt', 'rule': 'bundle'}],
              pin='model_pins/final_model.pt'),
            A('#3-config', 'bob/prior', 'bundle/config.json', b'{"a":1}', [{'pattern': 'final_model.pt', 'rule': 'bundle'}],
              pin='model_pins/config.json'),
        ]}


def write(root, rel, data):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'wb') as f:
        f.write(data)


def make_tree(root, legacy=False, extra=None):
    for ds, files in FILES.items():
        owner, slug = ds.split('/')
        for rel, data in files.items():
            write(root, os.path.join(slug if legacy else f'datasets/{owner}/{slug}', rel), data)
    for rel, data in COMP_FILES.items():
        write(root, os.path.join(COMP if legacy else f'competitions/{COMP}', rel), data)
    for rel, data in (extra or {}).items():
        write(root, rel, data)
    return root


def run(root, m=None, strict=False):
    rep = os.path.join(os.path.dirname(root), 'report.json')
    r = G.guard_run(m or manifest(), strict=strict, input_root=root, report_path=rep)
    assert json.load(open(rep)) == json.loads(json.dumps(r))
    return r


def codes(r):
    return sorted({v['code'] for v in r['violations']})


def by_id(r, aid):
    return next(a for a in r['artifacts'] if a['id'] == aid)


def test_test_manifest_is_schema_valid():
    assert M.problems(manifest()) == []


def test_clean_tree_passes_both_layouts():
    for legacy in (False, True):
        with tempfile.TemporaryDirectory() as d:
            root = make_tree(os.path.join(d, 'input'), legacy=legacy)
            r = run(root)
            assert r['ok'] and r['violations'] == [], r['violations']
            pop = by_id(r, '#13-pop')
            assert pop['resolved_sha256'] == sha(b'pop') and pop['resolved_size'] == 3 and pop['origin'] == 'author-code'
            assert pop['resolved_dataset'] == 'bob/prior' and pop['resolved_path'].endswith('prior/pop.npy')
            code = by_id(r, '#2-code')
            assert code['sha256'] == tree_digest({'casmi/engine.py': b'code'}) and code['size'] == 4
            assert all(m['id'] for m in r['mounts']) and {m['owner_verified'] for m in r['mounts'] if m['kind'] != 'competition'} == {not legacy}
            run(root, strict=True)


def test_extra_and_missing_mounts():
    with tempfile.TemporaryDirectory() as d:
        root = make_tree(os.path.join(d, 'input'), extra={'datasets/mallory/stray/readme.txt': b'x', 'notebooks/eve/out/a.csv': b'y'})
        r = run(root)
        extra = [v for v in r['violations'] if v['code'] == 'extra_mount']
        assert len(extra) == 2 and codes(r) == ['extra_mount']
        try:
            run(root, strict=True)
        except G.GuardError as e:
            assert 'extra_mount' in str(e)
        else:
            raise AssertionError('strict guard did not raise')
        m = manifest()
        m['datasets'].append({'id': 'carol/absent', 'why': 'w', 'planned': False, 'frozen_inventory': False})
        r = run(make_tree(os.path.join(d, 'input2')), m)
        assert [v['subject'] for v in r['violations'] if v['code'] == 'missing_mount'] == ['carol/absent']
        m['datasets'][-1]['planned'] = True                       # planned datasets need not be mounted
        assert run(os.path.join(d, 'input2'), m)['ok']


def test_owner_is_part_of_the_whitelist():
    with tempfile.TemporaryDirectory() as d:
        root = make_tree(os.path.join(d, 'input'))
        os.rename(os.path.join(root, 'datasets/bob'), os.path.join(root, 'datasets/mallory'))
        r = run(root)
        assert 'extra_mount' in codes(r) and 'missing_mount' in codes(r)


def test_wrong_hash_and_missing_file():
    with tempfile.TemporaryDirectory() as d:
        root = make_tree(os.path.join(d, 'input'))
        write(root, 'datasets/alice/assets/pkg-a/w.pt', b'weights-B')
        os.remove(os.path.join(root, 'datasets/bob/prior/pop.npy'))
        r = run(root)
        assert [v['subject'] for v in r['violations'] if v['code'] == 'hash_mismatch'] == ['#6-w']
        assert by_id(r, '#6-w')['sha256'] == sha(b'weights-B')
        assert 'missing_artifact' in codes(r) and 'resolve_missing' in codes(r)
        write(root, 'datasets/bob/prior/pop.npy', b'pop')
        write(root, 'datasets/alice/assets/pkg-a/engine/code/casmi/extra.py', b'new')       # tree digest changes
        r = run(root)
        assert codes(r) == ['hash_mismatch'] and {v['subject'] for v in r['violations']} == {'#6-w', '#2-code'}


def test_shorter_stray_path_wins_and_is_flagged():
    """A second listed dataset carrying pop.npy at a shorter path wins find('pop.npy'): the guard must catch it."""
    with tempfile.TemporaryDirectory() as d:
        root = make_tree(os.path.join(d, 'input'), extra={'datasets/zed/s/pop.npy': b'stray'})
        m = manifest()
        m['datasets'].append({'id': 'zed/s', 'why': 'listed, unrelated', 'planned': False, 'frozen_inventory': False})
        r = run(root, m)
        bad = [v for v in r['violations'] if v['subject'] == '#13-pop']
        assert [v['code'] for v in bad] == ['resolve_mismatch'] and 'zed/s/pop.npy' in bad[0]['detail']
        rec = [x for x in by_id(r, '#13-pop')['resolves'] if x['within'] is None][0]
        frozen_find = sorted(glob.glob(f'{root}/**/pop.npy', recursive=True), key=len)[0]       # frozen cell 26 find()
        assert rec['winners'] == [frozen_find] and rec['winner_datasets'] == ['zed/s']
        ok = [x for x in by_id(r, '#13-pop')['resolves'] if x['within']]
        assert ok[0]['ok']                                         # the within-anchored path still resolves to bob/prior
        try:
            run(root, m, strict=True)
        except G.GuardError as e:
            assert 'resolve_mismatch #13-pop' in str(e)
        else:
            raise AssertionError('strict guard did not raise')


def test_equal_length_tie_is_ambiguous():
    with tempfile.TemporaryDirectory() as d:
        root = make_tree(os.path.join(d, 'input'), extra={'datasets/bob/prioq/pop.npy': b'pop'})
        m = manifest()
        m['datasets'].append({'id': 'bob/prioq', 'why': 'same length slug', 'planned': False, 'frozen_inventory': False})
        r = run(root, m)
        assert [v['code'] for v in r['violations'] if v['subject'] == '#13-pop'] == ['resolve_ambiguous']


def test_unique_and_all_rules():
    with tempfile.TemporaryDirectory() as d:
        root = make_tree(os.path.join(d, 'input'), extra={'datasets/alice/assets/copy/full/x/full.pt': b'full',
                                                          'datasets/alice/assets/models-x/fp_three.pt': b'fp3'})
        r = run(root)
        assert [v['code'] for v in r['violations'] if v['subject'] == '#7-full'] == ['resolve_ambiguous']
        assert {v['subject'] for v in r['violations'] if v['code'] == 'resolve_mismatch'} == {'#20-one', '#20-two'}


def test_bundle_rule():
    with tempfile.TemporaryDirectory() as d:
        root = make_tree(os.path.join(d, 'input'), extra={'datasets/alice/assets/other/final_model.pt': b'other-net',
                                                          'datasets/alice/assets/other/config.json': b'{"a":1}'})
        assert run(root)['ok']                                     # a second bundle that does not match the pins is fine
        write(root, 'datasets/alice/assets/other/final_model.pt', b'net')
        r = run(root)
        assert {v['subject'] for v in r['violations']} == {'#3-net', '#3-config'}
        assert all(v['code'] == 'resolve_mismatch' for v in r['violations'])


def test_planned_and_forbidden():
    with tempfile.TemporaryDirectory() as d:
        root = make_tree(os.path.join(d, 'input'), extra={'datasets/bob/prior/ext/external_delta.parquet': b'x'})
        m = manifest()
        m['datasets'].append({'id': 'me/ours', 'why': 'w', 'planned': True, 'frozen_inventory': True})
        m['artifacts'].append(A('#21-rows', 'me/ours', 'rows/rank_train.npz', None, [{'pattern': 'rank_train.npz'}],
                                status='planned', origin='ours', producer={'plan': 'WP5'}))
        assert M.problems(m) == []
        r = run(root, m)
        assert codes(r) == ['forbidden_present', 'planned_not_mounted', 'resolve_missing']
        assert by_id(r, '#21-rows')['expected_path'] is None


def test_report_lists_every_artifact_once():
    with tempfile.TemporaryDirectory() as d:
        r = run(make_tree(os.path.join(d, 'input')))
        assert [a['id'] for a in r['artifacts']] == [a['id'] for a in manifest()['artifacts']]
        assert r['files_hashed'] >= 10 and r['preset'] == 'test' and r['python_tag'].startswith('cp3')



def _own_engine2_tree(root):
    """Mock /kaggle/input of r0a --variant own-engine2 (placeholders for every file) and the manifest the guard checks."""
    from r0 import dryrun
    m = dryrun.built_manifest('r0a', ('own-engine2',))
    M.validate(m, strict=True)
    return dryrun.mock_tree(m, root)


def test_own_engine2_guard_refuses_public_nets_old_rows_and_other_hashes():
    ours = 'datasets/ilkeryasin8'
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, 'input')
        mm = _own_engine2_tree(root)
        assert run(root, mm)['ok']
        for layout in ('datasets/prvsiyan/casmi26-fp-models-v2', 'casmi26-fp-models-v2'):   # (a) public nets, either layout
            for n in ('fp_single_s2.pt', 'fp_merged_m1.pt'):
                write(root, f'{layout}/{n}', b'public ' + n.encode())
            r = run(root, mm)
            assert codes(r) == ['extra_mount', 'forbidden_present'], codes(r)
            assert all('/casmi26-r0-e2nets/fp-models/' in w for w in by_id(r, '#20-fp-single-s2')['resolves'][0]['winners'])
            shutil.rmtree(os.path.join(root, 'datasets/prvsiyan' if layout.startswith('datasets/') else layout))
        assert run(root, mm)['ok']
        rank = os.path.join(root, ours, 'casmi26-r0-e2own/casmi26-ranker-features/rank_train.npz')
        good = open(rank, 'rb').read()
        write(root, os.path.relpath(rank, root), b'rows built with the public nets')     # (b) other rows, our nets
        r = run(root, mm)
        assert [(v['code'], v['subject']) for v in r['violations']] == [('hash_mismatch', '#21-rank-train')]
        write(root, os.path.relpath(rank, root), good)
        write(root, f'{ours}/casmi26-r0-e2nets/fp-models/fp_merged_m1.pt', b'another net')   # (c) one .pt with another hash
        r = run(root, mm)
        assert [(v['code'], v['subject']) for v in r['violations']] == [('hash_mismatch', '#20-fp-merged-m1')]
        try:
            run(root, mm, strict=True)
        except G.GuardError as e:
            assert 'hash_mismatch #20-fp-merged-m1' in str(e)
        else:
            raise AssertionError('strict guard did not raise')
        write(root, f'{ours}/casmi26-r0-e2nets/fp-models/fp_merged_m2.pt', b'a third net')   # an extra net in our folder
        assert 'resolve_mismatch' in codes(run(root, mm))

if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
