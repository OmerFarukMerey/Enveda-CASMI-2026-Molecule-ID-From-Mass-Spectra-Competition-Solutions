"""R0b engine-1 dataset (r0/datasets.py assemble --only engine1, pin) on a synthetic tree: layout, refusals, pin.

Pinned without data: (1) the assembly holds every path the r0b manifest gives for the casmi26-r0-engine1 artifacts
(#2, #5-#10) except the ranker and MANIFEST.json, which come only with --ranker; our A sits under fe_A.pt, fpnet_0.pt
and casmi26-v3-models/fpnet_0.pt, B under fe_B.pt and fpnet_1.pt; the training records travel under training/; (2) it
refuses a net whose sha256 differs from its run.json, a net that has not passed ACCEPT.json, a v4b copy that differs from
the author's MANIFEST.json, and a ranker built on other nets than ours; (3) pin gives directory artifacts the guard's tree
digest, keeps the origin of byte copies and refuses a copy whose sha256 is not the one already pinned, credits the nets to
the e1_nets kernels, and leaves #9 / #2-v4b-manifest planned without a ranker; (4) with --ranker our MANIFEST.json lists
our hashes (only a ranker whose ACCEPT.json passes is taken), and frozen cell 26's check (every MANIFEST file equal on disk) passes on the assembly.
usage: python tests/test_r0_engine1.py   (or pytest)
"""
import copy, hashlib, json, os, sys, tempfile

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SOL)
from r0 import datasets as D  # noqa: E402
from r0 import guard_cell as G  # noqa: E402
from r0 import manifest as M  # noqa: E402

R0B = M.load(os.path.join(SOL, 'r0', 'manifest.r0b.json'))
E1 = f'ilkeryasin8/{D.ENGINE1_SLUG}'


def touch(path, data=b'x'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)


def sha(b):
    return hashlib.sha256(b).hexdigest()


CODE = {'code/casmi/engine.py': b'engine', 'code/casmi/fpnet.py': b'fpnet', 'code/fe_v4/ctxlib.py': b'ctx',
        'code/fe_v4/res/derivation/prior_tables.pkl': b'prior', 'code/fe_v4/res/frag2/a.npy': b'frag2',
        'code/fe_v4/res/analog_struct/b.npy': b'analog', 'code/fe_v4/res/fragnet/stageA.npz': b'stageA'}


def tree(d, accept_b=True):
    data = os.path.join(d, 'r0')
    e1 = os.path.join(data, 'e1nets', 'weights')
    for net, (file, _, _) in D.E1_NETS.items():
        nd = os.path.join(e1, net, f'casmi26-r0-e1-net-{net}')
        body = f'weights {net}'.encode()
        touch(os.path.join(nd, file), body)
        touch(os.path.join(nd, 'TRAINING.md'), f'training {net}'.encode())
        touch(os.path.join(nd, 'run.json'), json.dumps(dict(
            status='complete', net=dict(kernel=f'casmi26-r0-e1-train-{net}', seed=7), command=['python', '-u', 'train.py'],
            gpu='Tesla T4', job_hours=7.5, precision='fp16', output=dict(file=file, sha256=sha(body), size=len(body)))).encode())
    touch(os.path.join(data, 'e1nets', 'ACCEPT.json'), json.dumps(dict(rule={'limit_mean': -0.01}, nets={
        n: dict(all={'diff': 0.0}, **{'pass': n != 'b' or accept_b}) for n in D.E1_NETS})).encode())
    v4b = os.path.join(d, 'v4b')
    files = dict(CODE, **{'fe_D.pt': b'fe_D', 'LICENSE-NOTICE.txt': b'MIT'})
    for rel, b in files.items():
        touch(os.path.join(v4b, rel), b)
    touch(os.path.join(v4b, 'code', 'casmi', '__pycache__', 'x.pyc'), b'cache')        # not copied
    man = dict(dataset=D.V4B_DATASET, families=['derivation'], fe_models=[{'file': 'fe_A.pt'}, {'file': 'fe_B.pt'}, {'file': 'fe_D.pt'}],
               ranker={'file': 'ranker_v4b.pkl', 'n_features': 160}, files={**{k: sha(v) for k, v in files.items() if k != 'LICENSE-NOTICE.txt'},
                                                                         'fe_A.pt': sha(b'pa'), 'fe_B.pt': sha(b'pb'), 'fpnet_0.pt': sha(b'pa'),
                                                                         'ranker_v4b.pkl': sha(b'pr')})
    raw = json.dumps(man).encode()
    touch(os.path.join(v4b, 'MANIFEST.json'), raw)
    pool = os.path.join(d, 'pool')
    touch(os.path.join(pool, 'fp_bits.npy'), b'bits')
    return data, v4b, pool, sha(raw), files


def ranker_dir(d, data, nets_ok=True, accepted=True):
    r = os.path.join(d, 'ranker')
    touch(os.path.join(r, 'ranker_v4b.pkl'), b'our ranker')
    a = json.load(open(os.path.join(data, 'e1nets', 'weights', 'a', 'casmi26-r0-e1-net-a', 'run.json')))['output']['sha256']
    b = json.load(open(os.path.join(data, 'e1nets', 'weights', 'b', 'casmi26-r0-e1-net-b', 'run.json')))['output']['sha256']
    touch(os.path.join(r, 'run.json'), json.dumps(dict(
        status='complete', script='solutions/fusion-v4n/kaggle_jobs/e1_ranker/build_job.py', commit='beef', command='fit',
        kernel='ilkeryasin8/casmi26-r0-e1-ranker-fit v1', inputs={'fpnet_a.pt': a if nets_ok else sha(b'public'), 'fpnet_b.pt': b},
        output=dict(file='ranker_v4b.pkl', sha256=sha(b'our ranker'), size=10))).encode())
    touch(os.path.join(r, 'ACCEPT.json'), json.dumps({'pass': accepted, 'ranker_sha256': sha(b'our ranker')}).encode())
    touch(os.path.join(r, 'TRAINING.md'), b'ranker training')
    return r


class Patched:
    """The two hard-coded third-party sha256 pins, pointed at the synthetic files."""

    def __init__(self, man_sha):
        self.man_sha = man_sha

    def __enter__(self):
        self.old = D.V4B_MANIFEST_SHA, D.POOL_BITS_SHA
        D.V4B_MANIFEST_SHA, D.POOL_BITS_SHA = self.man_sha, sha(b'bits')

    def __exit__(self, *a):
        D.V4B_MANIFEST_SHA, D.POOL_BITS_SHA = self.old


def assemble(data, v4b, pool, out, *extra):
    return D.main(['assemble', '--only', 'engine1', '--data', data, '--v4b', v4b, '--pool', pool, '--out', out, *extra])


def refused(*args):
    try:
        assemble(*args)
    except SystemExit as e:
        return str(e)
    raise AssertionError('not refused')


COPIES = ('#5-fold-safe-bits',)        # ours by origin, but a byte copy of the v2-pool bit list


def synthetic_manifest(files):
    """r0b with the engine-1 artifacts as before their pin: our files planned and unhashed, the byte copies of the
    author's files pinned to the synthetic files' digests."""
    m = copy.deepcopy(R0B)
    for a in m['artifacts']:
        if a['dataset'] != E1:
            continue
        if a['origin'] == 'ours' and a['id'] not in COPIES:
            a.update(status='planned', sha256=None, size=None)
            continue
        if a['id'] in COPIES:
            a.update(status='planned', sha256=sha(b'bits'), size=4)
            continue
        if M.is_tree(a['path']):
            p = a['path'][len('casmi26-v4b-models/'):]
            rels = sorted(r[len(p):] for r in files if r.startswith(p))
            rels = [r for r in rels if not any(r.startswith(x) for x in a.get('exclude', ()))]
            a['sha256'] = sha(''.join(f'{r}\t{sha(files[p + r])}\n' for r in rels).encode())
        else:
            a['sha256'] = sha(files[a['path'].split('/', 1)[1]])
    return m


def test_layout_matches_the_r0b_manifest():
    with tempfile.TemporaryDirectory() as d:
        data, v4b, pool, man_sha, _ = tree(d)
        out = os.path.join(d, 'upload')
        with Patched(man_sha):
            assert assemble(data, v4b, pool, out) == 0
        root = os.path.join(out, D.ENGINE1_SLUG)
        b = json.load(open(os.path.join(root, 'BUILD.json')))
        assert b['dataset'] == E1 and json.load(open(os.path.join(root, 'dataset-metadata.json')))['isPrivate'] is True
        for a in R0B['artifacts']:
            if a['dataset'] != E1:
                continue
            present = any(r.startswith(a['path']) for r in b['files']) if M.is_tree(a['path']) else a['path'] in b['files']
            assert present == (a['id'] not in ('#9-ranker-v4b', '#2-v4b-manifest')), a['id']
        f = b['files']
        a_sha, b_sha = sha(b'weights a'), sha(b'weights b')
        assert {f[p]['sha256'] for p in ('casmi26-v4b-models/fe_A.pt', 'casmi26-v4b-models/fpnet_0.pt', 'casmi26-v3-models/fpnet_0.pt')} == {a_sha}
        assert {f[p]['sha256'] for p in ('casmi26-v4b-models/fe_B.pt', 'casmi26-v3-models/fpnet_1.pt')} == {b_sha}
        assert f['casmi26-fpnet-full1/fpnet_full1.pt']['sha256'] == sha(b'weights full1')
        assert all(f'training/{n}/{x}' in f for n in D.E1_NETS for x in ('run.json', 'TRAINING.md')) and 'training/ACCEPT.json' in f
        assert not any('__pycache__' in r for r in f)
        contract = json.load(open(os.path.join(root, 'casmi26-fold-safe-fpnet', 'MODEL_INPUTS.json')))
        assert contract['checkpoint_sha256'] == sha(b'weights fold0') and contract['output_bits'] == 10226
        assert b['inputs']['net-a']['build']['commit'] == D.E1_COMMIT and b['inputs']['v4b-copy']['build']['schema'] == 'r0-copy'


def test_refusals():
    with tempfile.TemporaryDirectory() as d:
        data, v4b, pool, man_sha, _ = tree(d)
        touch(os.path.join(data, 'e1nets', 'weights', 'full1', 'casmi26-r0-e1-net-full1', 'fpnet_full1.pt'), b'other')
        with Patched(man_sha):
            assert 'differ from run.json' in refused(data, v4b, pool, os.path.join(d, 'o'))
    with tempfile.TemporaryDirectory() as d:
        data, v4b, pool, man_sha, _ = tree(d, accept_b=False)
        with Patched(man_sha):
            assert 'not passed its acceptance' in refused(data, v4b, pool, os.path.join(d, 'o'))
    with tempfile.TemporaryDirectory() as d:
        data, v4b, pool, man_sha, _ = tree(d)
        touch(os.path.join(v4b, 'code', 'casmi', 'engine.py'), b'edited')
        with Patched(man_sha):
            assert "differs from the author's MANIFEST.json" in refused(data, v4b, pool, os.path.join(d, 'o'))
        assert 'not the public' in refused(data, v4b, pool, os.path.join(d, 'o'))         # real pins: synthetic MANIFEST refused
    with tempfile.TemporaryDirectory() as d:
        data, v4b, pool, man_sha, _ = tree(d)
        r = ranker_dir(d, data, nets_ok=False)
        with Patched(man_sha):
            assert 'not with our A / B' in refused(data, v4b, pool, os.path.join(d, 'o'), '--ranker', r)
        r = ranker_dir(d, data, accepted=False)
        with Patched(man_sha):
            assert 'has not passed its acceptance' in refused(data, v4b, pool, os.path.join(d, 'o'), '--ranker', r)


def test_pin_without_ranker():
    with tempfile.TemporaryDirectory() as d:
        data, v4b, pool, man_sha, files = tree(d)
        out = os.path.join(d, 'upload')
        with Patched(man_sha):
            assert assemble(data, v4b, pool, out) == 0
        man = os.path.join(d, 'manifest.json')
        json.dump(synthetic_manifest(files), open(man, 'w'), indent=1)
        pinned, missing = D.pin(man, out)
        assert set(missing) == {'#9-ranker-v4b', '#2-v4b-manifest'}
        m = M.load(man)
        a = {x['id']: x for x in m['artifacts']}
        assert a['#9-ranker-v4b']['status'] == 'planned' and a['#2-v4b-manifest']['status'] == 'planned'
        assert a['#6-fe-A']['status'] == 'pinned' and a['#6-fe-A']['sha256'] == sha(b'weights a') and a['#6-fe-A']['origin'] == 'ours'
        assert a['#6-fe-A']['producer']['script'] == D.E1_SCRIPT and a['#6-fe-A']['producer']['commit'] == D.E1_COMMIT
        assert a['#6-fe-A']['producer']['kernel'] == 'ilkeryasin8/casmi26-r0-e1-train-a'
        assert '--precision fp16' in a['#6-fe-A']['producer']['command'] and '--nets fold0' in a['#5-fpnet-fold0']['producer']['command']
        assert a['#8-fe-D']['origin'] == 'author-code' and 'copied_by' in a['#8-fe-D']['producer']
        assert a['#2-v4b-code']['origin'] == 'author-code' and a['#2-v4b-code']['status'] == 'pinned'
        assert a['#5-fold-safe-bits']['producer']['copy_of'] == D.POOL_DATASET
        assert a['#5-fold-safe-marker']['producer']['script'] == 'solutions/fusion-v4n/r0/datasets.py'
        # tree digests equal the guard's on the assembled folder
        root = os.path.join(out, D.ENGINE1_SLUG)
        for i in ('#2-v4b-code', '#10-res-fragnet'):
            p = os.path.join(root, a[i]['path'])
            rels = G.guard_tree_files(p, a[i].get('exclude', ()))
            want = sha(''.join(f'{r}\t{G.guard_sha256(os.path.join(p, r))}\n' for r in rels).encode())
            assert a[i]['sha256'] == want, i
        assert {d_['id']: d_['planned'] for d_ in m['datasets']}[E1] is False and E1 in m['assembled']
        assert M.problems(M.select(m), strict=False) == []
        assert any('planned' in p for p in M.problems(M.select(m), strict=True))
        # a copy that is not the pinned third-party file is refused
        bad = synthetic_manifest(files)
        next(x for x in bad['artifacts'] if x['id'] == '#8-fe-D')['sha256'] = sha(b'public fe_D')
        json.dump(bad, open(man, 'w'), indent=1)
        try:
            D.pin(man, out)
            raise AssertionError('not refused')
        except SystemExit as e:
            assert '#8-fe-D' in str(e)


def test_ranker_brings_our_manifest():
    with tempfile.TemporaryDirectory() as d:
        data, v4b, pool, man_sha, files = tree(d)
        out = os.path.join(d, 'upload')
        r = ranker_dir(d, data)
        with Patched(man_sha):
            assert assemble(data, v4b, pool, out, '--ranker', r) == 0
        root = os.path.join(out, D.ENGINE1_SLUG)
        v4mod = os.path.join(root, 'casmi26-v4b-models')
        ours = json.load(open(os.path.join(v4mod, 'MANIFEST.json')))
        assert ours['dataset'] == E1 and ours['files']['ranker_v4b.pkl'] == sha(b'our ranker')
        assert ours['files']['fe_A.pt'] == ours['files']['fpnet_0.pt'] == sha(b'weights a')
        bad = []                                       # frozen cell 26, verbatim logic: every listed file equal on disk
        for rel, h in sorted(ours['files'].items()):
            p = os.path.join(v4mod, 'code', rel[len('code/'):]) if rel.startswith('code/') else os.path.join(v4mod, rel)
            if not os.path.exists(p) or G.guard_sha256(p) != h:
                bad.append(rel)
        assert bad == []
        man = os.path.join(d, 'manifest.json')
        json.dump(synthetic_manifest(files), open(man, 'w'), indent=1)
        pinned, missing = D.pin(man, out)
        assert missing == []
        a = {x['id']: x for x in M.load(man)['artifacts']}
        assert a['#9-ranker-v4b']['producer']['script'].endswith('e1_ranker/build_job.py') and a['#9-ranker-v4b']['producer']['commit'] == 'beef'
        assert a['#2-v4b-manifest']['sha256'] == G.guard_sha256(os.path.join(v4mod, 'MANIFEST.json'))
        assert M.problems(M.select(M.load(man)), strict=True) == []


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
