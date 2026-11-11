"""Data-free tests of the r0b engine-1 ranker jobs (kaggle_jobs/e1_ranker): recipe constants, kernels, acceptance summary."""
import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
JOBS = os.path.join(SOL, 'kaggle_jobs', 'e1_ranker')


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(JOBS, file))
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod


B = _load('e1ranker_build_job', 'build_job.py')
A = _load('e1ranker_accept_job', 'accept_job.py')
R0A = json.load(open(os.path.join(SOL, 'r0', 'manifest.r0a.json')))
R0B = json.load(open(os.path.join(SOL, 'r0', 'manifest.r0b.json')))
art = lambda m, i: next(a for a in m['artifacts'] if a['id'] == i)
FAKE_CODE = {'ahmedberatozer-casmi26-training-code/fe_v4/simulate_v1ctx.py': dict(sha256='0' * 64, size=1)}
PUB_JSON = os.path.join(B.E1.AHMED_SRC, 'fe_v4', 'ranker_v4b.json')


def test_recipe_matches_the_authors_records():
    assert (B.SEED, B.NSHARD) == (21, 6)                              # launch_sim1x.sh: seed 21 default, NSHARD 6
    assert sorted(s for k in range(B.SIM_KERNELS) for s in B.shards_of(k)) == list(range(B.NSHARD))
    assert B.FIT_ARGS[:6] == ['--rounds', '500', '--lr', '0.03', '--seeds', '0,1,2,3']
    assert B.FAMS_BUILD == 'ids,' + B.FAMS_FIT and B.FAMS_FIT.split(',') == A.FAMILIES
    assert B.HARD_CAP_H + 0.4 < B.SESSION_H
    if os.path.exists(PUB_JSON):                                      # the author's record of the public fit
        pub = json.load(open(PUB_JSON))
        assert pub['fams'] == B.FAMS_FIT.split(',') and pub['rounds'] == 500 and pub['seeds'] == '0,1,2,3'
        assert (pub['n_groups'], pub['n_rows'], len(pub['features'])) == (
            B.PUBLIC_RANKER['n_groups'], B.PUBLIC_RANKER['n_rows'], B.PUBLIC_RANKER['n_features'])


def test_nets_are_the_pinned_ones():
    assert B.OUR_NETS['fpnet_a.pt'][1] == art(R0B, '#6-fe-A')['sha256'] == art(R0B, '#6-v3-fpnet-0')['sha256']
    assert B.OUR_NETS['fpnet_b.pt'][1] == art(R0B, '#6-fe-B')['sha256']
    assert B.FE_D[1] == art(R0B, '#8-fe-D')['sha256'] == art(R0A, '#8-fe-D')['sha256']
    assert B.V4B_MANIFEST_SHA == art(R0A, '#2-v4b-manifest')['sha256']
    pub, ours = A.ARMS['public'], A.ARMS['ours']
    for k, i in (('A', '#6-fe-A'), ('B', '#6-fe-B'), ('ranker', '#9-ranker-v4b'), ('full1', '#7-fpnet-full1')):
        assert pub[k][1] == art(R0A, i)['sha256'], k
    assert ours['full1'][1] == art(R0B, '#7-fpnet-full1')['sha256'] and ours['A'][1] == B.OUR_NETS['fpnet_a.pt'][1]
    assert ours['ranker'][1] is None                                   # ours: recorded in the kernel, checked by the assembler


def test_kernels_compile_and_mount_what_they_say():
    with tempfile.TemporaryDirectory() as d:
        for k in range(B.SIM_KERNELS):
            slug = B.SIM_SLUG.format(k)
            text = B.kernel_text('sim', FAKE_CODE, 'u', slug, 'abc', shards=B.shards_of(k))
            ast.parse(text)
            assert f'SHARDS = {B.shards_of(k)!r}' in text and "'--seed', str(SEED)" in text
            kd = B.write_kernel(d, slug, text, 'u', True, B.datasets('u'))
            meta = json.load(open(os.path.join(kd, 'kernel-metadata.json')))
            assert meta['enable_gpu'] and meta['machine_shape'] == 'NvidiaTeslaT4' and meta['is_private'] and not meta['enable_internet']
            assert meta['docker_image'] == R0B['docker_image']
        text = B.kernel_text('fit', FAKE_CODE, 'u', B.FIT_SLUG, 'abc', sim_sources=['u/' + B.SIM_SLUG.format(k) for k in range(3)])
        ast.parse(text)
        for s in ('build_feats.py', 'train_v4_ranker.py', "'--no_lock'", 'v4b_only.txt', "ours['features'] == pub['features']"):
            assert s in text, s
        # the fit's run.json carries what r0/datasets.py assemble --ranker checks: status, output sha256, the nets' sha256
        assert "status='complete'" in text and "inputs=dict(nets_used" in text and 'output=out' in text
        resume = B.kernel_text('sim', FAKE_CODE, 'u', B.SIM_SLUG.format(0) + '-s2', 'abc', shards=[0, 3], resume_from='u/' + B.SIM_SLUG.format(0))
        ast.parse(resume)
        assert B.SIM_SLUG.format(0) in resume.split('ALLOWED_MOUNTS = ')[1].split('\n')[0]


def test_accept_kernels():
    with tempfile.TemporaryDirectory() as d:
        orig = B.E1.write_code_dataset
        B.E1.write_code_dataset = lambda out, user: (None, FAKE_CODE)
        try:
            for arm in ('public', 'ours'):
                kd = A.kernel(arm, d, 'u')
                text = open(os.path.join(kd, os.path.basename(kd) + '.py')).read()
                ast.parse(text)
                meta = json.load(open(os.path.join(kd, 'kernel-metadata.json')))
                assert meta['enable_gpu'] is False and f"ARM = {arm!r}" in text
                if arm == 'public':
                    assert A.FULL1 in meta['dataset_sources'] and B.ENGINE1 not in meta['dataset_sources']
                else:
                    assert B.ENGINE1 in meta['dataset_sources'] and meta['kernel_sources'] == [f'u/{B.FIT_SLUG}']
        finally:
            B.E1.write_code_dataset = orig


def test_stage_candidate_carries_the_bundle_and_refuses_foreign_rows(tmp_path):
    import hashlib
    rk = tmp_path / 'bundle'; rk.mkdir()
    (rk / 'ranker_v4b.pkl').write_bytes(b'pickle bytes')
    for n in ('ranker_v4b.json', 'TRAINING.md'):
        (rk / n).write_text(n)
    sha = hashlib.sha256(b'pickle bytes').hexdigest()
    nets = {'fpnet_a.pt': B.OUR_NETS['fpnet_a.pt'][1], 'fpnet_b.pt': B.OUR_NETS['fpnet_b.pt'][1], 'fe_D.pt': B.FE_D[1]}
    run = dict(status='complete', output=dict(file='ranker_v4b.pkl', sha256=sha), inputs=dict(nets))
    (rk / 'run.json').write_text(json.dumps(run))
    d = A.stage(str(rk), str(tmp_path / 'out'), 'u')
    assert os.path.basename(d) == A.CANDIDATE_SLUG
    assert (tmp_path / 'out' / A.CANDIDATE_SLUG / B.OUT_DIR / 'ranker_v4b.pkl').read_bytes() == b'pickle bytes'
    meta = json.load(open(os.path.join(d, 'dataset-metadata.json')))
    assert meta['isPrivate'] and meta['id'] == f'u/{A.CANDIDATE_SLUG}'
    rec = json.load(open(os.path.join(d, 'NETS.json')))
    assert rec['ranker']['sha256'] == sha and rec['ranker']['path'] == A.ARMS['ours']['ranker'][0]
    assert set(rec['nets']) == {'A', 'B', 'D', 'full1'}
    assert {k: v['sha256'] for k, v in rec['nets'].items()} == {k: v[1] for k, v in A.ARMS['ours'].items() if k != 'ranker'}
    assert rec['nets']['A']['dataset'] == B.ENGINE1
    # the ours kernel mounts the candidate and its ALLOWED_MOUNTS admit it
    orig = B.E1.write_code_dataset
    B.E1.write_code_dataset = lambda out, user: (None, FAKE_CODE)
    try:
        kd = A.kernel('ours', str(tmp_path / 'k'), 'u', ranker_source=f'u/{A.CANDIDATE_SLUG}', qrange=(0, 719))
    finally:
        B.E1.write_code_dataset = orig
    meta = json.load(open(os.path.join(kd, 'kernel-metadata.json')))
    assert f'u/{A.CANDIDATE_SLUG}' in meta['dataset_sources'] and meta['kernel_sources'] == [] and not meta['enable_gpu']
    text = open(os.path.join(kd, os.path.basename(kd) + '.py')).read()
    assert A.CANDIDATE_SLUG in text.split('ALLOWED_MOUNTS = ')[1].split('\n')[0] and 'QRANGE = [0, 719]' in text
    for bad in (dict(run, inputs=dict(nets, **{'fpnet_a.pt': '0' * 64})), dict(run, status='failed'), dict(run, output=dict(sha256='1' * 64))):
        (rk / 'run.json').write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            A.stage(str(rk), str(tmp_path / 'out2'), 'u')


def _arm(ranks, sets, sids, regimes, folds):
    n = len(ranks)
    return dict(set=np.array(sets), fold=np.array(folds), sid=np.array(sids), regime=np.array(regimes), qlib=np.zeros(n, int),
                seed=np.full(n, 22), rank=np.array(ranks), n_cand=np.full(n, 50), sec=np.ones(n))


def test_summarize_pass_rule_and_alignment():
    sets = ['H'] * 6 + ['S'] * 4
    sids = [1, 1, 2, 2, 3, 3, 4, 5, 6, 7]
    reg = ['c1', 'c2', 'c1', 'c2', 'c3', 'c3', 'c1', 'c1', 'c2', 'c2']
    folds = ['twin'] * 6 + ['np', 'np', 'nplib', 'nplib']
    pub = _arm([1, 2, 1, 3, 0, 5, 1, 2, 1, 1], sets, sids, reg, folds)
    same = A.summarize(pub, dict(pub), 'ab' * 32)
    assert same['pass'] and same['ranker_sha256'] == 'ab' * 32
    assert same['sets']['H']['diff'] == 0.0 and set(same['sets']['H']['strata']) == {'c1', 'c2', 'c3'}
    assert set(same['sets']['S']['strata']) == {'np', 'nplib'}
    worse = dict(pub, rank=np.array([1, 2, 1, 3, 0, 5, 30, 30, 30, 30]))     # every S query lost: clearly worse
    res = A.summarize(pub, worse)
    assert not res['pass'] and res['sets']['H']['pass_'] and not res['sets']['S']['pass_']
    with pytest.raises(SystemExit):
        A.summarize(pub, dict(pub, sid=np.array(sids[::-1])))                  # different queries are refused


# ------------------------------------------------------------------------------------------- the RunPod / local route
RP = _load('e1ranker_runpod_job', 'runpod_job.py')


def test_runpod_sim_job_is_the_kaggle_kernel_for_all_six_shards():
    text = RP.sim_text(FAKE_CODE, 'abc')
    ast.parse(text)
    assert f'SHARDS = {list(range(B.NSHARD))!r}' in text and f"SLUG = {RP.SIM_SLUG!r}" in text
    assert text.split('\n', 1)[1] == B.kernel_text('sim', FAKE_CODE, B.USER, RP.SIM_SLUG, 'abc', shards=list(range(B.NSHARD))).split('\n', 1)[1]
    for s in ("CASMI_JOB_HOST", "CASMI_JOB_MAX_STRUCTS", "shard_{s}_run.json", "sec_per_query", "'--seed', str(SEED)"):
        assert s in text, s
    # the fit finds the pod's run record and refuses a smoke run
    fit = B.kernel_text('fit', FAKE_CODE, 'u', RP.FIT_SLUG, 'abc', sim_sources=[f'u/{RP.SIM_SLUG}'], fit_threads=10, launch='x')
    ast.parse(fit)
    assert f'sim/run_casmi26-r0-e1-sim-*.json' in fit and RP.SIM_SLUG.startswith('casmi26-r0-e1-sim-')
    assert "a smoke run (--max_structs)" in fit and 'FIT_THREADS = 10' in fit and "'--threads', '10'" in fit
    assert "'--threads', '4'" in B.kernel_text('fit', FAKE_CODE, 'u', B.FIT_SLUG, 'abc', sim_sources=['u/x'])   # the Kaggle kernel unchanged


def test_runpod_scripts_terminate_and_never_store_the_key():
    sc = RP.job_scripts('/r')
    for name, text in sc.items():
        assert 'api_key=$(penv RP_KEY)' in text or name == 'setup.sh'
        assert 'RP_KEY=' not in text and '> /r/key' not in text
        if shutil.which('bash'):
            assert subprocess.run(['bash', '-n'], input=text, text=True).returncode == 0, name
    job, guard = sc['job.sh'], sc['guard.sh']
    assert 'trap finish EXIT' in job and f'timeout --kill-after=120 {RP.JOB_TIMEOUT_H}h' in job and 'podTerminate' in job
    assert 'podStop' not in job + guard and f'sleep {int(RP.GUARD_H * 3600)}' in guard
    assert RP.GUARD_H >= RP.JOB_TIMEOUT_H + RP.FETCH_WAIT_MIN / 60 + 0.5          # upload + job + fetch wait fit under the cap
    assert f'CASMI_JOB_MAX_STRUCTS={RP.SMOKE_STRUCTS}' in job and job.index('smoke') < job.index('full run')


def test_runpod_feats_kernel_builds_all_families_and_records_hashes():
    text = RP.feats_text(FAKE_CODE, 'abc')
    ast.parse(text)
    assert f"FAMS_BUILD = {B.FAMS_BUILD!r}" in text and f"SLUG = {RP.FEATS_SLUG!r}" in text and 'FEAT_PROCS = 3' in text
    for s in ("'build_feats.py'", "time.sleep(65 - young)", "'features_run.json'", "contexts={os.path.relpath(c, W): rd_(c)",
              "features={os.path.relpath(p, W): rd_(p)", "a smoke run (--max_structs)", "CASMI_JOB_SMOKE_OK", "features missing",
              "OMP_NUM_THREADS='1'", "shard_{s}_run.json"):
        assert s in text, s
    # the same family list and thread settings as the Kaggle fit kernel's feature step
    fit = B.kernel_text('fit', FAKE_CODE, 'u', B.FIT_SLUG, 'abc', sim_sources=['u/x'])
    assert "'--fams', FAMS_BUILD" in fit and "OMP_NUM_THREADS='1', NUMBA_NUM_THREADS='1'" in fit and "NUMBA_NUM_THREADS='1'" in text


def test_runpod_job_runs_everything_on_the_pod_and_packs_without_contexts():
    job = RP.job_scripts('/r')['job.sh']
    order = ['pgrep -f "$J/job/guard.sh"', f'CASMI_JOB_MAX_STRUCTS={RP.SMOKE_STRUCTS}', f'CASMI_JOB_SMOKE_OK=1 $PY -u $J/job/{RP.FEATS_SLUG}.py',
             f'CASMI_JOB_WORKING=$J/out CASMI_JOB_TMP=$J/tmp $PY -u $J/job/{RP.SIM_SLUG}.py',
             f'CASMI_JOB_WORKING=$J/out CASMI_JOB_TMP=$J/tmp_feats $PY -u $J/job/{RP.FEATS_SLUG}.py',
             'tar -cf $J/result.tar -C $J/out --exclude=./sim/ctx .', 'sha256sum result.tar > result.sha256', 'touch $J/DONE']
    pos = [job.index(o) for o in order]
    assert pos == sorted(pos), order
    assert 'if [ -f $J/DONE ]' in job and '> $J/FAILED' in job and f'wait_fetch {RP.FETCH_WAIT_MIN}' in job
    assert "'" not in job.split("timeout --kill-after=120")[1].split("bash -c '", 1)[1].split("\n' $J $PY")[0]   # nothing closes the quote early


FETCH = os.path.join(JOBS, 'fetch_result.sh')


@pytest.mark.skipif(not shutil.which('bash') or not shutil.which('rsync') or not shutil.which('shasum'), reason='bash, rsync, shasum')
def test_fetch_result_fetches_verifies_and_terminates_with_stubs():
    assert subprocess.run(['bash', '-n', FETCH]).returncode == 0
    with tempfile.TemporaryDirectory() as d:
        pod, binp = os.path.join(d, 'pod'), os.path.join(d, 'bin'); os.makedirs(pod); os.makedirs(binp)
        open(os.path.join(binp, 'ssh'), 'w').write('#!/usr/bin/env bash\nwhile [ $# -gt 0 ]; do case "$1" in -i|-p|-o|-l) shift 2;; -*) shift;; *) break;; esac; done\n'
                                                   'shift\n[ -f "$STUB/down" ] && exit 255\nexec bash -c "$*"\n')
        open(os.path.join(binp, 'rp'), 'w').write(
            '#!/usr/bin/env bash\nif [ "$2" = status ]; then if [ -f "$STUB/terminated" ]; then echo \'{"clientBalance": 4, "currentSpendPerHr": 0, "pods": []}\'; '
            'else echo \'{"clientBalance": 5, "currentSpendPerHr": 0.59, "pods": [{"id": "p1", "desiredStatus": "RUNNING"}]}\'; fi\n'
            'else echo "$*" >> "$STUB/calls"; touch "$STUB/terminated"; fi\n')
        for f in ('ssh', 'rp'):
            os.chmod(os.path.join(binp, f), 0o755)
        def go(case):
            for f in ('terminated', 'calls', 'down'):
                if os.path.exists(os.path.join(d, f)):
                    os.remove(os.path.join(d, f))
            env = dict(os.environ, STUB=d, SSH=os.path.join(binp, 'ssh'), RP=os.path.join(binp, 'rp'), PY=sys.executable, POD_ROOT=pod,
                       POLL_S='1', DOWN_S='2', MAX_S='30', CONFIRM_S='0', RETRY_S='0')
            if case == 'down':
                open(os.path.join(d, 'down'), 'w').close()
            r = subprocess.run(['bash', FETCH, 'p1', 'root@1.2.3.4:2222', os.path.join(d, 'dest_' + case)], env=env, capture_output=True, text=True,
                               timeout=120)
            return r.returncode, r.stdout, open(os.path.join(d, 'calls')).read() if os.path.exists(os.path.join(d, 'calls')) else ''
        open(os.path.join(pod, 'job.log'), 'w').write('[job] x\n')
        open(os.path.join(pod, 'result.tar'), 'wb').write(os.urandom(5000))
        subprocess.run('shasum -a 256 result.tar > result.sha256 && touch DONE', shell=True, cwd=pod, check=True)
        rc, out, calls = go('done')
        assert rc == 0 and 'confirmed: pods [], currentSpendPerHr 0' in out and 'pod terminate --pod p1' in calls, out
        assert os.path.exists(os.path.join(pod, 'FETCHED')) and open(os.path.join(d, 'dest_done', 'result.tar'), 'rb').read() == open(os.path.join(pod, 'result.tar'), 'rb').read()
        os.remove(os.path.join(pod, 'FETCHED'))
        open(os.path.join(pod, 'result.sha256'), 'w').write('0' * 64 + '  result.tar\n')      # a corrupt transfer: refuse, terminate, exit 1
        rc, out, calls = go('badsha')
        assert rc == 1 and 'could not be fetched and verified' in out and 'pod terminate --pod p1' in calls and not os.path.exists(os.path.join(pod, 'FETCHED'))
        rc, out, calls = go('down')                                                     # SSH unreachable past DOWN_S
        assert rc == 1 and 'SSH unreachable for 2s' in out and 'pod terminate --pod p1' in calls
        os.remove(os.path.join(pod, 'DONE')); open(os.path.join(pod, 'FAILED'), 'w').write('exit 1\n')
        rc, out, calls = go('failed')
        assert rc == 1 and 'the job wrote FAILED' in out and os.path.exists(os.path.join(pod, 'FETCHED')) and 'pod terminate --pod p1' in calls


def test_runpod_create_refuses_dirty_accounts_volumes_and_prices(monkeypatch):
    calls = []
    state = dict(acc=dict(pods=[], networkVolumes=[], clientBalance=6.0, currentSpendPerHr=0))
    monkeypatch.setattr(RP, '_key', lambda: 'k')
    def gql(q, v=None):
        calls.append((q, v))
        if 'gpuTypes' in q:
            return dict(gpuTypes=[dict(id=g, communityPrice=0.3, securePrice=0.9) for g in RP.GPU_PREFERENCE])
        if 'podFindAndDeployOnDemand' in q:
            return dict(podFindAndDeployOnDemand=dict(id='p1', costPerHr=0.3, imageName=RP.IMAGE, machine={}))
        return dict(myself=state['acc'])
    monkeypatch.setattr(RP, 'gql', gql)
    pod = RP.create('ssh-ed25519 AAA')
    inp = next(v['i'] for q, v in calls if 'podFindAndDeployOnDemand' in q)
    assert pod['id'] == 'p1' and inp['volumeInGb'] == 0 and 'networkVolumeId' not in inp and inp['cloudType'] == 'COMMUNITY'
    assert inp['containerDiskInGb'] == RP.CONTAINER_GB and {e['key'] for e in inp['env']} == {'PUBLIC_KEY', 'RP_KEY'}
    with pytest.raises(SystemExit):                                       # secure price above the cap: nothing created
        RP.create('k', cloud='SECURE')
    state['acc'] = dict(state['acc'], pods=[dict(id='old')])
    with pytest.raises(SystemExit):                                       # an existing pod: refuse
        RP.create('k')


def test_accept_parts_merge_and_ranges():
    with tempfile.TemporaryDirectory() as d:
        orig = B.E1.write_code_dataset
        B.E1.write_code_dataset = lambda out, user: (None, FAKE_CODE)
        try:
            kd = A.kernel('ours', d, 'u', 'u/casmi26-r0-e1-ranker-candidate', (719, 1499))
        finally:
            B.E1.write_code_dataset = orig
        text = open(os.path.join(kd, os.path.basename(kd) + '.py')).read()
        ast.parse(text)
        assert os.path.basename(kd) == 'casmi26-r0-e1-ranker-accept-ours-q719-1499' and 'QRANGE = [719, 1499]' in text
        meta = json.load(open(os.path.join(kd, 'kernel-metadata.json')))
        assert 'u/casmi26-r0-e1-ranker-candidate' in meta['dataset_sources'] and meta['kernel_sources'] == []
        full = _arm(list(range(1, 11)), ['H'] * 5 + ['S'] * 5, list(range(10)), ['c1'] * 10, ['twin'] * 5 + ['np'] * 5)
        paths = []
        for i, (lo, hi, with_q) in enumerate(((0, 4, False), (7, 10, True), (4, 7, True))):    # v1 file without qidx + two parts
            part = {k: v[lo:hi] for k, v in full.items()}
            if with_q:
                part['qidx'] = np.arange(lo, hi)
            os.makedirs(os.path.join(d, str(i)))
            p = os.path.join(d, str(i), 'ranks_public.npz'); np.savez(p, **part); paths.append(p)
            json.dump(dict(of=10, range=[lo, hi]), open(os.path.join(d, str(i), 'accept_public.json'), 'w'))
        m = A.merge(paths)
        assert m['sid'].tolist() == list(range(10)) and m['rank'].tolist() == list(range(1, 11))
        with pytest.raises(SystemExit):
            A.merge(paths[:2])                                             # queries 4..6 missing
        with pytest.raises(SystemExit):
            A.merge(paths + paths[2:])                                     # a range twice


def _fake_result(d, nets):
    """An extracted result.tar as job.sh packs it: sim/ rows + shard and run records, feats/, features_run.json; no contexts."""
    import hashlib
    import pandas as pd
    h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
    sim = os.path.join(d, 'sim'); os.makedirs(sim)
    ctx = [f'sim/ctx/ctx_s{s}_c0.pkl' for s in range(B.NSHARD)]
    shard_runs = {}
    for s in range(B.NSHARD):
        np.savez(os.path.join(sim, f'rows_{s}.npz'), X=np.zeros((2, 1)), y=np.zeros(2), g=np.zeros(2), features=np.array(['f']))
        pd.DataFrame(dict(gid=[0], has_truth=[1])).to_parquet(os.path.join(sim, f'rows_{s}_meta.parquet'))
        outs = {f: dict(sha256=h(os.path.join(sim, f))) for f in (f'rows_{s}.npz', f'rows_{s}_meta.parquet')}
        p = os.path.join(sim, f'shard_{s}_run.json')
        json.dump(dict(status='complete', max_structs=0, nets=nets, outputs=outs), open(p, 'w'))
        shard_runs[s] = dict(sha256=h(p))
    json.dump(dict(kernel='u/' + RP.SIM_SLUG, shards=list(range(B.NSHARD)), status={s: 'complete' for s in range(B.NSHARD)}, max_structs=0, nets=nets),
              open(os.path.join(sim, f'run_{RP.SIM_SLUG}.json'), 'w'))
    feats = {}
    for fam in B.FAMS_BUILD.split(','):
        os.makedirs(os.path.join(d, 'feats', fam))
        for c in ctx:
            r = f'feats/{fam}/' + os.path.basename(c)[:-4] + '.npz'
            np.savez(os.path.join(d, r), F=np.zeros((1, 1))); feats[r] = dict(sha256=h(os.path.join(d, r)))
    rec = dict(status='complete', smoke=False, fams=B.FAMS_BUILD.split(','), nets=nets, shard_runs=shard_runs, seconds=3600.0,
               contexts={c: dict(sha256='0' * 64) for c in ctx}, features=feats, command='build_feats.py --fams x', host=dict(provider='runpod', pod_id='p1'))
    json.dump(rec, open(os.path.join(d, 'features_run.json'), 'w'))
    return rec


def _run_fit_feats(inp, tmp):
    import glob as _glob, hashlib
    text = B.kernel_text('fit', FAKE_CODE, 'u', RP.FIT_SLUG, 'abc', sim_sources=[f'u/{RP.SIM_SLUG}'], fit_threads=10, launch='x', feats_from=RP.SIM_SLUG)
    body = B.FIT_FEATS
    assert body in text and B.FIT_CTX not in text
    ns = dict(os=os, json=json, glob=_glob, time=__import__('time'), INPUT=inp, TMP=tmp, NSHARD=B.NSHARD, OUR_NETS=B.OUR_NETS, FE_D=B.FE_D,
              FAMS_BUILD=B.FAMS_BUILD, FEATS_FROM=RP.SIM_SLUG, PUBLIC_RANKER=B.PUBLIC_RANKER, ENV={}, log=lambda *a: None,
              sha256=lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest(),
              find=lambda pat: sorted(_glob.glob(f'{inp}/**/{pat}', recursive=True), key=len)[0])
    exec(body, ns)
    return ns


def test_fit_takes_the_pods_features_from_the_extracted_tar_and_refuses_tampering():
    nets = {'fpnet_a.pt': B.OUR_NETS['fpnet_a.pt'][1], 'fpnet_b.pt': B.OUR_NETS['fpnet_b.pt'][1], 'fe_D.pt': B.FE_D[1]}
    text = B.kernel_text('fit', FAKE_CODE, 'u', RP.FIT_SLUG, 'abc', sim_sources=[f'u/{RP.SIM_SLUG}'], fit_threads=10, launch='x', feats_from=RP.SIM_SLUG)
    ast.parse(text)
    assert "'build_feats.py'" not in text and 'train_v4_ranker.py' in text and "ours['features'] == pub['features']" in text
    assert 'if not FEATS_REC:' in text and 'features=(dict(record=' in text and "f'features: {feats_where}" in text
    kag = B.kernel_text('fit', FAKE_CODE, 'u', B.FIT_SLUG, 'abc', sim_sources=['u/x'])
    assert B.FIT_CTX in kag and B.FIT_FEATS not in kag and "'build_feats.py'" in kag                 # the Kaggle kernel builds them itself
    with tempfile.TemporaryDirectory() as d:
        res = os.path.join(d, 'inp', RP.SIM_SLUG); os.makedirs(res)
        _fake_result(res, nets)
        ns = _run_fit_feats(os.path.join(d, 'inp'), os.path.join(d, 'tmp'))
        assert ns['FE'] == os.path.join(res, 'feats') and ns['feat_h'] == 1.0 and ns['nets_used'] == nets and len(ns['meta']) == B.NSHARD
        assert sorted(os.listdir(os.path.join(d, 'tmp', 'sim'))) == sorted(f'rows_{s}{x}' for s in range(B.NSHARD) for x in ('.npz', '_meta.parquet'))
        bad = [('feature file changed', lambda: open(os.path.join(res, 'feats', 'ids', 'ctx_s0_c0.npz'), 'ab').write(b'x')),
               ('feature file missing', lambda: os.remove(os.path.join(res, 'feats', 'fragnet', 'ctx_s3_c0.npz'))),
               ('rows changed', lambda: open(os.path.join(res, 'sim', 'rows_2.npz'), 'ab').write(b'x')),
               ('shard record changed', lambda: open(os.path.join(res, 'sim', 'shard_1_run.json'), 'a').write(' ')),
               ('smoke features', lambda: json.dump(dict(json.load(open(os.path.join(res, 'features_run.json'))), smoke=True),
                                                    open(os.path.join(res, 'features_run.json'), 'w'))),
               ('other nets', lambda: json.dump(dict(json.load(open(os.path.join(res, 'features_run.json'))), nets=dict(nets, **{'fpnet_a.pt': '1' * 64})),
                                                open(os.path.join(res, 'features_run.json'), 'w')))]
        for what, spoil in bad:
            shutil.rmtree(res); os.makedirs(res); _fake_result(res, nets); shutil.rmtree(os.path.join(d, 'tmp'), ignore_errors=True)
            spoil()
            with pytest.raises(AssertionError):
                _run_fit_feats(os.path.join(d, 'inp'), os.path.join(d, 'tmp'))
            print('refused:', what)
        shutil.rmtree(res); os.makedirs(res)
        _fake_result(res, dict(nets, **{'fpnet_b.pt': '2' * 64}))                              # rows simulated with the public B
        shutil.rmtree(os.path.join(d, 'tmp'), ignore_errors=True)
        with pytest.raises(AssertionError):
            _run_fit_feats(os.path.join(d, 'inp'), os.path.join(d, 'tmp'))
        with pytest.raises(SystemExit):                                                         # the tar itself, not extracted
            RP.fit(d, os.path.join(d, 'fit'), 10, False)


@pytest.mark.skipif(not shutil.which('bash') or not shutil.which('awk'), reason='bash, awk')
def test_fetch_result_max_h_caps_the_wait():
    with tempfile.TemporaryDirectory() as d:
        binp = os.path.join(d, 'bin'); os.makedirs(binp); os.makedirs(os.path.join(d, 'pod'))
        open(os.path.join(binp, 'ssh'), 'w').write('#!/usr/bin/env bash\necho RUNNING\n')
        open(os.path.join(binp, 'rp'), 'w').write(
            '#!/usr/bin/env bash\nif [ "$2" = status ]; then if [ -f "$STUB/terminated" ]; then echo \'{"clientBalance": 4, "currentSpendPerHr": 0, "pods": []}\'; '
            'else echo \'{"clientBalance": 5, "currentSpendPerHr": 0.59, "pods": [{"id": "p1"}]}\'; fi\nelse touch "$STUB/terminated"; fi\n')
        for f in ('ssh', 'rp'):
            os.chmod(os.path.join(binp, f), 0o755)
        env = dict(os.environ, STUB=d, SSH=os.path.join(binp, 'ssh'), RP=os.path.join(binp, 'rp'), PY=sys.executable, POD_ROOT=os.path.join(d, 'pod'),
                   POLL_S='1', CONFIRM_S='0', START_EPOCH=str(int(__import__('time').time()) - 3600))
        r = subprocess.run(['bash', FETCH, 'p1', 'root@1.2.3.4:2222', os.path.join(d, 'dest')], env=dict(env, MAX_H='0.5'), capture_output=True, text=True, timeout=60)
        assert r.returncode == 1 and 'no DONE 1800s after start' in r.stdout and os.path.exists(os.path.join(d, 'terminated')), r.stdout
        os.remove(os.path.join(d, 'terminated'))
        r = subprocess.run(['bash', FETCH, 'p1', 'root@1.2.3.4:2222', os.path.join(d, 'dest')], env=dict(env, MAX_H='5.5h'), capture_output=True, text=True, timeout=60)
        assert r.returncode == 64 and 'bad MAX_H' in r.stderr and not os.path.exists(os.path.join(d, 'terminated'))
        r = subprocess.run(['bash', FETCH, 'p1', 'root@1.2.3.4:2222', os.path.join(d, 'dest')], env=dict(env, MAX_H='5.5', START_EPOCH=str(int(__import__('time').time()) - 19900)),
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 1 and 'no DONE 19800s after start' in r.stdout
