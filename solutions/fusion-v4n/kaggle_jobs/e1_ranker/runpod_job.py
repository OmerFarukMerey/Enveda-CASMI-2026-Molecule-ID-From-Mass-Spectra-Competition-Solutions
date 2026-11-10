"""Run the engine-1 ranker simulation (r0b #9 step 1) on one rented RunPod GPU and the features + fit (steps 2-3) on this machine, through the same generated job code as the Kaggle kernels of build_job.py.

Why: the Kaggle GPU quota was spent until 2026-11-14; the simulation is the only GPU step. Nothing of the recipe changes:
the pod runs build_job.kernel_text('sim') for all six shards side by side on one GPU (as the author ran them; the Kaggle
plan split them over three T4 sessions) against a /kaggle/input mirror uploaded from this machine; the fit runs
build_job.kernel_text('fit') here against a mirror that mounts the pod's output like a kernel output. The CASMI_JOB_*
variables are the local-run convention of kaggle_jobs/e1_nets/build_job.py.

    python $J/runpod_job.py stage                    # data/r0/e1ranker/runpod/{input,job}: mirror (hard links) + sim and feats kernels, job.sh, guard.sh, setup.sh
    python $J/runpod_job.py pod create|status|terminate [--pod ID]        # RunPod GraphQL; key from ~/.runpod/config.toml
    # on the pod (from this machine, over SSH): guard.sh first, then upload, setup.sh, job.sh. job.sh needs no agent: smoke, the six
    # shards, build_feats.py over all contexts (FEATS_SLUG kernel, features_run.json), result.tar (out/ without the context pickles)
    # + result.sha256, DONE. On this machine: $J/fetch_result.sh <pod> <host:port> <dest> waits for DONE, fetches, terminates.
    tar -xf data/r0/e1ranker/runpod/result/result.tar -C data/r0/e1ranker/runpod/result/out    # (mkdir it first) after fetch_result.sh
    python $J/runpod_job.py fit --sim data/r0/e1ranker/runpod/result/out [--threads 10] [--run]   # local fit on the pod's features -> data/r0/e1ranker/fit
Money rules (the pod): community cloud, at most MAX_PRICE USD/h, no volume of any kind, container disk only. guard.sh
terminates the pod GUARD_H hours after it starts whatever happens; job.sh runs under `timeout JOB_TIMEOUT_H` and its EXIT
trap terminates the pod after the outputs were fetched (flag file FETCHED) or on any failure. The API key reaches the
pod only as the container environment variable RP_KEY (read from /proc/1/environ, never written to a file there).
"""
import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib.util
_spec = importlib.util.spec_from_file_location('e1ranker_build_job', os.path.join(HERE, 'build_job.py'))
B = sys.modules.get('e1ranker_build_job') or importlib.util.module_from_spec(_spec)
if 'e1ranker_build_job' not in sys.modules:
    sys.modules['e1ranker_build_job'] = B; _spec.loader.exec_module(B)
E1 = B.E1

SIM_SLUG = 'casmi26-r0-e1-sim-runpod'            # the run json is sim/run_<SIM_SLUG>.json, which the fit globs
FEATS_SLUG = 'casmi26-r0-e1-feats-runpod'       # build_feats.py on the pod: out/feats/<fam>/<ctx>.npz + out/features_run.json
FIT_SLUG = 'casmi26-r0-e1-ranker-fit-local'
DATA = os.path.join(B.REPO, 'data')
STAGE = os.path.join(DATA, 'r0', 'e1ranker', 'runpod')
POD_ROOT = '/root/e1r'                            # container disk (no volume)
# local sources of the mirror (all byte copies of the Kaggle inputs; each is sha256-checked by the kernel prelude)
TRAIN = os.path.join(DATA, 'raw', 'train.parquet')
POOL_DIR = os.path.join(DATA, 'input', 'datasets', 'ahmedberatozer', 'casmi26-v2-pool')
V4B_MANIFEST = os.path.join(DATA, 'input', 'datasets', 'ahmedberatozer', 'casmi26-v4b-models', 'MANIFEST.json')
ENGINE1_UP = os.path.join(DATA, 'r0', 'upload', 'casmi26-r0-engine1')      # our A / B and the v4b byte copies (fe_D, fe_v4/res)
WHEEL = os.path.join(DATA, 'kaggle', 'wheels-dataset', 'rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl')
# pod environment: Python 3.12 and torch 2.10.0+cu128 as the chain image (data/r0/e1nets/out/*/run.json); the rest pinned to this
# machine's venv so the context pickles written there load here unchanged
TORCH = 'torch==2.10.0'
TORCH_INDEX = 'https://download.pytorch.org/whl/cu128'
TORCH_INDEX_VOLTA = 'https://download.pytorch.org/whl/cu126'     # the cu128 wheels have no sm_70 kernels (V100); fp16 like the T4
REQUIREMENTS = ['numpy==2.5.4', 'pandas==3.1.1', 'pyarrow==26.0.1', 'scipy==1.18.1', 'numba==0.68.1', 'llvmlite==0.50.0',
                'lightgbm==4.7.0', 'scikit-learn==1.9.1', 'joblib==1.6.0', 'pillow']
IMAGE = 'runpod/base:2.1.0-ubuntu2404'
GPU_PREFERENCE = ['NVIDIA GeForce RTX 4090', 'NVIDIA GeForce RTX 3090', 'NVIDIA RTX A5000', 'NVIDIA A40', 'NVIDIA L4',
                  'Tesla V100-SXM2-16GB', 'Tesla V100-PCIE-16GB']
MAX_PRICE = 0.60
CONTAINER_GB = 60
MIN_VCPU, MIN_RAM_GB = 8, 48
JOB_TIMEOUT_H = 6
GUARD_H = 7.75                                   # from pod start: upload (< 0.5 h) + JOB_TIMEOUT_H + the fetch wait
FETCH_WAIT_MIN, FAIL_WAIT_MIN = 60, 10
SMOKE_STRUCTS = 2

TERMINATE_SH = r'''
penv() { tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p" | head -1; }
POD=${RUNPOD_POD_ID:-$(penv RUNPOD_POD_ID)}
terminate() {          # podTerminate (remove, not stop); the key is read from PID 1's environment, never stored
  echo "[term] $(date -u +%FT%TZ) terminating pod $POD: $1"
  for i in 1 2 3 4 5 6; do
    curl -s -m 30 -H 'content-type: application/json' "https://api.runpod.io/graphql?api_key=$(penv RP_KEY)" \
      -d "{\"query\":\"mutation { podTerminate(input: {podId: \\\"$POD\\\"}) }\"}" && echo && break
    sleep 20
  done
}
'''

GUARD_SH = '''#!/usr/bin/env bash
# runpod_job.py: unconditional pod lifetime cap. Start first, right after SSH comes up:
#   nohup setsid bash {root}/job/guard.sh > {root}/guard.log 2>&1 < /dev/null &
{term}
echo "[guard] $(date -u +%FT%TZ) pod $POD terminates in {h} h"
sleep {s}
terminate "guard: {h} h lifetime cap"
'''

JOB_SH = '''#!/usr/bin/env bash
# runpod_job.py: the whole pod job, no agent needed. guard.sh (lifetime cap) if not running; then under timeout {th} h: smoke
# ({smoke} structures per shard, sim + features), the six shards, build_feats.py over all contexts ({feats_slug}: features_run.json),
# result.tar of out/ without the context pickles + result.sha256, then DONE. The EXIT trap terminates the pod once FETCHED exists
# (fetch_result.sh on the Mac), after {fw} min without it, or {ff} min after a failure (FAILED).
#   CASMI_JOB_HOST='<json>' nohup setsid bash {root}/job/job.sh > {root}/job.log 2>&1 < /dev/null &
J={root}
{term}
wait_fetch() {{ local end=$(( $(date +%s) + $1 * 60 )); while [ $(date +%s) -lt $end ] && [ ! -f $J/FETCHED ]; do sleep 30; done; }}
finish() {{
  rc=$?
  kill $SMI 2>/dev/null
  if [ -f $J/DONE ]; then echo "[job] $(date -u +%FT%TZ) DONE; waiting up to {fw} min for FETCHED"; wait_fetch {fw}
  else echo "exit $rc" > $J/FAILED; echo "[job] $(date -u +%FT%TZ) FAILED (exit $rc); waiting up to {ff} min for FETCHED"; wait_fetch {ff}; fi
  terminate "job exit $rc"
}}
trap finish EXIT
trap 'exit 143' TERM INT HUP
rm -f $J/DONE $J/FAILED $J/FETCHED $J/result.tar $J/result.sha256
pgrep -f "$J/job/guard.sh" >/dev/null || {{ nohup setsid bash $J/job/guard.sh > $J/guard.log 2>&1 < /dev/null & }}
pgrep -f "$J/job/guard.sh" >/dev/null || {{ echo "[job] guard.sh is not running"; exit 3; }}
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 60 > $J/gpu.csv 2>&1 &
SMI=$!
export CASMI_JOB_INPUT=$J/input
PY=$J/venv/bin/python
timeout --kill-after=120 {th}h bash -c '
  set -e
  J=$0; PY=$1
  echo "[job] $(date -u +%FT%TZ) smoke"
  rm -rf $J/smoke $J/tmp_smoke
  CASMI_JOB_WORKING=$J/smoke CASMI_JOB_TMP=$J/tmp_smoke CASMI_JOB_MAX_STRUCTS={smoke} $PY -u $J/job/{slug}.py > $J/smoke.log 2>&1
  CASMI_JOB_WORKING=$J/smoke CASMI_JOB_TMP=$J/tmp_smoke CASMI_JOB_SMOKE_OK=1 $PY -u $J/job/{feats_slug}.py > $J/smoke_feats.log 2>&1
  rm -rf $J/tmp_smoke $J/smoke
  echo "[job] $(date -u +%FT%TZ) smoke ok (sim + features); full run"
  CASMI_JOB_WORKING=$J/out CASMI_JOB_TMP=$J/tmp $PY -u $J/job/{slug}.py > $J/kernel.log 2>&1
  rm -rf $J/tmp
  echo "[job] $(date -u +%FT%TZ) simulation complete; features"
  CASMI_JOB_WORKING=$J/out CASMI_JOB_TMP=$J/tmp_feats $PY -u $J/job/{feats_slug}.py > $J/feats_kernel.log 2>&1
  rm -rf $J/tmp_feats
  echo "[job] $(date -u +%FT%TZ) features complete; packing"
  mkdir -p $J/out/logs
  cp $J/smoke.log $J/smoke_feats.log $J/kernel.log $J/feats_kernel.log $J/gpu.csv $J/guard.log $J/out/logs/
  tar -cf $J/result.tar -C $J/out --exclude=./sim/ctx .
  if tar -tf $J/result.tar | grep -q "\\.pkl$"; then echo "[job] context pickles in result.tar"; exit 4; fi
  (cd $J && sha256sum result.tar > result.sha256)
  echo "[job] $(date -u +%FT%TZ) result.tar $(stat -c %s $J/result.tar) bytes, sha256 $(cut -c1-16 $J/result.sha256)"
  touch $J/DONE
' $J $PY
rc=$?
if [ $rc -eq 0 ] && [ -f $J/DONE ]; then echo "[job] $(date -u +%FT%TZ) complete"; fi
exit $rc
'''

SETUP_SH = '''#!/usr/bin/env bash
# runpod_job.py: the job's Python ({py}), torch {torch} from {ti} ({tiv} on sm_7x), the rest pinned; RDKit comes from the mirrored wheel (kernel prelude)
set -euo pipefail
J={root}
command -v uv >/dev/null || pip install -q uv || (curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=$HOME/.local/bin:$PATH)
export PATH=$HOME/.local/bin:$PATH
uv venv --seed -p 3.12 $J/venv
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
TI={ti}; case "$CC" in 7.*) TI={tiv};; esac
echo "compute capability $CC: torch from $TI"
uv pip install -p $J/venv/bin/python {torch} --index-url $TI
uv pip install -p $J/venv/bin/python {reqs}
$J/venv/bin/python -c "import torch, numpy, pandas; assert torch.cuda.is_available(); x = torch.randn(256, 256, device='cuda', dtype=torch.float16); assert torch.isfinite(x @ x).all(); print(torch.__version__, torch.cuda.get_device_name(0), numpy.__version__, pandas.__version__)"
'''


def _link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def mirror_common(inp):
    """The /kaggle/input mirror both jobs mount: competition, pool, code dataset, v4b subset, our A / B, RDKit wheel."""
    if os.path.exists(inp):
        shutil.rmtree(inp)
    _link(TRAIN, os.path.join(inp, 'competitions', B.COMP, 'train.parquet'))
    for f in B.POOL_FILES:
        _link(os.path.join(POOL_DIR, f), os.path.join(inp, 'datasets', 'ahmedberatozer', 'casmi26-v2-pool', f))
    _, code_files = E1.write_code_dataset(os.path.join(inp, 'datasets', B.USER), B.USER)
    v4b = os.path.join(inp, 'datasets', 'ahmedberatozer', 'casmi26-v4b-models')
    _link(V4B_MANIFEST, os.path.join(v4b, 'MANIFEST.json'))
    man = json.load(open(V4B_MANIFEST))
    for rel in man['files']:
        if rel.startswith('code/fe_v4/res/'):
            _link(os.path.join(ENGINE1_UP, 'casmi26-v4b-models', rel), os.path.join(v4b, rel))
    _link(os.path.join(ENGINE1_UP, 'casmi26-v4b-models', 'fe_D.pt'), os.path.join(v4b, 'fe_D.pt'))
    for name, (rel, _) in B.OUR_NETS.items():
        _link(os.path.join(ENGINE1_UP, rel), os.path.join(inp, 'datasets', B.USER, 'casmi26-r0-engine1', rel))
    _link(WHEEL, os.path.join(inp, 'datasets', 'metric', 'rdkit-2026-3-3-wheel', os.path.basename(WHEEL)))
    return code_files


def sim_text(code_files, commit):
    return B.kernel_text('sim', code_files, B.USER, SIM_SLUG, commit, shards=list(range(B.NSHARD)))


def feats_text(code_files, commit):
    return B.kernel_text('feats', code_files, B.USER, FEATS_SLUG, commit)


def job_scripts(root=POD_ROOT):
    term = TERMINATE_SH.strip()
    return {'guard.sh': GUARD_SH.format(root=root, term=term, h=GUARD_H, s=int(GUARD_H * 3600)),
            'job.sh': JOB_SH.format(root=root, term=term, th=JOB_TIMEOUT_H, fw=FETCH_WAIT_MIN, ff=FAIL_WAIT_MIN, smoke=SMOKE_STRUCTS, slug=SIM_SLUG,
                                    feats_slug=FEATS_SLUG),
            'setup.sh': SETUP_SH.format(root=root, py='3.12', torch=TORCH, ti=TORCH_INDEX, tiv=TORCH_INDEX_VOLTA, reqs=' '.join(f"'{r}'" for r in REQUIREMENTS))}


def stage(out):
    code_files = mirror_common(os.path.join(out, 'input'))
    jd = os.path.join(out, 'job'); shutil.rmtree(jd, ignore_errors=True); os.makedirs(jd)
    commit = B.git_commit()
    open(os.path.join(jd, f'{SIM_SLUG}.py'), 'w').write(sim_text(code_files, commit))
    open(os.path.join(jd, f'{FEATS_SLUG}.py'), 'w').write(feats_text(code_files, commit))
    for n, t in job_scripts().items():
        open(os.path.join(jd, n), 'w').write(t)
    size = sum(os.path.getsize(p) for p in glob.glob(os.path.join(out, 'input', '**', '*'), recursive=True) if os.path.isfile(p))
    print(f'staged {out}: input {size / 1e9:.2f} GB, job {sorted(os.listdir(jd))}')
    return out


# ------------------------------------------------------------------------------------------------ RunPod GraphQL
def _key():
    for line in open(os.path.expanduser('~/.runpod/config.toml')):
        k, _, v = line.partition('=')
        if k.strip().lower() == 'apikey':
            return v.strip().strip('"\'')
    raise SystemExit('no apikey in ~/.runpod/config.toml')


def gql(query, variables=None):
    req = urllib.request.Request(f'https://api.runpod.io/graphql?api_key={_key()}', json.dumps(dict(query=query, variables=variables or {})).encode(),
                                 {'content-type': 'application/json', 'user-agent': 'casmi-r0-job'})
    d = json.load(urllib.request.urlopen(req, timeout=60))
    if d.get('errors'):
        raise SystemExit(f'RunPod API error: {d["errors"]}')
    return d['data']


def account():
    return gql('query { myself { clientBalance currentSpendPerHr pods { id name desiredStatus costPerHr imageName machine { gpuDisplayName } '
               'runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } } } networkVolumes { id } } }')['myself']


def create(pubkey, gpu=None, disk=CONTAINER_GB, vcpu=MIN_VCPU, ram=MIN_RAM_GB, cloud='COMMUNITY'):
    acc = account()
    if acc['pods'] or acc['networkVolumes']:
        raise SystemExit(f'account not clean before create: {acc}')
    gpus = {g['id']: g for g in gql('query { gpuTypes { id communityPrice securePrice } }')['gpuTypes']}
    errors = []
    for gid in ([gpu] if gpu else GPU_PREFERENCE):
        g = gpus.get(gid)
        price = g and g['communityPrice' if cloud == 'COMMUNITY' else 'securePrice']
        if not price or price > MAX_PRICE:
            continue
        inp = dict(cloudType=cloud, gpuCount=1, gpuTypeId=gid, volumeInGb=0, containerDiskInGb=disk, minVcpuCount=vcpu, minMemoryInGb=ram, imageName=IMAGE, name='casmi-r0-e1-sim', ports='22/tcp', supportPublicIp=True,
                   startSsh=True, env=[dict(key='PUBLIC_KEY', value=pubkey), dict(key='RP_KEY', value=_key())])
        try:
            pod = gql('mutation($i: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $i) { id costPerHr imageName '
                      'machine { gpuDisplayName } } }', dict(i=inp))['podFindAndDeployOnDemand']
        except SystemExit as e:
            errors.append(f'{gid}: {e}'); continue
        if pod:
            if pod['costPerHr'] > MAX_PRICE:
                terminate(pod['id']); raise SystemExit(f'price {pod["costPerHr"]} above {MAX_PRICE}: terminated')
            pod['created'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            return pod
    raise SystemExit(f'no pod could be created: {errors}')


def terminate(pod_id):
    return gql('mutation($p: String!) { podTerminate(input: {podId: $p}) }', dict(p=pod_id))


# ------------------------------------------------------------------------------------------------ local fit
def fit(sim, out, threads, run_it):
    """Mirror for the fit job (the common inputs plus the extracted result.tar of the pod mounted as SIM_SLUG) and the fit kernel, which
    takes the pod's rows and features (checked against features_run.json) and only fits; optionally run it."""
    if not os.path.isfile(os.path.join(sim, 'features_run.json')) or not os.path.isdir(os.path.join(sim, 'sim')):
        raise SystemExit(f'{sim} is not an extracted result.tar (want features_run.json, sim/, feats/): '
                         f'mkdir -p {sim} && tar -xf <dest>/result.tar -C {sim}')
    if glob.glob(os.path.join(sim, 'sim', 'ctx', '*.pkl')):
        raise SystemExit(f'{sim}/sim/ctx holds context pickles: the fit takes the pod\'s features, not contexts (result.tar has none)')
    inp = os.path.join(out, 'input')
    code_files = mirror_common(inp)
    for p in glob.glob(os.path.join(sim, '**', '*'), recursive=True):
        if os.path.isfile(p):
            _link(p, os.path.join(inp, SIM_SLUG, os.path.relpath(p, sim)))
    launch = ('python solutions/fusion-v4n/kaggle_jobs/e1_ranker/runpod_job.py stage, the pod job '
              f'data/r0/e1ranker/runpod/job/job.sh ({SIM_SLUG} and {FEATS_SLUG}), fetch_result.sh, then runpod_job.py fit --threads {threads} --run ({FIT_SLUG})')
    text = B.kernel_text('fit', code_files, B.USER, FIT_SLUG, B.git_commit(), sim_sources=[f'{B.USER}/{SIM_SLUG}'], fit_threads=threads, launch=launch,
                         feats_from=SIM_SLUG)
    kd = os.path.join(out, 'job'); os.makedirs(kd, exist_ok=True)
    kp = os.path.join(kd, f'{FIT_SLUG}.py'); open(kp, 'w').write(text)
    cpu = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip() or platform.processor()
    host = dict(provider='local', machine=f'the team Mac ({cpu}, {os.cpu_count()} CPUs, {platform.system()} {platform.release()})',
                python=sys.version.split()[0])
    env = dict(os.environ, CASMI_JOB_INPUT=inp, CASMI_JOB_WORKING=os.path.join(out, 'working'), CASMI_JOB_TMP=os.path.join(out, 'tmp'),
               CASMI_JOB_HOST=json.dumps(host))
    print('fit kernel', kp)
    if run_it:
        os.makedirs(env['CASMI_JOB_WORKING'], exist_ok=True); shutil.rmtree(env['CASMI_JOB_TMP'], ignore_errors=True)
        with open(os.path.join(out, 'fit-job.log'), 'w') as lf:
            rc = subprocess.call([sys.executable, '-u', kp], env=env, stdout=lf, stderr=subprocess.STDOUT)
        print('exit', rc, '->', os.path.join(env['CASMI_JOB_WORKING'], B.OUT_DIR))
        return rc
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('stage'); s.add_argument('--out', default=STAGE)
    p = sub.add_parser('pod'); p.add_argument('action', choices=['create', 'status', 'terminate'])
    p.add_argument('--pod'); p.add_argument('--pubkey'); p.add_argument('--gpu'); p.add_argument('--disk', type=int, default=CONTAINER_GB)
    p.add_argument('--vcpu', type=int, default=MIN_VCPU); p.add_argument('--ram', type=int, default=MIN_RAM_GB)
    p.add_argument('--cloud', choices=['COMMUNITY', 'SECURE'], default='COMMUNITY')
    f = sub.add_parser('fit'); f.add_argument('--sim', default=os.path.join(STAGE, 'result', 'out'), help='the extracted result.tar')
    f.add_argument('--out', default=os.path.join(DATA, 'r0', 'e1ranker', 'fit')); f.add_argument('--threads', type=int, default=10)
    f.add_argument('--run', action='store_true')
    a = ap.parse_args(argv)
    if a.cmd == 'stage':
        stage(a.out)
    elif a.cmd == 'fit':
        return fit(a.sim, a.out, a.threads, a.run)
    elif a.action == 'create':
        print(json.dumps(create(open(os.path.expanduser(a.pubkey)).read().strip(), a.gpu, a.disk, a.vcpu, a.ram, a.cloud), indent=1))
    elif a.action == 'status':
        print(json.dumps(account(), indent=1))
    else:
        print(json.dumps(terminate(a.pod)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
