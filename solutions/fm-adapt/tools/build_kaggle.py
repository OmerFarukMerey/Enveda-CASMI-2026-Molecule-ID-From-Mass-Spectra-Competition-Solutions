"""Generate the fm-adapt Kaggle GPU kernels (notebook.ipynb + kernel-metadata.json) under kaggle/<slug>/.

Usage: build_kaggle.py smoke [--slug S] [--panels np_b,holdout_b,xinst_a] [--limit-queries N]
       build_kaggle.py train [--slug S] [--lr 1e-4] [--batch-size 8] [--gpus 2] [--max-hours 10.5] [--max-epochs 20]
                             [--warmup 500] [--val-check-interval 3500] [--extra ARGS] [--resume-from KERNEL_SLUG]
                             [--base-from casmi26-fmadapt-smoke] [--base-score-hours 1.5] [--panels ...]
       build_kaggle.py score [--slug S] [--ckpt-from KERNEL_SLUG [--ckpt-name best.ckpt]] [--base-from KERNEL_SLUG]
                             [--panels ...] [--limit-queries N]
Every kernel: private, GPU T4 (machine_shape NvidiaTeslaT4), internet on, dataset ilkeryasin8/casmi26-fmadapt-data
(found under /kaggle/input by its manifest.json id), no competition source. The notebook embeds fmadapt/*.py,
tools/{gate1,paths}.py, the isoranker subset and the ms-pred patch (rebuild after editing them). Kaggle's system
Python (3.13) has no torch-scatter / torch-sparse wheels, so the install cell creates a uv-managed CPython 3.11 venv
(VENV, outside /kaggle/working so it is not saved as kernel output), installs the pinned CUDA stack into it, copies
ms-pred to /kaggle/working/ms-pred, applies the patch and installs it editable without deps. The notebook process only
orchestrates; every subprocess that imports torch / ms_pred / fmadapt runs on the venv's python (VPY).
  smoke  scores the panels with the official checkpoint (+ swap) into runs/base, then runs tools/gate1.py base vs base
         into runs/gate1_selfcheck (expected verdict FAIL on c1 with delta 0; rc 0/1 means the tool ran end to end).
  train  fine-tunes fp32 into runs/ft (DDP over --gpus GPUs, --batch-size per GPU; init from the official checkpoint,
         or resume from <resume-from>'s runs/ft/last.ckpt), validating + writing last.ckpt every --val-check-interval
         steps, then scores runs/ft/best.ckpt (else last.ckpt) into runs/ft and applies Gate 1 against runs/base from
         the attached <base-from> output (default: the smoke kernel); without one it scores the base itself when at
         least --base-score-hours of the 12 h session remain.
  score  scores a checkpoint into runs/base (official) or runs/scores (<ckpt-from>'s runs/ft/<ckpt-name>, then Gate 1
         against an attached runs/base).
Scoring always uses cuda:0. Result lines in /kaggle/working/fmadapt.log (and stdout) start with FMADAPT_ (KERNEL,
DATA, ENV, SCORE, SCORE_CHUNK, SCORE_DONE, TRAIN, GATE1), GLACIER_THROUGHPUT or GATE1:. Push with
`kaggle kernels push -p kaggle/<slug>` (the main loop does this).
"""
import argparse
import glob
import json
import os
import shlex
import subprocess
import sys

SOLUTION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISORANKER = os.path.join(os.path.dirname(SOLUTION), 'isomer-ranker')
USER = 'ilkeryasin8'
DATASET = f'{USER}/casmi26-fmadapt-data'
PATCH = 'patches/ms-pred-708148c.patch'
PANELS = ('np_b', 'holdout_b', 'xinst_a')
DEFAULT_BASE_FROM = 'casmi26-fmadapt-smoke'

# Pinned CUDA stack (ms-pred pyproject extra cu124 + its uv.lock resolution at the pin), installed into a Python 3.11
# venv (pyg publishes torch-2.6 wheels for cp310-cp312 only).
UV = 'uv==0.12.23'
VENV_PYTHON = '3.11'
TORCH = ('torch==2.6.0+cu124', 'torchvision==0.21.0+cu124')
TORCH_INDEX = 'https://download.pytorch.org/whl/cu124'
DGL = ('dgl==2.5.0+cu124',)
DGL_LINKS = 'https://data.dgl.ai/wheels/torch-2.6/cu124/repo.html'
PYG = ('torch-scatter==2.1.2+pt26cu124', 'torch-sparse==0.6.18+pt26cu124')
PYG_LINKS = 'https://data.pyg.org/whl/torch-2.6.0+cu124.html'
PYPI = ('rdkit==2025.3.6', 'pytorch-lightning==2.6.6', 'torchmetrics==1.9.0', 'lightning-utilities==0.15.3',
        'linsatnet==0.1.3', 'torchdata==0.9.0', 'einops==0.8.2', 'h5py==3.16.0', 'pathos==0.3.5',
        'multiprocess==0.70.19', 'numpy==2.2.6', 'pandas==2.3.3', 'pyarrow==25.0.1', 'scipy==1.15.3',
        'pyyaml==6.0.3', 'tqdm==4.70.1', 'matplotlib==3.10.9', 'seaborn==0.13.2', 'platformdirs==4.12.3',
        'packaging==26.3', 'tensorboardx==2.6.5')
PYGMTOOLS = 'pygmtools @ git+https://github.com/Thinklab-SJTU/pygmtools.git@5b7b3f84a34528e455a6df6404822c306aa45dc1'

# GLACIER architecture / schedule of the official MassSpecGym run (configs/glacier/joint_train_msg.yaml); the
# fine-tune must rebuild exactly this model for the strict weight load.
MSG_ARGS = shlex.split(
    '--hidden-size 256 --graphormer-layers 5 --graphormer-dropout 0.1 --inten-dropout 0.1 --frag-dropout 0.1 '
    '--embed-elem-group --add-hs --embed-adduct --embed-collision --embed-instrument --encode-forms '
    '--inten-decoder-layers 4 --inten-encoder-layers 3 --frag-encoder-layers 0 --frag-decoder-layers 4 '
    '--max-broken-bonds 6 --max-breakpoints 200 --multi-hop-max-dist 10 --num-edge-dis 10 --num-bins 150000 '
    '--enable-aux-loss --sk-tau 0.05 --linsat-tau 15 --inten-weight 1 --frag-weight 0.1 '
    '--magma-warmup-steps 2500 --magma-decay-rate 0.9 --magma-decay-steps 2500 --inten-loss-fn cosine '
    '--pe-embed-k 14 --ppm-tol 20 --lr-decay-rate 0.9 --weight-decay 0 --seed 1 '
    '--dataset-name msp --dataset-labels labels.tsv --magma-folder magma_outputs')


def embedded_sources():
    """{path under /kaggle/working/src: text} of every embedded file."""
    files = {f'fmadapt/{os.path.basename(p)}': p for p in sorted(glob.glob(os.path.join(SOLUTION, 'fmadapt', '*.py')))}
    files.update({f'tools/{t}': os.path.join(SOLUTION, 'tools', t) for t in ('gate1.py', 'paths.py')})
    files.update({f'isoranker/{m}.py': os.path.join(ISORANKER, 'isoranker', f'{m}.py')
                  for m in ('__init__', 'constants', 'evaluate', 'identity', 'spectra')})
    files[PATCH] = os.path.join(SOLUTION, PATCH)
    out = {}
    for rel, path in files.items():
        with open(path, encoding='utf-8') as f:
            out[rel] = f.read()
    return out


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=SOLUTION, capture_output=True, text=True,
                              check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def code_cell(src, cid):
    lines = src.rstrip('\n').split('\n')
    return {'cell_type': 'code', 'id': cid, 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': [line + '\n' for line in lines[:-1]] + [lines[-1]]}


def cell_setup(embed, commit, mode):
    return f'''# fm-adapt {mode} kernel (generated by solutions/fm-adapt/tools/build_kaggle.py; edit the repo + rebuild)
import json
import os
import shutil
import subprocess
import sys
import time

EMBED = {embed!r}
GIT_COMMIT = {commit!r}
T_START = time.time()
SESSION_HOURS = 12.0
WORK = '/kaggle/working'
SRC = f'{{WORK}}/src'
LOG = f'{{WORK}}/fmadapt.log'
for rel, text in EMBED.items():
    path = os.path.join(SRC, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
VENV = '/tmp/venv311'            # outside /kaggle/working: a multi-GB venv must not become kernel output
VPY = f'{{VENV}}/bin/python'
ENV = {{**os.environ, 'PYTHONPATH': SRC, 'PYTHONUNBUFFERED': '1', 'PYTHONNOUSERSITE': '1', 'MPLBACKEND': 'Agg',
       'VIRTUAL_ENV': VENV, 'UV_CACHE_DIR': '/tmp/uv-cache',
       'PATH': f'{{VENV}}/bin' + os.pathsep + os.environ.get('PATH', '')}}
RESULT_PREFIXES = ('FMADAPT_', 'GLACIER_THROUGHPUT', 'GATE1:')


def result(line):
    """Print a result line and append it to the greppable log."""
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\\n')


def run(cmd, cwd=WORK, env=None, timeout=None, quiet=False):
    """Run cmd streaming its output; result lines go to the log. Returns (returncode, output text)."""
    print('$', ' '.join(map(str, cmd)), flush=True)
    t0, lines = time.time(), []
    proc = subprocess.Popen(list(map(str, cmd)), cwd=cwd, env=env or ENV, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip('\\n')
            lines.append(line)
            if line.startswith(RESULT_PREFIXES):
                result(line)
            elif not quiet:
                print(line, flush=True)
            if timeout and time.time() - t0 > timeout:
                proc.kill()
                lines.append(f'TIMEOUT after {{timeout}} s')
                break
        rc = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
    return rc, '\\n'.join(lines)


def hours_left():
    return SESSION_HOURS - (time.time() - T_START) / 3600


result(f'FMADAPT_KERNEL mode={mode} git={{GIT_COMMIT}} files={{len(EMBED)}}')'''


def cell_data():
    return f'''# locate the dataset by its manifest id (works for /kaggle/input/<slug>/ and nested mounts)
def find_dataset(dataset_id={DATASET!r}):
    hits = []
    for root, dirs, files in os.walk('/kaggle/input'):
        if root.count(os.sep) > 6:
            dirs[:] = []
            continue
        if 'manifest.json' in files:
            with open(os.path.join(root, 'manifest.json')) as f:
                if json.load(f).get('id') == dataset_id:
                    hits.append(root)
    assert len(hits) == 1, f'expected one {{dataset_id}} under /kaggle/input, found {{hits}}'
    return hits[0]


def find_input(suffix, exclude=()):
    """Paths under /kaggle/input ending with suffix (e.g. 'runs/ft/last.ckpt'), skipping the excluded roots."""
    out = []
    for root, _, files in os.walk('/kaggle/input'):
        if any(root.startswith(e) for e in exclude):
            continue
        for n in files:
            p = os.path.join(root, n)
            if p.endswith('/' + suffix):
                out.append(p)
    return sorted(out)


DATA = find_dataset()
with open(os.path.join(DATA, 'manifest.json')) as f:
    DATA_MANIFEST = json.load(f)
OFFICIAL_CKPT = os.path.join(DATA, 'ckpt', 'best.ckpt')
PANELS_DIR = os.path.join(DATA, 'panels')
result(f'FMADAPT_DATA root={{DATA}} msp_trainable={{DATA_MANIFEST["msp_trainable"]}} '
       f'msp_files={{len(DATA_MANIFEST["msp_files"])}} panels={{sorted(os.listdir(PANELS_DIR))}}')'''


def cell_install():
    return f'''# Python {VENV_PYTHON} venv (uv-managed CPython) with the pinned CUDA stack + patched ms-pred; the notebook
# process stays on the system python and only orchestrates
rc, out = run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', {UV!r}])
assert rc == 0, 'pip install uv failed'
UVX = [sys.executable, '-m', 'uv']
if os.path.exists(VENV):
    shutil.rmtree(VENV)
rc, out = run(UVX + ['venv', VENV, '--python', {VENV_PYTHON!r}, '--python-preference', 'only-managed'])
assert rc == 0, 'uv venv failed'
UVPIP = UVX + ['pip', 'install', '--python', VPY]
CONSTRAINTS = f'{{WORK}}/constraints.txt'
with open(CONSTRAINTS, 'w') as f:
    f.write({''.join(t + chr(10) for t in TORCH + DGL + PYG + PYPI)!r})
steps = [
    UVPIP + {list(TORCH)!r} + ['--index-url', {TORCH_INDEX!r}],
    UVPIP + ['-c', CONSTRAINTS, '--index-strategy', 'unsafe-best-match', '-f', {DGL_LINKS!r}] + {list(DGL)!r},
    UVPIP + ['-c', CONSTRAINTS, '--index-strategy', 'unsafe-best-match', '-f', {PYG_LINKS!r}] + {list(PYG)!r},
    UVPIP + ['-c', CONSTRAINTS] + {list(PYPI)!r} + [{PYGMTOOLS!r}],
]
for cmd in steps:
    rc, out = run(cmd)
    assert rc == 0, f'uv pip install failed ({{rc}}): {{cmd}}'
MSPRED = f'{{WORK}}/ms-pred'
if os.path.exists(MSPRED):
    shutil.rmtree(MSPRED)
shutil.copytree(os.path.join(DATA, 'ms-pred'), MSPRED)
patch = os.path.join(SRC, {PATCH!r})
rc, out = run(['git', 'apply', '--verbose', patch], cwd=MSPRED)
if rc != 0:
    rc, out = run(['patch', '-p1', '-i', patch], cwd=MSPRED)
assert rc == 0, 'ms-pred patch did not apply'
rc, out = run(UVPIP + ['--no-deps', '-e', MSPRED])
assert rc == 0, 'uv pip install -e ms-pred failed'
probe = (
    "import platform, torch, dgl, torch_scatter, torch_sparse, pytorch_lightning as pl, rdkit, numpy, pandas;"
    "print('FMADAPT_ENV status=imported python=%s torch=%s cuda=%s gpus=%s dev=%s dgl=%s scatter=%s sparse=%s pl=%s "
    "rdkit=%s numpy=%s pandas=%s' % (platform.python_version(), torch.__version__, torch.cuda.is_available(),"
    "torch.cuda.device_count(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"
    "dgl.__version__, torch_scatter.__version__, torch_sparse.__version__, pl.__version__, rdkit.__version__,"
    "numpy.__version__, pandas.__version__), flush=True);"
    "from ms_pred.glacier.joint_model import JointModel;"
    "import ms_pred.glacier.predict_smis_joint, fmadapt.score, fmadapt.gate;"
    "import ms_pred.glacier.train_joint as tj; assert hasattr(tj, 'load_init_weights'), 'patch not active';"
    "assert torch.cuda.is_available(), 'no CUDA device';"
    "print('FMADAPT_ENV status=ok', flush=True)"
)
rc, out = run([VPY, '-c', probe])
if rc != 0:
    tail = ' | '.join(out.splitlines()[-3:])
    result(f'FMADAPT_ENV status=fail rc={{rc}} python={{VPY}} err={{tail}}')
    raise RuntimeError('venv import check failed: ' + tail)
TRAIN_JOINT = os.path.join(MSPRED, 'src', 'ms_pred', 'glacier', 'train_joint.py')
MSG_ARGS = {list(MSG_ARGS)!r}


def shadow_dataset():
    """ms-pred reads data/spec_datasets/msp relative to its cwd: link the read-only dataset files into a writable
    shadow dir. Returns the split file name to use."""
    assert DATA_MANIFEST['msp_trainable'], 'dataset has no trainable msp/ (labels, split, magma_tree_with_inten)'
    shadow = os.path.join(MSPRED, 'data', 'spec_datasets', 'msp')
    if os.path.exists(shadow):
        shutil.rmtree(shadow)
    os.makedirs(os.path.dirname(shadow), exist_ok=True)
    os.symlink(os.path.join(DATA, 'msp'), shadow)
    return 'split.tsv'


def score(ckpt, run_dir, panels, limit_queries=None):
    cmd = [VPY, '-m', 'fmadapt.score', '--ckpt', ckpt, '--run', run_dir, '--panels-dir', PANELS_DIR,
           '--swap', '--device', 'cuda:0', '--workers', '2', '--batch-size', '32']
    for p in panels:
        cmd += ['--panel', p]
    if limit_queries:
        cmd += ['--limit-queries', str(limit_queries)]
    t0 = time.time()
    rc, _ = run(cmd)
    result(f'FMADAPT_SCORE_DONE run={{run_dir}} rc={{rc}} seconds={{time.time() - t0:.0f}}')
    return rc


def find_base():
    """A runs/base directory holding np_b scores: this session's, else one from an attached kernel output."""
    own = f'{{WORK}}/runs/base'
    if os.path.exists(os.path.join(own, 'np_b.scores.parquet')):
        return own
    hits = [os.path.dirname(p) for p in find_input('runs/base/np_b.scores.parquet', exclude=(DATA,))]
    return hits[0] if hits else None


def gate(base_dir, ft_run, out=None):
    """tools/gate1.py base vs ft (rc 0 PASS, 1 FAIL, other: the tool failed)."""
    cmd = [VPY, os.path.join(SRC, 'tools', 'gate1.py'), '--base', base_dir, '--ft', ft_run, '--panels-dir', PANELS_DIR]
    rc, _ = run(cmd + (['--out', out] if out else []))
    result(f'FMADAPT_GATE1 rc={{rc}} base={{base_dir}} ft={{ft_run}} out={{out or ft_run}}')
    return rc'''


def cell_smoke(panels, limit_queries):
    return f'''# smoke: official checkpoint scores (+ swap) into runs/base, then a Gate 1 self-check (base vs base)
PANELS = {list(panels)!r}
LIMIT_QUERIES = {limit_queries!r}
BASE = f'{{WORK}}/runs/base'
rc = score(OFFICIAL_CKPT, BASE, PANELS, LIMIT_QUERIES)
assert rc == 0, 'base scoring failed'
if {{'np_b', 'holdout_b'}} <= set(PANELS):
    rc = gate(BASE, BASE, out=f'{{WORK}}/runs/gate1_selfcheck')
    result(f'FMADAPT_GATE1_SELFCHECK ran={{rc in (0, 1)}} rc={{rc}} (base vs base: FAIL on c1 is expected)')'''


def cell_train(cfg):
    return f'''# train: fine-tune GLACIER fp32 (init from the official checkpoint or resume), score with best.ckpt, Gate 1
CFG = json.loads({json.dumps(cfg)!r})
RUN = f'{{WORK}}/runs/ft'
os.makedirs(RUN, exist_ok=True)
split_name = shadow_dataset()
args = [*MSG_ARGS, '--gpu', '--split-name', split_name, '--save-dir', RUN, '--num-workers', '4',
        '--strategy', 'ddp' if CFG['gpus'] > 1 else 'auto', '--precision', '32',
        '--batch-size', str(CFG['batch_size']), '--learning-rate', str(CFG['lr']), '--warmup', str(CFG['warmup']),
        '--max-epochs', str(CFG['max_epochs']), '--max-hours', str(CFG['max_hours']),
        '--val-check-interval', str(CFG['val_check_interval']), *CFG['extra'].split()]
resume = None
if CFG['resume_from']:
    hits = find_input('runs/ft/last.ckpt', exclude=(DATA,))
    assert hits, 'resume requested but no runs/ft/last.ckpt under /kaggle/input'
    resume = hits[0]
    prev_best = os.path.join(os.path.dirname(resume), 'best.ckpt')
    if os.path.exists(prev_best):
        shutil.copy2(prev_best, os.path.join(RUN, 'best.ckpt'))
    args += ['--resume-checkpoint', resume]
else:
    args += ['--init-checkpoint', OFFICIAL_CKPT]
gpus = ','.join(str(i) for i in range(CFG['gpus']))
t0 = time.time()
rc, out = run([VPY, TRAIN_JOINT, *args], cwd=MSPRED, env=dict(ENV, CUDA_VISIBLE_DEVICES=gpus))
best_ok, last_ok = (os.path.exists(os.path.join(RUN, n)) for n in ('best.ckpt', 'last.ckpt'))
result(f'FMADAPT_TRAIN rc={{rc}} hours={{(time.time() - t0) / 3600:.2f}} resume={{resume}} best={{best_ok}} '
       f'last={{last_ok}}')
ckpt = next((p for p in (os.path.join(RUN, 'best.ckpt'), os.path.join(RUN, 'last.ckpt')) if os.path.exists(p)), None)
assert ckpt, 'training left no checkpoint'
result(f'FMADAPT_SCORE_CKPT {{ckpt}}')
score(ckpt, RUN, CFG['panels'])
base = find_base()
if base is None and hours_left() > CFG['base_score_hours']:
    result(f'FMADAPT_BASE no attached runs/base; scoring the official checkpoint ({{hours_left():.1f}} h left)')
    score(OFFICIAL_CKPT, f'{{WORK}}/runs/base', CFG['panels'])
    base = find_base()
if base is None:
    result('FMADAPT_GATE1 skipped (no runs/base scores attached and no time to score the base)')
else:
    gate(base, RUN)'''


def cell_score(cfg):
    return f'''# score: a checkpoint (official -> runs/base, or an attached kernel's runs/ft ckpt -> runs/scores), Gate 1
CFG = json.loads({json.dumps(cfg)!r})
if CFG['ckpt_from']:
    hits = find_input('runs/ft/' + CFG['ckpt_name'], exclude=(DATA,))
    assert hits, f"no runs/ft/{{CFG['ckpt_name']}} under /kaggle/input"
    ckpt, run_dir = hits[0], f'{{WORK}}/runs/scores'
else:
    ckpt, run_dir = OFFICIAL_CKPT, f'{{WORK}}/runs/base'
result(f'FMADAPT_SCORE_CKPT {{ckpt}}')
score(ckpt, run_dir, CFG['panels'], CFG['limit_queries'])
if CFG['ckpt_from']:
    base = find_base()
    if base is None:
        result('FMADAPT_GATE1 skipped (no runs/base scores attached)')
    else:
        gate(base, run_dir)'''


def cell_summary():
    return '''# summary: every result line of this session
if os.path.exists(LOG):
    with open(LOG) as f:
        print(f.read())
else:
    print('no log')
for root, _, files in os.walk(f'{WORK}/runs'):
    for n in sorted(files):
        if n.endswith(('.json', '.md')):
            print('---', os.path.join(root, n))
            with open(os.path.join(root, n)) as f:
                print(f.read()[:4000])'''


def notebook(mode, mode_cell):
    cells = [code_cell(cell_setup(embedded_sources(), git_commit(), mode), 'setup'),
             code_cell(cell_data(), 'data'), code_cell(cell_install(), 'install'),
             code_cell(mode_cell, mode), code_cell(cell_summary(), 'summary')]
    kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    return {'cells': cells, 'metadata': {'kernelspec': kernelspec, 'language_info': {'name': 'python'}},
            'nbformat': 4, 'nbformat_minor': 5}


def metadata(slug, kernel_sources=()):
    return {'id': f'{USER}/{slug}', 'title': slug, 'code_file': 'notebook.ipynb', 'language': 'python',
            'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True, 'enable_tpu': False,
            'enable_internet': True, 'machine_shape': 'NvidiaTeslaT4', 'dataset_sources': [DATASET],
            'competition_sources': [], 'kernel_sources': [k if '/' in k else f'{USER}/{k}' for k in kernel_sources],
            'model_sources': []}


def write_kernel(out, nb, meta):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'notebook.ipynb'), 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    with open(os.path.join(out, 'kernel-metadata.json'), 'w') as f:
        json.dump(meta, f, indent=1)


def _csv(text, cast=str):
    return [cast(x) for x in text.split(',') if x]


def build(args):
    """(out dir, notebook, metadata) for parsed CLI args."""
    panels = _csv(args.panels)
    unknown = sorted(set(panels) - set(PANELS))
    if unknown:
        raise SystemExit(f'build_kaggle: unknown panels {unknown}')
    slug = args.slug or f'casmi26-fmadapt-{args.mode}'
    sources = []
    if args.mode == 'smoke':
        cell = cell_smoke(panels, args.limit_queries)
    elif args.mode == 'train':
        cfg = {'lr': args.lr, 'batch_size': args.batch_size, 'max_hours': args.max_hours, 'max_epochs': args.max_epochs,
               'warmup': args.warmup, 'val_check_interval': args.val_check_interval, 'gpus': args.gpus,
               'extra': args.extra, 'resume_from': args.resume_from, 'base_score_hours': args.base_score_hours,
               'panels': panels}
        cell = cell_train(cfg)
        base_from = DEFAULT_BASE_FROM if args.base_from is None else args.base_from
        sources = [s for s in (args.resume_from, base_from) if s]
    else:
        cfg = {'ckpt_from': args.ckpt_from, 'ckpt_name': args.ckpt_name, 'panels': panels,
               'limit_queries': args.limit_queries}
        cell = cell_score(cfg)
        sources = [s for s in (args.ckpt_from, args.base_from) if s]
    out = args.out or os.path.join(SOLUTION, 'kaggle', slug)
    return out, notebook(args.mode, cell), metadata(slug, list(dict.fromkeys(sources)))


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('mode', choices=('smoke', 'train', 'score'))
    ap.add_argument('--slug')
    ap.add_argument('--out')
    ap.add_argument('--panels', default=','.join(PANELS))
    ap.add_argument('--limit-queries', type=int)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--batch-size', type=int, default=8, help='train: batch size per GPU')
    ap.add_argument('--max-hours', type=float, default=10.5)
    ap.add_argument('--max-epochs', type=int, default=20)
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--val-check-interval', type=float, default=3500,
                    help='train: validate + write last.ckpt every N steps (>1) or fraction of an epoch (<=1)')
    ap.add_argument('--base-score-hours', type=float, default=1.5,
                    help='train: score the base in-kernel only if this much session time is left')
    ap.add_argument('--gpus', type=int, default=2, choices=(1, 2))
    ap.add_argument('--extra', default='', help='extra train_joint.py arguments, appended verbatim')
    ap.add_argument('--resume-from', help='kernel slug whose output has runs/ft/last.ckpt')
    ap.add_argument('--base-from', help=f'kernel slug whose output has runs/base for Gate 1 (train default '
                                        f'{DEFAULT_BASE_FROM}; pass "" to attach none)')
    ap.add_argument('--ckpt-from', help='score mode: kernel slug whose output has runs/ft/<ckpt-name>')
    ap.add_argument('--ckpt-name', default='best.ckpt')
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    if args.mode == 'train' and args.max_hours > 10.5:
        print(f'WARNING: --max-hours {args.max_hours} leaves under 1.5 h of the 12 h session for install + scoring')
    out, nb, meta = build(args)
    write_kernel(out, nb, meta)
    print(f'wrote {out}/notebook.ipynb ({len(nb["cells"])} cells) + kernel-metadata.json (id {meta["id"]}, private, '
          f'T4, internet on, kernel_sources {meta["kernel_sources"]})')
    print(f'push: kaggle kernels push -p {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
