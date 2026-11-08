"""Write the private code dataset, the CPU prepare kernel and the private T4 kernels that retrain the neural spectrum scorer (r0b #3) and its 80-epoch variant with sanpier's published train.py.

Recipe decision, time budgets and quota: README.md next to this file (written before any run). In short:
  prep   CPU kernel: sanpier's prepare.py (one recorded alias patch, PREP_SUBS) on train.parquet with the published split
         seed 20261023, RDKit 2026.03.3 from metric/rdkit-2026-3-3-wheel. Checks: data_audit identity counts, the content
         digest of the published molecules.parquet (key, split), spectra within SPECTRA_TOL (exact match reported). Output: /kaggle/working/scorer_prep/
         (work/ = the trainer's cache, run.json with sha256 of every file, PREPARE.md).
  s16    T4: train.run(cfg) unchanged, published config with training seed 20261108 (16 x 500, patience 4, 3 h + 3 h).
  s80    T4: the same with epochs 80 and budgets 5 h + 6 h, seed 20261023 (alexchilton/casmi26-scorer-train-v80 recipe).
  smoke  T4: the s80 config for 2 epochs x 150 steps (300 steps), to measure the epoch and validation time.
Every training kernel mounts only the competition (train.parquet, sha256 checked against the prep run), the code dataset
and the prep kernel's output (sha256 of every cache file checked); a second session (--resume_from) also mounts the first
session's output and runs only the refit stage. Output: /kaggle/working/<dataset>/<bundle>/ (final_model.pt,
best_validation_model.pt, model.py, features.py, config.json, config_used.json, histories, TRAINING.md, run.json),
<dataset>/dataset-metadata.json (private), <dataset>/code/kernel.py and /kaggle/working/resume/.

    python solutions/fusion-v4n/kaggle_jobs/scorer/build_job.py [--out data/r0/scorer/jobs] [--nets s16,s80] [--smoke]
                                                               [--resume_from <user>/<first kernel>]
Pushes nothing. Local check without Kaggle: CASMI_JOB_DRY=1 CASMI_JOB_INPUT=<mock /kaggle/input> CASMI_JOB_WORKING=<dir>
CASMI_JOB_TMP=<dir> python <kernel>.py (the prep kernel records its checks instead of failing on them; a training kernel
trains 2 x 5 steps on the CPU).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(SOL))
USER = 'ilkeryasin8'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
SANPIER = 'sanpier/casmi-spectrum-model-v1'
WHEEL = 'metric/rdkit-2026-3-3-wheel'
RDKIT = '2026.03.3'
CODE_SLUG = 'casmi26-r0-scorer-train-code'
SAN_SRC = os.path.join(REPO, 'data', 'input', 'datasets', 'sanpier', 'casmi-spectrum-model-v1', 'casmi_spectrum_model_v1')
SAN_DIR = 'sanpier-casmi-spectrum-model-v1'
# sanpier's files copied byte for byte into the code dataset (sha256 = the author's own sha256.json); no weight, no data
SAN_FILES = {
    'train.py': '6204c62462be4f686fa2e1d46d7d42b994c0087ee8e51fc84208e299d72081d2',
    'prepare.py': '3cd819e73715e657e9b1d280ffc1a8de3210b106431f52d1756ce813b86d223b',
    'features.py': 'a97ad9b3ab3711517864d56e497e1672cb29bb05683c72b52db9f9b0a17b1455',
    'model.py': '2547418857386d1c2513fd1ab6c70961e6a96e73d9d495bbfe3052197e69dc39',
    'inference.py': 'c43086b2150ab912f812ec152676422d592fae2b2b835458aabcfe32591fa04a',
    'runtime_test.py': 'a9f0c849913e25e7f1de73b26ea4505df70a754c36a9446e367280b2cad05667',
    'config.json': '563fb2a2a81ca48ea094f9ab78c157a48a6e9a5503e85e6ce8f0fb3615c1cc03',
    'README.txt': '77aeeb5d1a08d6269c8c8454053e665ff5eee5eb74fac4939838c0f2fdd7397f',
    'environment.json': '26f6d15fe5f7399e2e30313dc2d320a83d0dda1c5bf5561eae467f27e9b715f2',
    'data_audit.json': 'b6cbfbfd3d936066ad53b6846f09433827b4180718e99ccb2f352ae568624fed',
    'training_history.json': '04910f1028a01d505253d4f713c043e84dc37ed91127fcde7f5b51403c96b702',
    'refit_history.json': '7801237d850a9e28f030e6c9cb205c2567fb61fa41a166fdfac5a21fc4988ca8',
    'training_result.json': 'b1ec8850960aa1d439f72a73f432b5daedfee5764509885db91b56e53496f92e',
    'sha256.json': '99b2a7ef0e39cb4fb1bd3104f340b51255cb830640c8a9c00595920be7b05eb1',
}
# public weights (not copied; the acceptance kernel mounts sanpier's dataset and checks them)
PUBLIC_WEIGHTS = {'final_model.pt': '44436b2daec64373e66f9120dd2389c24fc83dd9430ebeeac18e3cb49dcb9642',
                  'best_validation_model.pt': '969d13443fcf168eae1e00e56a8e0ae87dcb16f337cb6dbac959e7cd218f089c'}
# the one patch: train.parquet carries only normalized_smiles, the published ALIASES do not list it (dataset card; the same
# substitution as alexchilton/casmi26-scorer-train-v80)
PREP_SUBS = [("'smiles':['smiles','canonical_smiles']", "'smiles':['smiles','canonical_smiles','normalized_smiles']")]
PREPARE_SHA_AFTER = '18dfddd5eed90fd41c4b5ccd962fbaf67581f1c9e720d9f714b7330b970249e3'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'   # train.parquet named in data_audit.json
SPLIT_SEED = 20261023
# content digests of sanpier's published run (frame_digest / candidates_digest below); the prep and train kernels compare
MOL_DIGEST = 'dbeedbee89d8ad8b316031e023b8f7d2208b2ea6f8ed5b0c9e83c7d4d168ed49'        # molecules.parquet key, split
MOL_SMI_DIGEST = 'bd59f2953e71a4637c8892cc6a3b63612b0d23adbb680df2444d38693e0e5de2'    # key, smiles, formula (report only)
SPEC_DIGEST = 'a16d0adf1effc4b27940a4736464dc3e5e14d3ebf05b3643d2d642002e1fb740'       # spectrum_split_manifest key, split
VALCAND_DIGEST = 'bcdf4a7c2973fd2109f3bffd8095c93b4f5f0d45cfbc8cbfc399c005bede6ac1'    # validation_candidates.npz
SPECTRA_TOL = 10           # spectra kept by the dedup may differ by a few with the numpy version (see PREP_BODY)
AUDIT = dict(spectra=2430327, molecules=273833, competition_identities=273833, validation_identities=27383,
             rejected={'duplicate_model_input': 10242, 'too_few_peaks': 99039}, input_rows=2539608)
SESSION_H = 12.0
HARD_CAP_H = 11.5          # wall hours from kernel start after which the trainer is killed (checkpoints of every epoch are kept)
PREP = dict(kernel='casmi26-r0-scorer-prep', folder='scorer_prep')
NETS = {
    's16': dict(cfg=dict(seed=20261108, epochs=16, holdout_hours=3.0, refit_hours=3.0), bundle='casmi_spectrum_model_r0',
                dataset='casmi26-r0-scorer', kernel='casmi26-r0-scorer-train-s16',
                recipe='sanpier config.json verbatim except the training seed',
                replaces='sanpier/casmi-spectrum-model-v1 casmi_spectrum_model_v1/final_model.pt (r0b #3)'),
    's80': dict(cfg=dict(seed=20261023, epochs=80, holdout_hours=5.0, refit_hours=6.0), bundle='casmi_spectrum_model_r0_s80',
                dataset='casmi26-r0-scorer-s80', kernel='casmi26-r0-scorer-train-s80',
                recipe='alexchilton/casmi26-scorer-train-v80: sanpier config.json except epochs 80, holdout_hours 5, refit_hours 6',
                replaces='the second scorer of the public 0.480 chain (bgunshui, deleted kernel output; audit row #4)'),
}
SMOKE = dict(kernel='casmi26-r0-scorer-smoke', steps=300, base='s80', dataset='casmi26-r0-scorer-smoke', bundle='smoke_bundle')


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()


def frame_digest(df, cols):
    """sha256 of json {column: values as str} (parquet bytes depend on the pyarrow version, the content does not)."""
    return sha256_bytes(json.dumps({c: df[c].astype(str).tolist() for c in cols}).encode())


def candidates_digest(npz):
    """sha256 over (key, int64 candidate ids) of a validation_candidates.npz in numeric key order."""
    import numpy as np
    h = hashlib.sha256()
    for k in sorted(npz.files, key=int):
        h.update(k.encode()); h.update(np.ascontiguousarray(npz[k]).astype('<i8').tobytes())
    return h.hexdigest()


def prepare_patch(src_text):
    """The patched prepare.py: each substitution must match exactly once."""
    out = src_text
    for old, new in PREP_SUBS:
        assert out.count(old) == 1, f'prepare.py patch anchor not unique: {old!r}'
        out = out.replace(old, new)
    return out


def net_cfg(published, key, smoke=False):
    """The training config of a net: the published config.json with the net's overrides (paths are set in the kernel)."""
    base = NETS[SMOKE['base'] if smoke else key]
    cfg = dict(published, **base['cfg'])
    if smoke:
        cfg.update(epochs=2, steps_per_epoch=SMOKE['steps'] // 2, holdout_hours=0.5, refit_hours=0.5)
    return cfg


def builder_commit():
    try:
        c = subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', REPO, 'status', '--porcelain', '--', HERE], capture_output=True, text=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        c, dirty = None, None
    return dict(commit=c, dirty=dirty, script='solutions/fusion-v4n/kaggle_jobs/scorer/build_job.py')


def published_config():
    p = os.path.join(SAN_SRC, 'config.json')
    assert sha256(p) == SAN_FILES['config.json'], 'local sanpier config.json differs from the published one'
    return json.load(open(p))


def write_code_dataset(out, user):
    d = os.path.join(out, CODE_SLUG)
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(os.path.join(d, SAN_DIR))
    for f, want in SAN_FILES.items():
        src = os.path.join(SAN_SRC, f)
        assert sha256(src) == want, f'local sanpier {f} differs from the published sha256'
        shutil.copy(src, os.path.join(d, SAN_DIR, f))
    files = {}
    for dp, _, fns in os.walk(d):
        for f in sorted(fns):
            p = os.path.join(dp, f)
            files[os.path.relpath(p, d)] = dict(sha256=sha256(p), size=os.path.getsize(p))
    src = dict(files=files, sources={SAN_DIR: dict(
        dataset=SANPIER, licence='Apache-2.0 (dataset card: checkpoints, author-created training scripts, configurations)',
        local_copy='data/input/datasets/sanpier/casmi-spectrum-model-v1 (downloaded 2026-11-08)',
        not_copied=sorted(PUBLIC_WEIGHTS) + ['last_validation_model.pt', 'molecules.parquet', 'spectrum_split_manifest.parquet',
                                              'validation_candidates.npz', 'validation_predictions.csv'])},
        patch=dict(file=f'{SAN_DIR}/prepare.py', subs=PREP_SUBS, sha256_before=SAN_FILES['prepare.py'], sha256_after=PREPARE_SHA_AFTER,
                   applied='in the kernel, to a staged copy; the file in this dataset is the published one'))
    json.dump(src, open(os.path.join(d, 'SOURCES.json'), 'w'), indent=1)
    json.dump(dict(title=CODE_SLUG, id=f'{user}/{CODE_SLUG}', isPrivate=True, licenses=[dict(name='other')],
                   subtitle='sanpier spectrum scorer training code, byte copies, no weight (R0b)',
                   description='Byte copies of the code, config and run records of sanpier/casmi-spectrum-model-v1 (Apache-2.0), '
                               'without any checkpoint or data file. sha256 of every file in SOURCES.json. Used by the r0b '
                               'scorer retraining kernels.'),
              open(os.path.join(d, 'dataset-metadata.json'), 'w'), indent=1)
    return d, files


COMMON = r'''
import glob, hashlib, json, os, shutil, subprocess, sys, threading, time
T0 = time.time()
INPUT = os.environ.get('CASMI_JOB_INPUT', '/kaggle/input'); W = os.environ.get('CASMI_JOB_WORKING', '/kaggle/working')
TMP = os.environ.get('CASMI_JOB_TMP', '/kaggle/tmp/scorer')
DRY = os.environ.get('CASMI_JOB_DRY') == '1'


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()


def frame_digest(df, cols):
    return hashlib.sha256(json.dumps({c: df[c].astype(str).tolist() for c in cols}).encode()).hexdigest()


def find(pattern):
    hits = sorted(glob.glob(f'{INPUT}/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


# ---- mounts: nothing but the inputs this kernel declares
for p in glob.glob(f'{INPUT}/**/*', recursive=True):
    if os.path.isfile(p):
        rel = os.path.relpath(p, INPUT)
        assert any(k in rel.split(os.sep) for k in ALLOWED_MOUNTS), f'unexpected input {rel}'
_hits = glob.glob(f'{INPUT}/**/{CODE_SLUG}/SOURCES.json', recursive=True)
CODE = os.path.dirname(sorted(_hits, key=len)[0]) if _hits else os.path.dirname(find('SOURCES.json'))
for rel, want in CODE_FILES.items():
    got = sha256(os.path.join(CODE, rel))
    assert got == want['sha256'], f'code file {rel}: {got} != {want["sha256"]}'
log('code dataset', CODE, 'verified', len(CODE_FILES), 'files')
# ---- the kit, staged: sanpier's files unchanged, prepare.py with the recorded alias patch
KIT = os.path.join(TMP, 'kit'); shutil.rmtree(KIT, ignore_errors=True); shutil.copytree(os.path.join(CODE, SAN_DIR), KIT)
_src = open(os.path.join(KIT, 'prepare.py')).read()
for old, new in PREP_SUBS:
    assert _src.count(old) == 1, old
    _src = _src.replace(old, new)
open(os.path.join(KIT, 'prepare.py'), 'w').write(_src)
assert sha256(os.path.join(KIT, 'prepare.py')) == PREPARE_SHA_AFTER, 'patched prepare.py differs from the recorded patch'
PUBLISHED_CFG = json.load(open(os.path.join(KIT, 'config.json')))
'''

PREP_BODY = r'''
# ---- RDKit 2026.03.3 (the metric pin; the identities are tautomer-canonical InChIKey14)
_probe = subprocess.run([sys.executable, '-c', 'import rdkit; print(rdkit.__version__)'], capture_output=True, text=True)
have = _probe.stdout.strip() if _probe.returncode == 0 else None      # probed out of process: a loaded rdkit cannot be swapped
if have != RDKIT:
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    whl = [w for w in glob.glob(f'{INPUT}/**/rdkit-*.whl', recursive=True) if tag in w]
    log('rdkit', have, '-> wheel', whl)
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--force-reinstall', whl[0]],
                       capture_output=True, text=True)
    print(r.stdout[-500:], r.stderr[-500:])
    import importlib
    importlib.invalidate_caches()
import rdkit
log('rdkit', rdkit.__version__)
assert rdkit.__version__ == RDKIT, 'the identities are built with RDKit 2026.03.3 (the metric pin)'
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')          # tautomer / kekulize warnings only; no effect on the results
import pandas as pd
TRAIN = find('train.parquet'); train_sha = sha256(TRAIN)
log('train.parquet', TRAIN, train_sha)
assert train_sha == TRAIN_SHA or DRY, 'train.parquet differs from the file sanpier trained on'
OUT = os.path.join(W, PREP['folder']); WORK = os.path.join(OUT, 'work')
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
cfg = dict(PUBLISHED_CFG, seed=SPLIT_SEED, train_path=TRAIN, work=WORK, output=None, external_paths=[])
sys.path.insert(0, KIT)
import prepare, features
assert os.path.dirname(os.path.abspath(prepare.__file__)) == KIT and os.path.dirname(os.path.abspath(features.__file__)) == KIT
t = time.time()
report = prepare.prepare(cfg)
prep_s = time.time() - t
log('prepare.prepare %.0f s' % prep_s)
mol = pd.read_parquet(os.path.join(WORK, 'molecules.parquet')); spec = pd.read_parquet(os.path.join(WORK, 'spectra.parquet'))
src0 = report['sources'][0]
got_audit = dict(spectra=report['spectra'], molecules=report['molecules'], competition_identities=report['competition_identities'],
                 validation_identities=report['validation_identities'], rejected=report['rejected'], input_rows=src0['input_rows'])
checks = dict(
    audit_identities=all(got_audit[k] == AUDIT[k] for k in ('molecules', 'competition_identities', 'validation_identities', 'input_rows'))
                     and got_audit['rejected'].get('too_few_peaks') == AUDIT['rejected']['too_few_peaks'],
    audit_spectra_within=abs(got_audit['spectra'] - AUDIT['spectra']) <= SPECTRA_TOL,
    audit_exact=got_audit == AUDIT,
    molecules_key_split=frame_digest(mol, ['key', 'split']) == MOL_DIGEST,
    spectra_key_split=frame_digest(spec, ['key', 'split']) == SPEC_DIGEST,
    molecules_key_smiles_formula=frame_digest(mol, ['key', 'smiles', 'formula']) == MOL_SMI_DIGEST)
# required: the identities, their split and the spectrum count up to SPECTRA_TOL. The dedup of prepare.py hashes float16 peak and
# float32 metadata bytes, so a numpy other than the author's 2.0.2 can keep or drop a near-duplicate spectrum (this Mac, numpy
# 2.5.4: 2,430,328 spectra, duplicate_model_input 10,241, identities and split identical); exact equality is reported.
required = ['audit_identities', 'audit_spectra_within', 'molecules_key_split']
ok = all(checks[k] for k in required)
log('checks against the published run', checks)
files = {f: dict(sha256=sha256(os.path.join(WORK, f)), size=os.path.getsize(os.path.join(WORK, f))) for f in sorted(os.listdir(WORK))}
status = 'complete' if ok else 'MISMATCH with the published run: ' + ','.join(k for k in required if not checks[k])
rec = dict(status=status, dry=DRY, checks=checks, required_checks=required, split_seed=SPLIT_SEED, cfg=cfg, report=report,
           train_parquet=dict(path=TRAIN, sha256=train_sha), files=files, rdkit=rdkit.__version__, python=sys.version.split()[0],
           pandas=pd.__version__, prepare_seconds=prep_s, job_hours=(time.time() - T0) / 3600, code_files=CODE_FILES,
           prepare_patch=dict(subs=PREP_SUBS, sha256_before=CODE_FILES[f'{SAN_DIR}/prepare.py']['sha256'], sha256_after=PREPARE_SHA_AFTER),
           builder=BUILDER, cpu_count=os.cpu_count())
json.dump(rec, open(os.path.join(OUT, 'run.json'), 'w'), indent=1)
md = f"""# scorer_prep: sanpier's prepare.py on train.parquet (r0b scorer cache)

Status: **{status}**. Split seed {SPLIT_SEED} (published). RDKit {rdkit.__version__}, python {sys.version.split()[0]}.
prepare.prepare: {prep_s / 3600:.2f} h; job {(time.time() - T0) / 3600:.2f} h. train.parquet sha256 `{train_sha}`.
Code: sanpier/casmi-spectrum-model-v1 byte copies; prepare.py patched with {PREP_SUBS!r}
(sha256 {CODE_FILES[f'{SAN_DIR}/prepare.py']['sha256']} -> {PREPARE_SHA_AFTER}). No external paths, no test file.
Generated by solutions/fusion-v4n/kaggle_jobs/scorer/build_job.py at commit {BUILDER['commit']}.

## Checks against the published run
{json.dumps(checks, indent=1)}

## Report
{json.dumps(report, indent=1)}

## Files (work/)
{json.dumps(files, indent=1)}
"""
open(os.path.join(OUT, 'PREPARE.md'), 'w').write(md)
os.makedirs(os.path.join(OUT, 'code'))
shutil.copy(os.path.abspath(__file__) if '__file__' in globals() else sys.argv[0], os.path.join(OUT, 'code', 'kernel.py'))
shutil.rmtree(KIT, ignore_errors=True)
log('done', status)
if not ok and not DRY:
    raise SystemExit(status)
'''

RUNNER = r'''
"""Runs sanpier's train.py unchanged: mode full = train.run(cfg); mode refit = the refit stage train.run would run next."""
import json, os, sys, time
from pathlib import Path
kit, cfg_path, mode = sys.argv[1:4]
sys.path.insert(0, kit)
import torch, train
assert os.path.dirname(os.path.abspath(train.__file__)) == kit
cfg = json.load(open(cfg_path))
if mode == 'full':
    result = train.run(cfg)
else:
    root = Path(cfg['output']); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if cfg['require_gpu'] and device.type != 'cuda':
        raise RuntimeError('Enable a Kaggle GPU accelerator before training')
    torch.set_num_threads(min(4, os.cpu_count() or 1)); data = train.Data(cfg)
    result = json.load(open(root / 'holdout_result.json'))
    assert (root / 'best_validation_model.pt').exists()
    result['refit'] = train.train_stage(data, cfg, root, device, refit=True, epochs=result['best_epoch'],
                                        deadline=time.monotonic() + cfg['refit_hours'] * 3600)
    if not (root / 'final_model.pt').exists():
        import shutil; shutil.copy2(root / 'best_validation_model.pt', root / 'final_model.pt')
        result['final_model_training'] = 'holdout training only (no successful full refit)'
    else:
        result['final_model_training'] = 'full data, including former validation identities; DO NOT evaluate this model on that holdout'
    (root / 'training_result.json').write_text(json.dumps(result, indent=2))
print('RUNNER_RESULT', json.dumps(result), flush=True)
'''

TRAIN_BODY = r'''
import torch
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
log('torch', torch.__version__, 'gpu', gpu)
assert gpu is not None or DRY, 'no CUDA device: attach a T4'
# ---- inputs: the prep kernel's cache (sha256 of every file against its run.json) and train.parquet
PREPD = os.path.dirname(find(f"{PREP['folder']}/run.json"))
prep_run = json.load(open(os.path.join(PREPD, 'run.json')))
assert prep_run['status'] == 'complete' or (DRY and prep_run.get('dry')), f"prep run status {prep_run['status']}"
TRAIN = find('train.parquet'); train_sha = sha256(TRAIN)
assert train_sha == prep_run['train_parquet']['sha256'], 'train.parquet differs from the one the cache was prepared from'
assert train_sha == TRAIN_SHA or DRY
WORK = os.path.join(TMP, 'work'); shutil.rmtree(WORK, ignore_errors=True); os.makedirs(WORK)
inputs = {'train.parquet': dict(path=TRAIN, sha256=train_sha)}
for f, want in prep_run['files'].items():
    got = sha256(os.path.join(PREPD, 'work', f)); assert got == want['sha256'], f'prepared cache {f}: {got} != {want["sha256"]}'
    shutil.copy(os.path.join(PREPD, 'work', f), os.path.join(WORK, f)); inputs[f'scorer_prep/work/{f}'] = dict(sha256=got, size=want['size'])
log('prepared cache verified and copied', sorted(prep_run['files']), '%.0f s' % (time.time() - T0))
OUT = os.path.join(W, NET['dataset']); BUNDLE = os.path.join(OUT, NET['bundle']); RES = os.path.join(W, 'resume')
for d in (OUT, RES):
    shutil.rmtree(d, ignore_errors=True)
os.makedirs(BUNDLE); os.makedirs(RES)
cfg = dict(PUBLISHED_CFG, **NET_CFG)
cfg.update(train_path=TRAIN, work=WORK, output=BUNDLE, external_paths=[])
if DRY:
    cfg.update(require_gpu=False, epochs=2, steps_per_epoch=5, max_validation_molecules=50)
mode = 'full'
if RESUME_FROM:
    # second session: the holdout stage of the first one, then only the refit stage
    R1 = os.path.dirname(find('resume/training_history.json'))
    for f in RESUME_FILES:
        if os.path.exists(os.path.join(R1, f)):
            shutil.copy(os.path.join(R1, f), os.path.join(BUNDLE, f)); inputs[f'resume/{f}'] = dict(sha256=sha256(os.path.join(R1, f)))
    mode = 'refit'
json.dump(cfg, open(os.path.join(TMP, 'cfg.json'), 'w'), indent=2)
open(os.path.join(TMP, 'runner.py'), 'w').write(RUNNER)
env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONHASHSEED=str(cfg['seed']))


def run(cmd, logf, cap_s):
    log('run:', ' '.join(cmd))
    lines = []; killed = [False]
    pr = subprocess.Popen(cmd, cwd=TMP, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)

    def _kill():
        killed[0] = True; pr.kill()
    timer = threading.Timer(cap_s, _kill); timer.start()
    with open(logf, 'a') as lf:
        for line in pr.stdout:
            sys.stdout.write(line); lines.append((time.time() - T0, line.rstrip('\n'))); lf.write(line); lf.flush()
    rc = pr.wait(); timer.cancel()
    return rc, lines, killed[0]


cap = HARD_CAP_H * 3600 - (time.time() - T0)
if SMOKE_STEPS:
    cap = 3600
cmd = [sys.executable, '-u', os.path.join(TMP, 'runner.py'), KIT, os.path.join(TMP, 'cfg.json'), mode]
t_train = time.time()
rc, lines, killed = run(cmd, os.path.join(BUNDLE, 'train.log'), cap)
train_h = (time.time() - t_train) / 3600
log('trainer exit', rc, 'KILLED by the hard cap' if killed else '', f'{train_h:.2f} h')


def jl(name):
    p = os.path.join(BUNDLE, name)
    return json.load(open(p)) if os.path.exists(p) else None


hist = jl('training_history.json') or []; refit = jl('refit_history.json') or []
result = jl('training_result.json')
# the holdout stage's result as train.train_stage returns it (best = first strict maximum), for a refit-only second session
if hist and not RESUME_FROM:
    best_i = max(range(len(hist)), key=lambda i: (hist[i]['diagnostic_mrr25'], -i))
    hres = dict(best_epoch=hist[best_i]['epoch'], best_diagnostic_mrr25=hist[best_i]['diagnostic_mrr25'], completed_epochs=len(hist),
                time_budget_exhausted=bool(hist[-1].get('partial_epoch')), source='reconstructed from training_history.json')
    if result:
        hres = {k: v for k, v in result.items() if k not in ('refit', 'final_model_training')}
    json.dump(hres, open(os.path.join(BUNDLE, 'holdout_result.json'), 'w'), indent=2)
for f in RESUME_FILES:
    if os.path.exists(os.path.join(BUNDLE, f)):
        shutil.copy(os.path.join(BUNDLE, f), os.path.join(RES, f))
if os.path.exists(os.path.join(BUNDLE, 'last_validation_model.pt')):
    os.remove(os.path.join(BUNDLE, 'last_validation_model.pt'))          # kept in resume/ only
for f in ('model.py', 'features.py'):
    shutil.copy(os.path.join(KIT, f), os.path.join(BUNDLE, f))
    assert sha256(os.path.join(BUNDLE, f)) == CODE_FILES[f'{SAN_DIR}/{f}']['sha256']
for f in ('config.json', 'config_used.json'):
    json.dump(cfg, open(os.path.join(BUNDLE, f), 'w'), indent=2)
shutil.copy(os.path.join(WORK, 'data_audit.json'), os.path.join(BUNDLE, 'data_audit.json'))
valcand = None
if os.path.exists(os.path.join(BUNDLE, 'validation_candidates.npz')):
    import numpy as np
    z = np.load(os.path.join(BUNDLE, 'validation_candidates.npz')); h = hashlib.sha256()
    for k in sorted(z.files, key=int):
        h.update(k.encode()); h.update(np.ascontiguousarray(z[k]).astype('<i8').tobytes())
    valcand = h.hexdigest()
refit_done = bool(result and result.get('refit') and not result['refit']['time_budget_exhausted']
                  and result['refit']['completed_epochs'] == result['best_epoch'])
final_ok = os.path.exists(os.path.join(BUNDLE, 'final_model.pt')) and bool(result) and result['final_model_training'].startswith('full data')
if rc == 0 and not killed and final_ok and refit_done:
    status = 'complete'
elif rc == 0 and not killed and final_ok:
    status = 'PARTIAL: the refit stopped on its deadline (final_model.pt is the last refit epoch saved)'
elif killed:
    status = 'KILLED by the hard cap: continue with --resume_from'
else:
    status = f'FAILED (exit {rc})'
ep_lines = [(t, l) for t, l in lines if l.startswith('HOLDOUT {') or l.startswith('REFIT {')]
walls = [dict(stage=l.split()[0], epoch=i + 1, at_s=round(t, 1)) for i, (t, l) in enumerate(ep_lines)]
epoch_s = [r['seconds'] for r in hist] + [r['seconds'] for r in refit]
steps_per_s = (sum(r['steps'] for r in hist + refit) / sum(epoch_s)) if epoch_s else None
val_s = None
hl = [t for t, l in ep_lines if l.startswith('HOLDOUT {')]
if len(hl) >= 2 and len(hist) >= 2:
    val_s = (hl[-1] - hl[-2]) - hist[len(hl) - 1]['seconds']      # wall of the last holdout epoch minus its training seconds
mods = {}
for f in ('final_model.pt', 'best_validation_model.pt'):
    p = os.path.join(BUNDLE, f)
    if os.path.exists(p):
        ck = torch.load(p, map_location='cpu', weights_only=True)
        mods[f] = dict(epoch=ck.get('epoch'), stage=ck.get('stage'), params=int(sum(v.numel() for v in ck['state_dict'].values())))
md = f"""# {NET['dataset']}: neural spectrum scorer retrained by us with sanpier's unchanged train.py (r0b)

Status: **{status}**{' (SMOKE, ' + str(SMOKE_STEPS) + ' steps)' if SMOKE_STEPS else ''}{' (DRY local check)' if DRY else ''}.
Net `{NET_KEY}`: {NET['recipe']}. Replaces: {NET['replaces']}.
Training seed {cfg['seed']}; split seed {SPLIT_SEED} (prepare.py, published; the held-out identities are sanpier's).
Config keys changed from the published config.json (paths aside): {json.dumps({k: cfg[k] for k in sorted(cfg) if PUBLISHED_CFG.get(k) != cfg[k] and k not in ('output', 'work', 'train_path')})}.
Data: competition train.parquet only (sha256 `{train_sha}`), prepared by the kernel {PREP['kernel']} with sanpier's
prepare.py (alias patch {PREP_SUBS!r}); no external spectra, no test file, no third-party weight read, no NIST data.
GPU {gpu}, torch {torch.__version__}; trainer {train_h:.2f} h, job {(time.time() - T0) / 3600:.2f} h; mode {mode}{', resumed from ' + RESUME_FROM if RESUME_FROM else ''}.
Generated by solutions/fusion-v4n/kaggle_jobs/scorer/build_job.py at commit {BUILDER['commit']}{' (dirty)' if BUILDER['dirty'] else ''}.

## Result (train.py's training_result.json)
{json.dumps(result, indent=1)}

Checkpoints: {json.dumps(mods)}. validation_candidates.npz digest {'equals' if valcand == VALCAND_DIGEST else 'DIFFERS from'} the published run's.
Throughput: {steps_per_s if steps_per_s is None else round(steps_per_s, 2)} steps/s over {len(epoch_s)} epochs; validation pass about {val_s if val_s is None else round(val_s, 1)} s.

## Holdout history (trainer's diagnostic MRR@25 on 1,000 held-out molecules; the acceptance is a separate paired test)
```
{chr(10).join(json.dumps(r) for r in hist)}
```
## Refit history
```
{chr(10).join(json.dumps(r) for r in refit)}
```
"""
open(os.path.join(BUNDLE, 'TRAINING.md'), 'w').write(md)
outputs = {f: dict(sha256=sha256(os.path.join(BUNDLE, f)), size=os.path.getsize(os.path.join(BUNDLE, f))) for f in sorted(os.listdir(BUNDLE))}
rec = dict(net=NET_KEY, spec=NET, status=status, smoke_steps=SMOKE_STEPS, dry=DRY, resume_from=RESUME_FROM, mode=mode, cfg=cfg,
           split_seed=SPLIT_SEED, prep_run=dict(kernel=PREP['kernel'], status=prep_run['status'], checks=prep_run['checks'],
           rdkit=prep_run['rdkit'], builder=prep_run.get('builder')), command=cmd, gpu=gpu, torch=torch.__version__,
           python=sys.version.split()[0], train_hours=train_h, job_hours=(time.time() - T0) / 3600, hard_cap_h=HARD_CAP_H,
           killed=killed, exit=rc, inputs=inputs, code_files=CODE_FILES, builder=BUILDER, result=result, checkpoints=mods,
           validation_candidates_digest=valcand, validation_candidates_equal_published=valcand == VALCAND_DIGEST,
           steps_per_s=steps_per_s, validation_seconds=val_s, epoch_walls=walls, outputs=outputs)
json.dump(rec, open(os.path.join(BUNDLE, 'run.json'), 'w'), indent=1)
os.makedirs(os.path.join(OUT, 'code'))
shutil.copy(os.path.abspath(__file__) if '__file__' in globals() else sys.argv[0], os.path.join(OUT, 'code', 'kernel.py'))
json.dump(dict(title=NET['dataset'], id=f"{USER}/{NET['dataset']}", isPrivate=True, licenses=[dict(name='other')],
               subtitle=f"r0b: neural spectrum scorer {NET_KEY} retrained by us with sanpier's train.py",
               description=f"Bundle folder {NET['bundle']}/ trained on the competition train.parquet only; recipe, inputs and hashes in "
                           f"TRAINING.md / run.json. Code: sanpier/casmi-spectrum-model-v1 (Apache-2.0)."),
          open(os.path.join(OUT, 'dataset-metadata.json'), 'w'), indent=1)
shutil.rmtree(WORK, ignore_errors=True)
if SMOKE_STEPS:
    print('SMOKE_SUMMARY', json.dumps(dict(status=status, steps_per_s=steps_per_s, validation_seconds=val_s, epoch_s=epoch_s,
                                           train_hours=train_h, job_hours=(time.time() - T0) / 3600)), flush=True)
log('done', status, sorted(os.listdir(BUNDLE)), sorted(os.listdir(RES)))
if status != 'complete':
    raise SystemExit(status)
'''

RESUME_FILES = ['best_validation_model.pt', 'last_validation_model.pt', 'training_history.json', 'holdout_result.json',
                'validation_predictions.csv', 'validation_candidates.npz']


def consts(code_files, user, mounts):
    return dict(USER=user, CODE_SLUG=CODE_SLUG, SAN_DIR=SAN_DIR, RDKIT=RDKIT, PREP_SUBS=PREP_SUBS, PREPARE_SHA_AFTER=PREPARE_SHA_AFTER,
                TRAIN_SHA=TRAIN_SHA, SPLIT_SEED=SPLIT_SEED, MOL_DIGEST=MOL_DIGEST, MOL_SMI_DIGEST=MOL_SMI_DIGEST,
                SPEC_DIGEST=SPEC_DIGEST, VALCAND_DIGEST=VALCAND_DIGEST, AUDIT=AUDIT, SPECTRA_TOL=SPECTRA_TOL, PREP=PREP, HARD_CAP_H=HARD_CAP_H,
                CODE_FILES=code_files, ALLOWED_MOUNTS=mounts, BUILDER=builder_commit())


def prep_kernel_text(code_files, user):
    c = consts(code_files, user, [COMP, CODE_SLUG, WHEEL.split('/')[1]])
    hdr = ("r0b scorer cache: sanpier's prepare.py (alias patch recorded) on train.parquet, split seed 20261023, CPU; writes "
           "/kaggle/working/scorer_prep/. Generated by solutions/fusion-v4n/kaggle_jobs/scorer/build_job.py, do not edit.")
    return '\n'.join([f'"""{hdr}"""'] + [f'{k} = {v!r}' for k, v in c.items()] + [COMMON, PREP_BODY])


def train_kernel_text(key, code_files, user, published, smoke=False, resume_from=None):
    net = dict(NETS[SMOKE['base']], dataset=SMOKE['dataset'], bundle=SMOKE['bundle'], kernel=SMOKE['kernel']) if smoke else NETS[key]
    mounts = [COMP, CODE_SLUG, PREP['kernel']] + ([resume_from.split('/')[1]] if resume_from else [])
    c = consts(code_files, user, mounts)
    cfg = net_cfg(published, key, smoke)
    c.update(NET_KEY='smoke' if smoke else key, NET=net, NET_CFG={k: v for k, v in cfg.items() if published.get(k) != v},
             SMOKE_STEPS=SMOKE['steps'] if smoke else 0, RESUME_FROM=resume_from, RESUME_FILES=RESUME_FILES, RUNNER=RUNNER)
    what = f"smoke ({SMOKE['steps']} steps)" if smoke else f"net {key}"
    hdr = (f"r0b neural spectrum scorer, {what}: sanpier's train.py unchanged on the prepared train.parquet cache, training seed "
           f"{cfg['seed']}, {cfg['epochs']} x {cfg['steps_per_epoch']} steps max, T4; writes /kaggle/working/{net['dataset']}/{net['bundle']}/. "
           f"Generated by solutions/fusion-v4n/kaggle_jobs/scorer/build_job.py, do not edit.")
    return '\n'.join([f'"""{hdr}"""'] + [f'{k} = {v!r}' for k, v in c.items()] + [COMMON, TRAIN_BODY])


def write_kernel(out, slug, text, user, gpu, kernel_sources=(), datasets=()):
    kd = os.path.join(out, slug)
    os.makedirs(kd, exist_ok=True)
    code = f'{slug}.py'
    open(os.path.join(kd, code), 'w').write(text)
    meta = dict(id=f'{user}/{slug}', title=slug, code_file=code, language='python', kernel_type='script', is_private=True,
                enable_gpu=gpu, enable_tpu=False, enable_internet=False, dataset_sources=sorted({f'{user}/{CODE_SLUG}', *datasets}),
                competition_sources=[COMP], kernel_sources=sorted(kernel_sources), model_sources=[])
    if gpu:
        meta['machine_shape'] = 'NvidiaTeslaT4'
    json.dump(meta, open(os.path.join(kd, 'kernel-metadata.json'), 'w'), indent=1)
    return kd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=os.path.join(REPO, 'data', 'r0', 'scorer', 'jobs'))
    ap.add_argument('--user', default=USER)
    ap.add_argument('--nets', default=','.join(NETS))
    ap.add_argument('--smoke', action='store_true', help='also write the smoke kernel')
    ap.add_argument('--resume_from', default=None, help='<user>/<kernel> of a first session whose resume/ output a refit-only session continues')
    a = ap.parse_args(argv)
    for n in NETS.values():
        assert n['cfg']['holdout_hours'] + n['cfg']['refit_hours'] + 0.3 < HARD_CAP_H < SESSION_H - 0.3, n
    os.makedirs(a.out, exist_ok=True)
    published = published_config()
    d, files = write_code_dataset(a.out, a.user)
    print('wrote', d, len(files), 'files')
    prep_src = f'{a.user}/{PREP["kernel"]}'
    if not a.resume_from:
        print('wrote', write_kernel(a.out, PREP['kernel'], prep_kernel_text(files, a.user), a.user, gpu=False, datasets=[WHEEL]))
    for k in a.nets.split(','):
        slug = NETS[k]['kernel'] + ('-s2' if a.resume_from else '')
        ks = [prep_src] + ([a.resume_from] if a.resume_from else [])
        print('wrote', write_kernel(a.out, slug, train_kernel_text(k, files, a.user, published, resume_from=a.resume_from), a.user,
                                    gpu=True, kernel_sources=ks))
    if a.smoke:
        print('wrote', write_kernel(a.out, SMOKE['kernel'], train_kernel_text(SMOKE['base'], files, a.user, published, smoke=True),
                                    a.user, gpu=True, kernel_sources=[prep_src]))


if __name__ == '__main__':
    main()
