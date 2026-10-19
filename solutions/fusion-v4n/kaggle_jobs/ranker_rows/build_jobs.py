"""Write the Kaggle CPU kernels of our rankers: C0 (ranker_rows/s<i>/, ../ranker_fit/), the C1a seen chain (--mode seen) and C1b (--mode c1b).

Each kernel is ONE self-contained script: the sources it needs (clean/ranker_rows.py, clean/fit_ranker.py and the nb/embed
modules clean_engine, clean_guard, pc_join, ranker_infer, pc/probe_core2) are embedded and written to /kaggle/working/ours at
run time, so the kernels run exactly the code of this commit. Private, CPU, internet off; inputs = the C0 whitelist subset
the stage reads (scratch/c0/CONTRACT.md) and the competition. Nothing is pushed by this script.

    python kaggle_jobs/ranker_rows/build_jobs.py [--mode c0] [--n_shards 5] [--n_mol 4000] [--workers 4] [--max_hours 10.5]
    kaggle kernels push -p kaggle_jobs/ranker_rows/s00 ... s04      # after approval; then, when all shards are complete:
    kaggle kernels push -p kaggle_jobs/ranker_fit
    kaggle kernels output ilkeryasin8/casmi26-c0-ranker-fit -p <dir>  # <dir>/casmi26-clean-ranker-c0 = the dataset folder

Runtime estimate. Local smoke 2026-10-16 (Apple silicon, 2 spawned workers, one thread each, 20 molecules of shard 0/200,
mini PubChem tier of the same mass windows): 35 s per molecule and worker (mean; PubChem probe 12 s, views c2 / drop
4 to 14 s, c1 for 20% of the molecules), 18.7 s per molecule wall. Kaggle CPU (4 vCPU = 2 cores x 2 threads, Xeon about
2.2 GHz) assumed 1.5 to 2.5 times slower per thread with a parallel gain of 2.5 to 3 for 4 workers: 17 to 36 s per
molecule wall, so 800 molecules per shard take 3.8 to 8.0 h plus about 20 min of setup (spectrum cache, sampling).
Default: 4,000 molecules in 5 shards. --max_hours 10.5 stops taking new molecules and still writes the outputs.
Memory: one engine per worker (spawned): about 3.5 GB each, 14 GB for 4 workers, the tier memory-mapped.

--mode seen (scratch/c0/CONTRACT_C1A.md): ../seen_rows/s<i>/ = kernels casmi26-c1-seenrows-s<i> (clean/ranker_rows.py --mode seen:
class-1 view only, train structures of every fold with spectra in >= 2 libraries, engine bank + model_views = our all-data
FPNet ilkeryasin8/casmi26-clean-fpnet-all/fpnet_own_all.pt, PubChem probe fpnet_fold0) and ../seen_fit/ = kernel
casmi26-c1-seen-ranker-fit writing /kaggle/working/casmi26-clean-ranker-seen (dataset ilkeryasin8/casmi26-clean-ranker-seen).
    python kaggle_jobs/ranker_rows/build_jobs.py --mode seen          # 2 shards x 2,000 molecules, 3 workers, --max_hours 5
    kaggle kernels push -p kaggle_jobs/seen_rows/s00 ; ... s01         # after casmi26-clean-fpnet-all exists; then
    kaggle kernels push -p kaggle_jobs/seen_fit
Runtime estimate (seen). Local smoke 2026-10-17 (Apple silicon, 1 worker, 1 thread, 10 molecules of shard 0/400): 5.3 s per
molecule (one c1 view, 1 to 8 s; 9 of 10 lists >= 0.7, so the PubChem probe ran once), against 35 s per molecule and worker
for C0's three views + probe. C0 on Kaggle took 7.4 to 13.2 s per molecule wall (3 to 4 workers, 1.6 to 2.9 h for 800
molecules incl. setup): scaled by 5.3 / 35 that is 1.5 to 2 s per molecule wall, so 2,000 molecules per shard take about
1 to 1.5 h (up to about 3 h if the probe or the CPU is twice as slow) plus about 20 min of setup. 4,000 molecules give about
3,900 c1 lists (every drawn key has a class-1 view; a few drop out on the label-key check), the size asked for a stable
fit. 3 workers (4 ran out of memory once in C0, about 3.5 GB per engine + 0.2 GB for the probe's fpnet_fold0).
"""
# --mode c1b (2026-10-19): C1a scored 0.332 against C0's 0.347; its seen ranker, fitted on class-1 lists only, put library
# analogs first on class-2-like lists with lib_max >= 0.7 (validation: 0.855 / 0.550 / 0.604 / 0.750 -> 0.732 / 0.654 /
# 0.427 / 0.462 by band). C1b keeps one chain with fpnet_fold0 and fits one ranker on C0's rows (unseen answers) plus
# class-1 rows of structures fpnet_fold0 has seen (--seen_folds train): seen and unseen answers meet the same network.
# 2 shards x 2 workers (3 ran out of memory in one seen shard), --max_hours 8.
import argparse
import base64
import json
import os
import shutil
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(os.path.dirname(HERE))
USER = 'ilkeryasin8'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
ROWS_INPUTS = ['ahmedberatozer/casmi26-v4b-models', 'ahmedberatozer/casmi26-v2-pool', 'ahmedberatozer/casmi26-pubchem-tier',
               'dmitriigluzdov/casmi26-fold-safe-fpnet', 'metric/rdkit-2026-3-3-wheel', f'{USER}/casmi26-clean-fe-res']
FIT_INPUTS = ['metric/rdkit-2026-3-3-wheel']
SEEN_SHARDS, SEEN_MOL, SEEN_MAX_HOURS = 2, 4000, 5.0   # seen mode defaults (runtime estimate above)
ROWS_EMBED = {'clean/ranker_rows.py': 'clean/ranker_rows.py', 'embed/clean_engine.py': 'nb/embed/clean_engine.py',
              'embed/clean_guard.py': 'nb/embed/clean_guard.py', 'embed/pc_join.py': 'nb/embed/pc_join.py',
              'embed/ranker_infer.py': 'nb/embed/ranker_infer.py', 'embed/pc/probe_core2.py': 'nb/embed/pc/probe_core2.py'}
FIT_EMBED = {'clean/fit_ranker.py': 'clean/fit_ranker.py', 'embed/ranker_infer.py': 'nb/embed/ranker_infer.py',
             'embed/clean_guard.py': 'nb/embed/clean_guard.py'}

COMMON = r'''
import base64, glob, json, os, subprocess, sys, time, zlib
T0 = time.time()
W = '/kaggle/working'; OURS = os.path.join(W, 'ours')
for rel, b in EMBED.items():
    p = os.path.join(OURS, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'w').write(zlib.decompress(base64.b64decode(b)).decode('utf-8'))
sys.path.insert(0, os.path.join(OURS, 'embed'))
import clean_guard
os.makedirs(os.path.join(W, 'numba_cache'), exist_ok=True)
os.environ.update(NUMBA_CACHE_DIR=os.path.join(W, 'numba_cache'), PYTHONHASHSEED='0', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  NUMBA_NUM_THREADS='1', PYTHONUNBUFFERED='1')

def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)

def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]

def sha256(path, n=1 << 22):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()

tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
whl = [w for w in glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True) if tag in w]
log('rdkit wheel:', whl)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-500:])
import rdkit; log('rdkit', rdkit.__version__)
assert rdkit.__version__ == '2026.03.3', 'metric is pinned to RDKit 2026.03.3'
'''

ROWS_TAIL = r'''
log('inputs:', clean_guard.check_inputs(whitelist=tuple(WHITELIST)))
V4CODE = os.path.dirname(os.path.dirname(find('casmi26-v4b-models/**/casmi/engine.py')))
POOL = os.path.dirname(find('casmi26-v2-pool/**/pool_meta.parquet'))
TIER = os.path.dirname(find('casmi26-pubchem-tier/**/pc_smiles.npy'))
FS = os.path.dirname(find('casmi26-fold-safe-fpnet/**/fpnet_fold0.pt'))
FPCK = find(FP_CKPT)                 # engine bank + model_views: fpnet_fold0.pt (C0) or our all-data FPNet (seen)
RES = os.path.dirname(os.path.dirname(find('casmi26-clean-fe-res/**/frag2/caps.txt')))
TRAIN = [p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len)
         if os.path.exists(os.path.join(os.path.dirname(p), 'sample_submission.csv'))][0]
assert os.path.isdir(os.path.join(RES, 'analog_struct')), RES
OUT = os.path.join(W, 'rows')
cmd = [sys.executable, os.path.join(OURS, 'clean', 'ranker_rows.py'), '--v4code', V4CODE, '--pool_dir', POOL, '--work', os.path.join(W, 'work'),
       '--train', TRAIN, '--fp_ckpt', FPCK, '--split', os.path.join(FS, 'split.parquet'), '--res_dir', RES,
       '--pc_dir', TIER, '--embed', os.path.join(OURS, 'embed'), '--out', OUT, '--n_mol', str(N_MOL), '--seed', str(SEED),
       '--shard', str(SHARD), '--n_shards', str(N_SHARDS), '--workers', str(WORKERS), '--max_hours', str(MAX_HOURS)]
if MODE == 'seen':                   # class-1 lists; the PubChem probe keeps fpnet_fold0 (the notebook's PC_NET 'fold0')
    cmd += ['--mode', 'seen', '--views', 'c1', '--pc_ckpt', os.path.join(FS, 'fpnet_fold0.pt')]
    if SEEN_FOLDS:
        cmd += ['--seen_folds', SEEN_FOLDS]
log('run:', ' '.join(cmd))
subprocess.run(cmd, check=True)
job = dict(shard=SHARD, n_shards=N_SHARDS, n_mol=N_MOL, seed=SEED, workers=WORKERS, cmd=cmd, secs=time.time() - T0,
           res_sha256={os.path.relpath(p, RES): sha256(p) for p in sorted(glob.glob(os.path.join(RES, '*', '*')))},
           code_sha256={os.path.relpath(p, V4CODE): sha256(p) for p in sorted(glob.glob(os.path.join(V4CODE, '**', '*.py'), recursive=True))},
           ours_sha256={rel: sha256(os.path.join(OURS, rel)) for rel in EMBED}, blocked=clean_guard.blocked())
json.dump(job, open(os.path.join(OUT, f'job_s{SHARD:03d}.json'), 'w'), indent=1)
import shutil
for d in ('work', 'numba_cache', 'ours'):
    shutil.rmtree(os.path.join(W, d), ignore_errors=True)
log('done', sorted(os.listdir(OUT)))
'''

FIT_TAIL = r'''
m = clean_guard.mounted()
def ours(o, s):                      # a row kernel's output: flat <slug>, notebooks/<slug> or notebooks/<user>/<slug>
    if s in ROW_KERNELS:
        return True
    d = os.path.join('/kaggle/input', o or '', s)
    return o in ('notebooks', 'kernels') and s == USER and set(os.listdir(d)) <= set(ROW_KERNELS)
bad = [f'{o}/{s}' for o, s in m if not (clean_guard.allowed(o, s, tuple(WHITELIST)) or ours(o, s))]
assert not bad, f'inputs outside the whitelist: {bad}'
log('inputs:', m)
files = sorted(glob.glob('/kaggle/input/**/rows_s*.parquet', recursive=True))
assert len(files) == N_SHARDS, f'expected {N_SHARDS} shard outputs, found {files}'
ROWS = sorted({os.path.dirname(f) for f in files})
assert len(ROWS) == N_SHARDS, f'one rows folder per kernel expected, found {ROWS}'
OUT = os.path.join(W, DS)
cmd = [sys.executable, os.path.join(OURS, 'clean', 'fit_ranker.py'), '--rows', ','.join(ROWS), '--out', OUT, '--seeds', str(SEEDS),
       '--cv_seeds', str(CV_SEEDS), '--threads', '4', '--embed', os.path.join(OURS, 'embed')]
log('run:', ' '.join(cmd))
subprocess.run(cmd, check=True)
json.dump(dict(title=DS, id=f'{USER}/{DS}', licenses=[dict(name='other')], subtitle=DS_SUBTITLE, description=DS_DESC),
          open(os.path.join(OUT, 'dataset-metadata.json'), 'w'), indent=1)
import shutil
shutil.rmtree(OURS, ignore_errors=True)
log('done', sorted(os.listdir(OUT)))
'''


def embed(mapping):
    return {rel: base64.b64encode(zlib.compress(open(os.path.join(SOL, src), 'rb').read(), 9)).decode('ascii') for rel, src in mapping.items()}


def metadata(slug, code_file, datasets, kernels=()):
    return dict(id=f'{USER}/{slug}', title=slug, code_file=code_file, language='python', kernel_type='script', is_private=True,
                enable_gpu=False, enable_tpu=False, enable_internet=False, dataset_sources=list(datasets),
                competition_sources=[COMP] if 'rows' in slug else [], kernel_sources=list(kernels), model_sources=[])


def write(folder, slug, header, consts, emb, tail, datasets, kernels=()):
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    os.makedirs(folder)
    code = f'{slug}.py'
    body = [f'"""{header}"""'] + [f'{k} = {v!r}' for k, v in consts.items()] + [f'EMBED = {json.dumps(emb, indent=0)}', COMMON, tail]
    open(os.path.join(folder, code), 'w').write('\n'.join(body))
    json.dump(metadata(slug, code, datasets, kernels), open(os.path.join(folder, 'kernel-metadata.json'), 'w'), indent=1)


JOBS = os.path.dirname(HERE)
SPEC = {   # per mode: folders, slugs, the engine's network, inputs, defaults (sizes: module docstring)
    'c0': dict(rows_dir=HERE, fit_dir=os.path.join(JOBS, 'ranker_fit'), slug='casmi26-c0-rows-s{:02d}', fit_slug='casmi26-c0-ranker-fit',
               ds='casmi26-clean-ranker-c0', fp='casmi26-fold-safe-fpnet/**/fpnet_fold0.pt', inputs=ROWS_INPUTS,
               n_shards=5, n_mol=4000, workers=4, max_hours=10.5,
               rows_what='C0 ranker rows', mols='fold-0 hold-out molecules', fit_what='C0 ranker fit',
               subtitle='C0 ranker: LightGBM lambdarank on fold-safe rows of the clean engine',
               desc='Fitted by solutions/fusion-v4n/clean/fit_ranker.py on rows of clean/ranker_rows.py (fold-0 hold-out '
                    'molecules of dmitriigluzdov/casmi26-fold-safe-fpnet, engine of nb/embed/clean_engine.py). See TRAINING.md.'),
    'seen': dict(rows_dir=os.path.join(JOBS, 'seen_rows'), fit_dir=os.path.join(JOBS, 'seen_fit'), slug='casmi26-c1-seenrows-s{:02d}',
                 fit_slug='casmi26-c1-seen-ranker-fit', ds='casmi26-clean-ranker-seen', fp='casmi26-clean-fpnet-all/**/fpnet_own_all.pt',
                 inputs=ROWS_INPUTS + [f'{USER}/casmi26-clean-fpnet-all'], n_shards=SEEN_SHARDS, n_mol=SEEN_MOL, workers=3, max_hours=SEEN_MAX_HOURS,
                 rows_what='C1a seen-chain ranker rows (class-1 view, all-data FPNet)',
                 mols='train structures of every fold with spectra in >= 2 libraries', fit_what='C1a seen-chain ranker fit',
                 subtitle='C1a seen-chain ranker: LightGBM lambdarank, class-1 rows, all-data FPNet',
                 desc='Fitted by solutions/fusion-v4n/clean/fit_ranker.py on rows of clean/ranker_rows.py --mode seen (class-1 view '
                      'of train structures with spectra in >= 2 libraries, engine of nb/embed/clean_engine.py with our all-data '
                      'FPNet casmi26-clean-fpnet-all/fpnet_own_all.pt). Serves lists with lib_max >= SEEN_GATE. See TRAINING.md.'),
    'c1b': dict(rows_dir=os.path.join(JOBS, 'c1b_rows'), fit_dir=os.path.join(JOBS, 'c1b_fit'), slug='casmi26-c1b-rows-s{:02d}',
                fit_slug='casmi26-c1b-ranker-fit', ds='casmi26-clean-ranker-c1b', fp='casmi26-fold-safe-fpnet/**/fpnet_fold0.pt',
                inputs=ROWS_INPUTS, n_shards=2, n_mol=4000, workers=2, max_hours=8.0, row_mode='seen', seen_folds='train',
                extra_fit_kernels=[f'casmi26-c0-rows-s{i:02d}' for i in range(5)],
                rows_what='C1b class-1 rows (structures seen by fpnet_fold0)',
                mols='train structures outside the fold-0 hold-out with spectra in >= 2 libraries', fit_what='C1b ranker fit',
                subtitle='C1b ranker: LightGBM lambdarank on C0 rows + class-1 rows of structures fpnet_fold0 has seen',
                desc='Fitted by solutions/fusion-v4n/clean/fit_ranker.py on the five C0 row shards (fold-0 hold-out molecules, '
                     'c1 / c2 / drop views) and class-1 rows of train structures outside the hold-out (clean/ranker_rows.py --mode '
                     'seen --seen_folds train), all with fpnet_fold0.pt in the engine of nb/embed/clean_engine.py. One chain, '
                     'every lib_max. See TRAINING.md.'),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--mode', default='c0', choices=sorted(SPEC), help='c0 = the C0 jobs (ranker_rows/s*, ranker_fit); seen = seen_rows/s*, seen_fit')
    ap.add_argument('--n_shards', type=int, default=None); ap.add_argument('--n_mol', type=int, default=None)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--max_hours', type=float, default=None); ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--cv_seeds', type=int, default=2)
    a = ap.parse_args()
    sp = SPEC[a.mode]
    for k in ('n_shards', 'n_mol', 'workers', 'max_hours'):
        if getattr(a, k) is None:
            setattr(a, k, sp[k])
    os.makedirs(sp['rows_dir'], exist_ok=True)
    for old in os.listdir(sp['rows_dir']):
        if old.startswith('s') and os.path.isdir(os.path.join(sp['rows_dir'], old)):
            shutil.rmtree(os.path.join(sp['rows_dir'], old))
    emb = embed(ROWS_EMBED)
    slugs = []
    for i in range(a.n_shards):
        slug = sp['slug'].format(i); slugs.append(slug)
        hdr = (f"{sp['rows_what']}, shard {i} of {a.n_shards} ({a.n_mol} {sp['mols']}, seed {a.seed}); generated by "
               f'solutions/fusion-v4n/kaggle_jobs/ranker_rows/build_jobs.py --mode {a.mode}, do not edit. CPU, {a.workers} workers; '
               f'writes /kaggle/working/rows/.')
        write(os.path.join(sp['rows_dir'], f's{i:02d}'), slug, hdr, dict(MODE=sp.get('row_mode', a.mode), SEEN_FOLDS=sp.get('seen_folds'), SHARD=i,
              N_SHARDS=a.n_shards, N_MOL=a.n_mol, SEED=a.seed, WORKERS=a.workers, MAX_HOURS=a.max_hours, FP_CKPT=sp['fp'], USER=USER,
              WHITELIST=sp['inputs']), emb, ROWS_TAIL, sp['inputs'])
    kernels = list(sp.get('extra_fit_kernels', [])) + slugs
    hdr = (f"{sp['fit_what']} on {len(kernels)} row shards (kernel outputs {', '.join(kernels)}); generated by "
           f"solutions/fusion-v4n/kaggle_jobs/ranker_rows/build_jobs.py --mode {a.mode}, do not edit. Writes /kaggle/working/{sp['ds']}/.")
    write(sp['fit_dir'], sp['fit_slug'], hdr,
          dict(N_SHARDS=len(kernels), SEEDS=a.seeds, CV_SEEDS=a.cv_seeds, USER=USER, WHITELIST=FIT_INPUTS, ROW_KERNELS=kernels, DS=sp['ds'],
               DS_SUBTITLE=sp['subtitle'], DS_DESC=sp['desc']),
          embed(FIT_EMBED), FIT_TAIL, FIT_INPUTS, [f'{USER}/{s}' for s in kernels])
    print('wrote', a.n_shards, 'shard kernels in', os.path.relpath(sp['rows_dir'], SOL), 'and', os.path.relpath(sp['fit_dir'], SOL))


if __name__ == '__main__':
    main()
