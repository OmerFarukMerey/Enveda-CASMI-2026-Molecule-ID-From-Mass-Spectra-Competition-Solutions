# setup: offline rdkit wheel, input discovery, MANIFEST check, embedded sources written to /kaggle/working/ours
import os, sys, glob, re, subprocess, time, json, hashlib, pickle
T0 = time.time()
FAILS = []                       # stage fallbacks of this run (see CFG['STRICT'])
WORK = '/kaggle/working'
STAGE = os.path.join(WORK, 'stage_cache')
OURS = os.path.join(WORK, 'ours')
for _f in ('submission.csv', 'submission.csv.tmp'):   # submission guard: a table of an earlier session never survives this run;
    if os.path.exists(os.path.join(WORK, _f)):       #   the only writer is the last cell (nb/99_write.py)
        os.remove(os.path.join(WORK, _f)); print('removed stale', _f)
os.makedirs(os.path.join(WORK, 'numba_cache'), exist_ok=True)
os.environ['NUMBA_CACHE_DIR'] = os.path.join(WORK, 'numba_cache')
for _rel, _src in EMBED.items():        # EMBED is injected by tools/build_notebook.py from nb/embed/
    _p = os.path.join(OURS, _rel); os.makedirs(os.path.dirname(_p), exist_ok=True)
    open(_p, 'w').write(_src)
sys.path.insert(0, OURS)
assert CFG['CLEAN'] or not CFG['SEEN_NET'], 'SEEN_NET (C1a seen chain) is a CLEAN-run option'
if CFG['CLEAN']:                        # C0: whitelist of /kaggle/input + every loader refuses the blocker paths from here on
    import clean_guard                  #   (C1a: + the seen chain's two datasets when SEEN_NET is set)
    print('CLEAN inputs:', clean_guard.check_inputs(whitelist=clean_guard.whitelist(bool(CFG['SEEN_NET']), CFG['OUR_RANKER_DS'])), flush=True)
    clean_guard.install()

def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]

def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()

def dump(name, obj):
    if CFG['DUMP_STAGES']:
        os.makedirs(STAGE, exist_ok=True)
        json.dump(obj, open(os.path.join(STAGE, f'{name}.json'), 'w'))

def log(*a):
    print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)

if CFG['HASHSEED'] is not None:   # inherited by every later subprocess; the kernel's own string hashing is fixed since its start
    os.environ['PYTHONHASHSEED'] = str(int(CFG['HASHSEED']))

def resources(tag):
    """One log line per stage boundary: resident memory of the kernel, available RAM, free disk of the work folder, GPU memory in use."""
    d = {}
    try:
        import psutil, shutil
        vm = psutil.virtual_memory()
        d.update(kernel_rss_gb=round(psutil.Process().memory_info().rss / 2 ** 30, 2), ram_avail_gb=round(vm.available / 2 ** 30, 1),
                 ram_total_gb=round(vm.total / 2 ** 30, 1), disk_free_gb=round(shutil.disk_usage(WORK).free / 2 ** 30, 1),
                 disk_total_gb=round(shutil.disk_usage(WORK).total / 2 ** 30, 1))
        o = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15).stdout
        d['gpu_mb'] = [int(x) for x in o.split()]
    except Exception as e:
        d['err'] = repr(e)[:80]
    log('RESOURCES', tag, d)

tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
whl = [w for w in glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True) if tag in w]
log('rdkit wheel:', whl)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-500:])
import rdkit; log('rdkit', rdkit.__version__)
assert rdkit.__version__ == '2026.03.3', 'metric is pinned to RDKit 2026.03.3'

V4CODE = os.path.dirname(os.path.dirname(find('casmi26-v4b-models/**/casmi/engine.py')))
V4MOD = os.path.dirname(find('casmi26-v4b-models/**/MANIFEST.json'))
V3CODE = os.path.dirname(os.path.dirname(find('casmi26-v3-models/**/casmi/engine.py')))
V3MOD = os.path.dirname(find('casmi26-v3-models/**/ranker_0.pkl'))
POOL_DIR = os.path.dirname(find('pool_meta.parquet'))
PC_DIR = os.path.dirname(find('pc_smiles.npy'))
COMP = os.path.dirname(find('test.parquet'))
MAN = json.load(open(os.path.join(V4MOD, 'MANIFEST.json')))
bad = []
for rel, h in sorted(MAN['files'].items()):
    if CFG['CLEAN'] and not (rel.startswith('code/') and rel.endswith('.py')):   # CLEAN: the code is checked, weights / res are never opened
        continue
    p = os.path.join(V4CODE, rel[len('code/'):]) if rel.startswith('code/') else os.path.join(V4MOD, rel)
    if not os.path.exists(p) or sha256(p) != h:
        bad.append(rel)
assert not bad, f'dataset files differ from MANIFEST.json: {bad}'
if CFG['CLEAN']:                        # fitted tables without training code, and the upstream res when ours replace them
    _res = os.path.join(V4CODE, 'fe_v4', 'res')
    clean_guard.install([os.path.join(_res, 'derivation'), os.path.join(_res, 'fragnet')] + ([_res] if CFG['FE_RES_DIR'] else []))
    assert CFG['FP_BANK'] == 'fold0' and CFG['RANKER'] == 'ours' and CFG['RANKER_LIB_GATE'] is None, 'CLEAN: FP_BANK fold0, RANKER ours, no gate'
    _on = [k for k in ('USE_ENG', 'USE_ICE', 'USE_GL', 'ICE_FT', 'ENG_EXTRA_FPNET', 'E006_FUSE', 'E006_BASE', 'PC_MODELS', 'PC_JOIN_CONF',
                       'GEN_ANALOG', 'PC_PROMOTE', 'ADD_JOIN_MU', 'POP_SPLIT', 'NP_MU', 'NP_JOIN_MU') if CFG[k]]
    assert not _on, f'CLEAN: these stages read inputs outside the whitelist: {_on}'
    assert not CFG['SEEN_NET'] or (CFG['SEEN_RANKER_DS'] and CFG['SEEN_GATE'] is not None), 'SEEN_NET needs SEEN_RANKER_DS and SEEN_GATE'
log('V4CODE', V4CODE, '| V4MOD', V4MOD, '| V3CODE', V3CODE, '| POOL', POOL_DIR, '| PC', PC_DIR, '| COMP', COMP)
log(f"{len(MAN['files'])} files in MANIFEST.json ({'code checked, weights never opened' if CFG['CLEAN'] else 'all match'}); families {MAN['families']}")

import fusion_core
import determ
log('hash facts of this kernel:', determ.hash_facts(), '| HASHSEED for subprocesses:', CFG['HASHSEED'], '| ADDUCT_TIE:', CFG['ADDUCT_TIE'])
log('embedded sources:', sorted(EMBED))
json.dump(CFG, open(os.path.join(WORK, 'cfg.json'), 'w'), indent=1)
