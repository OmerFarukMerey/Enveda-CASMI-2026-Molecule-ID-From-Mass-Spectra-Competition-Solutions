"""Build the legacy engine-2 training cache (pair R) by running the vendored cubres legacy-v2 builders unchanged, then gate it.

Sequence (legacy/public_source/README.txt, design 5.1 item 1), each step a subprocess in a fresh work directory:
  prepare_legacy_exports flat -> build_fps -> build_coconut -> build_dataset -> prepare_legacy_exports selected
  -> [bit-list gate] -> build_pool
Gates, recorded in BUILD.json:
  * bits: the rebuilt fp_bits.npy against the published list (sha256 a61e372f...). On a difference the difference is
    recorded and up_train/ is rewritten with the PUBLISHED list (same packing as prepare_legacy_exports.select_fingerprints),
    before build_pool, so the pool and the targets keep the runtime bit order; the rebuilt files stay in up_train_rebuilt/.
  * structures: struct_fp has EXPECT_STRUCTS (275,810) rows.
  * split: split.pkl equals an independent recomputation of build_dataset's rule (sorted NP-library keys in cleaned
    COCONUT, all enveda-np-examples forced, 2,500 extra drawn with default_rng(0)); size = forced + extra (~2,750);
    no structure has spectra in both roles; every VAL key has spectra in spec.npz.
Outputs: <cache>/ (the trainer inputs: ds/spec.npz, ds/split.pkl, up_train/{fp_bits.npy,fp_meta.pkl}, pool_fp.npy packed,
pool_mass.npy, pool_meta.pkl; hard links into the work dir), <cache>/BUILD.json, and the sorted VAL key list.

    python solutions/fusion-v4n/r0/eng2/nets_cache.py [--work data/r0/eng2/work] [--cache data/r0/eng2/cache] [--resume]
"""
import argparse
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import threading
import time
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(SOL))
DATA = os.environ.get('CASMI_DATA', os.path.join(REPO, 'data'))
LEGACY = os.path.join(HERE, 'legacy')
SRC = os.path.join(LEGACY, 'public_source')
UPSTREAM_COMMIT = '242e4b3cfd2752d44742d57f11e42b3abba5eb1f'
PUBLISHED_BITS_SHA = 'a61e372fc41091bf5c7467e08134081266262665077cb9e2c56d73e4887f3013'
EXPECT_STRUCTS = 275810
EXPECT_POOL = 711705                      # legacy pool rows (OBSERVED_LEGACY_ARTIFACT_BINDINGS.json), recorded, not gated
VAL_EXTRA = 2500
NP_LIBS = {'enveda-np-examples', 'riken', 'gnps', 'massbank', 'mona', 'spectraverse', 'msdial', 'drug_plus', 'masaryk'}
COCO_CSV = 'coconut_csv-09-2026.csv'      # the name build_coconut.py opens
COCO_COLS = ('canonical_smiles', 'molecular_formula', 'np_likeness')
CACHE_FILES = ('ds/spec.npz', 'ds/split.pkl', 'up_train/fp_bits.npy', 'up_train/fp_meta.pkl', 'pool_fp.npy', 'pool_mass.npy', 'pool_meta.pkl')


def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()


def bytes_sha(b):
    return hashlib.sha256(b).hexdigest()


def array_sha(a):
    """sha256 of the .npy serialisation, so it compares with a file hash of np.save output."""
    import io
    buf = io.BytesIO(); np.save(buf, a, allow_pickle=False)
    return bytes_sha(buf.getvalue())


# ---------------------------------------------------------------- gates (pure functions, unit-tested)

def bits_gate(built, published):
    built = np.asarray(built); published = np.asarray(published)
    sb, sp = set(built.tolist()), set(published.tolist())
    return dict(equal=bool(built.shape == published.shape and (built == published).all()), n_built=int(len(built)),
                n_published=int(len(published)), only_built=sorted(sb - sp), only_published=sorted(sp - sb),
                sha_built=array_sha(built), sha_published=array_sha(published))


def select_with_bits(packed_full, nbits_full, bits):
    """prepare_legacy_exports.select_fingerprints with a given column list (the published one) instead of the frequency rule."""
    full = np.unpackbits(packed_full, axis=1)[:, :nbits_full]
    return np.packbits(np.ascontiguousarray(full[:, np.asarray(bits)]), axis=1)


def recompute_split(ik, lib, idx, coco_keys, n_extra=VAL_EXTRA, seed=0):
    """build_dataset.py's structure split, re-implemented: returns (VAL, forced) as sets of inchikey14."""
    np_keys = set()
    for i in idx:
        if lib[i] in NP_LIBS and ik[i] in coco_keys:
            np_keys.add(ik[i])
    np_keys = np.array(sorted(np_keys))
    forced = set(ik[i] for i in idx if lib[i] == 'enveda-np-examples')
    rng = np.random.default_rng(seed)
    pool = np.array([k for k in np_keys if k not in forced])
    extra = set(rng.choice(pool, size=min(n_extra, len(pool)), replace=False).tolist()) if len(pool) else set()
    return forced | extra, forced


def split_gate(six, is_val, struct_keys, val, forced, recomputed=None, n_extra=VAL_EXTRA):
    """Role checks on a built spec cache: six = structure row per spectrum, is_val per spectrum, struct_keys = row -> key."""
    six = np.asarray(six, np.int64); is_val = np.asarray(is_val, bool)
    n = len(struct_keys)
    nv = np.bincount(six, weights=is_val.astype(np.float64), minlength=n)
    nt = np.bincount(six, weights=(~is_val).astype(np.float64), minlength=n)
    both = int(((nv > 0) & (nt > 0)).sum())
    val_rows = {struct_keys[i] for i in np.where(nv > 0)[0]}
    val = set(val); forced = set(forced)
    extra = val - forced
    out = dict(val_structures=len(val), forced=len(forced), val_extra=len(extra), structures_in_both_roles=both,
               val_structures_with_spectra=len(val_rows), val_spectra=int(is_val.sum()), train_spectra=int((~is_val).sum()),
               train_structures=int((nt > 0).sum()), val_keys_without_spectra=len(val - val_rows), spectra_val_not_in_val=len(val_rows - val),
               forced_subset=forced <= val, extra_size_ok=len(extra) == n_extra)
    if recomputed is not None:
        out['recomputed_equal'] = (set(recomputed[0]) == val and set(recomputed[1]) == forced)
    out['pass'] = bool(both == 0 and out['val_keys_without_spectra'] == 0 and out['spectra_val_not_in_val'] == 0 and out['forced_subset']
                       and out['extra_size_ok'] and out.get('recomputed_equal', True))
    return out


# ---------------------------------------------------------------- running the published steps

class MemSampler(threading.Thread):
    """Peak summed RSS of a process tree (ps every 5 s): the builders fork 10 workers, so one process's maxrss undercounts."""
    def __init__(self, pid):
        super().__init__(daemon=True); self.pid = pid; self.peak = 0; self.stop = threading.Event()

    def run(self):
        while not self.stop.wait(5.0):
            try:
                rows = subprocess.run(['ps', '-A', '-o', 'pid=,ppid=,rss='], capture_output=True, text=True).stdout.split('\n')
            except OSError:
                continue
            kids, rss = {}, {}
            for r in rows:
                p = r.split()
                if len(p) == 3:
                    kids.setdefault(int(p[1]), []).append(int(p[0])); rss[int(p[0])] = int(p[2])
            tot, todo = 0, [self.pid]
            while todo:
                q = todo.pop(); tot += rss.get(q, 0); todo += kids.get(q, [])
            self.peak = max(self.peak, tot * 1024)


def run_step(name, cmd, work, logdir):
    t = time.time()
    with open(os.path.join(logdir, f'{name}.log'), 'w') as lf:
        p = subprocess.Popen(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        ms = MemSampler(p.pid); ms.start()
        for line in p.stdout:
            sys.stdout.write(f'[{name}] {line}'); lf.write(line)
        rc = p.wait(); ms.stop.set()
    rec = dict(step=name, cmd=cmd, cwd=work, rc=rc, seconds=round(time.time() - t, 1), peak_tree_rss_gb=round(ms.peak / 2**30, 2))
    print(json.dumps(rec), flush=True)
    if rc != 0:
        raise SystemExit(f'step {name} failed with exit code {rc}; log {logdir}/{name}.log')
    return rec


def git_state():
    try:
        h = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'solutions/fusion-v4n/r0/eng2'], cwd=REPO,
                                    capture_output=True, text=True).stdout.strip())
        return dict(commit=h, eng2_dirty=dirty)
    except OSError:
        return dict(commit=None)


def extract_coconut(src, dst):
    """Put the COCONUT CSV where build_coconut.py opens it: a .zip (the lite release) is extracted, a .csv is linked."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if src.endswith('.zip'):
        with zipfile.ZipFile(src) as z:
            names = [n for n in z.namelist() if n.endswith('.csv')]
            assert len(names) == 1, names
            with z.open(names[0]) as f, open(dst, 'wb') as g:
                shutil.copyfileobj(f, g, 1 << 22)
        member = names[0]
    else:
        os.symlink(os.path.abspath(src), dst); member = None
    with open(dst) as f:
        header = f.readline().strip().split(',')
    missing = [c for c in COCO_COLS if c not in header]
    if missing:
        raise SystemExit(f'COCONUT file {src} lacks {missing}; build_coconut.py needs {COCO_COLS} '
                         f'(the full public CSV coconut_csv-09-2026.csv from coconut.naturalproducts.net has them)')
    return dict(source=src, member=member, columns_ok=True, n_columns=len(header))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--train', default=os.path.join(DATA, 'raw', 'train.parquet'))
    ap.add_argument('--coconut', default=os.path.join(DATA, 'external', 'coconut-2026-09', 'coconut_csv_lite-09-2026.zip'))
    ap.add_argument('--published_bits', default=os.path.join(DATA, 'external', 'coconut-casmi26-prvsiyan', 'fp_bits.npy'))
    ap.add_argument('--work', default=os.path.join(DATA, 'r0', 'eng2', 'work'))
    ap.add_argument('--cache', default=os.path.join(DATA, 'r0', 'eng2', 'cache'))
    ap.add_argument('--val_keys', default=os.path.join(DATA, 'r0', 'eng2', 'val_keys.txt'))
    ap.add_argument('--resume', action='store_true', help='skip steps already recorded as done in <work>/steps.json')
    ap.add_argument('--expect_structs', type=int, default=EXPECT_STRUCTS)
    a = ap.parse_args(argv)
    T0 = time.time()
    work = os.path.abspath(a.work); logdir = os.path.join(work, 'logs'); state_p = os.path.join(work, 'steps.json')
    if os.path.exists(work) and not a.resume:
        raise SystemExit(f'{work} exists: the published writers need a fresh directory (or pass --resume)')
    os.makedirs(logdir, exist_ok=True)
    state = json.load(open(state_p)) if os.path.exists(state_p) else dict(steps={}, notes={})
    save = lambda: json.dump(state, open(state_p, 'w'), indent=1)
    py = sys.executable
    pub_bits = np.load(a.published_bits, allow_pickle=False)
    assert sha256(a.published_bits) == PUBLISHED_BITS_SHA, 'published bit list hash changed'

    def step(name, cmd, outputs):
        if a.resume and name in state['steps'] and all(os.path.exists(os.path.join(work, o)) for o in outputs):
            print(f'[{name}] done earlier, skipped', flush=True); return
        state['steps'][name] = run_step(name, cmd, work, logdir); save()

    if 'coconut' not in state['notes']:
        state['notes']['coconut'] = extract_coconut(a.coconut, os.path.join(work, 'db', 'coconut', COCO_CSV)); save()
    step('flat', [py, os.path.join(SRC, 'prepare_legacy_exports.py'), 'flat', '--train', os.path.abspath(a.train), '--output', 'data'],
         ['data/lib_meta.pkl'])
    link = os.path.join(work, 'data', 'train.parquet')
    if not os.path.lexists(link):
        os.symlink(os.path.abspath(a.train), link)
    step('build_fps', [py, os.path.join(SRC, 'build_fps.py')], ['data/struct_fp.npy', 'data/struct_fp_meta.pkl'])
    step('build_coconut', [py, os.path.join(SRC, 'build_coconut.py')], ['db/coconut_clean.parquet'])
    step('build_dataset', [py, os.path.join(SRC, 'build_dataset.py')], ['ds/spec.npz', 'ds/split.pkl'])
    step('selected', [py, os.path.join(SRC, 'prepare_legacy_exports.py'), 'selected', '--data', 'data', '--output', 'up_train'],
         ['up_train/fp_bits.npy', 'up_train/fp_sel.npy', 'up_train/fp_meta.pkl'])

    # ---- bit-list gate (before build_pool: the pool takes its columns from up_train/fp_bits.npy)
    if 'bits' not in state['notes']:
        built = np.load(os.path.join(work, 'up_train', 'fp_bits.npy'), allow_pickle=False)
        g = bits_gate(built, pub_bits); g['action'] = 'kept rebuilt (identical)' if g['equal'] else 'replaced by the published list'
        if not g['equal']:
            shutil.copytree(os.path.join(work, 'up_train'), os.path.join(work, 'up_train_rebuilt'))
            meta = pickle.load(open(os.path.join(work, 'data', 'struct_fp_meta.pkl'), 'rb'))
            sel = select_with_bits(np.load(os.path.join(work, 'data', 'struct_fp.npy')), meta['nbits'], pub_bits)
            np.save(os.path.join(work, 'up_train', 'fp_bits.npy'), pub_bits, allow_pickle=False)
            np.save(os.path.join(work, 'up_train', 'fp_sel.npy'), sel, allow_pickle=False)
            pickle.dump({'keys': meta['keys'], 'smiles': meta['smiles'], 'nbits': int(len(pub_bits))},
                        open(os.path.join(work, 'up_train', 'fp_meta.pkl'), 'wb'), protocol=4)
        g['final_sha'] = sha256(os.path.join(work, 'up_train', 'fp_bits.npy'))
        assert g['final_sha'] == PUBLISHED_BITS_SHA
        state['notes']['bits'] = {k: (v[:50] if isinstance(v, list) else v) for k, v in g.items()}
        state['notes']['bits']['only_built_count'] = len(g['only_built']); state['notes']['bits']['only_published_count'] = len(g['only_published'])
        save()
    print('bits gate:', json.dumps(state['notes']['bits'])[:600], flush=True)
    step('build_pool', [py, os.path.join(SRC, 'build_pool.py')], ['pool_fp.npy', 'pool_mass.npy', 'pool_meta.pkl'])

    # ---- structure and split gates
    meta = pickle.load(open(os.path.join(work, 'up_train', 'fp_meta.pkl'), 'rb'))
    keys = list(meta['keys'])
    spec = np.load(os.path.join(work, 'ds', 'spec.npz'))
    six, is_val, srcrow = spec['six'], spec['is_val'], spec['src']
    sp = pickle.load(open(os.path.join(work, 'ds', 'split.pkl'), 'rb'))
    lm = pickle.load(open(os.path.join(work, 'data', 'lib_meta.pkl'), 'rb'))
    import pandas as pd
    coco = set(pd.read_parquet(os.path.join(work, 'db', 'coconut_clean.parquet')).ik14)
    rec = recompute_split(lm['inchikey14'], lm['ingest_lib'], srcrow, coco)
    sg = split_gate(six, is_val, keys, sp['VAL'], sp['forced'], recomputed=rec)
    pool_mass = np.load(os.path.join(work, 'pool_mass.npy'))
    pm = pickle.load(open(os.path.join(work, 'pool_meta.pkl'), 'rb'))
    struct_gate = dict(structures=len(keys), expected=a.expect_structs, pass_=len(keys) == a.expect_structs)
    counts = dict(raw_spectra=int(len(lm['inchikey14'])), cache_spectra=int(len(six)), cache_structures_observed=int(len(np.unique(six))),
                  legacy_cache_spectra=2334531, legacy_cache_structures_observed=273983, pool_rows=int(len(pool_mass)),
                  legacy_pool_rows=EXPECT_POOL, pool_from_train=int((pm['src'] == 0).sum()), pool_from_coconut=int((pm['src'] == 1).sum()),
                  coconut_clean_unique_ik14=len(coco), nbits=int(meta['nbits']), pool_mass_sorted=bool((np.diff(pool_mass) >= 0).all()))
    del lm, spec
    print('split gate:', json.dumps(sg), '\nstructure gate:', struct_gate, '\ncounts:', counts, flush=True)

    # ---- val keys, cache folder (hard links), BUILD.json
    os.makedirs(os.path.dirname(os.path.abspath(a.val_keys)), exist_ok=True)
    with open(a.val_keys, 'w') as f:
        f.write(''.join(k + '\n' for k in sorted(sp['VAL'])))
    cache = os.path.abspath(a.cache)
    if os.path.exists(cache):
        shutil.rmtree(cache)
    for rel in CACHE_FILES:
        os.makedirs(os.path.dirname(os.path.join(cache, rel)) or cache, exist_ok=True)
        os.link(os.path.join(work, rel), os.path.join(cache, rel))
    inputs = {'train.parquet': dict(path=os.path.abspath(a.train), bytes=os.path.getsize(a.train), sha256=sha256(a.train)),
              'coconut': dict(path=os.path.abspath(a.coconut), bytes=os.path.getsize(a.coconut), sha256=sha256(a.coconut),
                              extracted_csv_sha256=sha256(os.path.join(work, 'db', 'coconut', COCO_CSV))),
              'published_fp_bits.npy': dict(path=os.path.abspath(a.published_bits), sha256=PUBLISHED_BITS_SHA)}
    code = {os.path.relpath(os.path.join(dp, f), LEGACY): sha256(os.path.join(dp, f))
            for dp, _, fs in os.walk(LEGACY) for f in sorted(fs) if f.endswith('.py')}
    code['nets_cache.py'] = sha256(os.path.abspath(__file__))
    outputs = {rel: dict(bytes=os.path.getsize(os.path.join(cache, rel)), sha256=sha256(os.path.join(cache, rel))) for rel in CACHE_FILES}
    vk = dict(path=os.path.abspath(a.val_keys), lines=len(sp['VAL']), sha256=sha256(a.val_keys))
    import numpy, rdkit, pandas, pyarrow
    build = dict(schema='r0-eng2-legacy-cache/1', built_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                 repo=git_state(), upstream=dict(repo='https://github.com/cubres/enveda-casmi-2026', commit=UPSTREAM_COMMIT,
                                                 path='reproduction/legacy-v2'),
                 python=sys.version.split()[0], packages=dict(numpy=numpy.__version__, rdkit=rdkit.__version__, pandas=pandas.__version__,
                                                               pyarrow=pyarrow.__version__),
                 steps=list(state['steps'].values()), notes=state['notes'], gates=dict(bits=state['notes']['bits'], structures=struct_gate, split=sg),
                 counts=counts, inputs=inputs, code_sha256=code, outputs=outputs, val_keys=vk,
                 cache_bytes=sum(o['bytes'] for o in outputs.values()), wall_seconds_this_invocation=round(time.time() - T0, 1))
    json.dump(build, open(os.path.join(cache, 'BUILD.json'), 'w'), indent=1)
    ok = struct_gate['pass_'] and sg['pass']
    print(f"cache {cache}: {build['cache_bytes'] / 2**30:.2f} GiB; gates {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(main())
