"""Engine state cache of the rows driver: the frozen load_library / build_pool / build_index run once, saved as flat arrays, memory-mapped by every shard worker.

`prepare` runs the frozen casmi_engine setup exactly as `casmi_engine.main` does (load_library, build_pool,
row_p = POOL['k2i'].reindex(L['ik']), build_index), with `casmi_engine.find` resolving the three candidate tables and
`fp_bits.npy` to explicit paths (as the frozen eng_runner.py does for `fp_bits.npy`). Pool construction must include
the PubChemLite block: the frozen build_pool skips it silently on any error, so a skip fails the cache here.
Extra per-row metadata the query frames need (library, adduct, mode, instrument, collision energies) is read from
train.parquet beside it. Strings are stored as utf-8 bytes + offsets, so no pickle is written or read for the cache.
"""
import hashlib
import json
import os
import shutil
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rows_engine import E, REP_SETS

CHEBI = os.path.join('casmi-chebi-lmsd-structures', 'bio_fp.npy')
PCL = os.path.join('casmi26-pubchemlite-cc0-candidate-fingerprints', 'pubchemlite_fp.npy')
L_KEYS = ('off', 'mz', 'it', 'prec', 'nm', 'pol', 'tims', 'row_p')
MMAP = {'mz', 'it', 'off', 'rmz', 'rit', 'fp'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def table_files(coco, bio, pcl, bits):
    return {'coco_fp.npy': os.path.join(coco, 'coco_fp.npy'), 'coco_mass.npy': os.path.join(coco, 'coco_mass.npy'),
            'coco_meta.pkl': os.path.join(coco, 'coco_meta.pkl'),
            'bio_fp.npy': os.path.join(bio, 'bio_fp.npy'), 'bio_mass.npy': os.path.join(bio, 'bio_mass.npy'),
            'bio_meta.pkl': os.path.join(bio, 'bio_meta.pkl'),
            'pubchemlite_fp.npy': os.path.join(pcl, 'pubchemlite_fp.npy'),
            'pubchemlite_mass.npy': os.path.join(pcl, 'pubchemlite_mass.npy'),
            'pubchemlite_meta.pkl': os.path.join(pcl, 'pubchemlite_meta.pkl'), 'fp_bits.npy': bits}


def save_strs(path, values):
    enc = [b'' if v is None else str(v).encode('utf-8') for v in values]
    off = np.zeros(len(enc) + 1, np.int64)
    np.cumsum([len(b) for b in enc], out=off[1:])
    np.save(path + '.off.npy', off)
    np.save(path + '.utf8.npy', np.frombuffer(b''.join(enc), np.uint8))
    np.save(path + '.null.npy', np.array([v is None for v in values], bool))


def load_strs(path):
    off = np.load(path + '.off.npy')
    raw = np.load(path + '.utf8.npy').tobytes()
    null = np.load(path + '.null.npy')
    out = np.empty(len(off) - 1, dtype=object)
    for i in range(len(out)):
        out[i] = None if null[i] else raw[off[i]:off[i + 1]].decode('utf-8')
    return out


def _codes(values):
    names = sorted({v for v in values if v is not None})
    ix = {v: i for i, v in enumerate(names)}
    return np.array([-1 if v is None else ix[v] for v in values], np.int16), names


def row_meta(train):
    """Per-row library, adduct, ionization mode, instrument and collision energies (list or null), in row order."""
    f = pq.ParquetFile(train)
    lib, add, mode, ins, ce_null, ce_len, ce_val = [], [], [], [], [], [], []
    for i in range(f.num_row_groups):
        t = f.read_row_group(i, columns=['ingest_lib', 'adduct', 'ionization_mode', 'instrument_type', 'collision_energy_ev'])
        lib += t.column('ingest_lib').cast(pa.string()).to_pylist()
        add += t.column('adduct').cast(pa.string()).to_pylist()
        mode += t.column('ionization_mode').cast(pa.string()).to_pylist()
        ins += t.column('instrument_type').cast(pa.string()).to_pylist()
        ce = t.column('collision_energy_ev').combine_chunks()
        null = ce.is_null().to_numpy(zero_copy_only=False)
        o = ce.offsets.to_numpy().astype(np.int64)
        lens = np.diff(o)
        vals = ce.values.to_numpy(zero_copy_only=False)[o[0]:o[-1]].astype(np.float64)
        ce_val.append(vals[np.repeat(~null, lens)])
        ce_null.append(null)
        ce_len.append(np.where(null, 0, lens))
    ce_null = np.concatenate(ce_null)
    ce_off = np.zeros(len(ce_null) + 1, np.int64)
    np.cumsum(np.concatenate(ce_len), out=ce_off[1:])
    M = dict(ce_null=ce_null, ce_off=ce_off, ce_val=np.concatenate(ce_val))
    if len(M['ce_val']) != ce_off[-1]:
        raise RuntimeError('collision energy flattening mismatch')
    for k, v in (('lib', lib), ('adduct', add), ('mode', mode), ('instr', ins)):
        M[k], M[k + '_names'] = _codes(v)
    return M


def prepare(train, coco, bio, pcl, bits, out, workers):
    """Run the frozen engine setup once and save it under `out` (atomic: written to out.tmp, then renamed)."""
    import multiprocessing as mp
    mp.set_start_method('fork', force=True)          # build_pool's worker pool must inherit the patched find
    files = table_files(coco, bio, pcl, bits)
    resolve = {'coco_fp.npy': files['coco_fp.npy'], CHEBI: files['bio_fp.npy'], PCL: files['pubchemlite_fp.npy'],
               'fp_bits.npy': bits}

    def find(name):
        if name not in resolve:
            raise FileNotFoundError(name)
        return resolve[name]

    logs = []
    frozen_log = E.log

    def log(msg):
        logs.append(str(msg))
        frozen_log(msg)

    E.find, E.log = find, log
    t0 = time.time()
    L = E.load_library(train)
    POOL = E.build_pool(L, workers)
    if any('PubChemLite CC0 skipped' in m for m in logs):
        raise RuntimeError('frozen build_pool skipped the PubChemLite block: ' + [m for m in logs if 'skipped' in m][0])
    E.POOL = POOL
    L['row_p'] = POOL['k2i'].reindex(L['ik']).fillna(-1).values.astype(np.int64)
    I = E.build_index(L)
    t_setup = time.time() - t0
    M = row_meta(train)
    man = dict(train=dict(path=os.path.abspath(train), sha256=sha256(train)),
               tables={k: dict(path=os.path.abspath(p), sha256=sha256(p)) for k, p in files.items()},
               engine_log=logs, setup_seconds=round(t_setup, 1))
    save(out, L, M, I, POOL, man)
    man['seconds'] = round(time.time() - t0, 1)
    json.dump(man, open(os.path.join(out, 'MANIFEST.json'), 'w'), indent=1)
    E.find, E.log = find, frozen_log
    return man


def save(out, L, M, I, POOL, man):
    """Write the engine state as flat arrays (atomic: out.tmp, then renamed); `man` gains names and counts."""
    tmp = out + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for k in L_KEYS:
        np.save(os.path.join(tmp, f'L_{k}.npy'), np.asarray(L[k]))
    save_strs(os.path.join(tmp, 'L_ik'), list(L['ik']))
    for k in ('ce_null', 'ce_off', 'ce_val', 'lib', 'adduct', 'mode', 'instr'):
        np.save(os.path.join(tmp, f'M_{k}.npy'), M[k])
    np.save(os.path.join(tmp, 'I_lib_rows.npy'), I['lib_rows'])
    np.save(os.path.join(tmp, 'I_lib_nm.npy'), I['lib_nm'])
    for name in REP_SETS:
        for k, v in I[name].items():
            np.save(os.path.join(tmp, f'I_{name}_{k}.npy'), np.asarray(v))
    np.save(os.path.join(tmp, 'P_fp.npy'), POOL['fp'])
    np.save(os.path.join(tmp, 'P_mass.npy'), POOL['mass'])
    save_strs(os.path.join(tmp, 'P_keys'), list(POOL['keys']))
    save_strs(os.path.join(tmp, 'P_smiles'), list(POOL['smiles']))
    man['names'] = {k: list(M[k + '_names']) for k in ('lib', 'adduct', 'mode', 'instr')}
    man['counts'] = dict(spectra=int(len(L['prec'])), pool=int(len(POOL['mass'])), lib_rows=int(len(I['lib_rows'])),
                         reps={n: int(len(I[n]['rep'])) for n in REP_SETS}, rows_in_pool=int((np.asarray(L['row_p']) >= 0).sum()))
    json.dump(man, open(os.path.join(tmp, 'MANIFEST.json'), 'w'), indent=1)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)


def load(cache):
    """(L, M, I, POOL, manifest) from a prepared cache; the large arrays are memory-mapped read-only."""
    man = json.load(open(os.path.join(cache, 'MANIFEST.json')))

    def ld(name, key):
        return np.load(os.path.join(cache, name), mmap_mode='r' if key in MMAP else None)

    L = {k: ld(f'L_{k}.npy', k) for k in L_KEYS}
    M = {k: np.load(os.path.join(cache, f'M_{k}.npy')) for k in ('ce_null', 'ce_off', 'ce_val', 'lib', 'adduct', 'mode', 'instr')}
    for k, v in man['names'].items():
        M[k + '_names'] = v
    I = dict(lib_rows=np.load(os.path.join(cache, 'I_lib_rows.npy')), lib_nm=np.load(os.path.join(cache, 'I_lib_nm.npy')))
    for name in REP_SETS:
        I[name] = {k: ld(f'I_{name}_{k}.npy', k) for k in ('rep', 'rep_p', 'rep_nm', 'roff', 'rmz', 'rit')}
    POOL = dict(fp=ld('P_fp.npy', 'fp'), mass=np.load(os.path.join(cache, 'P_mass.npy')),
                keys=load_strs(os.path.join(cache, 'P_keys')), smiles=load_strs(os.path.join(cache, 'P_smiles')))
    return L, M, I, POOL, man


def load_ik(cache):
    return load_strs(os.path.join(cache, 'L_ik'))
