"""Shared helpers of the engine-2 table builders: paths, the engine's fingerprint featurizer, safe meta reading, BUILD.json.

The featurizer reproduces `casmi_engine.fp_and_mass` / `_fp_init` (prvsiyan's analog-propagation pipeline, public Kaggle
notebook, Apache-2.0; embedded verbatim in `nb/embed/eng/casmi_engine.py`): the raw 10,407-bit vector is Morgan radius 2
(4,096) | Morgan radius 3 (4,096) | RDKit path fingerprint maxPath 6 (2,048) | MACCS (167), the `fp_bits.npy` columns are
taken from it and packed with `np.packbits`; the mass is `Descriptors.ExactMolWt`. `tests/test_r0_tables.py` checks
bit-for-bit equality against the embedded engine function.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(os.path.dirname(HERE))
RAW_BLOCKS = (('morgan2', 4096), ('morgan3', 4096), ('rdkit6', 2048), ('maccs', 167))
RAW_BITS = sum(n for _, n in RAW_BLOCKS)            # 10,407
ENGINE_NBITS = 6930                                 # casmi_engine.pool_fps slices [:, :6930]
RDKIT_VERSION = '2026.03.3'                         # the metric pins it; every key here is computed with it

_spec = importlib.util.spec_from_file_location('_fusion_paths', os.path.join(SOL, 'tools', 'paths.py'))
paths = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(paths)
DATA = paths.DATA
R0 = os.path.join(DATA, 'r0')
EXT = os.path.join(DATA, 'external')
DIRS = {'coco': 'coconut-casmi26-candidates', 'bio': 'casmi-chebi-lmsd-structures',
        'pcl': 'casmi26-pubchemlite-cc0-candidate-fingerprints'}   # folder names the engine's finds resolve


def train_parquet() -> str:
    """Competition train.parquet: the /kaggle/input mirror if present, else the research layout data/raw/."""
    p = os.path.join(paths.COMP, 'train.parquet')
    return p if os.path.exists(p) else os.path.join(DATA, 'raw', 'train.parquet')


def out_dir(kind: str) -> str:
    return os.path.join(R0, DIRS[kind])


def check_rdkit() -> str:
    from rdkit import rdBase
    if rdBase.rdkitVersion != RDKIT_VERSION:
        raise RuntimeError(f'RDKit {rdBase.rdkitVersion} found, {RDKIT_VERSION} required (keys must match the metric)')
    return rdBase.rdkitVersion


# ------------------------------------------------------------------ featurizer (casmi_engine.fp_and_mass)
_G: dict = {}


def _generators():
    if 'm2' not in _G:
        from rdkit import RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        RDLogger.DisableLog('rdApp.*')
        _G['m2'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
        _G['m3'] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
        _G['rk'] = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
    return _G['m2'], _G['m3'], _G['rk']


def raw_fingerprint(mol) -> np.ndarray:
    """uint8 0/1 vector of RAW_BITS for an RDKit mol (the concatenation casmi_engine.fp_and_mass indexes)."""
    from rdkit.Chem import MACCSkeys
    m2, m3, rk = _generators()
    return np.concatenate([m2.GetFingerprintAsNumPy(mol).astype(np.uint8), m3.GetFingerprintAsNumPy(mol).astype(np.uint8),
                           rk.GetFingerprintAsNumPy(mol).astype(np.uint8),
                           np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)])


def set_bits(bits) -> None:
    _G['bits'] = np.asarray(bits)


def fp_and_mass(smi: str):
    """(packed selected bits uint8[ceil(nbits/8)], ExactMolWt) or None; same contract as casmi_engine.fp_and_mass."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    _generators()
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return np.packbits(raw_fingerprint(m)[_G['bits']]), float(ExactMolWt(m))
    except Exception:
        return None


def _init_worker(bits):
    set_bits(bits)
    _generators()


def _fp_chunk(smis):
    return [fp_and_mass(s) for s in smis]


def fingerprint_all(smiles, bits, workers: int, chunk: int = 2000):
    """fp_and_mass over a list in input order (worker pool; the result order does not depend on scheduling)."""
    parts = [list(smiles[i:i + chunk]) for i in range(0, len(smiles), chunk)]
    if workers <= 1:
        _init_worker(bits)
        return [r for p in parts for r in _fp_chunk(p)]
    with Pool(workers, initializer=_init_worker, initargs=(np.asarray(bits),)) as pool:
        return [r for p in pool.map(_fp_chunk, parts) for r in p]


def parallel_map(fn, items, workers: int, chunk: int = 2000):
    """fn(list) -> list over chunks of items, order kept."""
    parts = [list(items[i:i + chunk]) for i in range(0, len(items), chunk)]
    if workers <= 1:
        return [r for p in parts for r in fn(p)]
    with Pool(workers) as pool:
        return [r for p in pool.map(fn, parts) for r in p]


def pack_table(results, nbits: int):
    """results of fp_and_mass -> (ok mask, fp uint8[n_ok, ceil(nbits/8)], mass float64[n_ok])."""
    ok = np.array([r is not None for r in results], bool)
    nb = (nbits + 7) // 8
    fp = np.stack([r[0] for r in results if r is not None]) if ok.any() else np.zeros((0, nb), np.uint8)
    mass = np.array([r[1] for r in results if r is not None], np.float64)
    return ok, fp, mass


# ------------------------------------------------------------------ metas
class _MetaUnpickler(pickle.Unpickler):
    """Only plain containers and numpy arrays; anything else (code) is refused. Used for every meta we read."""
    OK = {('numpy._core.multiarray', '_reconstruct'), ('numpy.core.multiarray', '_reconstruct'),
          ('numpy', 'ndarray'), ('numpy', 'dtype')}

    def find_class(self, module, name):
        if (module, name) in self.OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'refused global {module}.{name}')


def load_meta(path: str) -> dict:
    with open(path, 'rb') as fh:
        return _MetaUnpickler(fh).load()


def save_meta(path: str, meta: dict) -> None:
    with open(path, 'wb') as fh:
        pickle.dump(meta, fh, protocol=4)


def train_keys(path: str) -> set:
    import pyarrow.parquet as pq
    return set(pq.read_table(path, columns=['inchikey14']).column(0).drop_null().to_pylist())


# ------------------------------------------------------------------ provenance
def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _rel(path: str) -> str:
    p = os.path.abspath(path)
    d = os.path.abspath(DATA)
    return 'data/' + os.path.relpath(p, d) if p.startswith(d + os.sep) else p


def git_commit() -> dict:
    def run(*a):
        return subprocess.run(['git', *a], cwd=SOL, capture_output=True, text=True).stdout.strip()
    rel = os.path.relpath(HERE, run('rev-parse', '--show-toplevel') or SOL)
    return {'commit': run('rev-parse', 'HEAD'), 'tables_dir_dirty_or_untracked': bool(run('status', '--porcelain', '--', HERE)),
            'tables_dir': rel}


def write_build(out: str, inputs: dict, outputs: list, counts: dict, rules: dict, started: float, extra: dict | None = None):
    """BUILD.json next to the outputs: command, git commit, input / output sha256, row counts, rules, versions, seconds."""
    from rdkit import rdBase
    rec = {
        'command': ['python', os.path.relpath(os.path.abspath(sys.argv[0]), paths.REPO)] + sys.argv[1:],
        'git': git_commit(),
        'built_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'seconds': round(time.time() - started, 1),
        'inputs': {k: {'path': _rel(v), 'sha256': sha256(v), 'bytes': os.path.getsize(v)} for k, v in inputs.items()},
        'outputs': {os.path.basename(p): {'sha256': sha256(p), 'bytes': os.path.getsize(p)} for p in outputs},
        'counts': counts, 'rules': rules,
        'versions': {'python': sys.version.split()[0], 'rdkit': rdBase.rdkitVersion, 'numpy': np.__version__},
    }
    if extra:
        rec.update(extra)
    with open(os.path.join(out, 'BUILD.json'), 'w') as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)
        fh.write('\n')
    return rec
