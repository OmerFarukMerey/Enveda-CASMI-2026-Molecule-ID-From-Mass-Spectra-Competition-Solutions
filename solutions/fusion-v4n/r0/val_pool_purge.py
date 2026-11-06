"""Frozen-side helpers of build_r0.py --validation mix --val-pool-purge: purged answers behave like PubChem-only answers.

Pasted by r0/validation.py into frozen cell 30 (after the validation switch), so it runs in the frozen pipeline's process
with its globals (os, json, pd, COMP); also imports locally for tests (set COMP and call setup()). The patches in
validation.POOL_PURGE_PATCHES call the four functions below at frozen cells 32 (engine 2), 34 (PubChem channel module
and runner) and 39 (engine 1), and outer cell 15 reads the key file. Standard library, pandas and RDKit only.
"""
import json
import os

R0_VAL_EMU_FILE = '/kaggle/working/val_emu_keys.json'
R0_VAL_EMU = set()
R0_VAL_EMU_STATS = {}
_R0_MK = {}

# appended to probe_core2.py (the PubChem channel module of its worker processes)
R0_VAL_PC_PATCH = (
    "\n\n# R0 validation --val-pool-purge: emulated answers are not pool structures for the PubChem channel\n"
    "_r0_val_init_worker = init_worker\n"
    "def init_worker(*a, **k):\n"
    "    _r0_val_init_worker(*a, **k)\n"
    "    import json as _rj\n"
    "    _W['pool_keys'] = _W['pool_keys'] - set(_rj.load(open(os.environ['R0_VAL_EMU_KEYS'])))\n")
_RUN_A = "    pfp = np.load(os.path.join(POOL_DIR, 'pool_fp.npy'), mmap_mode='r')\n"
_RUN_A_ADD = ("    _r0_emu = set(json.load(open(os.environ['R0_VAL_EMU_KEYS'])))\n"
              "    _r0_mask = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['key']).key.isin(_r0_emu).values\n")
_RUN_B = "            best = float((F @ z.astype(np.float64)).max())\n"
_RUN_B_NEW = ("            _fz = F @ z.astype(np.float64)\n"
              "            _fz[_r0_mask[a:b]] = -np.inf\n"
              "            best = float(_fz.max()) if np.isfinite(_fz).any() else float('nan')\n")


def r0_val_metric_key(smiles):
    """Metric key (RDKit: RemoveStereochemistry, TautomerEnumerator().Canonicalize, InChIKey[:14]) or None."""
    if smiles not in _R0_MK:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog('rdApp.*')
        k = None
        try:
            m = Chem.MolFromSmiles(str(smiles))
            if m is not None:
                Chem.RemoveStereochemistry(m)
                k = Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(m))[:14] or None
        except Exception:
            k = None
        _R0_MK[smiles] = k
    return _R0_MK[smiles]


def r0_val_setup(comp, key_file=R0_VAL_EMU_FILE):
    """Emulated keys of the 'purged' answers in comp/val_labels.csv: pool key, InChIKey14 and metric key of each.
    Writes them to key_file and R0_VAL_EMU_KEYS (read by the PubChem worker, the runner and the MIDX layer)."""
    import pandas as pd
    lab = pd.read_csv(os.path.join(comp, 'val_labels.csv'), dtype=str)
    emu = lab[lab.val_class == 'purged']
    keys = set(emu.metric_key_pool.dropna()) | set(emu.inchikey14.dropna()) | {r0_val_metric_key(s) for s in emu.smiles}
    R0_VAL_EMU.clear()
    R0_VAL_EMU.update(k for k in keys if isinstance(k, str) and len(k) == 14)
    with open(key_file, 'w') as f:
        json.dump(sorted(R0_VAL_EMU), f)
    os.environ['R0_VAL_EMU_KEYS'] = key_file
    R0_VAL_EMU_STATS.clear()
    R0_VAL_EMU_STATS.update(answers=int(len(emu)), keys=len(R0_VAL_EMU), engine2_rows_dropped=0, engine1_rows_skipped=0)
    return R0_VAL_EMU_STATS


def r0_val_drop_eng(v):
    """An engine-2 list entry {smiles, keys, ...} without rows whose key or metric key is emulated."""
    smi, keys = list(v.get('smiles') or []), list(v.get('keys') or [])
    keep = [i for i, s in enumerate(smi)
            if not ((i < len(keys) and keys[i] in R0_VAL_EMU) or r0_val_metric_key(s) in R0_VAL_EMU)]
    R0_VAL_EMU_STATS['engine2_rows_dropped'] = R0_VAL_EMU_STATS.get('engine2_rows_dropped', 0) + len(smi) - len(keep)
    out = dict(v, smiles=[smi[i] for i in keep])
    if len(keys) == len(smi):
        out['keys'] = [keys[i] for i in keep]
    return out


def r0_val_skip_pool(pid, key):
    """True for an engine-1 pool candidate (pid >= 0) with an emulated key; generated rows (pid < 0) stay."""
    hit = int(pid) >= 0 and key in R0_VAL_EMU
    R0_VAL_EMU_STATS['engine1_rows_skipped'] = R0_VAL_EMU_STATS.get('engine1_rows_skipped', 0) + int(hit)
    return hit


def r0_val_runner(text):
    """pc_runner.py source whose best_pool_fz ignores pool rows with an emulated key."""
    assert text.count(_RUN_A) == 1 and text.count(_RUN_B) == 1, 'R0 validation: pc_runner anchors moved'
    return text.replace(_RUN_A, _RUN_A + _RUN_A_ADD).replace(_RUN_B, _RUN_B_NEW)
