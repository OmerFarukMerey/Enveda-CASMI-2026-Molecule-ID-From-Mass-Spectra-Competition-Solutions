"""Build SIMX on COSU (0.534): ICEBERG and GLACIER as a formula-local 20 % column inside cosmorin's cell 39 (ranks 2-25, KEEP1).

Plan and reading: ../EXPERIMENTS.md, "Lead (12-12): keep probing".
Usage: python build_simx.py   ->   scratch/probes/casmi26-sub-simx/
"""
from build_swap import build, REPO
OLD1 = "        'v11': _c2s.get('_v11_out') or {},"
NEW1 = OLD1 + "\n        'ice': _c2s.get('_ice_out') or {},   # ours (SIMX)\n        'gl': _c2s.get('_gl_out') or {},     # ours (SIMX)"
OLD2 = "        z_lin = n5._zscore(lin, valid)"
NEW2 = '''        # ours (SIMX): ICEBERG and GLACIER, z-scored within each formula group, as a 20% column on covered lists
        _sx = []
        for _sk in ("ice", "gl"):
            _sd = (jn4_src.get(_sk) or {}).get(mid) or {}
            _a = np.array([float(_sd[s]) if _sd.get(s) is not None else np.nan for s in top25], dtype=np.float64)
            if np.isfinite(_a).sum() >= 2:
                _z = np.zeros(K, dtype=np.float64)
                _fm = [fm_map.get(s) for s in top25]
                for _f in {f for f in _fm if f}:
                    _ix = np.array([i for i, f in enumerate(_fm) if f == _f and np.isfinite(_a[i])], dtype=int)
                    if len(_ix) >= 2 and float(np.std(_a[_ix])) > 1e-9:
                        _z[_ix] = (_a[_ix] - _a[_ix].mean()) / _a[_ix].std()
                if np.any(_z != 0):
                    _sx.append(_z)
        if _sx:
            audit["n_simx"] = audit.get("n_simx", 0) + 1
            lin = 0.8 * n5._zscore(lin, valid) + 0.2 * np.mean(_sx, axis=0)
''' + OLD2
if __name__ == '__main__':
    build(REPO/'scratch/probes/casmi26-sub-cosu', 'casmi26-sub-simx', own=False, patches=[OLD1+'=>'+NEW1, OLD2+'=>'+NEW2], out=REPO/'scratch/probes')
