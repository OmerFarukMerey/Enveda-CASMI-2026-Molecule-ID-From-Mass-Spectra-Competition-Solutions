"""B1: do mass-matched BRICS recombinations of a molecule's spectral-analog parents reach its true structure?

Pre-registration and result: ../EXPERIMENTS.md, "2026-12-05: B1". Panels: (a) the 250 enveda-np-examples structures (their own
train spectra), (b) vh3's 120 h3 molecules (reported only). Parents = V66AG `neighbours()`; products = RDKit BRICSBuild over the
parents' fragments, kept within 10 ppm of a query neutral mass; analog reach = V66AG `generate_candidates` of the same parents.
Usage: python brics_reach.py [--workers 6]   ->   scratch/brics/brics_reach.json, scratch/brics/rows.parquet
"""
import argparse
import gc
import json
import multiprocessing as mp
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import BRICS, rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'analog'))
import common as C  # noqa: E402
from analog_core import ADDUCT_MASS, generate_candidates, neighbours  # noqa: E402
from extlib_conflict import to_k14  # noqa: E402

RDLogger.DisableLog('rdApp.*')
VH = C.REPO / 'scratch/vt-tier/own/vh'
OUT = C.REPO / 'scratch/brics'
PPM, MAX_PRODUCTS, MAX_SECONDS, DEPTH, LEAK_SIM = 10.0, 200_000, 90.0, 3, 0.999
NEED_SHARE, NEED_SCAFFOLDS, MAX_MEDIAN_KEPT = 0.05, 3, 5000
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
COLS = ['inchikey14', 'normalized_smiles', 'ms2_mzs', 'ms2_normalized_intensities', 'base_peak_intensity', 'adduct',
        'ionization_mode', 'precursor_mz', 'ingest_lib']
_LIB = None


def neutral_masses(q):
    return sorted({round(p - ADDUCT_MASS[a], 5) for a, p, _, _ in q if a in ADDUCT_MASS})


def brics_products(parents, masses):
    """Mass-matched BRICS recombinations of the parents' fragments: (kept SMILES set, products built, seconds)."""
    frags = set()
    for smi in parents:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            frags |= set(BRICS.BRICSDecompose(m))
    mols = [f for f in (Chem.MolFromSmiles(s) for s in sorted(frags)) if f is not None]
    kept, n, t0 = set(), 0, time.time()
    if not mols or not masses:
        return kept, 0, 0.0
    lo = [mm * (1 - PPM * 1e-6) for mm in masses]
    hi = [mm * (1 + PPM * 1e-6) for mm in masses]

    class _Cap(BaseException):  # not an Exception, so the per-product handlers below cannot swallow it
        pass

    def _stop(*_):
        raise _Cap

    signal.signal(signal.SIGALRM, _stop)
    signal.alarm(int(MAX_SECONDS))  # BRICSBuild can spend minutes between two yields; the cap must hold inside it too
    try:
        for prod in BRICS.BRICSBuild(mols, maxDepth=DEPTH):
            n += 1
            if n >= MAX_PRODUCTS:
                break
            try:
                prod.UpdatePropertyCache(strict=False)
                w = CalcExactMolWt(prod)
            except Exception:  # noqa: BLE001 - an unbuildable product is skipped
                continue
            if any(a <= w <= b for a, b in zip(lo, hi)):
                try:
                    Chem.SanitizeMol(prod)
                    kept.add(Chem.MolToSmiles(prod))
                except Exception:  # noqa: BLE001
                    continue
    except _Cap:
        pass
    finally:
        signal.alarm(0)
    return kept, n, time.time() - t0


def work(job):
    panel, mid, truth_smi, q = job
    lib = _LIB
    truth = to_k14(truth_smi)
    tf = GEN.GetFingerprint(Chem.MolFromSmiles(truth_smi))
    nb = neighbours(lib, q)
    keep = []
    for row in nb:
        smi = lib.structs.smiles[row[0]]
        pm = Chem.MolFromSmiles(smi)
        if pm is None or DataStructs.TanimotoSimilarity(tf, GEN.GetFingerprint(pm)) >= LEAK_SIM or to_k14(smi) == truth:
            continue
        keep.append(row)
    parents = [lib.structs.smiles[r[0]] for r in keep]
    cands = generate_candidates(lib, keep) if keep else pd.DataFrame(columns=['smiles'])
    analog_hit = truth in {to_k14(s) for s in set(cands.smiles)}
    kept, built, secs = brics_products(parents, neutral_masses(q))
    brics_hit = truth in {to_k14(s) for s in kept}
    try:
        scaf = MurckoScaffoldSmiles(smiles=truth_smi)
    except Exception:  # noqa: BLE001
        scaf = truth_smi
    return dict(panel=panel, mol=mid, n_parents=len(parents), analog_cands=int(cands.smiles.nunique()) if len(cands) else 0,
                brics_built=built, brics_kept=len(kept), seconds=round(secs, 1), analog_hit=analog_hit,
                brics_hit=brics_hit, scaffold=scaf)


def main():
    global _LIB
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--limit', type=int, default=0, help='smoke test: first N molecules per panel')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ans = pd.read_csv(VH / 'answers.csv')
    np_rows = pq.read_table(C.TRAIN, columns=COLS, filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    drop = set(ans.inchikey14) | set(np_rows.inchikey14)
    _LIB = C.without(C.load_library(), drop)
    jobs = [('np', k, g.normalized_smiles.iloc[0], C.qspecs_of(g)) for k, g in np_rows.groupby('inchikey14')]
    te = pd.read_parquet(VH / 'test.parquet')
    for r in ans[ans.group == 'h3'].itertuples(index=False):
        jobs.append(('h3', r.molecule_id, r.smiles, C.qspecs_of(te[te.molecule_id == r.molecule_id])))
    del np_rows, te
    if a.limit:
        jobs = [j for p in ('np', 'h3') for j in [x for x in jobs if x[0] == p][:a.limit]]
    print(f'{len(jobs)} molecules', flush=True)
    gc.collect()
    gc.freeze()
    rows = []
    with mp.get_context('fork').Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(work, jobs, chunksize=2)):
            rows.append(r)
            if n % 25 == 0:
                print(f'  {n}/{len(jobs)}', flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / 'rows.parquet')
    rep = {}
    for panel, g in df.groupby('panel'):
        new = g[g.brics_hit & ~g.analog_hit]
        rep[panel] = dict(molecules=len(g), with_parents=int((g.n_parents > 0).sum()), analog_reach=int(g.analog_hit.sum()),
                          brics_reach=int(g.brics_hit.sum()), brics_only=len(new), brics_only_scaffolds=int(new.scaffold.nunique()),
                          median_kept=float(g.brics_kept.median()), p90_kept=float(g.brics_kept.quantile(0.9)),
                          median_seconds=float(g.seconds.median()))
    a_ = rep.get('np', {})
    rep['gate'] = dict(share=a_.get('brics_only', 0) / max(1, a_.get('molecules', 1)),
                       PASS=a_.get('brics_only', 0) >= NEED_SHARE * a_.get('molecules', 0)
                       and a_.get('brics_only_scaffolds', 0) >= NEED_SCAFFOLDS and a_.get('median_kept', 1e9) <= MAX_MEDIAN_KEPT)
    print(json.dumps(rep, indent=2))
    (OUT / 'brics_reach.json').write_text(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()
