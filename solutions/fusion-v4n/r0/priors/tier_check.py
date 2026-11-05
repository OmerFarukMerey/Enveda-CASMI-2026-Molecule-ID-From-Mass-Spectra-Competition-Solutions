"""Check the PubChem tier (ahmedberatozer/casmi26-pubchem-tier) against its published rule applied to local PubChem files.

The tier's producer is `scripts/02c_build_pubchem.py` of ahmedberatozer/casmi26-training-code (MIT): stream
Compound/Extras CID-Mass.gz (cid, formula, monoisotopic mass) and CID-SMILES.gz in CID order; keep a CID when
150 <= mass <= 1250, the formula has only C, H, N, O, P, S, F, Cl, Br, I and contains C (a charge suffix fails the
parse), the SMILES has no '.' and no isotope label `[<digits><letter>`; strip '@', '/', '\\'; sort rows by mass (stable).
This script re-implements the filter (no code of the package is imported) and, without building the SMILES buffer:
  1. keeps the float64 masses (and CIDs) of every kept row of the given files, optionally only CIDs <= --max_cid;
  2. compares them with the tier's pc_mass.npy as multisets (exact float64 equality): rows in both, only local, only tier;
  3. with --sample (pubchem_tier_sample.csv of the popularity prior: tier_row, smiles, monoisotopic_mass, pubchem_cid),
     checks that the representative CID of each sampled tier row passes the filter locally with the same stripped SMILES
     and the same mass (5 decimals).
usage: python r0/priors/tier_check.py --smiles CID-SMILES.gz --mass CID-Mass.gz --tier_mass pc_mass.npy --out DIR
                                      [--sample CSV] [--max_cid N]
"""
import argparse, array, gzip, os, re, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _build  # noqa: E402

ALLOWED = {'C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I'}
FORMULA_RE = re.compile(r'([A-Z][a-z]?)(\d*)')
ISO_RE = re.compile(r'\[\d+[A-Za-z]')
STEREO_RE = re.compile(r'[@/\\]')
LO, HI = 150.0, 1250.0


def formula_ok(f):
    pos, has_c = 0, False
    for m in FORMULA_RE.finditer(f):
        if m.start() != pos:
            return False
        pos = m.end(); el = m.group(1)
        if el not in ALLOWED:
            return False
        has_c |= el == 'C'
    return pos == len(f) and has_c


def smiles_ok(smi):
    return '.' not in smi and not ISO_RE.search(smi)


def strip(smi):
    return STEREO_RE.sub('', smi)


def scan(mass_lines, smiles_lines, max_cid=0, want=None):
    """Merge-join two CID-sorted streams; returns (masses, cids, {cid: (stripped smiles, mass)} for cids in want)."""
    masses, cids, got = array.array('d'), array.array('q'), {}
    want = want or set()
    ls = next(smiles_lines, '')
    for lm in mass_lines:
        p = lm.rstrip('\n').split('\t')
        if len(p) < 3:
            continue
        cid = int(p[0])
        if max_cid and cid > max_cid:
            break
        try:
            mass = float(p[2])
        except ValueError:
            continue
        if not (LO <= mass <= HI) or not formula_ok(p[1]):
            continue
        while ls and int(ls.split('\t', 1)[0]) < cid:
            ls = next(smiles_lines, '')
        if not ls:
            break
        q = ls.rstrip('\n').split('\t', 1)
        if int(q[0]) != cid or len(q) < 2 or not smiles_ok(q[1]):
            continue
        masses.append(mass); cids.append(cid)
        if cid in want:
            got[cid] = (strip(q[1]), mass)
    return np.frombuffer(masses, np.float64).copy(), np.frombuffer(cids, np.int64).copy(), got


def multiset_compare(local, tier):
    a = np.sort(local); b = np.asarray(tier)
    ua, ca = np.unique(a, return_counts=True); ub, cb = np.unique(b, return_counts=True)
    common, ia, ib = np.intersect1d(ua, ub, assume_unique=True, return_indices=True)
    both = int(np.minimum(ca[ia], cb[ib]).sum())
    return dict(local_rows=int(len(a)), tier_rows=int(len(b)), rows_in_both=both, only_local=int(len(a) - both),
                only_tier=int(len(b) - both))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smiles', required=True); ap.add_argument('--mass', required=True)
    ap.add_argument('--tier_mass', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--sample', default=None); ap.add_argument('--max_cid', type=int, default=0)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    import pandas as pd
    sample = pd.read_csv(a.sample, usecols=['tier_row', 'pubchem_cid', 'smiles', 'monoisotopic_mass'],
                         keep_default_na=False) if a.sample else None
    want = set(int(c) for c in sample.pubchem_cid if int(c) > 0) if sample is not None else set()
    with gzip.open(a.mass, 'rt') as fm, gzip.open(a.smiles, 'rt') as fs:
        masses, cids, got = scan(fm, iter(fs), a.max_cid, want)
    tier = np.load(a.tier_mass, mmap_mode='r', allow_pickle=False)
    res = dict(kept=int(len(masses)), max_cid_kept=int(cids.max()) if len(cids) else 0, scan_seconds=round(time.time() - t0))
    if a.max_cid:
        # a CID slice: only "local rows present in the tier" is meaningful
        u = np.unique(np.asarray(tier)); j = np.minimum(np.searchsorted(u, masses), len(u) - 1)
        res['slice'] = dict(max_cid=a.max_cid, local_rows=int(len(masses)), local_mass_found_in_tier=int((u[j] == masses).sum()))
    else:
        res['multiset'] = multiset_compare(masses, tier)
        o = np.sort(masses); u = np.unique(np.asarray(tier)); j = np.minimum(np.searchsorted(u, o), len(u) - 1)
        miss = ~(u[j] == o)
        oc = cids[np.argsort(masses, kind='stable')][miss]
        res['only_local_cid_quantiles'] = {q: int(np.percentile(oc, q)) for q in (5, 25, 50, 75, 95)} if len(oc) else {}
    if sample is not None:
        s = sample[sample.pubchem_cid > 0]
        ok_smi = ok_mass = present = 0
        for c, smi, m in zip(s.pubchem_cid.astype(int), s.smiles, s.monoisotopic_mass):
            if c in got:
                present += 1; ok_smi += got[c][0] == smi; ok_mass += round(got[c][1], 5) == round(float(m), 5)
        res['sample'] = dict(rows=int(len(sample)), with_cid=int(len(s)), rep_cid_kept_locally=present,
                             same_stripped_smiles=int(ok_smi), same_mass_5dp=int(ok_mass))
    np.save(os.path.join(a.out, 'local_kept_mass.npy'), np.sort(masses))
    inputs = dict(smiles=a.smiles, mass=a.mass, tier_mass=a.tier_mass)
    if a.sample:
        inputs['sample'] = a.sample
    _build.write_build(a.out, __file__, vars(a), inputs, dict(local_kept_mass=os.path.join(a.out, 'local_kept_mass.npy')), res, t0)
    print(res, flush=True)


if __name__ == '__main__':
    main()
