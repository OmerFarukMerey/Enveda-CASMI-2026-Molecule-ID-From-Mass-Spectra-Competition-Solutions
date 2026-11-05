"""Rebuild the synonym prior (`*_lsynonyms.npy`) of the popularity prior from PubChem CID-Synonym-filtered.gz and compare.

dmitriigluzdov/casmi26-pubchem-popularity-prior added `pc_lsynonyms`, `pool_lsynonyms` (2026-10-19) and
`delta_pc_lsynonyms`, `growth_pc_lsynonyms` (2026-10-20) without a script. Its stated rule (TECHNICAL_NOTES.md,
"Synonym and parent method"; PUBCHEM_EXTRAS.json): natural log1p of the number of records in PubChem
`Compound/Extras/CID-Synonym-filtered.gz` for the row's existing representative CID (`*_cid.npy`), float16; no
aggregation over stereo CIDs; 0 for cid 0 or no synonym. The author used the 2026-10-18 snapshot (md5
d78a86fea4e567d9d53f1514e0418722); PubChem replaces the file weekly, so a later snapshot reproduces the rule, not
every value. This script reports how many rows agree.

usage: python r0/priors/pop_synonyms.py --synonyms CID-Synonym-filtered.gz --pop DIR --out DIR [--ref DIR]
  --pop  directory with pc_cid.npy, pool_cid.npy, delta_pc_cid.npy, growth_pc_cid.npy (and the published
         *_lsynonyms.npy for the comparison; override with --ref). Writes four *_lsynonyms.npy and <out>/BUILD.json.
"""
import argparse, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _build  # noqa: E402

PREFIXES = ('pc', 'pool', 'delta_pc', 'growth_pc')


def count_records(path, chunk=20_000_000):
    """Per-CID record counts of a two-column (cid, text) tab file, gzip or plain; returns uint32 array indexed by CID."""
    import pandas as pd
    counts = np.zeros(1, np.uint32); n = 0
    for ch in pd.read_csv(path, sep='\t', header=None, usecols=[0], names=['cid'], dtype={'cid': np.int64},
                          chunksize=chunk, quoting=3, na_filter=False, engine='c'):
        c = ch.cid.to_numpy()
        m = int(c.max()) + 1
        if m > len(counts):
            counts = np.concatenate([counts, np.zeros(m - len(counts), np.uint32)])
        counts += np.bincount(c, minlength=len(counts)).astype(np.uint32)
        n += len(c)
    return counts, n


def lsyn(cid, counts):
    cid = np.asarray(cid, np.int64)
    ok = (cid > 0) & (cid < len(counts))
    n = np.zeros(len(cid), np.float64); n[ok] = counts[cid[ok]]
    return np.log1p(n).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--synonyms', required=True); ap.add_argument('--pop', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--ref', default=None)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); ref = a.ref or a.pop
    counts, nrec = count_records(a.synonyms)
    inputs, outputs = dict(synonyms=a.synonyms), {}
    result = dict(records=int(nrec), cids_with_synonyms=int((counts > 0).sum()), compare={})
    for prefix in PREFIXES:
        cp = os.path.join(a.pop, f'{prefix}_cid.npy'); inputs[f'{prefix}_cid'] = cp
        new = lsyn(np.load(cp, mmap_mode='r', allow_pickle=False), counts)
        p = os.path.join(a.out, f'{prefix}_lsynonyms.npy'); np.save(p, new); outputs[f'{prefix}_lsynonyms'] = p
        rp = os.path.join(ref, f'{prefix}_lsynonyms.npy')
        if os.path.exists(rp):
            r = np.load(rp, mmap_mode='r', allow_pickle=False); inputs[f'ref_{prefix}_lsynonyms'] = rp
            rr = np.asarray(r); eq = rr == new
            result['compare'][prefix] = dict(
                rows=int(len(new)), equal_rows=int(eq.sum()), equal_fraction=float(eq.mean()) if len(new) else 1.0,
                ref_nonzero=int((rr > 0).sum()), new_nonzero=int((new > 0).sum()),
                mean_abs_diff=float(np.abs(rr.astype(np.float64) - new.astype(np.float64)).mean()) if len(new) else 0.0,
                ref_zero_new_nonzero=int(((rr == 0) & (new > 0)).sum()), ref_nonzero_new_zero=int(((rr > 0) & (new == 0)).sum()),
                byte_identical=_build.sha256(rp) == _build.sha256(p))
    _build.write_build(a.out, __file__, vars(a), inputs, outputs, result, t0)
    for k, v in result['compare'].items():
        print(k, v, flush=True)


if __name__ == '__main__':
    main()
