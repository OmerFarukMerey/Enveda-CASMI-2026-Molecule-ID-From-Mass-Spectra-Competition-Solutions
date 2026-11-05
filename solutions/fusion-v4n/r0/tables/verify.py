"""Compare a rebuilt engine-2 table with its public original: schema, key overlap, fingerprint / mass / SMILES equality.

Public metas are read with common.load_meta (numpy arrays and plain containers only, no code). Writes VERIFY.json next to
our table and prints a summary. `--recompute N` also re-runs fp_and_mass on the SMILES of N public rows whose packed
fingerprint differs from ours, to tell an RDKit-version difference from a SMILES difference.

usage: python solutions/fusion-v4n/r0/tables/verify.py {coco,bio,pcl} [--ours DIR] [--public DIR] [--recompute 200]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

PREFIX = {'coco': 'coco', 'bio': 'bio', 'pcl': 'pubchemlite'}
PUBLIC = {'coco': 'coconut-casmi26-prvsiyan', 'bio': 'sergiomalv__casmi-chebi-lmsd-structures',
          'pcl': 'franciscoangulo__casmi26-pubchemlite-cc0-candidate-fingerprints'}


def load(d, pre):
    meta = C.load_meta(os.path.join(d, f'{pre}_meta.pkl'))
    fp = np.load(os.path.join(d, f'{pre}_fp.npy'), allow_pickle=False)
    mass = np.load(os.path.join(d, f'{pre}_mass.npy'), allow_pickle=False)
    return meta, fp, mass


def schema(meta, fp, mass):
    return {'meta_type': type(meta).__name__, 'meta_fields': {k: [type(v).__name__, str(getattr(v, 'dtype', '')),
                                                                     len(v) if hasattr(v, '__len__') else v]
                                                                 for k, v in sorted(meta.items())},
            'fp': [str(fp.dtype), list(fp.shape)], 'mass': [str(mass.dtype), list(mass.shape)],
            'mass_sorted': bool(np.all(np.diff(mass) >= 0)), 'mass_finite': bool(np.isfinite(mass).all()),
            'unique_keys': len(set(meta['keys'])), 'rows': len(meta['keys'])}


def compare(kind, ours, public, recompute=0):
    pre = PREFIX[kind]
    mo, fo, so = load(ours, pre)
    mp, fpb, sp = load(public, pre)
    ko = {k: i for i, k in enumerate(mo['keys'])}
    kp = {k: i for i, k in enumerate(mp['keys'])}
    both = [k for k in kp if k in ko]
    io = np.array([ko[k] for k in both], np.int64); ip = np.array([kp[k] for k in both], np.int64)
    fp_eq = (fo[io] == fpb[ip]).all(1) if len(both) else np.zeros(0, bool)
    smi_o = np.asarray(mo['smiles'], dtype=object)[io]; smi_p = np.asarray(mp['smiles'], dtype=object)[ip]
    smi_eq = smi_o == smi_p
    dm = np.abs(so[io] - sp[ip])
    nbits_diff = np.unpackbits(fo[io][~fp_eq] ^ fpb[ip][~fp_eq], axis=1).sum(1) if (~fp_eq).any() else np.zeros(0)
    rep = {'ours': schema(mo, fo, so), 'public': schema(mp, fpb, sp),
           'overlap': {'both': len(both), 'ours_only': len(ko) - len(both), 'public_only': len(kp) - len(both)},
           'on_overlap': {'fp_identical': int(fp_eq.sum()), 'fp_differs': int((~fp_eq).sum()),
                          'fp_differs_bits_median': float(np.median(nbits_diff)) if len(nbits_diff) else 0.0,
                          'smiles_identical': int(smi_eq.sum()),
                          'fp_differs_where_smiles_identical': int((~fp_eq & smi_eq).sum()),
                          'mass_max_abs_diff': float(dm.max()) if len(dm) else 0.0,
                          'mass_within_1e-6': int((dm <= 1e-6).sum()), 'mass_within_1e-3': int((dm <= 1e-3).sum())},
           'examples': {'ours_only': [[k, mo['smiles'][ko[k]]] for k in list(k for k in ko if k not in kp)[:10]],
                        'public_only': [[k, mp['smiles'][kp[k]]] for k in list(k for k in kp if k not in ko)[:10]],
                        'fp_differs': [[both[j], smi_o[j], smi_p[j]] for j in np.where(~fp_eq)[0][:10]]}}
    if recompute and (~fp_eq & smi_eq).any():
        C.set_bits(np.load(os.path.join(C.out_dir('coco'), 'fp_bits.npy')))
        js = np.where(~fp_eq & smi_eq)[0][:recompute]
        same_as_ours = sum(1 for j in js if (r := C.fp_and_mass(smi_p[j])) is not None and np.array_equal(r[0], fo[io[j]]))
        rep['recompute_public_smiles'] = {'checked': len(js), 'fp_and_mass_here_equals_ours': same_as_ours}
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kind', choices=sorted(PREFIX))
    ap.add_argument('--ours')
    ap.add_argument('--public')
    ap.add_argument('--recompute', type=int, default=200)
    a = ap.parse_args()
    ours = a.ours or C.out_dir(a.kind)
    public = a.public or os.path.join(C.EXT, PUBLIC[a.kind])
    rep = compare(a.kind, ours, public, a.recompute)
    rep['paths'] = {'ours': C._rel(ours), 'public': C._rel(public)}
    with open(os.path.join(ours, 'VERIFY.json'), 'w') as fh:
        json.dump(rep, fh, indent=1, sort_keys=True, default=str)
        fh.write('\n')
    print(json.dumps({k: rep[k] for k in ('overlap', 'on_overlap')}, indent=1))
    print('rows ours', rep['ours']['rows'], 'public', rep['public']['rows'], 'recompute', rep.get('recompute_public_smiles'))


if __name__ == '__main__':
    main()
