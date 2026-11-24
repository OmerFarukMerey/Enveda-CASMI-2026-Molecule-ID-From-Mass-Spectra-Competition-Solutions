"""vh3 stage 2 and 3 of the H3 selection: a local shortlist (no spectra), then the pick on Kaggle (spectra), then the assembled selection file.

H3 = simulated class 3 for the virtual tier (~120 molecules): fold-0 structures that are one tier-transform away from another pool
structure (stage 1: vh3_h3_structures.py), natural-product-like where possible, with query spectra chosen like vh2's nphard.
  shortlist (local, needs data/input pool files + stage-1 json + vh2_selection.json): a parent that is not held out, mass 250-800 Da;
            natural-product-like = pool source 3 (also in a
            COCONUT / LOTUS table) or, for source 1, `nplike` (Fsp3 >= 0.25, >= 1 stereocentre, >= 2 rings, >= 15 heavy atoms, no
            halogen); seeded subsample.
  pick      (Kaggle, `vh3_select_kernel.py`, needs train.parquet and engine 2's mass tables): spectra rules of vh2's nphard (timsTOF /
            Q-TOF-type instrument, adduct in the visible test's set, collision energy 20-60 eV, >= 5 peaks, precursor within 5 ppm
            of the structure's mass), not an enveda-180 / enveda-np-examples structure, engine 2 has a structure within 25 ppm
            and the mass is <= 1292.6554; half source 3, half source 1 (`nplike`; source 3 fills up when source 1 runs short); chain check: every H3 truth keeps a parent that is not
            held out (selected or vh2's 300).
  assemble  vh2's 300 + the h3 group -> vh3_selection.json (what build_vh3.py embeds); adds nbr_sim = best other-pool-structure Morgan-2
            Tanimoto of each truth (local, parses the pool), for the report's terciles.
usage: python solutions/vt-tier/harness/vh3_select_h3.py shortlist --structures s.json --out shortlist.json
       python solutions/vt-tier/harness/vh3_select_h3.py assemble --pick h3_pick.json --out solutions/vt-tier/harness/vh3_selection.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if len(HERE.parents) > 2 else HERE      # a Kaggle script sits at /kaggle/src
SEED = 20261125
N_H3, N_SRC3 = 120, 60
TOF_RE = r'(?i)(q-?tof|timstof|maxis|^esi-tof$|^lc-esi-tof$|lc-q-tof)'          # vh2's nphard rule
CE_LO, CE_HI, MIN_PEAKS, MAX_PPM = 20.0, 60.0, 5, 5.0
MAX_TARGET = 1292.6554
MASS_LO, MASS_HI = 250.0, 800.0
DELTA = {'[M+H]+': 1.00727645, '[M-H]-': -1.00727645, '[M+CH2O2-H]-': 44.99820285, '[M+Na]+': 22.9892207,
         '[M+NH4]+': 18.03382555, '[M+K]+': 38.9631581, '[M+Cl]-': 34.96940126}


def nplike(smiles: str) -> bool:
    """Crude natural-product-likeness for structures no NP table lists: Fsp3 >= 0.25, >= 1 stereocentre, >= 2 rings, >= 15 heavy atoms, no halogen."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    m = Chem.MolFromSmiles(smiles)
    if m is None or m.GetNumHeavyAtoms() < 15 or any(a.GetSymbol() in ('F', 'Cl', 'Br', 'I') for a in m.GetAtoms()):
        return False
    return (rdMolDescriptors.CalcFractionCSP3(m) >= 0.25 and rdMolDescriptors.CalcNumRings(m) >= 2
            and len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)) >= 1)


def drop_chain(chosen, parents):
    """Keys of `chosen` that keep a parent outside `chosen`; parents: {key: set of parent keys}. Iterates to a fixed point."""
    chosen = set(chosen)
    while True:
        bad = {k for k in chosen if not (parents[k] - chosen)}
        if not bad:
            return chosen
        chosen -= bad


def eligible_spectra(train, vis_adducts, mass):
    """Inchikey14s of `train` (DataFrame: inchikey14, instrument_type, adduct, collision_energy_ev, num_peaks, precursor_mz, ingest_lib) that
    have >= 1 spectrum meeting vh2's nphard rule against the exact masses `mass` {ik14: Da}, and no enveda-180 / np-examples row."""
    import pandas as pd
    t = train[train['inchikey14'].isin(set(mass))]
    bad = set(t.loc[t['ingest_lib'].isin(['enveda-180', 'enveda-np-examples']), 'inchikey14'])
    ce = t['collision_energy_ev'].map(lambda v: float(np.mean(v)) if v is not None and len(v) else np.nan)
    ex = t['inchikey14'].map(mass)
    ppm = ((t['precursor_mz'] - t['adduct'].map(DELTA) - ex) / ex * 1e6).abs()
    ok = (t['instrument_type'].fillna('').str.contains(TOF_RE, regex=True) & t['adduct'].isin(vis_adducts) & (t['num_peaks'].fillna(0) >= MIN_PEAKS)
          & ce.between(CE_LO, CE_HI) & (ppm <= MAX_PPM))
    return set(t.loc[ok, 'inchikey14']) - bad


def pick(items, ok_spectra, ok_engine2, held_keys, seed=SEED, n=N_H3, n_src3=N_SRC3):
    """items: shortlist rows (ik14, key, src, nplike, parents: [keys]). Returns the chosen rows, sorted by ik14.
    Half source 3, the rest source 1 with nplike; a chain check keeps every truth a parent outside the chosen set and held_keys."""
    pool = [x for x in items if x['ik14'] in ok_spectra and ok_engine2(x) and (set(x['parents']) - set(held_keys))]
    rng = np.random.default_rng(seed)
    s3 = sorted([x for x in pool if x['src'] == 3], key=lambda x: x['ik14'])
    s1 = sorted([x for x in pool if x['src'] == 1 and x['nplike']], key=lambda x: x['ik14'])
    order = lambda xs: [xs[i] for i in rng.permutation(len(xs))]
    want3 = min(n_src3, len(s3))
    # half source 3, half source 1; when source 1 runs short, source 3 fills up to n
    cand = order(s3)[:n + 40] + order(s1)[:n - want3 + 40]                     # spares for the chain check
    parents = {x['key']: set(x['parents']) - set(held_keys) for x in cand}
    keep = drop_chain({x['key'] for x in cand}, parents)
    chosen = [x for x in cand if x['key'] in keep]
    c1 = [x for x in chosen if x['src'] == 1][:n - want3]
    c3 = [x for x in chosen if x['src'] == 3][:n - len(c1)]          # source 1 is short after the spectra rules: source 3 fills up to n
    out = c3 + c1
    parents = {x['key']: set(x['parents']) - set(held_keys) for x in out}
    assert drop_chain({x['key'] for x in out}, parents) == {x['key'] for x in out}, 'chain check after truncation'
    return sorted(out, key=lambda x: x['ik14'])


def run_pick(items, vh2, train, e2):
    """The kernel's job as one function: shortlist rows + vh2 selection + train DataFrame (inchikey14, spectra columns, ingest_lib) + sorted engine-2
    masses -> the pick dict written as h3_pick.json (keys, masses, metric keys, meta, twins, rows removed by the complete hold-out)."""
    assert len(train) == vh2['n_train_rows'], (len(train), vh2['n_train_rows'])
    win = lambda m: int(np.searchsorted(e2, m * (1 + 2.5e-5)) - np.searchsorted(e2, m * (1 - 2.5e-5)))
    ok = eligible_spectra(train, vh2['vis_adducts'], {x['ik14']: x['mass'] for x in items})
    chosen = pick(items, ok, lambda x: x['mass'] <= MAX_TARGET and win(x['mass']) > 0, set(vh2['mkey'].values()) | set(vh2['mass']))
    held = set(vh2['mass']) | {x['ik14'] for x in chosen}
    twins = sorted({t for x in chosen for t in x['twins']} - held)
    drop = held | set(vh2['twin_keys']) | set(twins)
    return dict(h3=dict(keys=[x['ik14'] for x in chosen], mass={x['ik14']: x['mass'] for x in chosen}, mkey={x['ik14']: x['key'] for x in chosen},
                        meta={x['ik14']: dict(src=x['src'], row=x['row'], parents=x['parents'], nplike=x['nplike']) for x in chosen}),
                twin_keys=twins, rows_removed=int(train['inchikey14'].isin(drop).sum()), n_train_rows=int(len(train)),
                stats=dict(shortlist=len(items), spectra_ok=len(ok), chosen=len(chosen), src3=sum(x['src'] == 3 for x in chosen), src1=sum(x['src'] == 1 for x in chosen)))


def shortlist(structures, pool_meta, train_structs, vh2_sel, seed=SEED, n3=5000, n1=5000):
    """Stage-1 candidates -> compact shortlist rows [{ik14, key, src, mass, smiles, nplike, parents, twins, row}]."""
    held_ik = set(vh2_sel['mass']) | set(vh2_sel['twin_keys'])
    held_key = set(vh2_sel['mkey'].values()) | set(vh2_sel['mass'])
    ts = train_structs.set_index('sid')
    by_key = train_structs.groupby('key')['inchikey14'].agg(lambda s: sorted(set(s))).to_dict()
    rows = []
    for c in structures['candidates']:
        r = pool_meta.iloc[c['row']]
        ik = ts['inchikey14'].get(int(r['train_sid'])) if r['train_sid'] >= 0 else None
        pk = sorted({p['key'] for p in c['parents'] if p['key'] not in held_key})
        if ik is None or ik in held_ik or not pk or not (MASS_LO <= r['mass'] <= MASS_HI):
            continue
        rows.append(dict(ik14=ik, key=c['key'], src=int(r['src']), mass=round(float(r['mass']), 6), smiles=c['smiles'], parents=pk,
                         twins=[x for x in by_key.get(c['key'], []) if x != ik], row=int(c['row'])))
    rng = np.random.default_rng(seed)
    for x in rows:
        x['nplike'] = bool(x['src'] == 1 and nplike(x['smiles']))
    s3 = [x for x in rows if x['src'] == 3]
    s1 = [x for x in rows if x['src'] == 1 and x['nplike']]
    keep = [s3[i] for i in rng.permutation(len(s3))[:n3]] + [s1[i] for i in rng.permutation(len(s1))[:n1]]
    keep.sort(key=lambda x: x['ik14'])
    return keep, dict(eligible_src3=len(s3), eligible_src1_nplike=len(s1), shortlisted=len(keep))


def nbr_sims(rows, pool_meta):
    """Best Morgan-2 (2048 bit) Tanimoto of each pool row in `rows` to any other pool structure: {row: sim}. Parses the whole pool (~4 min)."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    for smi in pool_meta['smiles']:
        m = Chem.MolFromSmiles(smi)
        fps.append(gen.GetFingerprint(m) if m is not None else DataStructs.ExplicitBitVect(2048))
    out = {}
    for r in rows:
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[r], fps))
        sims[r] = -1.0
        out[int(r)] = round(float(sims.max()), 4)
    return out


def assemble(vh2_sel, pk, sims=None):
    """vh2 selection + the pick (`h3_pick.json` of the kernel) -> the vh3 selection dict; `sims` = {pool row: nbr_sim} from nbr_sims."""
    sel = json.loads(json.dumps(vh2_sel))
    g = json.loads(json.dumps(pk['h3']))
    for k, m in g['meta'].items():
        m['nbr_sim'] = (sims or {}).get(m['row'])
    assert not set(g['keys']) & set(sel['mass']), 'an H3 key is already held out by vh2'
    sel['mass'].update(g['mass'])
    sel['mkey'].update(g['mkey'])
    sel['twin_keys'] = sorted(set(sel['twin_keys']) | set(pk['twin_keys']))
    sel['groups'].append(dict(name='h3', keys=sorted(g['keys']), libs=None, inst_re=TOF_RE, ce=[CE_LO, CE_HI], min_peaks=MIN_PEAKS, cap=4, max_ppm=MAX_PPM))
    sel['expect'] = dict(rows_removed=int(pk['rows_removed']))
    assert sel['n_train_rows'] == pk['n_train_rows'], 'train.parquet row count differs from vh2'
    sel['h3_meta'] = g['meta']
    return sel


def main():
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('shortlist')
    d = REPO / 'data' / 'input' / 'datasets' / 'ahmedberatozer' / 'casmi26-v2-pool'
    s.add_argument('--structures', required=True)
    s.add_argument('--pool', default=str(d / 'pool_meta.parquet'))
    s.add_argument('--train-structs', default=str(d / 'train_structs.parquet'))
    s.add_argument('--vh2', default=str(REPO / 'solutions/fusion-v4n/kaggle/vh2/vh2_selection.json'))
    s.add_argument('--out', required=True)
    a_ = sub.add_parser('assemble')
    a_.add_argument('--pick', required=True)
    a_.add_argument('--vh2', default=str(REPO / 'solutions/fusion-v4n/kaggle/vh2/vh2_selection.json'))
    a_.add_argument('--pool', default=str(d / 'pool_meta.parquet'))
    a_.add_argument('--no-sim', action='store_true', help='skip the pool-wide neighbour similarity (tests)')
    a_.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'shortlist':
        rows, st = shortlist(json.load(open(a.structures)), pd.read_parquet(a.pool), pd.read_parquet(a.train_structs), json.load(open(a.vh2)))
        Path(a.out).write_text(json.dumps(dict(rows=rows, stats=st), separators=(',', ':')))
        print(st)
    else:
        pk = json.load(open(a.pick))
        sims = None if a.no_sim else nbr_sims([m['row'] for m in pk['h3']['meta'].values()], pd.read_parquet(a.pool, columns=['smiles']))
        sel = assemble(json.load(open(a.vh2)), pk, sims)
        Path(a.out).write_text(json.dumps(sel, separators=(',', ':')))
        print('groups', {g['name']: len(g['keys']) for g in sel['groups']}, 'rows_removed', sel['expect']['rows_removed'])


if __name__ == '__main__':
    main()
