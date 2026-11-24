"""Measure reference-tier layout, identities, route caps and PubChem membership on Kaggle."""
from __future__ import annotations

import argparse
import random
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem

from paths import MODELS, PC_SUPPLEMENT, POOL, PUBCHEM, REFERENCE, dataset_file
from tier import (TRANSFORMS, Tier, apply_transform, exact_mass, inchi14, parent_mol,
                  require_rdkit, smiles_form, write_json)

MODES = ('isomeric', 'nonisomeric', 'nostereo')
METRIC_PARENTS = 100
METRIC_WINDOWS = 12
METRIC_PC_ROWS = 80
ORDERS = ('stored', 'isomeric', 'nonisomeric')
CAPS = (1, 2, 4, 8, 12, 16, 24, 32, 64, 128, 1000)
MASS_TOL = 5e-6


def forms(mol):
    """Cheap SMILES forms; tautomer-canonical SMILES (about 44 ms per product) is only tested in sample_rows."""
    yield smiles_form(mol, 'isomeric')
    yield smiles_form(mol, 'nonisomeric')
    yield smiles_form(mol, 'nostereo')


@lru_cache(maxsize=65536)
def raw_key(smiles: bytes) -> str:
    mol = Chem.MolFromSmiles(smiles.decode('ascii'))
    return inchi14(mol, False) if mol is not None else ''


@lru_cache(maxsize=65536)
def metric_key(smiles: bytes) -> str:
    mol = Chem.MolFromSmiles(smiles.decode('ascii'))
    return inchi14(mol) if mol is not None else ''


def sample_rows(ref, indexes, pool_keys, pool_smiles):
    stats = Counter()
    mass_error = []
    first_examples = defaultdict(list)
    for i in indexes:
        smi = ref.smiles(i)
        mol = Chem.MolFromSmiles(smi.decode('ascii'))
        if mol is None:
            stats['invalid'] += 1
            continue
        key, raw = inchi14(mol), inchi14(mol, False)
        tauto = smiles_form(mol, 'tautomer').encode('ascii') == smi
        matched = {name: s.encode('ascii') == smi for name, s in zip(MODES, forms(mol))}
        stats['tautomer_canonical'] += tauto
        stats.update(name + '_canonical' for name, match in matched.items() if match)
        stats['with_stereo_syntax'] += b'@' in smi or b'/' in smi or b'\\' in smi
        stats['with_isotopes'] += any(atom.GetIsotope() != 0 for atom in mol.GetAtoms())
        stats['with_multiple_fragments'] += b'.' in smi
        stats['with_charge'] += Chem.GetFormalCharge(mol) != 0
        mass_error.append(float(ref.mass[i]) - exact_mass(mol))
        stats['missing_metric_key'] += not key
        for name, match in [('pool_metric_key', key in pool_keys), ('pool_raw_key', raw in pool_keys),
                            ('pool_smiles', smi in pool_smiles)]:
            if match:
                stats[name] += 1
                if len(first_examples[name]) < 8:
                    first_examples[name].append([i, smi.decode('ascii'), key])
    ae = np.abs(mass_error)
    return {'sampled': len(indexes), 'counts': dict(stats), 'mass_max_abs_delta': float(ae.max(initial=0)),
            'mass_equal': int(np.sum(ae == 0)), 'mass_within_5e-6': int(np.sum(ae <= MASS_TOL)),
            'examples': dict(first_examples)}


def uniqueness(ref, seeds, max_width):
    """Count collisions in sampled complete local mass windows, not just among sampled rows."""
    windows = {ref.window(ref.mass[i], MASS_TOL) for i in seeds}
    counts = Counter(seeds=len(seeds), distinct_windows=len(windows))
    examples = []
    last = -1
    for lo, hi in sorted(windows):
        if lo < last or hi - lo > max_width:
            counts['skipped_overlapping_or_dense_windows'] += 1
            continue
        last = hi
        counts['examined_windows'] += 1
        counts['examined_rows'] += hi - lo
        smiles_seen = set()
        raw_seen = {}
        metric_seen = {}
        use_metric = counts['examined_windows'] <= METRIC_WINDOWS
        counts['metric_windows'] += use_metric
        for i, smile in ref.rows(lo, hi):
            counts['duplicate_smiles_rows'] += smile in smiles_seen
            smiles_seen.add(smile)
            for name, seen, fn in (('raw_key', raw_seen, raw_key), ('metric_key', metric_seen, metric_key)):
                if name == 'metric_key' and not use_metric:
                    continue
                key = fn(smile)
                if not key:
                    continue
                counts[f'{name}_rows'] += 1
                old = seen.setdefault(key, i)
                if i != old:
                    counts[f'duplicate_{name}_rows'] += 1
                    if len(examples) < 12:
                        examples.append([name, key, old, ref.smiles(old).decode('ascii'), i, smile.decode('ascii')])
    return {'counts': dict(counts), 'examples': examples,
            'scope': 'same-mass neighbourhoods only; comparison checks all metric keys'}


def route_probe(ref, pool_smiles, pool_keys, indexes, transform):
    routes = {order: [] for order in ORDERS}
    all_strings = set()
    known = set(pool_smiles)
    metric_parents = set(indexes[:METRIC_PARENTS])
    for ordinal, parent_index in enumerate(indexes):
        smile = pool_smiles[parent_index].decode('ascii')
        stored = parent_mol(smile, 'stored')
        if stored is None:
            continue
        by_parent_form = {}
        for order in ORDERS:
            ordered_smile = smile if order == 'stored' else smiles_form(stored, order)
            if ordered_smile not in by_parent_form:
                mol = stored if order == 'stored' else parent_mol(smile, order)
                entries = []
                for bit, name in enumerate(TRANSFORMS):
                    for rank, product in enumerate(transform(mol, name, max_products=1000), 1):
                        fs = tuple(s.encode('ascii') for s in forms(product))
                        all_strings.update(fs)
                        entries.append((int(parent_index), bit, rank, exact_mass(product), fs))
                by_parent_form[ordered_smile] = entries
            routes[order].extend(by_parent_form[ordered_smile])
        if (ordinal + 1) % 250 == 0:
            print(f'probe regenerated {ordinal + 1}/{len(indexes)} parents', flush=True)
    by_smiles = defaultdict(list)
    for i, s in ref.rows():
        if s in all_strings:
            by_smiles[s].append(i)
    result = {}
    examples = defaultdict(list)
    for order, entries in routes.items():
        per_mode = {mode: defaultdict(Counter) for mode in MODES}
        cap_stats = {mode: {cap: Counter() for cap in CAPS} for mode in MODES}
        sampled = {mode: defaultdict(dict) for mode in MODES}
        for pid, bit, rank, mass, fs in entries:
            for mode, s in zip(MODES, fs):
                rows = by_smiles.get(s, ())
                matches = [i for i in rows if abs(ref.mass[i] - mass) <= MASS_TOL]
                by_bit = [i for i in matches if int(ref.arrays['tfmask'][i]) & (1 << bit)]
                raw = raw_key(s)
                key = metric_key(s) if pid in metric_parents else None
                outcome = ('tf_match' if by_bit else 'smiles_only' if matches else
                           'elsewhere_in_mass' if rows else 'missing')
                group = per_mode[mode][TRANSFORMS[bit]]
                group[(rank, outcome)] += 1
                group[(rank, 'pool_smiles')] += s in known
                group[(rank, 'pool_raw_key')] += raw in pool_keys
                group[(rank, 'metric_checked')] += key is not None
                group[(rank, 'pool_metric_key')] += key is not None and key in pool_keys
                for i in matches:
                    acc = sampled[mode][i]
                    acc[pid] = acc.get(pid, 0) | (1 << bit)
                for cap, stats in cap_stats[mode].items():
                    if rank <= cap:
                        stats[outcome] += 1
                        stats['eligible_by_raw'] += raw not in pool_keys
                        stats['eligible_by_raw_missing_bit'] += raw not in pool_keys and not by_bit
                        stats['metric_checked'] += key is not None
                        stats['eligible_by_metric'] += key is not None and key not in pool_keys
                        stats['eligible_by_metric_missing_bit'] += key is not None and key not in pool_keys and not by_bit
                    elif by_bit:
                        stats['tf_match_above_cap'] += 1
                if order == 'stored' and mode == 'nonisomeric' and outcome != 'tf_match' and raw not in pool_keys:
                    ex = examples[outcome]
                    if len(ex) < 12:
                        ex.append([pid, TRANSFORMS[bit], rank, mass, s.decode('ascii'), key])
        lower_bounds = {}
        for mode, rows in sampled.items():
            counts = Counter(rows=len(rows))
            for i, parent_bits in rows.items():
                mask = 0
                for bits in parent_bits.values():
                    mask |= bits
                npar = int(ref.arrays['npar'][i])
                tfmask = int(ref.arrays['tfmask'][i])
                counts['npar_less_than_sampled_distinct_parents'] += npar < len(parent_bits)
                counts['npar_equal_to_sampled_distinct_parents'] += npar == len(parent_bits)
                counts['npar_smaller_than_sampled_routes'] += npar < sum(b.bit_count() for b in parent_bits.values())
                counts['tfmask_contains_all_sampled_bits'] += tfmask & mask == mask
                counts['tfmask_equals_sampled_mask'] += tfmask == mask
            lower_bounds[mode] = dict(counts)
        result[order] = {
            'generated_routes': len(entries), 'route_counts_by_cap': cap_stats,
            'route_counts_by_bit_and_rank': {mode: {bit: {f'{rank}:{outcome}': n for (rank, outcome), n in c.items() if n}
                                                  for bit, c in groups.items()} for mode, groups in per_mode.items()},
            'npar_and_mask_bounds_at_uncapped': lower_bounds,
        }
    return {'parent_count': len(indexes), 'distinct_smiles_forms': len(all_strings), 'orders': result,
            'examples': dict(examples)}


def pc_tables():
    tables = {'base': Tier(dataset_file(PUBCHEM, 'pc_mass.npy'))}
    for name in ('delta', 'growth'):
        mass_path = dataset_file(PC_SUPPLEMENT, f'{name}_pc_mass.npy')
        tables[name] = Tier(mass_path)
    return tables


def pc_probe(ref, tables, rng, sample, max_width):
    """Test same-mass exact SMILES, raw InChIKey14 and metric key on each table."""
    p = ref.arrays['pc']
    targets = {flag: [] for flag in (0, 1)}
    for i in rng.sample(range(len(ref)), min(len(ref), sample * 40)):
        flag = int(p[i])
        if flag in targets and len(targets[flag]) < sample:
            targets[flag].append(i)
    result = {}
    for name, t in tables.items():
        by_flag = {}
        for flag, indexes in targets.items():
            counts = Counter(sampled=len(indexes))
            examples = defaultdict(list)
            for i in sorted(indexes):
                lo, hi = t.window(float(ref.mass[i]), MASS_TOL)
                counts['outside_table_mass_range'] += not (t.mass[0] <= ref.mass[i] <= t.mass[-1])
                if hi - lo > max_width:
                    counts['skipped_dense_windows'] += 1
                    continue
                look_for = ref.smiles(i)
                counts['queried'] += 1
                if any(look_for == x for _, x in t.rows(lo, hi)):
                    counts.update(('exact_smiles', 'raw_key', 'metric_key'))
                    match = 'exact_smiles'
                else:
                    raw = raw_key(look_for)
                    key = metric_key(look_for) if counts['queried'] <= METRIC_PC_ROWS else ''
                    counts['metric_tested'] += bool(key)
                    raw_found = metric_found = False
                    for _, x in t.rows(lo, hi):
                        raw_found |= bool(raw and raw == raw_key(x))
                        if key and not metric_found:
                            metric_found = key == metric_key(x)
                        if raw_found and (metric_found or not key):
                            break
                    counts['raw_key'] += raw_found
                    counts['metric_key'] += metric_found
                    match = ('raw_key_only' if raw_found and not metric_found and key else 'raw_key' if raw_found else
                             'metric_key_only' if metric_found else 'unmatched')
                if len(examples[match]) < 5:
                    examples[match].append([i, look_for.decode('ascii'), float(ref.mass[i]), hi - lo])
            by_flag[str(flag)] = {'counts': dict(counts), 'examples': dict(examples)}
        result[name] = {'file': str(t.mass_file), 'rows': len(t), 'reference_flag': by_flag}
    return result


def layout(ref):
    contents = {k: {'dtype': a.dtype.str, 'shape': a.shape,
                    'byteorder': a.dtype.byteorder, 'fortran_only': a.flags.f_contiguous and not a.flags.c_contiguous}
                for k, a in ref.arrays.items()}
    counts = Counter()
    for a in range(0, len(ref), 1_000_000):
        b = min(a + 1_000_000, len(ref))
        m = ref.mass[a:min(b + 1, len(ref))]
        counts['mass_descents'] += int(np.count_nonzero(m[1:] < m[:-1]))
        counts['mass_nonfinite'] += int(np.count_nonzero(~np.isfinite(ref.mass[a:b])))
        counts['zero_or_backward_offsets'] += int(np.count_nonzero(np.diff(ref.offset[a:b + 1]) <= 0))
        mask = ref.arrays['tfmask'][a:b]
        counts['empty_tfmask'] += int(np.count_nonzero(mask == 0))
        counts['unknown_tf_bits'] += int(np.count_nonzero(mask >> len(TRANSFORMS)))
        counts['zero_npar'] += int(np.count_nonzero(ref.arrays['npar'][a:b] == 0))
        pc = ref.arrays['pc'][a:b]
        counts['pc_positive'] += int(np.count_nonzero(pc == 1))
        counts['pc_nonbinary'] += int(np.count_nonzero((pc != 0) & (pc != 1)))
    return {'arrays': contents, 'mass_range': [float(ref.mass[0]), float(ref.mass[-1])],
            'first_and_last_offset': [int(ref.offset[0]), int(ref.offset[-1])], 'counts': dict(counts),
            'vt_tf_names.json': ref.names(), 'row_count': len(ref)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--parents', type=int, default=500)
    p.add_argument('--rows', type=int, default=3000)
    p.add_argument('--windows', type=int, default=150)
    p.add_argument('--pc-sample-per-flag', type=int, default=250)
    p.add_argument('--max-width', type=int, default=2500)
    p.add_argument('--seed', type=int, default=2601124)
    args = p.parse_args()
    require_rdkit()
    t0 = time.monotonic()
    rng = random.Random(args.seed)
    ref = Tier(dataset_file(REFERENCE, 'vt_mass.npy'), ('npar', 'tfmask', 'pc'))
    if ref.names() != list(TRANSFORMS):
        raise ValueError('Reference transform bits differ from the expected names')
    pool = pq.read_table(dataset_file(POOL, 'pool_meta.parquet'), columns=['key', 'smiles']).to_pydict()
    keys = set(pool['key'])
    smiles = [s.encode('ascii') for s in pool['smiles']]
    out = {'seed': args.seed, 'mass_tolerance_da': MASS_TOL, 'reference': layout(ref)}
    print(f'layout inspected for {len(ref)} rows', flush=True)
    out['sampled_rows'] = sample_rows(ref, rng.sample(range(len(ref)), args.rows), keys, set(smiles))
    out['local_uniqueness'] = uniqueness(ref, rng.sample(range(len(ref)), args.windows), args.max_width)
    write_json(args.out, out)
    print('row and uniqueness samples complete', flush=True)
    out['routes'] = route_probe(ref, smiles, keys, rng.sample(range(len(smiles)), args.parents),
                                apply_transform(dataset_file(MODELS, 'derive.py')))
    write_json(args.out, out)
    out['pubchem'] = pc_probe(ref, pc_tables(), rng, args.pc_sample_per_flag, args.max_width)
    out['runtime_seconds'] = time.monotonic() - t0
    write_json(args.out, out)
    print(f'semantics probe complete in {out["runtime_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
