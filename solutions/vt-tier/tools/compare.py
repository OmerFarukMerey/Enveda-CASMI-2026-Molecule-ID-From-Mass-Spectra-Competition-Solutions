"""Index and compare both tiers by the official tautomer-canonical metric key."""
from __future__ import annotations

import argparse
import heapq
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem

from generate import stages
from paths import KAGGLE_INPUT, OWN, POOL, REFERENCE, dataset_file
from shards import BUCKETS, Parts, bucket, cpu_count, interval, map_jobs, table_from_rows, write_parts
from tier import RDKIT, TRANSFORMS, Tier, inchi14, require_rdkit, sha256, smiles_form, write_json

INDEX = pa.schema([('bucket', pa.uint8()), ('key', pa.binary(14)), ('side', pa.uint8()),
                   ('row', pa.int32()), ('smiles', pa.binary()), ('mass', pa.float64()),
                   ('npar', pa.uint16()), ('mask', pa.uint64()), ('pc', pa.uint8()), ('parent', pa.int32())])
EXAMPLES = 6
META = ('mass', 'npar', 'tfmask', 'pc')


def open_tiers(input_root):
    return (Tier(dataset_file(REFERENCE, 'vt_mass.npy', input_root), ('npar', 'tfmask', 'pc')),
            Tier(dataset_file(OWN, 'vt_mass.npy', input_root), ('npar', 'tfmask', 'pc', 'parent')))


def indexed_rows(tiers, ranges, stats, invalid_examples):
    """Share expensive RDKit keys between identical strings in a millidalton band."""
    def side_rows(t, bounds, side):
        for i, s in t.rows(*bounds):
            yield float(t.mass[i]), side, i, s

    stream = heapq.merge(*(side_rows(t, bounds, side) for side, (t, bounds) in enumerate(zip(tiers, ranges, strict=True))))
    for _, band in itertools.groupby(stream, key=lambda r: math.floor(1000 * r[0])):
        keys = {}
        for mass, side, i, s in band:
            if s not in keys:
                mol = Chem.MolFromSmiles(s.decode('ascii'))
                keys[s] = inchi14(mol, False).encode('ascii') if mol is not None else b''
            key = keys[s]
            if not key:
                stats[f'{side}_invalid_key'] += 1
                if len(invalid_examples) < EXAMPLES:
                    invalid_examples.append([side, i, s.decode('ascii')])
                continue
            a = tiers[side].arrays
            stats[f'{side}_keyed_rows'] += 1
            yield (bucket(key), key, side, i, s, mass, int(a['npar'][i]), int(a['tfmask'][i]),
                   int(a['pc'][i]), int(a['parent'][i]) if side else -1)


def index_worker(job):
    paths, spans, dest, suffix = job
    require_rdkit()
    tiers = tuple(Tier(p, ('npar', 'tfmask', 'pc', 'parent') if side else ('npar', 'tfmask', 'pc'))
                  for side, p in enumerate(paths))
    stats = Counter()
    examples = []
    name = f'vt-key-index-{suffix}.parquet'
    write_parts(dest / name, table_from_rows(INDEX, indexed_rows(tiers, spans, stats, examples)))
    print(f'indexed {suffix}: {dict(stats)}', flush=True)
    return {'file': name, 'spans': spans, 'counts': dict(stats), 'invalid_examples': examples}


def split_spans(tiers, i, count):
    ref = tiers[0].mass
    a, b = interval(len(ref), i, count)
    low = float(ref[a]) if i > 0 and a < len(ref) else -math.inf if i == 0 else math.inf
    high = float(ref[b]) if i < count - 1 and b < len(ref) else math.inf
    return [(int(t.mass.searchsorted(low)), int(t.mass.searchsorted(high))) for t in tiers]


def index_stage(args):
    t0 = time.monotonic()
    tiers = open_tiers(args.input)
    if any(t.names() != list(TRANSFORMS) for t in tiers):
        raise ValueError('Input transform bits must be identical to the shipped 45 names')
    manifest = tiers[1].mass_file.with_name('MANIFEST.json')
    jobs = [(tuple(t.mass_file for t in tiers), split_spans(tiers, args.shard * args.workers + i, args.shards * args.workers),
             args.out, f'{args.shard:02d}-{i:02d}') for i in range(args.workers)]
    records = map_jobs(index_worker, jobs, args.workers)
    write_json(args.out / f'vt-key-stage-{args.shard:02d}.json', {
        'shard': args.shard, 'shards': args.shards, 'workers': records, 'tier_rows': [len(t) for t in tiers],
        'own_manifest_sha256': sha256(manifest), 'rdkit': RDKIT, 'comparison_code_sha256': sha256(Path(__file__)),
        'runtime_seconds': time.monotonic() - t0,
    })


def masks_union(rows):
    result = 0
    for row in rows:
        result |= row[4]
    return result


def mask_counts(counter, mask, kind):
    while mask:
        low = mask & -mask
        counter[(low.bit_length() - 1, kind)] += 1
        mask ^= low


def metadata(stats, category, left, right):
    if not math.isfinite(left[2]) or not math.isfinite(right[2]):
        raise ValueError('Nonfinite tier mass')
    delta = abs(left[2] - right[2])
    for suffix, matched in (('rows', True), ('mass_exact', delta == 0), ('mass_within_1e-8', delta <= 1e-8),
                            ('mass_within_1e-6', delta <= 1e-6), ('mass_within_5e-6', delta <= 5e-6),
                            ('npar_equal', left[3] == right[3]), ('tfmask_equal', left[4] == right[4]),
                            ('pc_equal', left[5] == right[5])):
        stats[f'{category}_{suffix}'] += matched
    stats[f'{category}_mass_abs_sum'] += delta
    max_key = f'{category}_max_abs_mass_delta'
    stats[max_key] = max(stats[max_key], delta)


def row_example(row):
    if row is None:
        return None
    i, s, mass, npar, mask, pc, parent = row
    return {'row': i, 'smiles': s.decode('ascii'), 'mass': mass, 'npar': npar, 'pc': pc, 'parent': parent,
            'transforms': [name for j, name in enumerate(TRANSFORMS) if mask & (1 << j)]}


def observe(examples, category, key, left=None, right=None, **extra):
    if len(examples[category]) < EXAMPLES:
        examples[category].append({'metric_key': key.decode('ascii'), 'reference': row_example(left),
                                   'ours': row_example(right), **extra})


def compare_key(key, ref, own, excluded, pool, counters, examples):
    stats, tf, src = counters
    if ref:
        stats['reference_metric_keys'] += 1
        stats['reference_extra_rows_per_metric_key'] += len(ref) - 1
    if own:
        stats['our_metric_keys'] += 1
        stats['our_extra_rows_per_metric_key'] += len(own) - 1
    ra, oa = masks_union(ref), masks_union(own)
    mask_counts(tf, ra, 'reference')
    mask_counts(tf, oa, 'ours')
    parent = min(row[6] for row in own) if own else None
    reconstructed = (min(parent, excluded[0]) if parent is not None else excluded[0]) if excluded else parent
    rs = pool[reconstructed] if reconstructed is not None else 'unattributed'
    os = pool[parent] if parent is not None else None
    if ref:
        src[(rs, 'reference')] += 1
    if own:
        src[(os, 'ours')] += 1
    if key in pool.keys:
        stats['reference_metric_keys_in_pool'] += bool(ref)
        stats['our_metric_keys_in_pool'] += bool(own)
    if len(ref) > 1:
        observe(examples, 'reference_duplicate_metric_key', key, ref[0], own[0] if own else None,
                alternate_reference=row_example(ref[1]))
    if len(own) > 1:
        observe(examples, 'own_duplicate_metric_key', key, ref[0] if ref else None, own[0],
                alternate_ours=row_example(own[1]))

    if not (ref and own):
        if ref:
            if excluded:
                kind = 'reference_only_with_pool_rejected_route'
            elif key in pool.keys:
                kind = 'reference_only_pool_metric_key_without_regenerated_route'
            else:
                kind = 'reference_only_no_regenerated_metric_key'
        else:
            kind = 'own_only_pool_metric_key' if key in pool.keys else 'own_only_nonpool_metric_key'
        stats[kind] += 1
        observe(examples, kind, key, ref[0] if ref else None, own[0] if own else None,
                excluded_parent=excluded[0] if excluded else None, attributed_reference_src=rs, own_src=os)
        return

    stats['shared_metric_keys'] += 1
    stats['shared_key_tfmask_union_equal'] += ra == oa
    src[(rs, 'reference_shared')] += 1
    src[(os, 'our_shared')] += 1
    if rs == os:
        src[(rs, 'same_inferred_source_shared')] += 1
    mask_counts(tf, ra, 'reference_key_shared')
    mask_counts(tf, oa, 'our_key_shared')
    mask_counts(tf, ra & oa, 'same_transform_shared')

    if len(ref) == len(own) == 1:
        exact = [(ref[0], own[0])] if ref[0][1] == own[0][1] else []
    else:
        by_smiles = defaultdict(list)
        for row in reversed(own):
            by_smiles[row[1]].append(row)
        exact = [(row, by_smiles[row[1]].pop()) for row in ref if by_smiles.get(row[1])]
    stats['shared_keys_with_exact_smiles'] += bool(exact)
    stats['shared_exact_smiles_rows'] += len(exact)
    for r, o in exact:
        metadata(stats, 'exact', r, o)
    r, o = exact[0] if exact else (ref[0], own[0])
    metadata(stats, 'key', r, o)
    if not exact:
        stats['shared_keys_without_any_exact_smiles'] += 1
        if len(examples['shared_key_different_smiles']) < EXAMPLES:
            left, right = [Chem.MolFromSmiles(x[1].decode('ascii')) for x in (r, o)]
            reason = ('stereo_or_isotope_annotation' if smiles_form(left, 'nonisomeric') == smiles_form(right, 'nonisomeric')
                      else 'same_noncanonical_raw_inchikey14' if inchi14(left, False) == inchi14(right, False)
                      else 'equal_only_after_metric_canonicalization')
            observe(examples, 'shared_key_different_smiles', key, r, o, observed_identity_relationship=reason)
    for name, differ in (('npar', r[3] != o[3]), ('tfmask', r[4] != o[4]), ('pc', r[5] != o[5]),
                         ('mass_gt_5e-6', abs(r[2] - o[2]) > 5e-6)):
        if differ:
            observe(examples, 'shared_key_disagrees_' + name, key, r, o)


class PoolSources:
    def __init__(self, path):
        p = pq.read_table(path, columns=['key', 'src'], use_threads=False).to_pydict()
        self.keys = {key.encode('ascii') for key in p['key'] if key}
        self.sources = [str(s) for s in p['src']]

    def __getitem__(self, i):
        if not 0 <= i < len(self.sources):
            raise ValueError(f'Invalid first parent row index: {i}')
        return self.sources[i]


_EXCLUDED = {}


def exclusions(path):
    """Pool-rejected products of our own generation: identity token -> (first parent, transform mask)."""
    if path not in _EXCLUDED:
        frame = pq.read_table(path, columns=['key', 'parent', 'tfmask'], use_threads=False).to_pydict()
        _EXCLUDED[path] = {k: (p, m) for k, p, m in zip(frame['key'], frame['parent'], frame['tfmask'], strict=True)}
    return _EXCLUDED[path]


def rekey_unmatched(groups, stats):
    """Raw-key groups present in one tier only are re-keyed by the tautomer-canonical metric key and merged.

    A raw key shared by both tiers is already a shared metric key (same skeleton, same canonical tautomer)."""
    shared = groups[0].keys() & groups[1].keys()
    for side, table in enumerate(groups):
        for raw in [k for k in table if k not in shared]:
            rows = table.pop(raw)
            mol = Chem.MolFromSmiles(rows[0][1].decode('ascii'))
            metric = inchi14(mol).encode('ascii') if mol is not None else b''
            stats[f'{side}_metric_canonicalisations'] += 1
            table.setdefault(metric or raw, []).extend(rows)


def compare_part(job):
    part, files, pool_path, excluded_path = job
    require_rdkit()
    groups = ({}, {})
    for p in files:
        for key, side, *row in Parts(p).rows(part):
            groups[side].setdefault(key, []).append(row)
    pool = PoolSources(pool_path)
    excluded = exclusions(excluded_path)
    counters = (Counter(), Counter(), Counter())
    rekey_unmatched(groups, counters[0])
    examples = defaultdict(list)
    for key, ref in groups[0].items():
        compare_key(key, ref, groups[1].pop(key, ()), excluded.get(key), pool, counters, examples)
    for key, own in groups[1].items():
        compare_key(key, (), own, excluded.get(key), pool, counters, examples)
    return (*counters, dict(examples))


def fraction(n, d):
    return n / d if d else None


def summary_stage(args):
    t0 = time.monotonic()
    tiers = open_tiers(args.input)
    index = stages(args.stages, 'vt-key')
    ends = [0, 0]
    files, invalid_examples = [], []
    totals = Counter()
    pool_path = dataset_file(POOL, 'pool_meta.parquet', args.input)
    manifest_path = tiers[1].mass_file.with_name('MANIFEST.json')
    man = json.loads(manifest_path.read_text())
    if man['pool_sha256'] != sha256(pool_path):
        raise ValueError('First parent indexes do not refer to this pool version')
    digest = sha256(manifest_path)
    code = sha256(Path(__file__))
    for h, path in index:
        if (h['tier_rows'], h['own_manifest_sha256'], h['rdkit'], h['comparison_code_sha256']) != (
                [len(t) for t in tiers], digest, RDKIT, code):
            raise ValueError(f'Comparison input mismatch: {h}')
        for w in h['workers']:
            for j, (lo, hi) in enumerate(w['spans']):
                if lo != ends[j] or hi < lo:
                    raise ValueError(f'Non-contiguous comparison coverage: {w}')
                ends[j] = hi
            totals.update(w['counts'])
            files.append(path / w['file'])
            invalid_examples.extend(w['invalid_examples'])
    if ends != [len(t) for t in tiers]:
        raise ValueError(f'Incomplete key indexing: {ends}')
    excluded_path = args.exclusions
    if excluded_path is None:
        selected = list(args.stages.rglob('comparison-pool-exclusions.parquet'))
        if len(selected) != 1:
            raise ValueError(f'Expected one independently regenerated pool exclusions file, found {selected}')
        excluded_path = selected[0]
    results = map_jobs(compare_part, [(i, files, pool_path, excluded_path) for i in range(BUCKETS)], args.workers)
    stats, tf, src, examples = Counter(), Counter(), Counter(), defaultdict(list)
    for c, t, s, ex in results:
        for k, v in c.items():
            if k.endswith('_max_abs_mass_delta'):
                stats[k] = max(stats[k], v)
            else:
                stats[k] += v
        tf.update(t)
        src.update(s)
        for k, v in ex.items():
            examples[k].extend(v[:EXAMPLES - len(examples[k])])
    n = stats['shared_metric_keys']
    overlap = {'shared_keys': n, 'reference_keys': stats['reference_metric_keys'], 'our_keys': stats['our_metric_keys'],
               'reference_to_ours': fraction(n, stats['reference_metric_keys']),
               'ours_to_reference': fraction(n, stats['our_metric_keys'])}
    rates = (overlap['reference_to_ours'], overlap['ours_to_reference'])
    overlap['r1_overlap_pass'] = all(x is not None and x >= .99 for x in rates)
    transform_cols = ('reference', 'ours', 'reference_key_shared', 'our_key_shared', 'same_transform_shared')
    by_transform = {}
    for i, name in enumerate(TRANSFORMS):
        record = {k: tf[(i, k)] for k in transform_cols}
        same = record['same_transform_shared']
        record.update(reference_to_ours_same_transform=fraction(same, record['reference']),
                      ours_to_reference_same_transform=fraction(same, record['ours']),
                      reference_to_ours_any_transform=fraction(record['reference_key_shared'], record['reference']),
                      ours_to_reference_any_transform=fraction(record['our_key_shared'], record['ours']))
        by_transform[name] = record
    src_cols = ('reference', 'ours', 'reference_shared', 'our_shared', 'same_inferred_source_shared')
    by_source = {}
    for source in sorted({s for s, _ in src}):
        record = {k: src[(source, k)] for k in src_cols}
        record.update(reference_to_ours=fraction(record['reference_shared'], record['reference']),
                      ours_to_reference=fraction(record['our_shared'], record['ours']))
        by_source[source] = record
    agreement = {}
    for c in ('key', 'exact'):
        rows = stats[f'{c}_rows']
        agreement[c] = {'paired_rows': rows, 'max_abs_mass_delta': stats[f'{c}_max_abs_mass_delta'],
                        'mean_abs_mass_delta': fraction(stats[f'{c}_mass_abs_sum'], rows)}
        for k in ('mass_exact', 'mass_within_1e-8', 'mass_within_1e-6', 'mass_within_5e-6', 'npar_equal', 'tfmask_equal', 'pc_equal'):
            agreement[c][k] = {'count': stats[f'{c}_{k}'], 'fraction': fraction(stats[f'{c}_{k}'], rows)}
    # Add rates only after aggregating all partitions; an invalid key is never an overlap event.
    write_json(args.out / 'comparison.json', {
        'rdkit': RDKIT, 'reference_rows': len(tiers[0]), 'our_rows': len(tiers[1]), 'overlap': overlap,
        'counts': dict(stats), 'parse_counts': dict(totals), 'invalid_examples': invalid_examples[:EXAMPLES],
        'agreement': agreement, 'per_transform': by_transform, 'per_parent_src': by_source,
        'source_method': ('Own src is the first physical pool parent over all rows of the metric key. '
                          'Reference has no parent column: src is inferred using our generated products and '
                          'our generated-but-pool-rejected products; keys without a regenerated route are unattributed.'),
        'agreement_method': ('Each shared key uses one exact-SMILES pair if possible, otherwise the first row '
                             'of each tier. The exact report uses all one-to-one exact-SMILES row pairs.'),
        'difference_examples': dict(examples), 'own_manifest_sha256': digest,
        'index_shard_seconds': [h['runtime_seconds'] for h, _ in index],
        'runtime_seconds': time.monotonic() - t0,
    })
    print(f'R1 key overlap: {overlap}', flush=True)


def main():
    t0 = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('index', 'report'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--input', type=Path)
    p.add_argument('--stages', type=Path, default=KAGGLE_INPUT)
    p.add_argument('--exclusions', type=Path)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--workers', type=int, default=cpu_count())
    args = p.parse_args()
    require_rdkit()
    args.out.mkdir(parents=True, exist_ok=True)
    (index_stage if args.stage == 'index' else summary_stage)(args)
    print(f'VT comparison {args.stage} complete in {time.monotonic() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
