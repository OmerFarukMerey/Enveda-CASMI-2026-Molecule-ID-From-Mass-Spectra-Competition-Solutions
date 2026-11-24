"""Generate independent pool/PubChem shards and merge them into a mass-sorted virtual tier."""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem

from paths import KAGGLE_INPUT, MODELS, PC_SUPPLEMENT, POOL, PUBCHEM, dataset_file
from shards import BATCH, BUCKETS, Parts, bucket, cpu_count, interval, map_jobs, parquet_rows, table_from_rows, write_parts
from tier import (RDKIT, TRANSFORMS, Tier, apply_transform, exact_mass, heavy_atoms, inchi14, parent_mol, require_rdkit,
                  sha256, smiles_form, write_json)

IDENTITIES = ('smiles', 'raw_key', 'metric_key')
TABLES = {'base': (PUBCHEM, 'pc_mass.npy'), 'delta': (PC_SUPPLEMENT, 'delta_pc_mass.npy'),
          'growth': (PC_SUPPLEMENT, 'growth_pc_mass.npy')}
DTYPES = {'mass': '<f8', 'off': '<i8', 'smiles': '|u1', 'npar': '<u2', 'tfmask': '<u8',
          'pc': '|u1', 'parent': '<i4'}
BUCKET = ('bucket', pa.uint8())
S = pa.binary()
KEY = pa.binary(14)
I = pa.int32()
M = pa.uint64()
D = pa.float64()
ROUTES = pa.schema([BUCKET, ('identity', S), ('parent', I), ('ordinal', I), ('smiles', S), ('mass', D),
                    ('tfmask', M), ('pc_token', S)])
BLOCKED = pa.schema([BUCKET, ('key', S), ('parent', I), ('tfmask', M)])
PC_KEYS = pa.schema([BUCKET, ('token', S)])
CANDIDATES = pa.schema([BUCKET, ('pc_token', S), ('mass', D), ('smiles', S), ('parent', I),
                       ('npar', pa.uint16()), ('tfmask', M), ('ident', S)])
PACKED = pa.schema([*list(CANDIDATES)[2:], ('pc', pa.uint8())])
POOL_HITS = BLOCKED.remove(0)


@dataclass(frozen=True)
class Policy:
    """Semantics selected from probe evidence; there is intentionally no implicit policy."""

    parent_order: str
    smiles_mode: str
    max_products: int
    dedupe: str
    pool_filter: str
    pubchem_match: str
    pubchem_tables: tuple[str, ...]
    mass: str

    def __post_init__(self):
        if self.parent_order not in ('stored', 'isomeric', 'nonisomeric', 'nostereo'):
            raise ValueError(f'Invalid parent order: {self.parent_order}')
        if self.smiles_mode not in ('isomeric', 'nonisomeric', 'nostereo', 'tautomer'):
            raise ValueError(f'Invalid product SMILES mode: {self.smiles_mode}')
        if not 1 <= self.max_products <= 1000:
            raise ValueError('max_products must be in [1, 1000]')
        if any(v not in IDENTITIES for v in (self.dedupe, self.pool_filter, self.pubchem_match)):
            raise ValueError(f'Invalid identity policy: {self}')
        if not self.pubchem_tables or not set(self.pubchem_tables) <= TABLES.keys():
            raise ValueError(f'Invalid PubChem tables: {self.pubchem_tables}')
        if self.mass not in ('product', 'serialized'):
            raise ValueError(f'Invalid mass policy: {self.mass}')


def read_policy(text: str) -> Policy:
    data = json.loads(text)
    data['pubchem_tables'] = tuple(data['pubchem_tables'])
    return Policy(**data)


def code_sha256() -> str:
    h = hashlib.sha256()
    for name in ('generate.py', 'paths.py', 'shards.py', 'tier.py'):
        h.update(name.encode('ascii') + bytes.fromhex(sha256(Path(__file__).with_name(name))))
    return h.hexdigest()


def token_for(smiles: bytes, match: str) -> bytes:
    if match == 'smiles':
        return smiles
    mol = Chem.MolFromSmiles(smiles.decode('ascii'))
    return inchi14(mol, match == 'metric_key').encode('ascii') if mol is not None else b''


def pool_tokens(pool_smiles: list[str], keys: list[str], mode: str) -> dict[bytes, list[int]]:
    """Map each pool identity token to every pool row (pool_meta order) that carries it."""
    out: dict[bytes, list[int]] = {}
    for i, (s, k) in enumerate(zip(pool_smiles, keys, strict=True)):
        token = (k.encode('ascii') if k else b'') if mode == 'metric_key' else (
            s.encode('ascii') if mode == 'smiles' else token_for(s.encode('ascii'), mode))
        if token:
            out.setdefault(token, []).append(i)
    return out


def products_for_parent(pid, input_smiles, policy, pool, transform, stats):
    """Return eligible products and pool exclusions, merging repeated routes within a parent."""
    mol = parent_mol(input_smiles, policy.parent_order)
    if mol is None:
        stats['invalid_parents'] += 1
        return (), (), ()
    products = {}
    for bit, name in enumerate(TRANSFORMS):
        for product in transform(mol, name, max_products=policy.max_products):
            smile = smiles_form(product, policy.smiles_mode).encode('ascii')
            flag = 1 << bit
            if smile in products:
                products[smile][1] |= flag
            else:
                products[smile] = [exact_mass(product) if policy.mass == 'product' else None, flag]
    out, rejected, hits = [], [], []
    for ordinal, (smile, (mass, mask)) in enumerate(products.items()):
        cache = {'smiles': smile}
        parsed = None

        def token(mode):
            nonlocal parsed
            if mode not in cache:
                if parsed is None:
                    parsed = Chem.MolFromSmiles(smile.decode('ascii'))
                cache[mode] = inchi14(parsed, mode == 'metric_key').encode('ascii') if parsed is not None else b''
            return cache[mode]

        if token(policy.pool_filter) in pool:
            key = token(policy.pool_filter)
            if key:
                rejected.append((bucket(key), key, pid, mask))
            for prod in pool[token(policy.pool_filter)]:
                hits.extend((prod, pid, bit) for bit in range(len(TRANSFORMS)) if mask >> bit & 1)
            stats['pool_excluded_products'] += 1
            continue
        group = token(policy.dedupe)
        if not group:
            stats['missing_dedupe_identity'] += 1
            continue
        lookup = None if policy.pubchem_match == policy.dedupe else token(policy.pubchem_match)
        if mass is None:
            if parsed is None:
                parsed = Chem.MolFromSmiles(smile.decode('ascii'))
            if parsed is None:
                stats['invalid_products'] += 1
                continue
            mass = exact_mass(parsed)
        if not math.isfinite(mass):
            raise ValueError(f'Non-finite generated mass for {smile!r}')
        out.append((bucket(group), group, pid, ordinal, smile, mass, mask, lookup))
    stats['eligible_products'] += len(out)
    return out, rejected, hits


def route_worker(job):
    lo, hi, pool_file, derive_file, dest, suffix, policy = job
    require_rdkit()
    transform = apply_transform(derive_file)
    data = pq.read_table(pool_file, columns=['smiles', 'key'], use_threads=False).to_pydict()
    smiles = data['smiles']
    pool = pool_tokens(smiles, data['key'], policy.pool_filter)
    del data
    stats = Counter()
    rejects = {}
    hits = ([], [], [])

    def rows():
        for pid in range(lo, hi):
            accepted, blocked, hit_rows = products_for_parent(pid, smiles[pid], policy, pool, transform, stats)
            for column, values in zip(hits, zip(*hit_rows) if hit_rows else ((), (), ()), strict=True):
                column.extend(values)
            yield from accepted
            for part, key, parent, mask in blocked:
                row = rejects.get(key)
                if row is None:
                    rejects[key] = [part, key, parent, mask]
                else:
                    row[3] |= mask
            if (pid - lo + 1) % 5000 == 0:
                print(f'routes {suffix}: {pid - lo + 1}/{hi - lo} parents', flush=True)

    route_file = dest / f'vt-routes-{suffix}.parquet'
    block_file = dest / f'vt-blocked-{suffix}.parquet'
    write_parts(route_file, table_from_rows(ROUTES, rows()), ('parent', 'ordinal'))
    write_parts(block_file, table_from_rows(BLOCKED, rejects.values()))
    hit_file = dest / f'vt-poolhit-{suffix}.npz'
    np.savez(hit_file, prod=np.array(hits[0], np.int32), parent=np.array(hits[1], np.int32),
             tf=np.array(hits[2], np.uint8))
    return {'lo': lo, 'hi': hi, 'file': route_file.name, 'blocked': block_file.name, 'poolhit': hit_file.name,
            'counts': dict(stats)}


def route_stage(args, policy):
    t0 = time.monotonic()
    pool = dataset_file(POOL, 'pool_meta.parquet', args.input)
    derive = dataset_file(MODELS, 'derive.py', args.input)
    n = pq.ParquetFile(pool).metadata.num_rows
    start, end = interval(n, args.shard, args.shards)
    jobs = [(start + lo, start + hi, pool, derive, args.out, f'{args.shard:02d}-{i:02d}', policy)
            for i in range(args.workers) for lo, hi in [interval(end - start, i, args.workers)]]
    workers = map_jobs(route_worker, jobs, args.workers)
    write_json(args.out / f'vt-routes-stage-{args.shard:02d}.json', {
        'pool_size': n, 'pool_sha256': sha256(pool), 'derive_sha256': sha256(derive),
        'code_sha256': code_sha256(), 'rdkit': RDKIT, 'policy': asdict(policy),
        'shard': args.shard, 'shards': args.shards, 'workers': workers,
        'runtime_seconds': time.monotonic() - t0,
    })


def pc_worker(job):
    intervals, dest, suffix, mode = job
    require_rdkit()
    stats = Counter()

    def rows():
        for path, lo, hi in intervals:
            t = Tier(path)
            for i, s in t.rows(lo, hi):
                token = token_for(s, mode)
                if token:
                    yield bucket(token), token
                else:
                    stats['missing_tokens'] += 1
                if (i - lo + 1) % 500000 == 0:
                    print(f'PubChem {suffix} {path.name}: {i - lo + 1}/{hi - lo} rows', flush=True)

    path = dest / f'vt-pc-index-{suffix}.parquet'
    write_parts(path, table_from_rows(PC_KEYS, rows()))
    return {'file': path.name, 'intervals': [[p.name, lo, hi] for p, lo, hi in intervals], 'counts': dict(stats)}


def pc_stage(args, policy):
    t0 = time.monotonic()
    paths = [dataset_file(*TABLES[name], args.input) for name in policy.pubchem_tables]
    lengths = [len(Tier(p)) for p in paths]
    jobs = []
    for i in range(args.workers):
        ranges = [(p, *interval(n, args.shard * args.workers + i, args.shards * args.workers))
                  for p, n in zip(paths, lengths, strict=True)]
        jobs.append((ranges, args.out, f'{args.shard:02d}-{i:02d}', policy.pubchem_match))
    workers = map_jobs(pc_worker, jobs, args.workers)
    write_json(args.out / f'vt-pc-stage-{args.shard:02d}.json', {
        'inputs': dict(zip(policy.pubchem_tables, lengths, strict=True)),
        'match': policy.pubchem_match, 'rdkit': RDKIT, 'code_sha256': code_sha256(),
        'shard': args.shard, 'shards': args.shards, 'workers': workers,
        'runtime_seconds': time.monotonic() - t0,
    })


def stages(root, prefix):
    manifests = list(root.rglob(f'{prefix}-stage-*.json'))
    sources = sorted(((json.loads(p.read_text()), p.parent) for p in manifests), key=lambda pair: pair[0]['shard'])
    if not sources or [header['shard'] for header, _ in sources] != list(range(sources[0][0]['shards'])):
        raise ValueError(f'Missing or duplicate {prefix} stages under {root}: {manifests}')
    if any(header['shards'] != len(sources) for header, _ in sources):
        raise ValueError(f'Inconsistent {prefix} shard counts')
    return sources


def keep_row(smile: bytes, limits: dict) -> bool:
    return ((limits.get('max_smiles_len') is None or len(smile) <= limits['max_smiles_len'])
            and (limits.get('max_heavy') is None or heavy_atoms(smile) <= limits['max_heavy']))


def aggregate_routes(part: int, paths: list[Path], limits: dict, allowed=None):
    """Fold routes in ascending physical parent order.

    npar counts (parent, transform) routes: vt0 rows never have npar below their number of transform bits and
    a single parent giving one row by two transforms counts twice (probe_pool.py: npar by popcount table)."""
    groups = {}
    for path in paths:
        for group, parent, _, smile, mass, mask, pc_token in Parts(path).rows(part):
            if (allowed is not None and not allowed[parent]) or not keep_row(smile, limits):
                continue
            r = groups.get(group)
            routes = mask.bit_count()
            if r is None:
                # mass, SMILES, first parent, routes, mask, lookup token, last parent
                groups[group] = [mass, smile, parent, routes, mask, group if pc_token is None else pc_token, parent]
            else:
                if parent < r[6]:
                    raise ValueError('Route shards are not in physical parent order')
                r[3] += routes
                r[4] |= mask
                r[6] = parent
    return groups


def reduce_routes(job):
    part, files, dest, limits, allowed = job
    result = dest / f'candidate-{part:02d}.parquet'
    groups = aggregate_routes(part, files, limits, allowed)
    rows = ((bucket(token), token, mass, smile, parent, min(npar, 65535), mask, ident)
            for ident, (mass, smile, parent, npar, mask, token, _) in groups.items())
    write_parts(result, table_from_rows(CANDIDATES, rows))
    return result


def annotate(job):
    part, candidate_files, pc_files, dest = job
    rows = [row for p in candidate_files for row in Parts(p).rows(part)]
    if not rows:
        return None, 0, 0, 0
    wanted = {r[0] for r in rows if r[0]}
    seen = set()
    for pc_file in pc_files:
        for (token,) in Parts(pc_file).rows(part):
            if token in wanted:
                seen.add(token)
                wanted.remove(token)
        if not wanted:
            break
    table = table_from_rows(PACKED, ((*r[1:], int(r[0] in seen)) for r in rows))
    table = table.sort_by([('mass', 'ascending'), ('smiles', 'ascending')])
    path = dest / f'mass-run-{part:02d}.parquet'
    pq.write_table(table, path, compression='zstd', compression_level=3)
    return path, len(rows), sum(len(r[2]) for r in rows), sum(r[0] in seen for r in rows)


def packing(rows, dest, n, nbytes, with_rawkey):
    dtypes = {**DTYPES, **({'rawkey': '|S14'} if with_rawkey else {})}
    lengths = {k: n for k in dtypes}
    lengths.update(off=n + 1, smiles=nbytes)
    arrays = {k: np.lib.format.open_memmap(dest / f'vt_{k}.npy', mode='w+', dtype=dt, shape=(lengths[k],))
              for k, dt in dtypes.items()}
    arrays['off'][0] = 0
    size = 0
    start = 0
    while batch := list(islice(rows, BATCH)):
        masses, smiles, parents, counts, masks, idents, pcs = zip(*batch)
        stop = start + len(batch)
        raw = b''.join(smiles)
        end = size + len(raw)
        arrays['smiles'][size:end] = np.frombuffer(raw, dtype=np.uint8)
        arrays['off'][start + 1:stop + 1] = size + np.cumsum([len(s) for s in smiles], dtype=np.int64)
        columns = {'mass': masses, 'parent': parents, 'npar': counts, 'tfmask': masks, 'pc': pcs}
        if with_rawkey:
            columns['rawkey'] = idents
        for name, values in columns.items():
            arrays[name][start:stop] = values
        size, start = end, stop
    if (start, size) != (n, nbytes):
        raise ValueError(f'Packed size mismatch: {(start, size)} != {(n, nbytes)}')
    for a in arrays.values():
        a.flush()


def merge_poolhits(paths, dest):
    """Write vt_poolhit_{prod,parent,tf}.npy: unique (product pool row, parent pool row, transform bit)."""
    cols = {k: [] for k in ('prod', 'parent', 'tf')}
    for p in paths:
        with np.load(p) as z:
            for k in cols:
                cols[k].append(z[k])
    prod, parent, tf = (np.concatenate(cols[k]) for k in ('prod', 'parent', 'tf'))
    order = np.lexsort((tf, parent, prod))
    prod, parent, tf = prod[order], parent[order], tf[order]
    keep = np.ones(len(prod), bool)
    keep[1:] = (prod[1:] != prod[:-1]) | (parent[1:] != parent[:-1]) | (tf[1:] != tf[:-1])
    for name, array in (('prod', prod[keep]), ('parent', parent[keep]), ('tf', tf[keep])):
        np.save(dest / f'vt_poolhit_{name}.npy', array)
    return int(keep.sum())


def merge_blocked(paths, dest):
    """Retain independently generated ancestry for pool-rejected metric keys (comparison only)."""
    files = [Parts(p) for p in paths]
    with pq.ParquetWriter(dest, POOL_HITS, compression='zstd') as writer:
        for part in range(BUCKETS):
            groups = {}
            for file in files:
                for key, parent, mask in file.rows(part):
                    if key in groups:
                        old_parent, old_mask = groups[key]
                        groups[key] = min(old_parent, parent), old_mask | mask
                    else:
                        groups[key] = parent, mask
            if groups:
                table = table_from_rows(POOL_HITS, ((key, *rec) for key, rec in groups.items()))
                writer.write_table(table)


def merge_stage(args, policy):
    t0 = time.monotonic()
    routes = stages(args.stages, 'vt-routes')
    pc_index = stages(args.stages, 'vt-pc')
    pool_size = routes[0][0]['pool_size']
    expected_policy = json.loads(json.dumps(asdict(policy)))
    code = code_sha256()
    expected = {'pool_size': pool_size, 'pool_sha256': routes[0][0]['pool_sha256'],
                'derive_sha256': routes[0][0]['derive_sha256'], 'code_sha256': routes[0][0]['code_sha256'], 'rdkit': RDKIT}
    route_files, blocked_files, hit_files, pc_files = [], [], [], []
    position = 0
    for h, path in routes:
        if any(h[k] != v for k, v in expected.items()) or h['policy'] != expected_policy:
            raise ValueError(f'Route input/policy mismatch: {h}')
        for w in h['workers']:
            if w['lo'] != position:
                raise ValueError(f'Non-contiguous pool coverage: expected {position}, found {w}')
            position = w['hi']
            route_files.append(path / w['file'])
            blocked_files.append(path / w['blocked'])
            hit_files.append(path / w['poolhit'])
    if position != pool_size:
        raise ValueError(f'Incomplete pool coverage: {position}/{pool_size}')
    pc_inputs = pc_index[0][0]['inputs']
    offsets = [0] * len(policy.pubchem_tables)
    for h, path in pc_index:
        if (h['match'], h['rdkit'], h['code_sha256'], h['inputs']) != (
                policy.pubchem_match, RDKIT, pc_index[0][0]['code_sha256'], pc_inputs):
            raise ValueError(f'PubChem input/policy mismatch: {h}')
        for w in h['workers']:
            for i, (name, (filename, lo, hi)) in enumerate(zip(policy.pubchem_tables, w['intervals'], strict=True)):
                if filename != TABLES[name][1] or lo != offsets[i] or hi < lo:
                    raise ValueError(f'Non-contiguous PubChem coverage for {name}: {w}')
                offsets[i] = hi
            pc_files.append(path / w['file'])
    if offsets != [pc_inputs[name] for name in policy.pubchem_tables]:
        raise ValueError(f'Incomplete PubChem coverage: {offsets}, expected {pc_inputs}')
    limits = args.limits
    allowed = None
    if limits.get('max_parent_mass') is not None:
        pool_mass = pq.read_table(dataset_file(POOL, 'pool_meta.parquet', args.input), columns=['mass'])['mass'].to_numpy()
        if len(pool_mass) != pool_size:
            raise ValueError('Pool size differs from the route stages')
        allowed = pool_mass <= limits['max_parent_mass']
    with tempfile.TemporaryDirectory(dir=args.tmp, prefix='vt-merge-') as temp:
        scratch = Path(temp)
        candidates = map_jobs(reduce_routes, [(i, route_files, scratch, limits, allowed) for i in range(BUCKETS)], args.workers)
        print(f'deduplicated candidate partitions in {time.monotonic() - t0:.1f}s', flush=True)
        mass_runs = map_jobs(annotate, [(i, candidates, pc_files, scratch) for i in range(BUCKETS)], args.workers)
        for path in candidates:
            path.unlink()
        active = [(path, n, size, pc) for path, n, size, pc in mass_runs if path is not None]
        n, nbytes, n_pc = (sum(col) for col in zip(*(r[1:] for r in active))) if active else (0, 0, 0)
        print(f'PubChem matched {n_pc}/{n} rows; packing mass-sorted tier', flush=True)
        rows = heapq.merge(*(parquet_rows(path) for path, *_ in active), key=lambda r: (r[0], r[1]))
        packing(rows, args.out, n, nbytes, policy.dedupe == 'raw_key')
    merge_blocked(blocked_files, args.out / 'comparison-pool-exclusions.parquet')
    n_hits = merge_poolhits(hit_files, args.out)
    write_json(args.out / 'vt_tf_names.json', list(TRANSFORMS))
    mass_files = [*(args.out / f'vt_{k}.npy' for k in (*DTYPES, *(['rawkey'] if policy.dedupe == 'raw_key' else []))),
                  *(args.out / f'vt_poolhit_{k}.npy' for k in ('prod', 'parent', 'tf')),
                  args.out / 'vt_tf_names.json']
    write_json(args.out / 'MANIFEST.json', {
        **expected, 'rows': n, 'smiles_bytes': nbytes, 'pubchem_positive': n_pc, 'poolhit_rows': n_hits,
        'policy': expected_policy, 'merge_size_limits': limits, 'merge_code_sha256': code, 'pubchem_code_sha256': pc_index[0][0]['code_sha256'], 'pubchem_inputs': pc_inputs,
        'files': {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in mass_files},
        'route_shard_seconds': [h['runtime_seconds'] for h, _ in routes],
        'pc_shard_seconds': [h['runtime_seconds'] for h, _ in pc_index],
        'runtime_seconds': time.monotonic() - t0,
    })


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('routes', 'pc', 'merge'))
    p.add_argument('--policy-json', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--input', type=Path)
    p.add_argument('--stages', type=Path, default=KAGGLE_INPUT)
    p.add_argument('--tmp', type=Path)
    p.add_argument('--limits-json', default='{}', help='merge-time filters: max_parent_mass (pool_meta mass), max_heavy, max_smiles_len')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--workers', type=int, default=cpu_count())
    args = p.parse_args()
    require_rdkit()
    policy = read_policy(args.policy_json)
    args.limits = json.loads(args.limits_json)
    if set(args.limits) - {'max_heavy', 'max_smiles_len', 'max_parent_mass'}:
        raise ValueError(f'Unknown size limits: {args.limits}')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.tmp is not None:
        args.tmp.mkdir(parents=True, exist_ok=True)
    {'routes': route_stage, 'pc': pc_stage, 'merge': merge_stage}[args.stage](args, policy)
    print(f'VT {args.stage} stage complete in {time.monotonic() - start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
