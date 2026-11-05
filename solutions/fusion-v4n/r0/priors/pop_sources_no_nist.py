"""Rebuild the popularity prior's depositor masks with the spectral-library group restricted to MassBank Europe + MoNA.

The author's `pc_src_mask.npy` / `pool_src_mask.npy` (dmitriigluzdov/casmi26-pubchem-popularity-prior) OR a group bit per
representative CID when any of its PubChem substance records (SIDs) comes from a depositor of that group
(`scripts/build_sources.py` stages `index` -> `cids` -> `arrays`, groups from `scripts/make_source_groups.py` ->
`SOURCE_GROUPS.csv`). Bit 1 "spectral_library" = MassBank Europe | MoNA | NIST Mass Spectrometry Data Center. The stored
bit is a union, so NIST cannot be subtracted; this script reruns the author's stages unchanged (imported from the local
copy of `build_sources.py`, sha256 pinned below) on a current PubChem snapshot, twice:

  with_nist  the author's SOURCE_GROUPS.csv as shipped         -> snapshot drift  = with_nist vs author, per bit
  no_nist    the same table minus the NIST row(s) of bit 1      -> NIST effect     = no_nist vs with_nist, bit 1

and writes to --out (variant `hybrid`, default): the author's masks for every bit except 1, bit 1 from `no_nist`;
variant `rebuilt`: the `no_nist` masks for every bit. `pool_popularity.csv` is the author's file with `src_mask` and
the `src_<group>` columns re-derived from the new pool mask; every other cell is copied byte for byte. A pure-numpy
re-derivation of the per-CID OR on a slice of CID-SID checks the author's numba stage. BUILD.json records inputs
(snapshot dates from <raw>/provenance.json, sha256), outputs, counts and both comparisons.

usage: python r0/priors/pop_sources_no_nist.py --author DIR --raw DIR --work DIR --out DIR
         [--author-pc-mask FILE] [--variant hybrid|rebuilt] [--check-rows N]
  --author  local copy of the prior: scripts/build_sources.py, SOURCE_GROUPS.csv, pc_cid.npy, pool_cid.npy,
            pool_src_mask.npy, pool_popularity.csv (and pc_src_mask.npy unless --author-pc-mask is given)
  --raw     PubChem files: Source-Names, SID-Map.gz, CID-SID.gz, CID-MeSH (+ provenance.json)
  --work    scratch for the author's stages (about 5 GB; completed stages are reused)
"""
import argparse, csv, importlib.util, json, os, pathlib, shutil, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _build  # noqa: E402

GROUPS = {'spectral_library': 1, 'metabolite_pathway': 2, 'natural_product': 4, 'chebi': 8, 'lipidmaps': 16,
          'drug': 32, 'food': 64, 'toxicology': 128, 'chemical_vendor': 256, 'wikidata': 512}  # build_sources.py l.27
SPECTRAL = 'spectral_library'
KEEP_SPECTRAL = ('MassBank Europe', 'MassBank of North America (MoNA)')  # make_source_groups.py l.12 minus NIST
DROP_SPECTRAL = ('NIST Mass Spectrometry Data Center',)
AUTHOR_SHA = {'scripts/build_sources.py': '178d9ff452ca34e43844fa700592ceee6554cc7fd1eedc997c49a0893886ab18',
              'SOURCE_GROUPS.csv': 'db2550bdda3d4307bc527402614ad8202bc3650bd9fa980b4eb50c8bc2fe5adf'}
VARIANTS = ('with_nist', 'no_nist')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------ pure helpers (tested in tests/test_r0_priors_sources.py)
def restrict_groups(rows):
    """Author's group rows (dicts of SOURCE_GROUPS.csv) minus the NIST row(s) of spectral_library; asserts what is left."""
    out, dropped = [], []
    for r in rows:
        if r['group'] == SPECTRAL and r['current_display_name'] not in KEEP_SPECTRAL:
            assert r['current_display_name'] in DROP_SPECTRAL, ('unexpected spectral-library member', r)
            dropped.append(r); continue
        out.append(r)
    kept = sorted(r['current_display_name'] for r in out if r['group'] == SPECTRAL)
    assert kept == sorted(KEEP_SPECTRAL), kept
    assert dropped, 'no NIST row found in the spectral-library group'
    assert not any('NIST Mass Spectrometry' in r['current_display_name'] for r in out)
    return out, dropped


def read_groups(path):
    with open(path, newline='', encoding='utf-8') as f:
        rd = csv.DictReader(f); return rd.fieldnames, list(rd)


def write_groups(path, fields, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader(); w.writerows(rows)


def source_masks(rows, inventory):
    """Per depositor index: OR of the group bits of its names (build_sources.py cids(), mapping part).

    rows: group rows (source_name, group, bit); inventory: {source_name: source_id} as in the index stage's
    source_inventory.csv. Aliases share one source_id, so a bit set through one alias holds for the depositor."""
    n = max(inventory.values(), default=0) + 1
    mask = np.zeros(n, np.uint16); absent = []
    for r in rows:
        assert int(r['bit']) == GROUPS[r['group']], r
        if r['source_name'] not in inventory: absent.append(r['source_name']); continue
        mask[inventory[r['source_name']]] |= np.uint16(int(r['bit']))
    return mask, sorted(set(absent))


def or_by_cid(cid, sid, sid_source, src_mask):
    """Pure-numpy OR of depositor bits over the SIDs of each CID (independent of the author's numba `accumulate`).

    cid, sid: CID-SID rows (CID sorted); sid_source: depositor index per SID (0 = unknown); src_mask: bits per depositor.
    Returns (unique cids, mask) for CIDs that have at least one SID with a known depositor."""
    cid = np.asarray(cid, np.int64); sid = np.asarray(sid, np.int64)
    assert np.all(cid[1:] >= cid[:-1]), 'CID-SID must be CID sorted'
    src = np.zeros(len(sid), np.int64); ok = sid < len(sid_source)
    src[ok] = np.asarray(sid_source)[sid[ok]]
    keep = src > 0; c = cid[keep]; m = np.asarray(src_mask)[src[keep]].astype(np.uint16)
    if len(c) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.uint16)
    u, start = np.unique(c, return_index=True)
    return u, np.bitwise_or.reduceat(m, start).astype(np.uint16)


def gather(cid_mask, row_cid):
    """Row-aligned mask: row i gets the mask of its representative CID (build_sources.py arrays(); CID 0 -> 0)."""
    out = np.asarray(cid_mask)[np.asarray(row_cid, np.int64)].astype(np.uint16)
    out[np.asarray(row_cid) == 0] = 0
    return out


def hybrid(author, new, bits=GROUPS[SPECTRAL]):
    """Author's mask for every bit outside `bits`, `new` for `bits`."""
    author = np.asarray(author); new = np.asarray(new)
    assert author.shape == new.shape and author.dtype == new.dtype == np.uint16
    b = np.uint16(bits)
    return ((author & ~b) | (new & b)).astype(np.uint16)


def compare_bits(old, new, groups=GROUPS):
    """Per group: rows equal, gained (0 -> 1), lost (1 -> 0), set in old / new; plus whole-mask equality."""
    old = np.asarray(old); new = np.asarray(new); assert old.shape == new.shape
    out = {'rows': int(len(old)), 'mask_equal_rows': int((old == new).sum())}
    for g, b in groups.items():
        o = (old & b) > 0; n = (new & b) > 0
        out[g] = dict(equal=int((o == n).sum()), gained=int((~o & n).sum()), lost=int((o & ~n).sum()),
                      old_set=int(o.sum()), new_set=int(n.sum()))
    return out


def nist_effect(with_nist, no_nist, bit=GROUPS[SPECTRAL]):
    """Bit `bit` with vs without NIST on the same snapshot; asserts that no other bit differs and nothing is gained."""
    w = np.asarray(with_nist); n = np.asarray(no_nist); assert w.shape == n.shape
    assert np.array_equal(w & ~np.uint16(bit), n & ~np.uint16(bit)), 'NIST removal changed another bit'
    wb = (w & bit) > 0; nb = (n & bit) > 0
    assert not (nb & ~wb).any(), 'bit gained without NIST'
    return dict(rows=int(len(w)), with_nist=int(wb.sum()), no_nist=int(nb.sum()), lose_bit=int((wb & ~nb).sum()),
                keep_bit_via_massbank_or_mona=int((wb & nb).sum()))


def rewrite_pool_csv(src, dst, pool_mask, pool_cid=None, groups=GROUPS):
    """Copy `src` (author's pool_popularity.csv) to `dst`, re-deriving `src_mask` and `src_<group>` from `pool_mask`.

    Every other cell is copied as read (csv round trip, the author's writer settings: QUOTE_MINIMAL, '\\n'). Checks row
    order (pool_row == 0..n-1) and, when pool_cid is given, pubchem_cid (-1 = unmatched) == pool_cid. Returns the number
    of changed cells per rewritten column."""
    pool_mask = np.asarray(pool_mask)
    with open(src, newline='', encoding='utf-8') as f, open(dst + '.tmp', 'w', newline='', encoding='utf-8') as g:
        rd = csv.reader(f); w = csv.writer(g, lineterminator='\n'); h = next(rd); w.writerow(h)
        cols = {'src_mask': (h.index('src_mask'), None)}
        cols.update({'src_' + k: (h.index('src_' + k), b) for k, b in groups.items()})
        i_row, i_cid = h.index('pool_row'), h.index('pubchem_cid')
        changed = {k: 0 for k in cols}; n = 0
        for row in rd:
            assert int(row[i_row]) == n and n < len(pool_mask), ('pool_row out of order or beyond the mask', n)
            if pool_cid is not None:
                assert max(int(row[i_cid] or 0), 0) == int(pool_cid[n]), ('pubchem_cid misaligned', n)
            m = int(pool_mask[n])
            for k, (i, b) in cols.items():
                v = str(m) if b is None else str(int(m & b > 0))
                if row[i] != v: changed[k] += 1; row[i] = v
            w.writerow(row); n += 1
    assert n == len(pool_mask), (n, len(pool_mask))
    os.replace(dst + '.tmp', dst)
    return changed


# ------------------------------------------------------------------ the author's stages
def load_author(path):
    sha = _build.sha256(path); assert sha == AUTHOR_SHA['scripts/build_sources.py'], ('build_sources.py changed', sha)
    spec = importlib.util.spec_from_file_location('author_build_sources', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert mod.GROUPS == GROUPS
    return mod


def run_variant(bs, a, name, groups_csv, index_dir):
    """build_sources.py `cids arrays` on the shared index, in <work>/<name>; returns the stage directory."""
    work = os.path.join(a.work, name); out = os.path.join(work, 'out'); os.makedirs(out, exist_ok=True)
    for f in ('sid_source.u16', 'source_inventory.csv', 'index.done.json'):
        dst = os.path.join(work, f)
        if not os.path.lexists(dst): os.symlink(os.path.join(index_dir, f), dst)
    done = os.path.join(work, 'cids.done.json')
    if os.path.exists(done):  # the author reuses completed stages blindly; refuse a stale one
        assert json.load(open(done))['groups_sha256']['sha256'] == _build.sha256(groups_csv), 'stale cids stage: ' + done
    ns = argparse.Namespace(raw=pathlib.Path(a.raw), base=pathlib.Path(a.author), work=pathlib.Path(work),
                            out=pathlib.Path(out), cid_sid=pathlib.Path(a.raw) / 'CID-SID.gz',
                            groups=pathlib.Path(groups_csv))
    for stage in ('cids', 'arrays'):
        log(name, 'stage', stage); getattr(bs, stage)(ns)
    return work


def slice_check(raw, work, rows, check_rows):
    """Re-derive the per-CID masks of the first `check_rows` CID-SID rows with or_by_cid and compare to cid_src_mask."""
    import pandas as pd
    inv = pd.read_csv(os.path.join(work, 'source_inventory.csv'), keep_default_na=False)
    smask, _ = source_masks(rows, dict(zip(inv.source_name, inv.source_id)))
    sid_source = np.memmap(os.path.join(work, 'sid_source.u16'), dtype=np.uint16, mode='r')
    ch = pd.read_csv(os.path.join(raw, 'CID-SID.gz'), sep='\t', header=None, usecols=[0, 1], dtype=np.int64,
                     nrows=check_rows)
    c, s = ch.iloc[:, 0].to_numpy(), ch.iloc[:, 1].to_numpy()
    u, m = or_by_cid(c, s, sid_source, smask)
    cm = np.load(os.path.join(work, 'cid_src_mask.npy'), mmap_mode='r', allow_pickle=False)
    full = (u < c[-1]) & (u < len(cm))          # the last CID of the slice may continue past it
    eq = np.asarray(cm[u[full]]) == m[full]
    return dict(cid_sid_rows=int(len(c)), cids=int(full.sum()), equal=int(eq.sum()), all_equal=bool(eq.all()),
                spectral_cids=int(((m[full] & 1) > 0).sum()))


def inventory_counts(work):
    import pandas as pd
    inv = pd.read_csv(os.path.join(work, 'source_inventory.csv'), keep_default_na=False)
    pick = inv[inv.source_name.isin(KEEP_SPECTRAL + DROP_SPECTRAL + ('NIST', 'MassBank of North America - MoNA'))]
    return {r.source_name: int(r.sid_records) for r in pick.itertuples()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--author', required=True); ap.add_argument('--raw', required=True)
    ap.add_argument('--work', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--author-pc-mask', default=None); ap.add_argument('--variant', choices=('hybrid', 'rebuilt'),
                                                                       default='hybrid')
    ap.add_argument('--check-rows', type=int, default=60_000_000)
    a = ap.parse_args(); t0 = time.time()
    assert os.path.realpath(a.out) != os.path.realpath(a.author)
    os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    A = lambda n: os.path.join(a.author, n)
    assert _build.sha256(A('SOURCE_GROUPS.csv')) == AUTHOR_SHA['SOURCE_GROUPS.csv']
    bs = load_author(A('scripts/build_sources.py'))

    # groups: as shipped, and minus NIST
    fields, rows = read_groups(A('SOURCE_GROUPS.csv'))
    kept, dropped = restrict_groups(rows)
    g_with = os.path.join(a.work, 'SOURCE_GROUPS.with_nist.csv'); shutil.copyfile(A('SOURCE_GROUPS.csv'), g_with)
    g_no = os.path.join(a.work, 'SOURCE_GROUPS.no_nist.csv'); write_groups(g_no, fields, kept)

    # shared index stage (SID -> depositor), then cids + arrays per variant
    index_dir = os.path.join(a.work, 'index'); os.makedirs(index_dir, exist_ok=True)
    log('stage index'); bs.index(argparse.Namespace(raw=pathlib.Path(a.raw), work=pathlib.Path(index_dir)))
    works = {'with_nist': run_variant(bs, a, 'with_nist', g_with, index_dir),
             'no_nist': run_variant(bs, a, 'no_nist', g_no, index_dir)}
    res = {'variant': a.variant, 'groups_dropped': [r['source_name'] for r in dropped],
           'groups_rows': dict(author=len(rows), no_nist=len(kept)),
           'index': json.load(open(os.path.join(index_dir, 'index.done.json'))),
           'cids': {v: json.load(open(os.path.join(w, 'cids.done.json'))) for v, w in works.items()},
           'sid_records_today': inventory_counts(index_dir)}
    log('slice check'); res['slice_check'] = {
        'with_nist': slice_check(a.raw, works['with_nist'], rows, a.check_rows),
        'no_nist': slice_check(a.raw, works['no_nist'], kept, a.check_rows)}
    assert all(v['all_equal'] for v in res['slice_check'].values()), res['slice_check']

    # masks, comparisons
    L = lambda p: np.load(p, allow_pickle=False)
    author_pc = a.author_pc_mask or A('pc_src_mask.npy')
    final = {}
    for prefix, author_path in (('pc', author_pc), ('pool', A('pool_src_mask.npy'))):
        au = L(author_path)
        w = L(os.path.join(works['with_nist'], 'out', f'{prefix}_src_mask.npy'))
        n = L(os.path.join(works['no_nist'], 'out', f'{prefix}_src_mask.npy'))
        cid = L(A(f'{prefix}_cid.npy'))
        cm = np.load(os.path.join(works['no_nist'], 'cid_src_mask.npy'), mmap_mode='r', allow_pickle=False)
        assert np.array_equal(gather(cm, cid), n), 'arrays stage is not the CID gather'
        f = hybrid(au, n) if a.variant == 'hybrid' else n
        res[prefix] = {'drift_with_nist_vs_author': compare_bits(au, w), 'nist_effect': nist_effect(w, n),
                       'delivered_vs_author': compare_bits(au, f), 'rebuilt_no_nist_vs_author': compare_bits(au, n)}
        final[prefix] = f; del au, w, n, cid
        log(prefix, json.dumps(res[prefix]['nist_effect']))

    outputs = {}
    for prefix in ('pc', 'pool'):
        p = os.path.join(a.out, f'{prefix}_src_mask.npy'); np.save(p + '.tmp.npy', final[prefix])
        os.replace(p + '.tmp.npy', p); outputs[f'{prefix}_src_mask'] = p
    p = os.path.join(a.out, 'pool_popularity.csv')
    res['pool_popularity_changed_cells'] = rewrite_pool_csv(A('pool_popularity.csv'), p, final['pool'],
                                                           L(A('pool_cid.npy')))
    outputs['pool_popularity'] = p
    g_out = os.path.join(a.out, 'SOURCE_GROUPS.csv'); shutil.copyfile(g_no, g_out); outputs['SOURCE_GROUPS'] = g_out

    prov_path = os.path.join(a.raw, 'provenance.json')
    prov = json.load(open(prov_path)) if os.path.exists(prov_path) else {}
    raw_files = ('Source-Names', 'SID-Map.gz', 'CID-SID.gz', 'CID-MeSH')
    res['input_snapshots'] = {f: {k: prov.get('files', {}).get(f, {}).get(k) for k in ('url', 'last_modified', 'snapshot_date')}
                              for f in raw_files}
    res['author_snapshot'] = 'PubChem Extras Last-Modified 2026-09-27 (MANIFEST_SOURCES.json public_inputs)'
    inputs = {f: os.path.join(a.raw, f) for f in raw_files}
    if os.path.exists(prov_path): inputs['provenance.json'] = prov_path
    inputs.update({'author_build_sources.py': A('scripts/build_sources.py'), 'author_SOURCE_GROUPS.csv': A('SOURCE_GROUPS.csv'),
                   'author_pc_src_mask': author_pc, 'author_pool_src_mask': A('pool_src_mask.npy'),
                   'pc_cid': A('pc_cid.npy'), 'pool_cid': A('pool_cid.npy'), 'author_pool_popularity': A('pool_popularity.csv')})
    _build.write_build(a.out, __file__, vars(a), inputs, outputs, res, t0)
    log('done', round(time.time() - t0), 's')
    print(json.dumps({k: res[k] for k in ('pc', 'pool', 'pool_popularity_changed_cells', 'slice_check')}, indent=1))


if __name__ == '__main__':
    main()
