"""r0/priors/pop_sources_no_nist.py on small synthetic inputs: no competition data, no network.

Pinned: (1) group restriction: the NIST row leaves spectral_library, MassBank Europe and MoNA stay, every other group row
is untouched, an unknown spectral member or a missing NIST row fails; (2) bit assembly: per-depositor OR over aliases
and groups, per-CID OR over SIDs (unknown depositor and SIDs beyond the index skipped); (3) alignment: row gather by
representative CID (CID 0 -> 0) and the pool_popularity.csv rewrite (pool_row order, pubchem_cid == pool_cid, only
src_mask / src_* change, byte-identical when the mask is unchanged); (4) hybrid merge and the comparison counts.
usage: python tests/test_r0_priors_sources.py   (or pytest)
"""
import csv, os, sys, tempfile

import numpy as np

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SOL, 'r0', 'priors'))
import pop_sources_no_nist as NS  # noqa: E402


def _row(group, name, disp=None):
    return {'group': group, 'bit': str(NS.GROUPS[group]), 'source_name': name, 'source_dsn': 'x',
            'current_display_name': disp or name, 'pubchem_category': '', 'basis': '', 'source_url': ''}


ROWS = [_row('spectral_library', 'MassBank Europe'), _row('spectral_library', 'MassBank of North America (MoNA)'),
        _row('spectral_library', 'NIST Mass Spectrometry Data Center'), _row('metabolite_pathway', 'KEGG'),
        _row('chebi', 'ChEBI'), _row('chemical_vendor', 'Vendor A')]


def _raises(f, *a):
    try:
        f(*a)
    except AssertionError:
        return True
    return False


def test_restrict_groups():
    kept, dropped = NS.restrict_groups(ROWS)
    assert [r['source_name'] for r in dropped] == ['NIST Mass Spectrometry Data Center']
    assert kept == [r for r in ROWS if r['source_name'] != 'NIST Mass Spectrometry Data Center']
    assert _raises(NS.restrict_groups, [r for r in ROWS if 'NIST' not in r['source_name']])          # nothing to drop
    assert _raises(NS.restrict_groups, ROWS + [_row('spectral_library', 'GNPS')])                    # unknown member
    assert _raises(NS.restrict_groups, [r for r in ROWS if r['source_name'] != 'MassBank Europe'])   # member missing


def test_groups_csv_roundtrip():
    d = tempfile.mkdtemp(); p = os.path.join(d, 'g.csv'); fields = list(ROWS[0])
    NS.write_groups(p, fields, ROWS); f2, r2 = NS.read_groups(p)
    assert f2 == fields and r2 == ROWS


def test_source_masks_aliases_and_groups():
    # NIST has two aliases sharing one depositor index; Vendor A also sits in chebi
    inv = {'MassBank Europe': 1, 'NIST Mass Spectrometry Data Center': 2, 'NIST': 2, 'KEGG': 3, 'Vendor A': 4}
    rows = ROWS + [_row('chebi', 'Vendor A')]
    m, absent = NS.source_masks(rows, inv)
    assert absent == ['ChEBI', 'MassBank of North America (MoNA)']
    assert m.tolist() == [0, 1, 1, 2, 256 | 8]
    kept, _ = NS.restrict_groups(ROWS)
    m2, _ = NS.source_masks(kept, inv)
    assert m2.tolist() == [0, 1, 0, 2, 256]
    bad = [dict(ROWS[0], bit='2')]
    assert _raises(NS.source_masks, bad, inv)


def test_or_by_cid():
    sid_source = np.array([0, 1, 2, 3, 0, 4], np.uint16)          # SID 0 and 4: no depositor
    src_mask = np.array([0, 1, 2, 4, 256], np.uint16)
    cid = np.array([1, 1, 1, 3, 3, 7, 9])
    sid = np.array([1, 2, 4, 3, 5, 0, 99])                        # SID 99 beyond the index -> skipped
    u, m = NS.or_by_cid(cid, sid, sid_source, src_mask)
    assert u.tolist() == [1, 3] and m.tolist() == [1 | 2, 4 | 256]
    assert _raises(NS.or_by_cid, [2, 1], [1, 1], sid_source, src_mask)
    u, m = NS.or_by_cid([5], [0], sid_source, src_mask)
    assert len(u) == 0 and m.dtype == np.uint16


def test_gather():
    cm = np.array([7, 1, 2, 3], np.uint16)
    assert NS.gather(cm, np.array([3, 0, 1, 1], np.int32)).tolist() == [3, 0, 1, 1]


def test_hybrid_and_compare():
    au = np.array([0b1011, 0b0001, 0b0000, 0b0110, 0b0001], np.uint16)
    new = np.array([0b0000, 0b0001, 0b0101, 0b0000, 0b1110], np.uint16)
    h = NS.hybrid(au, new)
    assert h.tolist() == [0b1010, 0b0001, 0b0001, 0b0110, 0b0000]
    assert np.array_equal(h & ~np.uint16(1), au & ~np.uint16(1)) and np.array_equal(h & 1, new & 1)
    c = NS.compare_bits(au, h)
    assert c['spectral_library'] == dict(equal=2, gained=1, lost=2, old_set=3, new_set=2)
    assert all(c[g]['gained'] == c[g]['lost'] == 0 for g in NS.GROUPS if g != 'spectral_library')
    assert c['mask_equal_rows'] == 2
    assert _raises(NS.hybrid, au, new.astype(np.int64))


def test_nist_effect():
    w = np.array([1, 1 | 8, 0, 1, 2], np.uint16); n = np.array([0, 1 | 8, 0, 1, 2], np.uint16)
    assert NS.nist_effect(w, n) == dict(rows=5, with_nist=3, no_nist=2, lose_bit=1, keep_bit_via_massbank_or_mona=2)
    assert _raises(NS.nist_effect, w, np.array([0, 1, 0, 1, 2], np.uint16))   # another bit changed
    assert _raises(NS.nist_effect, n, w)                                       # bit gained without NIST


def _pool_csv(path, masks, cids):
    h = ['pool_row', 'inchikey14', 'pubchem_cid', 'smiles', 'src_mask'] + ['src_' + g for g in NS.GROUPS] + ['compound_name']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(h)
        for i, (m, c) in enumerate(zip(masks, cids)):
            w.writerow([i, 'AAAAAAAAAAAAAA', c if c > 0 else -1, 'C(=O)O', m] + [int(m & b > 0) for b in NS.GROUPS.values()]
                       + ['acid, "quoted"' if i == 0 else 'x'])


def test_rewrite_pool_csv():
    d = tempfile.mkdtemp(); src = os.path.join(d, 'a.csv'); dst = os.path.join(d, 'b.csv')
    masks = np.array([1 | 256, 1, 0, 2], np.uint16); cids = np.array([10, 0, 30, 40], np.int32)
    _pool_csv(src, masks, cids)
    ch = NS.rewrite_pool_csv(src, dst, masks, cids)
    assert all(v == 0 for v in ch.values()) and open(src, 'rb').read() == open(dst, 'rb').read()
    new = NS.hybrid(masks, np.array([0, 1, 0, 0], np.uint16))
    ch = NS.rewrite_pool_csv(src, dst, new, cids)
    assert ch['src_mask'] == 1 and ch['src_spectral_library'] == 1 and sum(ch.values()) == 2
    with open(src, newline='') as f1, open(dst, newline='') as f2:
        a, b = list(csv.reader(f1)), list(csv.reader(f2))
    h = a[0]; i_m, i_s = h.index('src_mask'), h.index('src_spectral_library')
    assert b[1][i_m] == '256' and b[1][i_s] == '0' and b[1][-1] == 'acid, "quoted"'
    assert all(x[:i_m] + x[i_s + 1:] == y[:i_m] + y[i_s + 1:] for x, y in zip(a, b))
    assert _raises(NS.rewrite_pool_csv, src, dst, masks, np.array([10, 0, 31, 40]))    # pubchem_cid misaligned
    assert _raises(NS.rewrite_pool_csv, src, dst, masks[:3], None)                      # row count


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
