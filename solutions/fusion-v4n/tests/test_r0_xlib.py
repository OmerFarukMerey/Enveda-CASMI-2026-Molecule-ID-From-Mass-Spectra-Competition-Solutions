"""External reference library (r0/xlib): source policy, safe readers, filters, an end-to-end build on synthetic sources, and the measurement scorer.

No competition data and no network: the three sources are written as tiny synthetic files (a MassBank zip, a GNPS
library JSON, an MSnLib MGF) and train keys as a small parquet. Pinned: (1) adduct names map to the ten test adducts
and nothing else, with the ion mode enforced; adduct shifts equal hand-computed ion masses; (2) GNPS catalogue
decisions drop propagated, imported and aggregated libraries, the NIST match set, the vendor library and the MSnLib
copy; forbidden metadata terms (NIST, METLIN, vendor libraries, in silico) drop a record, citations do not; (3) the
readers parse peaks and fields of each format and the JSON stream survives chunk boundaries; (4) the build keeps only
consistent MS2 records, keys them with tools/metric.py, flags in_train, drops duplicates and counts every reason in
BUILD.json; (5) the numba cosine equals the reference greedy cosine.
usage: python tests/test_r0_xlib.py   (or pytest)
"""
import json
import os
import sys
import tempfile
import zipfile

import numpy as np

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SOL, 'r0', 'xlib'))
import build as B  # noqa: E402
import measure as MS  # noqa: E402
import parse as P  # noqa: E402
import policy as PO  # noqa: E402

CAFFEINE = 'Cn1cnc2c1c(=O)n(C)c(=O)n2C'       # C8H10N4O2, 194.080376
CAFFEINE_M = 194.0803756


def test_adducts():
    assert PO.canon_adduct('[M+H]+') == '[M+H]+'
    assert PO.canon_adduct('M+H', 'positive') == '[M+H]+'
    assert PO.canon_adduct('M+H', 'negative') is None
    assert PO.canon_adduct('[M-H]-') == '[M-H]-'
    assert PO.canon_adduct('[M+HCOO]-') == '[M+CH2O2-H]-'
    assert PO.canon_adduct('M+FA-H', 'negative') == '[M+CH2O2-H]-'
    assert PO.canon_adduct('[M+H-H2O]+') == '[M-H2O+H]+'
    assert PO.canon_adduct('[M+H]-') is None
    for bad in ('[M]+', '[2M+H]+', '[M+2H]2+', '[M+CH3COO]-', '', None, '[M-2H]2-'):
        assert PO.canon_adduct(bad) is None, bad
    assert set(PO.ADDUCT_SHIFT) == set(PO.TEST_ADDUCTS)
    # hand values: [M+H]+ of caffeine 195.087652, [M+Na]+ 217.069596, [M+NH4]+ 212.114200, [M+Cl]- 229.049777
    assert abs(CAFFEINE_M + PO.ADDUCT_SHIFT['[M+H]+'] - 195.087652) < 2e-6
    assert abs(CAFFEINE_M + PO.ADDUCT_SHIFT['[M+Na]+'] - 217.069596) < 2e-6
    assert abs(CAFFEINE_M + PO.ADDUCT_SHIFT['[M+NH4]+'] - 212.114201) < 2e-6
    assert abs(CAFFEINE_M + PO.ADDUCT_SHIFT['[M+Cl]-'] - 229.049777) < 2e-6
    assert PO.canon_mode('Positive') == 'positive' and PO.canon_mode('NEGATIVE') == 'negative' and PO.canon_mode('x') is None


def test_gnps_decisions_and_terms():
    assert PO.gnps_decision('GNPS-LIBRARY', 'GNPS') == (True, 'gnps_deposited')
    assert PO.gnps_decision('GNPS-NIST14-MATCHES', 'GNPS') == (False, 'nist_match_set')
    assert PO.gnps_decision('GNPS-SCIEX-LIBRARY', 'GNPS') == (False, 'vendor_library')
    assert PO.gnps_decision('MSNLIB-POSITIVE', 'GNPS')[0] is False
    assert PO.gnps_decision('MONA', 'IMPORT') == (False, 'third_party_import')
    assert PO.gnps_decision('GNPS-DRUG-ANALOG', 'GNPS-PROPOGATED') == (False, 'propagated_annotation')
    assert PO.gnps_decision('ALL_GNPS', 'AGGREGATION')[0] is False
    assert PO.gnps_decision('SOME-METLIN-SET', 'GNPS') == (False, 'metlin')
    assert PO.forbidden_reason('Compound_Name: Spectral Match to X from NIST14') == 'nist'
    assert PO.forbidden_reason('COMMENT: CONFIDENCE Predicted') == 'in_silico'
    assert PO.forbidden_reason('source: mzCloud') == 'vendor_library'
    assert PO.forbidden_reason('Instrument: Thermo Q Exactive Orbitrap') is None
    assert PO.forbidden_reason('CH$LINK: INCHIKEY UPCDLBPYWXOCOK') is None


MB_RECORD = """ACCESSION: MSBNK-TEST-T00001
RECORD_TITLE: Caffeine; LC-ESI-QTOF; MS2; [M+H]+
LICENSE: CC BY-SA
CH$NAME: Caffeine
CH$SMILES: {smiles}
CH$IUPAC: InChI=1S/x
AC$INSTRUMENT: maXis (Bruker)
AC$INSTRUMENT_TYPE: LC-ESI-QTOF
AC$MASS_SPECTROMETRY: MS_TYPE {mstype}
AC$MASS_SPECTROMETRY: ION_MODE POSITIVE
AC$MASS_SPECTROMETRY: COLLISION_ENERGY 20 eV
{comment}MS$FOCUSED_ION: PRECURSOR_M/Z {prec}
MS$FOCUSED_ION: PRECURSOR_TYPE [M+H]+
PUBLICATION: Theoretical Studies of Something, Wiley 2018
PK$SPLASH: splash10-x
PK$ANNOTATION: m/z tentative_formula
  138.0662 C6H8N3O+ 1 138.0662 0.1
PK$NUM_PEAK: 4
PK$PEAK: m/z int. rel.int.
  110.0713 120 120
  138.0662 999 999
  195.0877 500 500
  199.5 10 10
//
"""


def test_parse_massbank():
    r = P.parse_massbank(MB_RECORD.format(smiles=CAFFEINE, mstype='MS2', comment='', prec='195.0877'), folder='TEST')
    assert r['record_id'] == 'MSBNK-TEST-T00001' and r['licence'] == 'CC BY-SA' and r['ms_level'] == '2'
    assert r['adduct_raw'] == '[M+H]+' and r['mode_raw'] == 'POSITIVE' and abs(r['precursor_mz'] - 195.0877) < 1e-9
    assert r['mz'] == [110.0713, 138.0662, 195.0877, 199.5] and r['intensity'][1] == 999
    assert r['collision_energy'] == '20 eV' and r['instrument_type'] == 'LC-ESI-QTOF'
    assert 'Theoretical' not in r['meta_text'] and B.pre_filter(r) is None    # citations are not metadata terms
    r = P.parse_massbank(MB_RECORD.format(smiles=CAFFEINE, mstype='MS', comment='', prec='195.0877'), folder='TEST')
    assert B.pre_filter(r) == 'not_ms2'
    r = P.parse_massbank(MB_RECORD.format(smiles=CAFFEINE, mstype='MS2', comment='COMMENT: annotated by MetFrag\n',
                                          prec='195.0877'), folder='TEST')
    assert B.pre_filter(r) == 'term_in_silico'
    r = P.parse_massbank(MB_RECORD.format(smiles=CAFFEINE, mstype='MS2', comment='', prec='195.0877'), folder='Waters')
    assert B.pre_filter(r) == 'sublib_vendor_library'


def test_json_stream_and_mgf():
    with tempfile.TemporaryDirectory() as d:
        objs = [dict(i=i, peaks_json=json.dumps([[100.0 + i, 1.0]] * (i + 1)), s='x' * (i * 7)) for i in range(40)]
        p = os.path.join(d, 'a.json')
        with open(p, 'w') as f:
            json.dump(objs, f, indent=2)
        got = list(P.iter_json_array(p, chunk=37))
        assert got == objs
        p = os.path.join(d, 'x_pos_ms2.mgf')
        with open(p, 'w') as f:
            f.write('BEGIN IONS\nNAME=a\nMSLEVEL=2\nADDUCT=[M+H]+\nPEPMASS=195.0877\nSMILES=C\nSPECTYPE=ALL_MSN_TO_PSEUDO_MS2\n'
                    '100.0 1.0\n110.5 2\nEND IONS\nBEGIN IONS\nNAME=b\nMSLEVEL=2\n100.0 1.0\nEND IONS\n')
        recs = list(P.msnlib_records(p, P.msnlib_sublib('x_pos_ms2.mgf')))
        assert len(recs) == 2 and recs[0]['sublib'] == 'x' and recs[0]['flags'] == ('pseudo_ms2',)
        assert recs[0]['mz'] == [100.0, 110.5] and recs[1]['flags'] == ()


def test_structure_key_and_peaks():
    B._winit()
    s = B.structure((CAFFEINE + '.Cl', None))
    assert s['status'] == 'ok' and s['n_frag'] == 2 and abs(s['mass'] - CAFFEINE_M) < 1e-5
    assert s['key'] == B._W['metric'].ik14(CAFFEINE)
    assert B.structure(('C[N+](C)(C)C', None))['status'] == 'charged'
    assert B.structure(('not a smiles', None))['status'] == 'unparsable'
    mz, it = B.clean_peaks([50.0, 120.0, 100.0, 300.0, 90.0], [0.0, 2.0, 4.0, 9.0, 1.0], 200.0)
    assert mz.tolist() == [90.0, 100.0, 120.0] and it.tolist() == [0.25, 1.0, 0.5]


def _mb_zip(path, records):
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('MassBank-data-x/README.md', 'readme')
        for folder, name, text in records:
            z.writestr(f'MassBank-data-x/{folder}/{name}.txt', text)


def _prov(d, src):
    with open(os.path.join(d, 'PROVENANCE.json'), 'w') as f:
        json.dump(dict(source=src, release='t', files=[]), f)


def test_build_end_to_end():
    import pandas as pd
    with tempfile.TemporaryDirectory() as root:
        ext, out = os.path.join(root, 'external'), os.path.join(root, 'xlib')
        mb, gn, ms = (os.path.join(ext, n) for n in ('massbank-t', 'gnps-t', 'msnlib-t'))
        for d in (mb, gn, ms, out):
            os.makedirs(d)
        good = MB_RECORD.format(smiles=CAFFEINE, mstype='MS2', comment='', prec='195.0877')
        _mb_zip(os.path.join(mb, 'MassBank-data-x.zip'), [
            ('TEST', 'A1', good),
            ('TEST', 'A2', good.replace('T00001', 'T00002')),                                   # duplicate spectrum
            ('TEST', 'A3', MB_RECORD.format(smiles=CAFFEINE, mstype='MS2', comment='', prec='196.0877').replace('T00001', 'T00003')),
            ('TEST', 'A4', MB_RECORD.format(smiles='CCO', mstype='MS2', comment='', prec='195.0877').replace('T00001', 'T00004')),
            ('Literature_Specs', 'A5', good.replace('T00001', 'T00005')),
        ])
        _prov(mb, 'massbank')
        gobj = [dict(spectrum_id='CCMSLIB1', ms_level='2', library_membership='GNPS-LIBRARY', spectrum_status='1',
                     Library_Class='1', Ion_Mode='Positive', Adduct='M+Na', Precursor_MZ='217.0696', Smiles=CAFFEINE,
                     Compound_Name='caffeine', Instrument='Orbitrap',
                     peaks_json=json.dumps([[138.066, 50.0], [160.048, 100.0], [217.07, 20.0]])),
                dict(spectrum_id='CCMSLIB2', ms_level='2', library_membership='GNPS-LIBRARY', spectrum_status='1',
                     Library_Class='1', Ion_Mode='Positive', Adduct='M+H', Precursor_MZ='195.0877', Smiles=CAFFEINE,
                     Compound_Name='Spectral Match to caffeine from NIST14', Instrument='qTof',
                     peaks_json=json.dumps([[138.066, 50.0], [160.048, 100.0], [195.0877, 20.0]])),
                dict(spectrum_id='CCMSLIB3', ms_level='2', library_membership='GNPS-LIBRARY', spectrum_status='1',
                     Library_Class='4', Ion_Mode='Positive', Adduct='M+H', Precursor_MZ='195.0877', Smiles=CAFFEINE,
                     Compound_Name='x', peaks_json='[]')]
        with open(os.path.join(gn, 'GNPS-LIBRARY.json'), 'w') as f:
            json.dump(gobj, f)
        _prov(gn, 'gnps')
        with open(os.path.join(ms, 'lib_neg_ms2.mgf'), 'w') as f:
            f.write('BEGIN IONS\nNAME=c\nMSLEVEL=2\nADDUCT=[M-H]-\nIONMODE=Negative\nPEPMASS=193.0731\n'
                    f'SMILES={CAFFEINE}\nINSTRUMENT_TYPE=Orbitrap\n80.0 1\n120.0 3\n150.0 2\nEND IONS\n')
        _prov(ms, 'msnlib')
        B._winit()
        pd.DataFrame(dict(normalized_smiles=['CCO'], ingest_libs=['gnps'], inchikey14=['x'], n_spec=[1],
                          key=[B._W['metric'].ik14('CCO')])).to_parquet(os.path.join(out, 'train_keys.parquet'))
        B.build(ext, out, 1, ['massbank', 'gnps', 'msnlib'])
        lib = pd.read_parquet(os.path.join(out, 'xlib.parquet'))
        rec = json.load(open(os.path.join(out, 'BUILD.json')))
        per = rec['result']['per_source']
        assert per['massbank'] == dict(kept=1, duplicate=1, precursor_inconsistent=2,
                                       sublib_not_measured_by_depositor=1, records_read=5), per['massbank']
        assert per['gnps'] == dict(kept=1, term_nist=1, library_class_4=1, records_read=3), per['gnps']
        assert per['msnlib'] == dict(kept=1, records_read=1)
        assert sorted(lib.adduct) == ['[M+H]+', '[M+Na]+', '[M-H]-'] and not lib.in_train.any()
        assert lib.key.nunique() == 1 and (lib.licence.iloc[0] == 'CC BY-SA')
        assert lib.loc[lib.source == 'massbank', 'num_peaks'].iloc[0] == 3        # 199.5 > precursor + 2 removed
        assert rec['result']['totals'] == dict(spectra=3, structures=1, structures_not_in_train=1)
        d = pd.read_parquet(os.path.join(out, 'dropped.parquet'))
        assert len(d) == 6 and set(d.reason) == {'duplicate', 'precursor_inconsistent', 'sublib_not_measured_by_depositor',
                                                  'term_nist', 'library_class_4'}


def test_gnps_catalogue():
    import fetch as F
    html = ('<div>Date Last Libraries Fully Exported</div> - 2026-03-29 01:42:23 <script>var app4 = new Vue({ data: '
            '{ library_list : [{"libraryname": "GNPS-LIBRARY", "type": "GNPS"}, {"libraryname": "MONA", "type": "IMPORT"}],'
            ' processed_list: []}})</script>')
    libs, exported = F.gnps_catalogue(html)
    assert exported == '2026-03-29' and [x['libraryname'] for x in libs] == ['GNPS-LIBRARY', 'MONA']


def test_cosine_and_prep():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = np.sort(rng.uniform(50, 300, 12)); b = np.sort(np.concatenate([a[:6] + rng.uniform(-0.012, 0.012, 6),
                                                                          rng.uniform(50, 300, 5)]))
        ia, ib = rng.uniform(0.01, 1, 12), rng.uniform(0.01, 1, 11)
        s1, n1 = MS.cosine(a, ia, b, ib)
        s2, n2 = MS._cosine_py(a, ia, b, ib)
        assert abs(s1 - s2) < 1e-9 and n1 == n2
    s, n = MS.cosine(np.array([100.0, 200.0]), np.array([1.0, 0.5]), np.array([100.005, 200.0]), np.array([1.0, 0.5]))
    assert abs(s - 1) < 1e-12 and n == 2
    mz, it = MS.prep([50.0, 60.0, 198.5, 199.0, 70.0], [0.005, 1.0, 5.0, 3.0, 0.5], 200.0)
    assert mz.tolist() == [60.0, 70.0] and it.tolist() == [1.0, 0.5]        # precursor region and < 1 % removed
    assert MS.instrument_class('LC-ESI-QFT', 'Q Exactive') == 'Orbitrap/FT'
    assert MS.instrument_class('qTof', None) == 'QTOF' and MS.instrument_class('timsTOF', None) == 'timsTOF'


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
