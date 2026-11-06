"""Source policy of the external reference library: which sub-libraries are kept or dropped and why, forbidden metadata terms, adduct names and masses.

Pure standard library; every rule here is a constant so that tests and BUILD.json can name it. The host rulings this
encodes (docs/landscape/update-2026-11-06.md section 3, docs/competition/gnps-nist14-2026-10-12.md): newer public
releases of MassBank, GNPS and MSnLib are allowed, CC BY-SA and non-commercial open records included; NIST and anything
derived from it, METLIN and vendor libraries are forbidden. GNPS-NIST14-MATCHES is allowed by name but left out (train
already holds almost all of it).
"""
from __future__ import annotations

import re

# ------------------------------------------------------------------ release pins (what fetch.py downloads)
MASSBANK_TAG = '2026.03'
MASSBANK_ZIP = f'https://github.com/MassBank/MassBank-data/archive/refs/tags/{MASSBANK_TAG}.zip'
GNPS_BASE = 'https://external.gnps2.org/gnpslibrary'
GNPS_CATALOGUE = GNPS_BASE                      # HTML page with the embedded library_list JSON
MSNLIB_RECORD = '21105617'                       # Zenodo "MSnLib Mass spectral libraries (.mgf and .json)", 2026-07-01
MSNLIB_API = f'https://zenodo.org/api/records/{MSNLIB_RECORD}'

# ------------------------------------------------------------------ GNPS sub-libraries
# Decision per catalogue entry. The catalogue type decides first, then the name rules below.
GNPS_TYPE_DROP = {
    'GNPS-PROPOGATED': 'propagated_annotation',          # annotations propagated computationally (GNPS's own label)
    'AGGREGATION': 'aggregation_duplicate',              # unions of the other libraries
    'IMPORT': 'third_party_import',                      # imported from other resources (MassBank, MoNA, HMDB, ...)
}
GNPS_NAME_DROP = {
    'GNPS-NIST14-MATCHES': 'nist_match_set',                         # labels from a NIST14 match (allowed by name, left out)
    'GNPS-SCIEX-LIBRARY': 'vendor_library',                          # distributed by an instrument vendor (host 742193)
    'MSNLIB-POSITIVE': 'duplicate_of_primary_msnlib',                # MSnLib is taken from its Zenodo record
    'MSNLIB-NEGATIVE': 'duplicate_of_primary_msnlib',
    'DEREPLICATOR_IDENTIFIED_LIBRARY': 'computational_annotation',   # identities from in-silico Dereplicator matches
    'GNPS-N-ACYL-LIPIDS-MASSQL': 'computational_annotation',         # identities from MassQL queries of public data
}
# Libraries whose records are not downloaded at all (the decision is made on the catalogue alone).
GNPS_NOT_DOWNLOADED = set(GNPS_NAME_DROP)

# ------------------------------------------------------------------ MassBank contributor folders
MASSBANK_FOLDER_DROP = {
    # contributed by mass-spectrometer vendors (host 742193: libraries "distributed by the mass spec companies")
    'Agilent': 'vendor_library', 'ENTACT_AGILENT': 'vendor_library', 'Waters': 'vendor_library',
    'JEOL_Ltd': 'vendor_library',
    'SMB_Measured': 'computational_annotation',  # unknowns annotated by MS-FINDER / CFM-ID / GNPS matches
    'Literature_Specs': 'not_measured_by_depositor',   # spectra transcribed from papers
}

# ------------------------------------------------------------------ forbidden metadata terms (any record field)
# NIST, METLIN, vendor and commercial libraries, in-silico / predicted / simulated / theoretical spectra.
FORBIDDEN_TERMS = (
    ('nist', re.compile(r'\bNIST\b|\bNIST\d|National Institute of Standards', re.I)),
    ('metlin', re.compile(r'METLIN', re.I)),
    ('vendor_library', re.compile(r'mzCloud|\bPCDL\b|MetaboBASE|HighChem|Wiley Registry|Sciex All[- ]in[- ]One|'
                                  r'\bvendor library\b|commercial (spectral )?library', re.I)),
    ('in_silico', re.compile(r'in[- ]?silico|\bpredicted\b|\bsimulated\b|\btheoretical\b|CFM-?ID|\bMS-?FINDER\b|'
                             r'\bMetFrag\b|\bICEBERG\b|\bGLACIER\b|\bSCARF\b', re.I)),
)


def forbidden_reason(text: str):
    """First forbidden category matched anywhere in the record's metadata text, else None."""
    for name, rx in FORBIDDEN_TERMS:
        if rx.search(text):
            return name
    return None


def gnps_decision(name: str, kind: str):
    """(keep, reason) for one GNPS catalogue entry."""
    if kind in GNPS_TYPE_DROP:
        return False, GNPS_TYPE_DROP[kind]
    if name in GNPS_NAME_DROP:
        return False, GNPS_NAME_DROP[name]
    r = forbidden_reason(name)
    if r:
        return False, r
    if kind != 'GNPS':
        return False, f'unknown_type:{kind}'
    return True, 'gnps_deposited'


# ------------------------------------------------------------------ adducts (the ten of the hidden test)
PROTON = 1.007276467
ELECTRON = 0.000548580
TEST_ADDUCTS = ('[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
                '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-')
H2O = 18.010564684
# m/z = M + shift for every test adduct (charge 1); cations lose an electron, anions gain one.
ADDUCT_SHIFT = {
    '[M+H]+': PROTON,
    '[M+NH4]+': 18.034374120 - ELECTRON,          # NH4 = N + 4 H (neutral), minus one electron
    '[M-H2O+H]+': PROTON - H2O,
    '[M-2H2O+H]+': PROTON - 2 * H2O,
    '[M+Na]+': 22.989769282 - ELECTRON,
    '[M+K]+': 38.963706486 - ELECTRON,
    '[M-H]-': -PROTON,
    '[M-H2O-H]-': -PROTON - H2O,
    '[M+CH2O2-H]-': 46.005479308 - PROTON,
    '[M+Cl]-': 34.968852682 + ELECTRON,
}
ADDUCT_MODE = {a: ('positive' if a.endswith('+') else 'negative') for a in TEST_ADDUCTS}

# Source spellings -> canonical name. Brackets, charge sign and spaces are normalised first (see canon_adduct).
_ALIASES = {
    'M+H': '[M+H]+', 'M+NH4': '[M+NH4]+', 'M+Na': '[M+Na]+', 'M+K': '[M+K]+',
    'M-H2O+H': '[M-H2O+H]+', 'M+H-H2O': '[M-H2O+H]+', 'M-2H2O+H': '[M-2H2O+H]+', 'M+H-2H2O': '[M-2H2O+H]+',
    'M-H': '[M-H]-', 'M-H2O-H': '[M-H2O-H]-', 'M-H-H2O': '[M-H2O-H]-',
    'M+CH2O2-H': '[M+CH2O2-H]-', 'M+HCOO': '[M+CH2O2-H]-', 'M+FA-H': '[M+CH2O2-H]-', 'M+HCOOH-H': '[M+CH2O2-H]-',
    'M-H+HCOOH': '[M+CH2O2-H]-', 'M+CHO2': '[M+CH2O2-H]-', 'M+HCO2': '[M+CH2O2-H]-', 'M+Formate': '[M+CH2O2-H]-',
    'M+Cl': '[M+Cl]-',
}


def canon_adduct(raw, mode=None):
    """Canonical test-adduct name for a source adduct string, or None if it is not one of the ten.

    `mode` ('positive' / 'negative' / None) resolves strings without a charge sign (GNPS writes 'M+H' and 'M-H')
    and rejects a sign that contradicts it.
    """
    if not isinstance(raw, str):
        return None
    s = raw.strip().replace(' ', '')
    if not s:
        return None
    sign = None
    m = re.fullmatch(r'\[?(.+?)\]?(\d?)([+-]?)', s)
    if not m:
        return None
    core, z, sg = m.group(1), m.group(2), m.group(3)
    if z not in ('', '1'):
        return None
    if sg:
        sign = 'positive' if sg == '+' else 'negative'
    core = core.strip('[]')
    if core.endswith(']'):
        core = core[:-1]
    out = _ALIASES.get(core)
    if out is None:
        return None
    amode = ADDUCT_MODE[out]
    if sign is not None and sign != amode:
        return None
    if mode is not None and mode != amode:
        return None
    return out


def canon_mode(raw):
    """'positive' / 'negative' / None from a source ion-mode string."""
    if not isinstance(raw, str):
        return None
    s = raw.strip().lower()
    if s.startswith('pos') or s in ('p', '+'):
        return 'positive'
    if s.startswith('neg') or s in ('n', '-'):
        return 'negative'
    return None


# ------------------------------------------------------------------ build constants
PREC_PPM = 20.0            # precursor m/z must be within max(PREC_PPM ppm, PREC_DA) of structure + adduct
PREC_DA = 0.005
MIN_PEAKS = 3              # peaks left after cleaning (m/z <= precursor + 2 Da, intensity > 0)
PEAK_ABOVE_PREC = 2.0      # the hidden test's own cleaning: peaks above precursor + 2 Da removed
DEDUP_MZ_DECIMALS = 3      # identical spectrum = same key, adduct, m/z rounded to 1 mDa, intensity to 1e-3 of base
DEDUP_INT_DECIMALS = 3
SOURCE_ORDER = ('massbank', 'msnlib', 'gnps')   # which copy of a duplicate is kept
