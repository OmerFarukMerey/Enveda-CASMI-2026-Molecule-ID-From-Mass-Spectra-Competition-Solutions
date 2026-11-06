"""Safe text readers for the three raw formats of the external library: MassBank record files (inside the release zip), GNPS library JSON (streamed), MGF.

Standard library only. Nothing is evaluated: JSON goes through json.JSONDecoder, everything else is split as text.
Every reader yields plain dicts with the same keys (see `record`), so build.py applies one set of filters to all sources.
"""
from __future__ import annotations

import json
import re
import zipfile


def record(**kw):
    """Normalised raw record; fields the source does not give stay None."""
    base = dict(source=None, record_id=None, sublib=None, licence=None, mode_raw=None, adduct_raw=None,
                precursor_mz=None, collision_energy=None, instrument=None, instrument_type=None, smiles=None,
                inchi=None, ms_level=None, mz=None, intensity=None, meta_text='', flags=())
    base.update(kw)
    return base


def _float(x):
    try:
        v = float(str(x).strip().split()[0])
    except (ValueError, IndexError, TypeError):
        return None
    return v if v == v and v not in (float('inf'), float('-inf')) else None


# ------------------------------------------------------------------ MassBank
_MB_SKIP_META = ('PK$', 'CH$LINK', 'CH$IUPAC', 'CH$SMILES', 'PUBLICATION', 'COPYRIGHT')


def parse_massbank(text: str, folder: str = None):
    """One MassBank record (text) -> record dict. Peaks from PK$PEAK (m/z, absolute intensity)."""
    fields, peaks, in_peaks = {}, [], False
    meta = []
    for line in text.split('\n'):
        if in_peaks:
            if line.startswith('  '):
                parts = line.split()
                if len(parts) >= 2:
                    mz, it = _float(parts[0]), _float(parts[1])
                    if mz is not None and it is not None:
                        peaks.append((mz, it))
                continue
            in_peaks = False
        if line.startswith('PK$PEAK:'):
            in_peaks = True
            continue
        if line.startswith('//'):
            break
        if ': ' not in line:
            continue
        k, v = line.split(': ', 1)
        fields.setdefault(k, []).append(v.strip())
        if not k.startswith(_MB_SKIP_META):
            meta.append(line)

    def one(k):
        return fields.get(k, [None])[0]

    def sub(k, tag):
        for v in fields.get(k, []):
            if v.startswith(tag + ' '):
                return v[len(tag) + 1:].strip()
        return None

    ms_type = sub('AC$MASS_SPECTROMETRY', 'MS_TYPE')
    flags = ('deprecated',) if 'DEPRECATED' in fields else ()
    return record(source='massbank', record_id=one('ACCESSION'), sublib=folder, licence=one('LICENSE'),
                  mode_raw=sub('AC$MASS_SPECTROMETRY', 'ION_MODE'),
                  adduct_raw=sub('MS$FOCUSED_ION', 'PRECURSOR_TYPE'),
                  precursor_mz=_float(sub('MS$FOCUSED_ION', 'PRECURSOR_M/Z')),
                  collision_energy=sub('AC$MASS_SPECTROMETRY', 'COLLISION_ENERGY'),
                  instrument=one('AC$INSTRUMENT'), instrument_type=one('AC$INSTRUMENT_TYPE'),
                  smiles=one('CH$SMILES'), inchi=one('CH$IUPAC'),
                  ms_level=(ms_type[2:] if ms_type and ms_type.startswith('MS') and ms_type[2:].isdigit() else
                            ('1' if ms_type == 'MS' else ms_type)),
                  mz=[p[0] for p in peaks], intensity=[p[1] for p in peaks], meta_text='\n'.join(meta), flags=flags)


def massbank_records(zip_path: str):
    """Yield one record per MassBank .txt record file of the release zip (top-level files are skipped)."""
    with zipfile.ZipFile(zip_path) as z:
        for n in sorted(z.namelist()):
            parts = n.split('/')
            if len(parts) < 3 or not n.endswith('.txt') or parts[1].startswith('.'):
                continue
            yield parse_massbank(z.read(n).decode('utf-8', 'replace'), folder=parts[1])


# ------------------------------------------------------------------ GNPS JSON (one array of objects, streamed)
def iter_json_array(path: str, chunk: int = 1 << 22):
    """Yield the objects of a top-level JSON array without loading the file (json.JSONDecoder.raw_decode)."""
    dec = json.JSONDecoder()
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        buf, pos, eof, started = '', 0, False, False
        while True:
            # skip separators
            while True:
                while pos < len(buf) and buf[pos] in ' \t\r\n,':
                    pos += 1
                if pos < len(buf) or eof:
                    break
                more = f.read(chunk)
                if not more:
                    eof = True
                buf, pos = buf[pos:] + more, 0
            if pos >= len(buf):
                return
            if not started:
                if buf[pos] != '[':
                    raise ValueError(f'{path}: not a JSON array')
                started, pos = True, pos + 1
                continue
            if buf[pos] == ']':
                return
            try:
                obj, end = dec.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if eof:
                    raise
                more = f.read(chunk)
                if not more:
                    eof = True
                buf, pos = buf[pos:] + more, 0
                continue
            yield obj
            pos = end
            if pos > (1 << 24):
                buf, pos = buf[pos:], 0


_GNPS_META = ('Compound_Name', 'Ion_Source', 'Compound_Source', 'Instrument', 'PI', 'Data_Collector', 'Adduct',
              'library_membership', 'source_file', 'submit_user', 'Library_Class', 'spectrum_status')


def parse_gnps(obj: dict, sublib: str = None):
    try:
        pk = json.loads(obj.get('peaks_json') or '[]')
    except json.JSONDecodeError:
        pk = []
    pk = [p for p in pk if isinstance(p, (list, tuple)) and len(p) >= 2]
    meta = '\n'.join(f'{k}: {obj.get(k)}' for k in _GNPS_META if obj.get(k) not in (None, '', 'N/A'))
    flags = []
    if str(obj.get('spectrum_status', '1')) != '1':
        flags.append('status_' + str(obj.get('spectrum_status')))
    lc = str(obj.get('Library_Class', '')).strip()
    if lc not in ('1', '2', '3'):
        flags.append('library_class_' + (lc or 'none'))
    smi = obj.get('Smiles')
    inchi = obj.get('INCHI')
    return record(source='gnps', record_id=obj.get('spectrum_id') or obj.get('SpectrumID'),
                  sublib=sublib or obj.get('library_membership'), licence='CC0 (GNPS default for deposited spectra)',
                  mode_raw=obj.get('Ion_Mode'), adduct_raw=obj.get('Adduct'), precursor_mz=_float(obj.get('Precursor_MZ')),
                  collision_energy=None, instrument=obj.get('Instrument'), instrument_type=obj.get('Instrument'),
                  smiles=None if smi in (None, '', 'N/A', ' ') else smi,
                  inchi=None if inchi in (None, '', 'N/A', ' ') else inchi,
                  ms_level=str(obj.get('ms_level', '')).strip() or None,
                  mz=[_float(p[0]) for p in pk], intensity=[_float(p[1]) for p in pk], meta_text=meta,
                  flags=tuple(flags))


def gnps_records(path: str, sublib: str):
    for obj in iter_json_array(path):
        if isinstance(obj, dict):
            yield parse_gnps(obj, sublib)


# ------------------------------------------------------------------ MGF (MSnLib)
_MGF_META = ('NAME', 'DESCRIPTION', 'ACQUISITION', 'INSTRUMENT_TYPE', 'SOURCE_INSTRUMENT', 'PI', 'DATACOLLECTOR',
             'SPECTYPE', 'FRAGMENTATION_METHOD', 'DATASET_ID', 'FEATURE_ID')


def mgf_blocks(path: str):
    """Yield (fields dict, peaks list) per BEGIN IONS ... END IONS block."""
    fields, peaks, inside = {}, [], False
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            s = line.strip()
            if s == 'BEGIN IONS':
                fields, peaks, inside = {}, [], True
            elif s == 'END IONS':
                if inside:
                    yield fields, peaks
                inside = False
            elif inside and s:
                if '=' in s and not s[0].isdigit():
                    k, v = s.split('=', 1)
                    fields.setdefault(k.strip().upper(), v.strip())
                else:
                    parts = s.split()
                    if len(parts) >= 2:
                        mz, it = _float(parts[0]), _float(parts[1])
                        if mz is not None and it is not None:
                            peaks.append((mz, it))


def msnlib_records(path: str, sublib: str):
    for i, (fd, pk) in enumerate(mgf_blocks(path)):
        flags = ('pseudo_ms2',) if fd.get('SPECTYPE') == 'ALL_MSN_TO_PSEUDO_MS2' else ()
        meta = '\n'.join(f'{k}: {fd[k]}' for k in _MGF_META if k in fd)
        rid = f'{sublib}:{i}:{fd.get("SCANS", "")}'
        yield record(source='msnlib', record_id=rid, sublib=sublib, licence='CC BY 4.0', mode_raw=fd.get('IONMODE'),
                     adduct_raw=fd.get('ADDUCT'), precursor_mz=_float(fd.get('PEPMASS')),
                     collision_energy=fd.get('COLLISION_ENERGY'),
                     instrument=fd.get('SOURCE_INSTRUMENT'), instrument_type=fd.get('INSTRUMENT_TYPE'),
                     smiles=fd.get('SMILES') or None, inchi=fd.get('INCHI') or None, ms_level=fd.get('MSLEVEL'),
                     mz=[p[0] for p in pk], intensity=[p[1] for p in pk], meta_text=meta, flags=flags)


def msnlib_sublib(filename: str) -> str:
    """'20250828_targetmol_hts_np_pos_ms2.mgf' -> '20250828_targetmol_hts_np'."""
    return re.sub(r'_(pos|neg)_ms2\.mgf$', '', filename)
