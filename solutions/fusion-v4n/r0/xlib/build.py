"""Build the external reference library (data/r0/xlib/xlib.parquet): one row per experimental MS2 spectrum from MassBank, GNPS and MSnLib, filtered, keyed with the metric key, de-duplicated, with BUILD.json counts.

usage: python solutions/fusion-v4n/r0/xlib/build.py [--external data/external] [--out data/r0/xlib] [--workers 10]
           [--sources massbank,gnps,msnlib] [--limit N]

Deterministic: inputs are read in sorted order, structures are keyed by solutions/fusion-v4n/tools/metric.py `ik14`
(RDKit 2026.03.3 asserted) applied to the largest fragment of the given structure, and duplicates keep the first copy in
policy.SOURCE_ORDER, then record order. Filters, in order (each drop is counted per source and reason in BUILD.json and
listed in dropped.parquet):
  sublib_*            sub-library dropped by policy (GNPS catalogue decisions, MassBank contributor folders)
  deprecated          MassBank record marked DEPRECATED
  not_ms2             MS level other than 2; pseudo_ms2 (MSnLib MSn tree merged into one spectrum)
  status_* / library_class_*   GNPS spectrum not active, or library class other than gold / silver / bronze
  term_*              forbidden metadata term (policy.FORBIDDEN_TERMS: nist, metlin, vendor_library, in_silico)
  no_structure, unparsable_structure, charged_structure, no_key
  adduct_not_test     not one of the ten test adducts (or ion mode contradicts it)
  no_precursor, precursor_inconsistent   |precursor - (M + adduct)| > max(20 ppm, 5 mDa)
  too_few_peaks       fewer than 3 peaks after cleaning (m/z <= precursor + 2 Da, intensity > 0)
  duplicate           same key, adduct and peaks (m/z to 1 mDa, base-normalised intensity to 1e-3) as a kept row
Train keys (in_train) are the same function on train.parquet's normalized_smiles, cached in <out>/train_keys.parquet.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import parse  # noqa: E402
import policy  # noqa: E402

SOL = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(SOL))
RDKIT_VERSION = '2026.03.3'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


paths = _load('_fusion_paths', os.path.join(SOL, 'tools', 'paths.py'))
DATA = paths.DATA


def train_parquet():
    p = os.path.join(paths.COMP, 'train.parquet')
    return p if os.path.exists(p) else os.path.join(DATA, 'raw', 'train.parquet')


# ------------------------------------------------------------------ structures (worker side)
_W = {}


def _winit():
    from rdkit import RDLogger, rdBase
    if rdBase.rdkitVersion != RDKIT_VERSION:
        raise RuntimeError(f'RDKit {rdBase.rdkitVersion} found, {RDKIT_VERSION} required')
    RDLogger.DisableLog('rdApp.*')
    _W['metric'] = _load('_fusion_metric', os.path.join(SOL, 'tools', 'metric.py'))
    from rdkit.Chem.MolStandardize import rdMolStandardize
    _W['lfc'] = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)


def structure(item):
    """(smiles, inchi) -> dict(status, parent_smiles, key, mass, n_frag). status: ok / unparsable / charged / no_key."""
    if not _W:
        _winit()
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    smi, inchi = item
    mol = None
    try:
        if smi:
            mol = Chem.MolFromSmiles(smi)
        if mol is None and inchi and str(inchi).startswith('InChI='):
            mol = Chem.MolFromInchi(inchi)
    except Exception:
        mol = None
    if mol is None:
        return dict(status='unparsable')
    nfrag = len(Chem.GetMolFrags(mol))
    try:
        if nfrag > 1:
            mol = _W['lfc'].choose(mol)
        psmi = Chem.MolToSmiles(mol)
    except Exception:
        return dict(status='unparsable')
    if sum(a.GetFormalCharge() for a in mol.GetAtoms()) != 0 or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return dict(status='charged', parent_smiles=psmi)
    key = _W['metric'].ik14(psmi)
    if key is None:
        return dict(status='no_key', parent_smiles=psmi)
    return dict(status='ok', parent_smiles=psmi, key=key, mass=float(ExactMolWt(mol)), n_frag=nfrag)


def train_key(smi):
    if not _W:
        _winit()
    return _W['metric'].ik14(smi)


def train_keys(out_dir, workers):
    """normalized_smiles -> metric key of every train structure, cached (ingest_lib per structure kept for reports)."""
    p = os.path.join(out_dir, 'train_keys.parquet')
    tp = train_parquet()
    if os.path.exists(p):
        return p
    import pandas as pd
    import pyarrow.parquet as pq
    t = pq.read_table(tp, columns=['normalized_smiles', 'ingest_lib', 'inchikey14']).to_pandas()
    g = t.groupby('normalized_smiles', sort=True).agg(ingest_libs=('ingest_lib', lambda s: ','.join(sorted(set(s)))),
                                                      inchikey14=('inchikey14', 'first'), n_spec=('ingest_lib', 'size'))
    smis = list(g.index)
    with Pool(workers, initializer=_winit) as pool:
        keys = pool.map(train_key, smis, chunksize=500)
    g['key'] = keys
    g = g.reset_index()
    g.to_parquet(p + '.tmp', index=False)
    os.replace(p + '.tmp', p)
    return p


# ------------------------------------------------------------------ record stream
def source_files(ext, sources):
    """(source, sublib, path) in a fixed order; checks each source's PROVENANCE.json exists."""
    out = []
    for src in sources:
        pat = dict(massbank='massbank-*', gnps='gnps-*', msnlib='msnlib-*')[src]
        dirs = sorted(d for d in glob.glob(os.path.join(ext, pat)) if os.path.isdir(d))
        if len(dirs) != 1:
            raise SystemExit(f'{src}: expected exactly one folder {pat} in {ext}, found {dirs}')
        d = dirs[0]
        if not os.path.exists(os.path.join(d, 'PROVENANCE.json')):
            raise SystemExit(f'{d}: PROVENANCE.json missing (run fetch.py)')
        if src == 'massbank':
            out += [(src, None, p) for p in sorted(glob.glob(os.path.join(d, '*.zip')))]
        elif src == 'gnps':
            for p in sorted(glob.glob(os.path.join(d, '*.json'))):
                name = os.path.basename(p)[:-5]
                if name == 'PROVENANCE':
                    continue
                out.append((src, name, p))
        else:
            out += [(src, parse.msnlib_sublib(os.path.basename(p)), p) for p in sorted(glob.glob(os.path.join(d, '*_ms2.mgf')))]
    return out


def iter_records(files):
    for src, sublib, p in files:
        if src == 'massbank':
            yield from parse.massbank_records(p)
        elif src == 'gnps':
            yield from parse.gnps_records(p, sublib)
        else:
            yield from parse.msnlib_records(p, sublib)


def clean_peaks(mz, it, prec):
    """Hidden-test cleaning: finite, intensity > 0, m/z <= precursor + 2 Da; sorted by m/z; base peak = 1."""
    mz = np.asarray([np.nan if v is None else v for v in mz] if isinstance(mz, list) else mz, dtype=np.float64)
    it = np.asarray([np.nan if v is None else v for v in it] if isinstance(it, list) else it, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    if prec is not None:
        ok &= mz <= prec + policy.PEAK_ABOVE_PREC
    mz, it = mz[ok], it[ok]
    o = np.argsort(mz, kind='stable')
    mz, it = mz[o], it[o]
    if len(it):
        it = it / it.max()
    return mz, it


def pre_filter(r):
    """Reason a raw record is dropped before structures are parsed, or None."""
    src = r['source']
    if src == 'massbank' and r['sublib'] in policy.MASSBANK_FOLDER_DROP:
        return 'sublib_' + policy.MASSBANK_FOLDER_DROP[r['sublib']]
    if 'deprecated' in r['flags']:
        return 'deprecated'
    if 'pseudo_ms2' in r['flags']:
        return 'pseudo_ms2'
    if str(r['ms_level']) != '2':
        return 'not_ms2'
    for f in r['flags']:
        if f.startswith(('status_', 'library_class_')):
            return f
    t = policy.forbidden_reason(r['meta_text'] or '')
    if t:
        return 'term_' + t
    if not r['smiles'] and not r['inchi']:
        return 'no_structure'
    return None


def spectrum_hash(key, adduct, mz, it):
    h = hashlib.sha1()
    h.update(f'{key}|{adduct}|'.encode())
    h.update(np.round(mz, policy.DEDUP_MZ_DECIMALS).tobytes())
    h.update(np.round(it, policy.DEDUP_INT_DECIMALS).tobytes())
    return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.run(['git', '-C', HERE, 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def build(ext, out, workers, sources, limit=None):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import rdBase
    if rdBase.rdkitVersion != RDKIT_VERSION:
        raise SystemExit(f'RDKit {rdBase.rdkitVersion} found, {RDKIT_VERSION} required')
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    files = source_files(ext, sources)
    counts = collections.Counter()
    seen = collections.Counter()
    dropped = []
    keep = []
    sub_seen = collections.Counter()
    for r in iter_records(files):
        src = r['source']
        seen[src] += 1
        sub_seen[(src, r['sublib'])] += 1
        why = pre_filter(r)
        if why:
            counts[(src, why)] += 1
            dropped.append((src, r['record_id'], r['sublib'], why))
            continue
        r['mz'] = np.asarray([np.nan if v is None else v for v in r['mz']], dtype=np.float64)
        r['intensity'] = np.asarray([np.nan if v is None else v for v in r['intensity']], dtype=np.float64)
        r['meta_text'] = None
        keep.append(r)
        if limit and len(keep) >= limit:
            break
    print(f'read {sum(seen.values())} records in {time.time() - t0:.0f}s, {len(keep)} pass the metadata filters', flush=True)

    items = sorted({(r['smiles'] or None, r['inchi'] if not r['smiles'] else None) for r in keep},
                   key=lambda x: (x[0] or '', x[1] or ''))
    with Pool(workers, initializer=_winit) as pool:
        res = pool.map(structure, items, chunksize=200)
    S = dict(zip(items, res))
    print(f'{len(items)} structures parsed in {time.time() - t0:.0f}s', flush=True)

    tk = pd.read_parquet(train_keys(out, workers))
    train_set = set(tk.key.dropna())

    order = {s: i for i, s in enumerate(policy.SOURCE_ORDER)}
    keep.sort(key=lambda r: (order[r['source']], r['sublib'] or '', r['record_id'] or ''))
    rows, hashes = [], set()
    for r in keep:
        src = r['source']
        s = S[(r['smiles'] or None, r['inchi'] if not r['smiles'] else None)]
        if s['status'] != 'ok':
            why = dict(unparsable='unparsable_structure', charged='charged_structure', no_key='no_key')[s['status']]
            counts[(src, why)] += 1
            dropped.append((src, r['record_id'], r['sublib'], why))
            continue
        mode = policy.canon_mode(r['mode_raw'])
        add = policy.canon_adduct(r['adduct_raw'], mode)
        if add is None:
            counts[(src, 'adduct_not_test')] += 1
            dropped.append((src, r['record_id'], r['sublib'], 'adduct_not_test'))
            continue
        mode = policy.ADDUCT_MODE[add]
        prec = r['precursor_mz']
        if prec is None or prec <= 0:
            counts[(src, 'no_precursor')] += 1
            dropped.append((src, r['record_id'], r['sublib'], 'no_precursor'))
            continue
        theo = s['mass'] + policy.ADDUCT_SHIFT[add]
        err = prec - theo
        if abs(err) > max(policy.PREC_PPM * 1e-6 * theo, policy.PREC_DA):
            counts[(src, 'precursor_inconsistent')] += 1
            dropped.append((src, r['record_id'], r['sublib'], 'precursor_inconsistent'))
            continue
        mz, it = clean_peaks(r['mz'], r['intensity'], prec)
        if len(mz) < policy.MIN_PEAKS:
            counts[(src, 'too_few_peaks')] += 1
            dropped.append((src, r['record_id'], r['sublib'], 'too_few_peaks'))
            continue
        h = spectrum_hash(s['key'], add, mz, it)
        if h in hashes:
            counts[(src, 'duplicate')] += 1
            dropped.append((src, r['record_id'], r['sublib'], 'duplicate'))
            continue
        hashes.add(h)
        rows.append(dict(source=src, record_id=r['record_id'], sublib=r['sublib'], licence=r['licence'],
                         ionization_mode=mode, adduct=add, adduct_given=r['adduct_raw'], precursor_mz=prec,
                         precursor_error_ppm=err / theo * 1e6, collision_energy_given=r['collision_energy'],
                         instrument_given=r['instrument'], instrument_type_given=r['instrument_type'],
                         smiles_given=r['smiles'], structure_from='smiles' if r['smiles'] else 'inchi',
                         parent_smiles=s['parent_smiles'], n_components=s['n_frag'], key=s['key'],
                         neutral_mass=s['mass'], in_train=s['key'] in train_set,
                         ms2_mzs=mz.tolist(), ms2_normalized_intensities=it.tolist(), num_peaks=int(len(mz)),
                         spectrum_sha1=h))
        counts[(src, 'kept')] += 1
    df = pd.DataFrame(rows)
    lib = os.path.join(out, 'xlib.parquet')
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), lib + '.tmp', compression='zstd')
    os.replace(lib + '.tmp', lib)
    dp = os.path.join(out, 'dropped.parquet')
    pd.DataFrame(dropped, columns=['source', 'record_id', 'sublib', 'reason']).to_parquet(dp, index=False)

    per = {}
    for (src, why), n in sorted(counts.items()):
        per.setdefault(src, {})[why] = n
    for src in per:
        per[src]['records_read'] = seen[src]
    kept_sub = df.groupby(['source', 'sublib']).size() if len(df) else pd.Series(dtype=int)
    sub = [dict(source=s, sublib=b, records_read=int(n), kept=int(kept_sub.get((s, b), 0)))
           for (s, b), n in sorted(sub_seen.items(), key=lambda x: (x[0][0], str(x[0][1])))]
    structs = df.groupby('source').agg(spectra=('key', 'size'), structures=('key', 'nunique')) if len(df) else None
    new = df[~df.in_train].groupby('source').agg(spectra=('key', 'size'), structures=('key', 'nunique')) if len(df) else None
    prov, result_gnps = {}, None
    for src in sources:
        d = sorted(glob.glob(os.path.join(ext, dict(massbank='massbank-*', gnps='gnps-*', msnlib='msnlib-*')[src])))[0]
        with open(os.path.join(d, 'PROVENANCE.json')) as f:
            pr = json.load(f)
        prov[src] = dict(folder=os.path.relpath(d, REPO), release=pr.get('release'),
                         files={x['path']: x['sha256'] for x in pr['files']})
        if src == 'gnps':
            result_gnps = pr.get('decisions')
    result = dict(per_source=per, sublibraries=sub,
                  totals=dict(spectra=int(len(df)), structures=int(df.key.nunique()) if len(df) else 0,
                              structures_not_in_train=int(df.loc[~df.in_train, 'key'].nunique()) if len(df) else 0),
                  by_source={s: dict(spectra=int(structs.loc[s, 'spectra']), structures=int(structs.loc[s, 'structures']),
                                     spectra_not_in_train=int(new.loc[s, 'spectra']) if s in new.index else 0,
                                     structures_not_in_train=int(new.loc[s, 'structures']) if s in new.index else 0)
                             for s in structs.index} if structs is not None else {},
                  train_structures=int(tk.key.nunique()), gnps_catalogue=result_gnps)
    rec = dict(script='solutions/fusion-v4n/r0/xlib/build.py', commit=git_commit(), argv=sys.argv,
               python=platform.python_version(), rdkit=rdBase.rdkitVersion,
               started=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(t0)), seconds=round(time.time() - t0, 1),
               policy=dict(prec_ppm=policy.PREC_PPM, prec_da=policy.PREC_DA, min_peaks=policy.MIN_PEAKS,
                           peak_above_prec=policy.PEAK_ABOVE_PREC, adducts=list(policy.TEST_ADDUCTS),
                           massbank_folder_drop=policy.MASSBANK_FOLDER_DROP, gnps_name_drop=policy.GNPS_NAME_DROP,
                           gnps_type_drop=policy.GNPS_TYPE_DROP,
                           forbidden_terms={n: rx.pattern for n, rx in policy.FORBIDDEN_TERMS}),
               sources=prov, train=dict(path=os.path.relpath(train_parquet(), REPO)),
               outputs={os.path.basename(p): dict(size=os.path.getsize(p), sha256=sha256(p)) for p in (lib, dp)},
               result=result)
    with open(os.path.join(out, 'BUILD.json'), 'w') as f:
        json.dump(rec, f, indent=1, default=str)
    print(json.dumps(result['totals']), json.dumps(result['by_source']))
    return lib


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--external', default=os.path.join(DATA, 'external'))
    ap.add_argument('--out', default=os.path.join(DATA, 'r0', 'xlib'))
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--sources', default='massbank,gnps,msnlib')
    ap.add_argument('--limit', type=int, default=None, help='debug: stop after N records pass the metadata filters')
    a = ap.parse_args(argv)
    build(a.external, a.out, a.workers, a.sources.split(','), a.limit)


if __name__ == '__main__':
    main()
