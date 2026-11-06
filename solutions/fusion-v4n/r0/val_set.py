"""Validation set of an R0 notebook (build_r0.py --validation mix): held-out train structures as a stand-in hidden test.

build_r0.py pastes this file into an outer cell of validation builds; it also imports locally (tests). Standard library
plus numpy, pandas and pyarrow, which the Kaggle image has before any wheel is installed.

Design (port of nb/02_smoke.py build_validation_mix, VAL_PURGE 'mix', to the R0 chain): the set is timsTOF / Enveda-like,
drawn from two train libraries in SOURCES (the Enveda natural-product panel `enveda-np-examples`, 250 structures, and
`enveda-180`), 5/8 and 3/8 of n. Per source the structures with at least one eligible spectrum (a test adduct, base peak
missing or >= 1000 counts) are sorted, permuted with RandomState(seed) (one generator, sources in SOURCES order) and taken
in that order, one structure per metric key (train_structs.parquet `key`, the pool's tautomer key) across both sources.
Positions 0, 2, 4, ... of a source's draw are class 'purged': every train row of their InChIKey14 and of every InChIKey14
sharing their metric key is removed from the train copy, so no library the chain builds at run time holds them (the
candidate pools still do). Odd positions are 'kept': only the spectra that became test spectra leave the train copy, the
structure's other spectra (own library and any other) stay searchable. Test spectra: the first max_spec eligible spectra
of the structure in its source library, file order. Everything is deterministic for (train.parquet, seed, n, max_spec).

Outputs in out_dir: train.parquet (purged copy, same schema and row-group layout), test.parquet (the visible test's
columns), sample_submission.csv (25 x 'CCO', like the visible one), val_labels.csv (molecule_id, inchikey14, smiles,
metric_key_pool, val_class, source, n_spectra) and VAL_SET.json (configuration, counts, ids per class, file hashes).
"""
import hashlib
import json
import os
import time

TEST_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
                '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
# (class name, ingest_lib in train.parquet, share of n)
SOURCES = (('np_panel', 'enveda-np-examples', 5 / 8), ('enveda180', 'enveda-180', 3 / 8))
TEST_COLS = ['molecule_id', 'spectrum_id', 'ms2_mzs', 'ms2_normalized_intensities', 'base_peak_intensity', 'adduct',
             'ionization_mode', 'instrument_type', 'precursor_mz', 'collision_energy_orig', 'collision_energy_ev',
             'collision_energy_orig_units']


def source_counts(n):
    """Molecules per source for n in total: round(n * share) for all but the last source, the rest for the last."""
    out, left = [], n
    for i, (_, _, share) in enumerate(SOURCES):
        k = left if i == len(SOURCES) - 1 else int(round(n * share))
        out.append(k)
        left -= k
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _molecule_ids(keys):
    """'m_' + 6 hex of md5(key) (the visible test's format); a collision takes the next salt, deterministically."""
    out, used = {}, set()
    for k in keys:
        salt = 0
        while True:
            mid = 'm_' + hashlib.md5((k if salt == 0 else f'{k}#{salt}').encode()).hexdigest()[:6]
            if mid not in used:
                break
            salt += 1
        used.add(mid)
        out[k] = mid
    return out


def eligible(meta):
    """Boolean mask of spectra that may become test spectra: a test adduct and base peak missing or >= 1000."""
    bpi = meta['base_peak_intensity']
    return (meta['adduct'].isin(TEST_ADDUCTS) & (bpi.isna() | (bpi >= 1000))).to_numpy()


def draw(meta, ik2key, n, seed):
    """[(inchikey14, class name, 'purged'|'kept')] in draw order; meta has ingest_lib, inchikey14, adduct,
    base_peak_intensity."""
    import numpy as np
    ok = eligible(meta)
    rng = np.random.RandomState(seed)
    picked, seen = [], set()
    for (name, lib, _), want in zip(SOURCES, source_counts(n)):
        keys = sorted(meta.loc[ok & (meta['ingest_lib'] == lib).to_numpy(), 'inchikey14'].unique())
        order = [keys[i] for i in rng.permutation(len(keys))]
        got = 0
        for k in order:
            if got >= want:
                break
            mk = ik2key.get(k, k)
            if mk in seen:
                continue
            seen.add(mk)
            picked.append((k, name, 'purged' if got % 2 == 0 else 'kept'))
            got += 1
        if got < want:
            raise ValueError(f'source {lib}: only {got} structures with an eligible spectrum, {want} requested')
    return picked


def build_val_set(train_path, structs_path, out_dir, n=400, seed=0, max_spec=4):
    """Write the validation competition folder (see the module docstring); returns the VAL_SET.json record."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    t0 = time.time()
    meta = pq.read_table(train_path, columns=['ingest_lib', 'inchikey14', 'adduct', 'base_peak_intensity']).to_pandas()
    st = pd.read_parquet(structs_path, columns=['inchikey14', 'key'])
    ik2key = dict(zip(st.inchikey14, st.key))
    picked = draw(meta, ik2key, n, seed)
    del meta
    lib_of = {name: lib for name, lib, _ in SOURCES}
    src = {k: lib_of[name] for k, name, _ in picked}
    cls = {k: c for k, _, c in picked}
    purged_keys = {ik2key.get(k, k) for k, c in cls.items() if c == 'purged'}
    purge = {k for k, c in cls.items() if c == 'purged'} | set(st.inchikey14[st.key.isin(purged_keys)])
    os.makedirs(out_dir, exist_ok=True)
    pf = pq.ParquetFile(train_path)
    writer, parts, cnt, rows_in, rows_out, purged_rows = None, [], {}, 0, 0, 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg)
        d = t.select(['inchikey14', 'ingest_lib', 'adduct', 'base_peak_intensity']).to_pandas()
        ik = d['inchikey14'].to_numpy()
        lib = d['ingest_lib'].to_numpy()
        ok = eligible(d)
        take = np.zeros(len(d), bool)
        for i in np.where(ok & d['inchikey14'].isin(set(src)).to_numpy())[0]:
            k = ik[i]
            if lib[i] == src[k] and cnt.get(k, 0) < max_spec:
                cnt[k] = cnt.get(k, 0) + 1
                take[i] = True
        gone = d['inchikey14'].isin(purge).to_numpy()
        kept = t.filter(pa.array(~(gone | take)))
        if writer is None:
            writer = pq.ParquetWriter(os.path.join(out_dir, 'train.parquet'), t.schema)
        writer.write_table(kept)
        rows_in += len(d)
        rows_out += kept.num_rows
        purged_rows += int((gone & ~take).sum())
        if take.any():
            parts.append(t.filter(pa.array(take)))
    writer.close()
    missing = sorted(k for k in cls if cnt.get(k, 0) == 0)
    if missing:
        raise ValueError(f'{len(missing)} drawn structures got no test spectrum: {missing[:5]}')
    q = pa.concat_tables(parts).to_pandas()
    mids = _molecule_ids([k for k, _, _ in picked])
    q['molecule_id'] = q['inchikey14'].map(mids)
    q['_ord'] = np.arange(len(q))
    q = q.sort_values(['molecule_id', '_ord'], kind='stable').reset_index(drop=True)
    q['spectrum_id'] = ['s_' + hashlib.md5(f'{seed}:{m}:{i}'.encode()).hexdigest()[:8]
                        for i, m in enumerate(q['molecule_id'])]
    assert q['spectrum_id'].is_unique, 'spectrum id collision'
    q[TEST_COLS].to_parquet(os.path.join(out_dir, 'test.parquet'), index=False)
    ids = sorted(mids.values())
    pd.DataFrame({'molecule_id': ids, 'smiles': ';'.join(['CCO'] * 25)}).to_csv(
        os.path.join(out_dir, 'sample_submission.csv'), index=False)
    name_of = {k: name for k, name, _ in picked}
    lab = q.groupby('molecule_id', sort=True).agg(inchikey14=('inchikey14', 'first'), smiles=('normalized_smiles', 'first'),
                                                  n_spectra=('spectrum_id', 'size')).reset_index()
    lab['metric_key_pool'] = [ik2key.get(k, k) for k in lab.inchikey14]
    lab['val_class'] = [cls[k] for k in lab.inchikey14]
    lab['source'] = [name_of[k] for k in lab.inchikey14]
    lab = lab[['molecule_id', 'inchikey14', 'smiles', 'metric_key_pool', 'val_class', 'source', 'n_spectra']]
    lab.to_csv(os.path.join(out_dir, 'val_labels.csv'), index=False)
    ce = q['collision_energy_ev']
    ce_null = int(sum(v is None or (hasattr(v, '__len__') and len(v) == 0) or (not hasattr(v, '__len__') and v != v)
                      for v in ce))
    groups = {f'{s}/{c}': sorted(lab.molecule_id[(lab.source == s) & (lab.val_class == c)])
              for s in [x[0] for x in SOURCES] for c in ('purged', 'kept')}
    rec = dict(design='mix: 5/8 enveda-np-examples + 3/8 enveda-180; even draw positions purged (all train rows of '
                      'the metric key gone), odd kept (only the test spectra gone)',
               n=n, seed=seed, max_spec=max_spec, sources=[list(s) for s in SOURCES], counts=source_counts(n),
               molecules=len(lab), spectra=int(len(q)), spectra_null_collision_energy=ce_null,
               molecules_without_mh=int(len(set(lab.molecule_id) - set(q.molecule_id[q.adduct == '[M+H]+']))),
               train_rows_in=rows_in, train_rows_out=rows_out, train_rows_purged=purged_rows,
               purged_inchikey14=len(purge), groups={k: len(v) for k, v in groups.items()}, ids=groups,
               test_sha256=_sha256(os.path.join(out_dir, 'test.parquet')),
               labels_sha256=_sha256(os.path.join(out_dir, 'val_labels.csv')),
               seconds=round(time.time() - t0, 1))
    with open(os.path.join(out_dir, 'VAL_SET.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    return rec
