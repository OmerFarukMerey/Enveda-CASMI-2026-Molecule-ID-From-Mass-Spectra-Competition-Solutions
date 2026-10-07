"""ms-pred dataset export (row selection, labels.tsv, splits/split.tsv, spec_files.hdf5 text) and isomer-panel export.

Selection (AGENTS.md): eligible rows have `keep`, an adduct in ADDUCT_TO_MSP, a finite ce, no NIST14 match, at least
`min_peaks` peaks and a structure SMILES. Training rows come from train_rows.npy minus every panel-truth group (H_B and
H_A; train_rows already holds no H_B row), val/test rows from split.json VAL groups. One row is kept per (group, adduct,
rounded ce, instr) in a seeded random order; the `tims` stratum is capped with at most `per_group` rows per group per
round, the `other` stratum fills COCONUT structures first with a negative-mode quota. Every random choice derives from
one `numpy.random.default_rng(seed)` stream, so the same inputs and seed give the same selection.

Spectrum text follows ms-pred's SIRIUS reader (`common.parse_spectra`): `>key value` meta lines, a blank line, then one
`>collision <ce>` block of `mz intensity` lines. The blank line matters: the reader groups consecutive `>` lines, so a
collision header glued to the meta block would be swallowed as metadata.
"""
import json
import math
import subprocess
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa

from fmadapt.constants import ADDUCT_TO_MSP, INSTR_TO_MSP

ROW_COLUMNS = ['row_index', 'group', 'ikey', 'ingest_lib', 'adduct', 'mode', 'instr', 'ce', 'precursor_mz', 'keep']
LABEL_COLUMNS = ['spec', 'smiles', 'ionization', 'formula', 'inchikey', 'instrument', 'collision_energies',
                 'precursor', 'dataset', 'stratum', 'group']
SPLITS = ('train', 'val', 'test')
PANEL_SIZES = {'np_b': None, 'holdout_b': 800, 'xinst_a': 800}
PANEL_SEED = 0

PANEL_QUERY_SCHEMA = pa.schema([
    ('query_id', pa.string()), ('row_index', pa.int64()), ('spec', pa.string()), ('mode', pa.int8()),
    ('adduct', pa.string()), ('msp_adduct', pa.string()), ('instrument', pa.string()), ('ce', pa.float32()),
    ('precursor_mz', pa.float64()), ('mz', pa.list_(pa.float32())), ('it', pa.list_(pa.float32())),
    ('truth_ikey', pa.string()), ('formula', pa.string()),
])
PANEL_CANDIDATE_SCHEMA = pa.schema([
    ('query_id', pa.string()), ('order', pa.int16()), ('cand_ikey', pa.string()), ('smiles', pa.string()),
    ('formula', pa.string()), ('is_truth', pa.bool_()),
])


@dataclass(frozen=True)
class SelectParams:
    tims_n: int = 120_000
    other_n: int = 130_000
    per_group: int = 2
    neg_frac: float = 0.30
    val_n: int = 10_000
    test_n: int = 1_000
    min_peaks: int = 3
    seed: int = 0


def round_ce(ce):
    """Collision energy rounded half-up to whole eV (NaN stays NaN); scalar or array."""
    return np.floor(np.asarray(ce, dtype=np.float64) + 0.5)


def ce_label(ce):
    """'40' for 40.0 / 39.6: the rounded eV as ms-pred writes collision energies."""
    return str(int(round_ce(ce)))


def spec_name(row_index):
    """ms-pred spectrum name of a train row."""
    return f'r{int(row_index)}'


def ms_text(spec, formula, precursor, ionization, inchikey, instrument, ce, mz, it):
    """SIRIUS .ms text for one spectrum, as ms-pred's parse_spectra / HDF5Dataset.read_str consumers expect."""
    meta = [f'>compound {spec}', f'>formula {formula}', f'>parentmass {float(precursor):.6f}',
            f'>ionization {ionization}', f'>InChIKey {inchikey}', f'>instrumentation {instrument}']
    peaks = [f'{float(m):.5f} {float(i):.6g}' for m, i in zip(mz, it)]
    return '\n'.join(meta) + f'\n\n>collision {ce_label(ce)}\n' + '\n'.join(peaks) + '\n'


def first_by_ikey(structures):
    """structures rows indexed by ikey, first occurrence in structures order (columns smiles, formula)."""
    s = structures.dropna(subset=['ikey']).drop_duplicates('ikey', keep='first')
    return s.set_index('ikey')[['smiles', 'formula']]


def eligible_mask(rows, n_peaks, nist_rows, known_ikeys, min_peaks):
    """(mask, counts of rows removed by each filter in order) over a rows table."""
    tests = [
        ('not_keep', rows['keep'].to_numpy(dtype=bool)),
        ('adduct', rows['adduct'].isin(list(ADDUCT_TO_MSP)).to_numpy()),
        ('ce', np.isfinite(rows['ce'].to_numpy(dtype=np.float64))),
        ('nist14', ~np.isin(rows['row_index'].to_numpy(), np.asarray(nist_rows, dtype=np.int64))),
        ('peaks', np.asarray(n_peaks)[rows['row_index'].to_numpy()] >= min_peaks),
        ('no_structure', rows['ikey'].isin(known_ikeys).to_numpy()),
    ]
    mask = np.ones(len(rows), dtype=bool)
    removed = {}
    for name, ok in tests:
        removed[name] = int((mask & ~ok).sum())
        mask &= ok
    return mask, removed


def _take_tims(df, n, per_group):
    """Rows in `u` order with at most per_group rows of any group before a group gets more; first n."""
    df = df.sort_values('u', kind='stable')
    tier = df.groupby('group', sort=False).cumcount().to_numpy() // per_group
    return df.assign(_tier=tier).sort_values(['_tier', 'u'], kind='stable').head(n).drop(columns='_tier')


def _take_other(df, n, neg_frac):
    """First n rows, COCONUT first, with ceil(neg_frac * n) negative-mode rows reserved when available."""
    df = df.assign(_nc=~df['coconut'].to_numpy(dtype=bool)).sort_values(['_nc', 'u'], kind='stable')
    if len(df) <= n:
        return df.drop(columns='_nc')
    neg = df[df['mode'] == 0].head(min(math.ceil(neg_frac * n), int((df['mode'] == 0).sum())))
    rest = df.drop(index=neg.index).head(n - len(neg))
    return pd.concat([neg, rest]).drop(columns='_nc')


def _val_test(df, rng, val_n, test_n):
    """Assign whole VAL groups (seeded order) to test until test_n rows, then to val until val_n; rest dropped."""
    groups = df.groupby('group', sort=True).indices
    keys = np.array(sorted(groups), dtype=np.int64)
    split = np.full(len(df), '', dtype=object)
    n_test = n_val = 0
    for g in keys[rng.permutation(keys.size)]:
        pos = groups[int(g)]
        if n_test + len(pos) <= test_n:
            split[pos] = 'test'
            n_test += len(pos)
        elif n_val + len(pos) <= val_n:
            split[pos] = 'val'
            n_val += len(pos)
        if n_test >= test_n and n_val >= val_n:
            break
    out = df.assign(split=split)
    return out[out['split'] != '']


def select(rows, n_peaks, split, train_rows, nist_rows, known_ikeys, coconut_ikeys, params=None):
    """(selected DataFrame with ROW_COLUMNS + split, stratum, coconut, u; report dict) per the AGENTS.md recipe.

    `params` defaults to SelectParams()."""
    params = params or SelectParams()
    rng = np.random.default_rng(params.seed)
    rows = rows[ROW_COLUMNS].reset_index(drop=True)
    mask, removed = eligible_mask(rows, n_peaks, nist_rows, known_ikeys, params.min_peaks)
    group = rows['group'].to_numpy()
    held = np.isin(group, sorted(split['H_B'] | split['H_A']))
    in_val = np.isin(group, sorted(split['VAL']))
    in_train_rows = np.isin(rows['row_index'].to_numpy(), np.asarray(train_rows, dtype=np.int64))
    in_train = in_train_rows & ~held & ~in_val
    pick = mask & (in_train | in_val)
    df = rows[pick].copy()
    df['u'] = rng.random(len(df))
    df['part'] = np.where(in_train[pick], 'train', 'val')
    df['ce_r'] = round_ce(df['ce'].to_numpy())
    before = len(df)
    df = df.sort_values('u', kind='stable').drop_duplicates(['group', 'adduct', 'ce_r', 'instr'], keep='first')
    df['stratum'] = np.where(df['instr'].to_numpy() == 0, 'tims', 'other')
    df['coconut'] = df['ikey'].isin(coconut_ikeys).to_numpy()
    train = df[df['part'] == 'train']
    tims = _take_tims(train[train['stratum'] == 'tims'], params.tims_n, params.per_group)
    other = _take_other(train[train['stratum'] == 'other'], params.other_n, params.neg_frac)
    val_test = _val_test(df[df['part'] == 'val'].reset_index(drop=True), rng, params.val_n, params.test_n)
    out = pd.concat([tims.assign(split='train'), other.assign(split='train'), val_test])
    out = out.drop(columns=['part', 'ce_r']).sort_values('row_index', kind='stable').reset_index(drop=True)
    report = {'rows': len(rows), 'removed': removed, 'eligible': int(mask.sum()),
              'panel_group_train_rows_removed': int((mask & in_train_rows & held).sum()),
              'pool_train': int((mask & in_train).sum()), 'pool_val': int((mask & in_val).sum()),
              'deduped_away': before - len(df),
              'available': {'tims': int((train['stratum'] == 'tims').sum()),
                            'other': int((train['stratum'] == 'other').sum()),
                            'val_groups_rows': int((df['part'] == 'val').sum())}}
    return out, report


def subsample(selected, n, seed=0):
    """About n rows of a selection (80 % train, 15 % val, rest test), round-robin over (stratum, mode) cells."""
    want = {'train': round(0.80 * n), 'val': round(0.15 * n)}
    want['test'] = n - want['train'] - want['val']
    rng = np.random.default_rng(seed)
    df = selected.assign(_r=rng.random(len(selected))).sort_values('_r', kind='stable')
    parts = []
    for name in SPLITS:
        part = df[df['split'] == name]
        rank = part.groupby(['stratum', 'mode'], sort=True).cumcount()
        cell = part.groupby(['stratum', 'mode'], sort=True).ngroup()
        parts.append(part.assign(_k=rank.to_numpy(), _c=cell.to_numpy())
                     .sort_values(['_k', '_c'], kind='stable').head(want[name]))
    out = pd.concat(parts).drop(columns=['_r', '_k', '_c'])
    return out.sort_values('row_index', kind='stable').reset_index(drop=True)


def labels_frame(selected, struct_by_ikey):
    """labels.tsv rows (LABEL_COLUMNS) for a selection."""
    s = struct_by_ikey.loc[selected['ikey'].to_numpy()]
    return pd.DataFrame({
        'spec': [spec_name(r) for r in selected['row_index'].tolist()],
        'smiles': s['smiles'].to_numpy(),
        'ionization': selected['adduct'].map(ADDUCT_TO_MSP).to_numpy(),
        'formula': s['formula'].to_numpy(),
        'inchikey': selected['ikey'].to_numpy(),
        'instrument': selected['instr'].map(INSTR_TO_MSP).to_numpy(),
        'collision_energies': [f"['{ce_label(c)}']" for c in selected['ce'].tolist()],
        'precursor': selected['precursor_mz'].to_numpy(dtype=np.float64),
        'dataset': selected['ingest_lib'].to_numpy(),
        'stratum': selected['stratum'].to_numpy(),
        'group': selected['group'].to_numpy(dtype=np.int64),
    })


def split_frame(selected):
    """splits/split.tsv rows (name, split)."""
    return pd.DataFrame({'name': [spec_name(r) for r in selected['row_index'].tolist()],
                         'split': selected['split'].to_numpy()})


def spec_texts(labels, ce, store):
    """(hdf5 key '<spec>.ms', .ms text) per labels row; `ce` is the raw ce per row, peaks come from the PeakStore."""
    for rec, c in zip(labels.itertuples(index=False), ce):
        mz, it = store.get(int(rec.spec[1:]))
        yield f'{rec.spec}.ms', ms_text(rec.spec, rec.formula, rec.precursor, rec.ionization, rec.inchikey,
                                        rec.instrument, c, mz, it)


# Same calls as ms-pred HDF5Dataset.write_str (misc_utils.py:1759-1767): vlen str dataset, shape (1,), gzip.
_H5_WRITER = '''
import json, sys
import h5py
dt = h5py.special_dtype(vlen=str)
n = 0
with h5py.File(sys.argv[1], "w") as f:
    for line in sys.stdin:
        key, text = json.loads(line)
        ds = f.create_dataset(key, (1,), dtype=dt, compression="gzip")
        ds[0] = text
        n += 1
print(n)
'''


def write_spec_files(path, items, python=None):
    """Write (key, text) pairs as ms-pred HDF5Dataset.write_str does; return the count.

    The writer runs in `python` (any interpreter with h5py, e.g. the ms-pred env; default this one), fed JSON lines.
    """
    cmd = [python or sys.executable, '-c', _H5_WRITER, path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert proc.stdin is not None
    for key, text in items:
        proc.stdin.write(json.dumps([key, text]) + '\n')
    out, _ = proc.communicate()
    if proc.returncode:
        raise RuntimeError(f'HDF5 writer {cmd[0]} failed with exit code {proc.returncode}')
    return int(out)


def subsample_queries(queries, n, seed=PANEL_SEED):
    """`n` queries drawn without replacement (seeded) from queries sorted by query_id; all when n is None or larger."""
    q = queries.sort_values('query_id', kind='stable').reset_index(drop=True)
    if n is None or n >= len(q):
        return q
    pick = np.sort(np.random.default_rng(seed).choice(len(q), size=n, replace=False))
    return q.iloc[pick].reset_index(drop=True)


def panel_frames(queries, candidates, rows, store, pool, nist_rows, n=None, seed=PANEL_SEED):
    """(queries-per-spectrum table, candidates table, report) for one isoranker panel.

    `rows` is rows.parquet indexed by row_index; `pool` is pool.parquet (positional, pool_row). NIST14-matching spectra
    are dropped first; queries left without spectra are dropped before the seeded subsample.
    """
    nist = set(np.asarray(nist_rows, dtype=np.int64).tolist())
    kept = [[r for r in ri if int(r) not in nist] for ri in queries['row_indices']]
    report = {'source_queries': len(queries), 'nist14_spectra_dropped': int(sum(len(a) - len(b) for a, b in
                                                                              zip(queries['row_indices'], kept)))}
    q = queries.assign(row_indices=kept)
    q = q[q['row_indices'].map(len) > 0]
    report['nist14_queries_dropped'] = len(queries) - len(q)
    q = subsample_queries(q, n, seed)
    recs = []
    for qr in q.itertuples(index=False):
        for r in qr.row_indices:
            row = rows.loc[int(r)]
            mz, it = store.get(int(r))
            ce = float(row['ce'])
            recs.append({
                'query_id': qr.query_id, 'row_index': int(r), 'spec': spec_name(r), 'mode': int(row['mode']),
                'adduct': row['adduct'], 'msp_adduct': ADDUCT_TO_MSP.get(row['adduct']),
                'instrument': INSTR_TO_MSP[int(row['instr'])],
                'ce': float(round_ce(ce)) if math.isfinite(ce) else float('nan'),
                'precursor_mz': float(row['precursor_mz']),
                'mz': np.asarray(mz, dtype=np.float32).tolist(), 'it': np.asarray(it, dtype=np.float32).tolist(),
                'truth_ikey': qr.truth_ikey, 'formula': qr.formula,
            })
    c = candidates[candidates['query_id'].isin(set(q['query_id']))].sort_values(['query_id', 'order'], kind='stable')
    pr = c['pool_row'].to_numpy(dtype=np.int64)
    cand = pd.DataFrame({'query_id': c['query_id'].to_numpy(), 'order': c['order'].to_numpy(dtype=np.int16),
                         'cand_ikey': c['cand_ikey'].to_numpy(),
                         'smiles': pool['smiles'].to_numpy(dtype=object)[pr],
                         'formula': pool['formula'].to_numpy(dtype=object)[pr],
                         'is_truth': c['is_truth'].to_numpy(dtype=bool)})
    qt = pa.Table.from_pylist(recs, schema=PANEL_QUERY_SCHEMA)
    ct = pa.Table.from_pandas(cand, schema=PANEL_CANDIDATE_SCHEMA, preserve_index=False)
    report.update({'queries': len(q), 'spectra': len(recs), 'candidates': len(cand),
                   'msp_adduct_null': sum(rec['msp_adduct'] is None for rec in recs)})
    return qt, ct, report
