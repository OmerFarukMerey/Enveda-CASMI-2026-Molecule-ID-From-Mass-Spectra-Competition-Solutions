"""Unseen-structure validation set of the R0 builder (build_r0.py --validation ext), built locally and shipped as the private dataset ilkeryasin8/casmi26-r0-valext.

usage: python solutions/fusion-v4n/r0/val_set_ext.py --n 300 [--seed 0] [--max-spec 4]
       [--out data/r0/upload/casmi26-r0-valext]   (writes <out>/valext/*, <out>/BUILD.json, <out>/dataset-metadata.json)

Why: `--validation mix` answers are train structures, which every public and every own network has seen, so it cannot
show how a model behaves on a structure it never trained on (r0/README.md, "Known blind spot"). This set uses timsTOF
spectra of Enveda-180 structures whose metric key (tautomer-canonical InChIKey14, RDKit 2026.03.3) is the key of no
normalized_smiles in train.parquet. Nothing is purged: the chain runs on the competition's own train.

Source: aryanawasthiteykik/casmi26-e180-not-in-train (e180_not_in_train.parquet: ik14, smiles, adduct, mode, precursor_mz,
mzs, intensities; Zenodo 20436851 + 21346580, CC BY 4.0), downloaded into data/external/ and read as data only.

Steps (deterministic for the inputs, seed, n and max_spec):
  1. structures: one per source ik14, smiles = its first in file order, answer_key = metric key of that smiles; a
     structure whose smiles disagree on the key, has no key, or whose key (or ik14) is a train key is dropped (counted).
  2. eligible spectra: positive mode, adduct in ADDUCTS, precursor within MAX_PPM of the answer's neutral mass + adduct.
  3. strata (val_class): `pubchem` = answer key or ik14 in the PubChem tier the chain's PubChem channel searches
     (pc_ik14.npy, the tier's InChIKey14 per row); `other_db` = not there but in another candidate table of the chain
     (COCONUT, ChEBI-LMSD, PubChemLite meta keys, the engine-1 pool); `none` = in no source. Answers in no source score 0
     in every arm, so the draw is pubchem : other_db : none = 0.7 : 0.2 : 0.1 of n; a short stratum is filled from
     pubchem (recorded). One RandomState(seed) permutes each stratum's sorted keys, strata in STRATA order.
  4. collision energy: the source has none, and the chain turns a missing one into NaN in engine 2's FPNet input
     (frozen parse_ce(None) -> nan). It is inferred per spectrum by a gradient-boosting classifier fitted on train's
     enveda-180 [M+H]+ / [M+NH4]+ spectra (the same library and instrument; classes 20, 40, 60 and the merged 20,40,60,
     the four the competition's Enveda spectra carry), from spectrum shape features and their rank within the
     structure-adduct group; held-out accuracy is recorded in VAL_SET.json. base_peak_intensity stays null, as in
     train for every library without it (the chain does not read it).
  5. test spectra: per molecule the first max_spec eligible spectra, [M+H]+ before [M+NH4]+, then file order.
Outputs in <out>/valext: ext_test.parquet (the competition's columns and arrow types), ext_sample_submission.csv (25 x
'CCO'; both installed in the kernel as test.parquet / sample_submission.csv),
val_labels.csv (molecule_id, smiles, answer_key, source='e180_ext', val_class, inchikey14, n_spectra, in_pubchem_tier,
in_other_db), train_keys.parquet (byte copy of data/r0/xlib/train_keys.parquet: normalized_smiles -> metric key of
every train structure, for the kernel's no-train-key assertion, r0/val_ext_install.py) and VAL_SET.json (configuration,
counts, checks, source provenance, sha256 of every file).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

R0 = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(R0)
REPO = os.path.dirname(os.path.dirname(SOL))
if SOL not in sys.path:
    sys.path.insert(0, SOL)

from r0 import val_set as S  # noqa: E402

DATASET = 'ilkeryasin8/casmi26-r0-valext'
FOLDER = 'valext'
SOURCE = 'e180_ext'
SOURCE_DATASET = 'aryanawasthiteykik/casmi26-e180-not-in-train'
SOURCE_DIR = os.path.join(REPO, 'data', 'external', 'aryanawasthiteykik__casmi26-e180-not-in-train-2026-11-16')
ADDUCTS = ('[M+H]+', '[M+NH4]+')
ADDUCT_MASS = {'[M+H]+': 1.007276, '[M+NH4]+': 18.033823}      # proton / NH4+ (electron mass removed, as the source)
MAX_PPM = 10.0
STRATA = (('pubchem', 0.7), ('other_db', 0.2), ('none', 0.1))
CE_CLASSES = ('20', '40', '60', '20,40,60')
CE_LIB = 'enveda-180'
CE_STRUCTURES = 12000           # train structures sampled for the CE classifier; the last quarter is held out
TEST_COLS = S.TEST_COLS
LABEL_COLS = ['molecule_id', 'smiles', 'answer_key', 'source', 'val_class', 'inchikey14', 'n_spectra',
              'in_pubchem_tier', 'in_other_db']
# the test and sample files carry an ext_ prefix: the chain (and the guard's #c-test / #c-sample-submission rules) finds
# the competition folder as the shortest **/test.parquet under /kaggle/input, and a mounted valext/test.parquet would win
SHIPPED = ('ext_test.parquet', 'ext_sample_submission.csv', 'val_labels.csv', 'train_keys.parquet')
CE_FEATURES = ('n', 'logn', 'prec', 'wmean', 'hi', 'lo', 'entropy', 'n1', 'medrel')
CE_GROUP_FEATURES = ('n', 'wmean', 'prec', 'entropy', 'n1')


def test_schema():
    """Arrow schema of the competition's test.parquet (fields and types; read from data/raw/test.parquet)."""
    import pyarrow as pa
    s, d = pa.large_string(), pa.list_(pa.float64())
    return pa.schema([('molecule_id', s), ('spectrum_id', s), ('ms2_mzs', d), ('ms2_normalized_intensities', d),
                      ('base_peak_intensity', pa.float64()), ('adduct', s), ('ionization_mode', s),
                      ('instrument_type', s), ('precursor_mz', pa.float64()), ('collision_energy_orig', s),
                      ('collision_energy_ev', d), ('collision_energy_orig_units', s)])


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def stratum_counts(n):
    """Molecules per stratum: round(n * share) for all but the last, the rest for the last."""
    out, left = [], n
    for i, (_, share) in enumerate(STRATA):
        k = left if i == len(STRATA) - 1 else int(round(n * share))
        out.append(k)
        left -= k
    return out


def stratum_of(in_pubchem, in_other):
    return 'pubchem' if in_pubchem else ('other_db' if in_other else 'none')


def structures(src, key_fn, train_keys, train_ik14=frozenset()):
    """(frame of kept structures: inchikey14, smiles, answer_key; drop counts). src has ik14 and smiles in file order."""
    import pandas as pd
    first = src.drop_duplicates('ik14')[['ik14', 'smiles']].reset_index(drop=True)
    keys = {s: key_fn(s) for s in sorted(set(src.smiles))}
    per = src.groupby('ik14', sort=False).smiles.agg(lambda v: sorted({keys[x] for x in v}, key=str))
    first['answer_key'] = first.smiles.map(keys)
    drop = dict(structures=int(len(first)), no_key=0, smiles_disagree=0, key_in_train=0, ik14_in_train=0)
    ok = []
    for ik, smi, k in zip(first.ik14, first.smiles, first.answer_key):
        if k is None:
            drop['no_key'] += 1
        elif len(per[ik]) > 1:
            drop['smiles_disagree'] += 1
        elif k in train_keys:
            drop['key_in_train'] += 1
        elif ik in train_ik14:
            drop['ik14_in_train'] += 1
        else:
            ok.append((ik, smi, k))
    out = pd.DataFrame(ok, columns=['inchikey14', 'smiles', 'answer_key'])
    if out.answer_key.duplicated().any():     # two source ik14 with one metric key: keep the first in file order
        drop['key_twin'] = int(out.answer_key.duplicated().sum())
        out = out[~out.answer_key.duplicated()].reset_index(drop=True)
    drop['kept'] = int(len(out))
    return out, drop


def eligible(src, mass_of):
    """Boolean mask of source spectra that may become test spectra (mass_of: inchikey14 -> neutral monoisotopic mass)."""
    import numpy as np
    m = src.ik14.map(mass_of).astype(float) + src.adduct.map(ADDUCT_MASS).astype(float)
    ppm = (src.precursor_mz.astype(float) - m) / src.precursor_mz.astype(float) * 1e6
    return ((src['mode'] == 'positive') & src.adduct.isin(ADDUCTS) & np.isfinite(ppm) & (ppm.abs() <= MAX_PPM)).to_numpy()


def draw(strata, n, seed):
    """[(answer_key, val_class)] and the record of the draw; strata: {answer_key: val_class}."""
    import numpy as np
    rng = np.random.RandomState(seed)
    order = {}
    for name, _ in STRATA:
        keys = sorted(k for k, c in strata.items() if c == name)
        order[name] = [keys[i] for i in rng.permutation(len(keys))]
    want = dict(zip([s for s, _ in STRATA], stratum_counts(n)))
    picked, rec = [], dict(wanted=dict(want), available={s: len(order[s]) for s in order}, drawn={}, filled_from_pubchem=0)
    short = 0
    for name, _ in STRATA:
        take = order[name][:want[name]]
        short += want[name] - len(take)
        picked += [(k, name) for k in take]
    if short:
        extra = order['pubchem'][want['pubchem']:want['pubchem'] + short]
        if len(extra) < short:
            raise ValueError(f'{len(picked) + len(extra)} structures available, {n} requested')
        picked += [(k, 'pubchem') for k in extra]
        rec['filled_from_pubchem'] = short
    rec['drawn'] = {s: sum(c == s for _, c in picked) for s, _ in STRATA}
    return picked, rec


def spectrum_features(mzs, its, pmz):
    """Shape features of one spectrum (CE_FEATURES): peaks, precursor intensity, intensity-weighted m/z / precursor, ..."""
    import numpy as np
    mz, it = np.asarray(mzs, float), np.asarray(its, float)
    s = it.sum() or 1.0
    near = np.abs(mz - pmz) < 0.02
    rel = mz / pmz
    p = it / s
    return [len(mz), float(np.log1p(len(mz))), float(it[near].max()) if near.any() else 0.0, float((rel * it).sum() / s),
            float(it[rel > 0.5].sum() / s), float(it[rel < 0.3].sum() / s), float(-(p * np.log(p + 1e-12)).sum()),
            float((it > 0.01).sum()), float(np.median(rel)) if len(rel) else 0.0]


def ce_frame(mzs, its, pmz, groups):
    """Feature frame: CE_FEATURES plus, per CE_GROUP_FEATURES, the rank (pct) and the ratio to the maximum within the
    spectrum's group (structure, adduct) and the group size."""
    import numpy as np
    import pandas as pd
    F = pd.DataFrame([spectrum_features(a, b, c) for a, b, c in zip(mzs, its, pmz)], columns=list(CE_FEATURES))
    g = pd.Series(list(groups)).astype(str).to_numpy()
    for c in CE_GROUP_FEATURES:
        v = F[c]
        F[c + '_rank'] = v.groupby(g).rank(pct=True).to_numpy()
        mx = v.groupby(g).transform('max').replace(0, 1.0)
        F[c + '_ratio'] = (v / mx).to_numpy()
    F['group_size'] = pd.Series(g).groupby(g).transform('size').to_numpy().astype(float)
    return F.astype(np.float64)


def fit_ce_model(train_path, seed=0, n_structures=CE_STRUCTURES):
    """(classifier, report): HistGradientBoosting on train's CE_LIB [M+H]+ / [M+NH4]+ spectra with a CE in CE_CLASSES,
    n_structures structures drawn with RandomState(seed); fitted on the first three quarters, accuracy on the rest."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from sklearn.ensemble import HistGradientBoostingClassifier
    t = pq.read_table(train_path, columns=['inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities',
                                           'collision_energy_orig'],
                      filters=[('ingest_lib', '==', CE_LIB), ('adduct', 'in', list(ADDUCTS))]).to_pandas()
    keys = sorted(t.inchikey14.unique())
    keys = [keys[i] for i in np.random.RandomState(seed).permutation(len(keys))[:n_structures]]
    fit_keys = set(keys[:len(keys) * 3 // 4])
    t = t[t.inchikey14.isin(set(keys))].reset_index(drop=True)
    X = ce_frame(t.ms2_mzs, t.ms2_normalized_intensities, t.precursor_mz, t.inchikey14 + '|' + t.adduct)
    keep = t.collision_energy_orig.isin(CE_CLASSES).to_numpy()     # groups keep their full context for the features
    y = t.collision_energy_orig.to_numpy()
    tr = keep & t.inchikey14.isin(fit_keys).to_numpy()
    te = keep & ~t.inchikey14.isin(fit_keys).to_numpy()
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X[tr], y[tr])
    p = clf.predict(X[te])
    conf = pd.crosstab(pd.Series(y[te], name='true'), pd.Series(p, name='pred'))
    report = dict(train_library=CE_LIB, adducts=list(ADDUCTS), classes=list(CE_CLASSES), structures=len(keys),
                  fit_spectra=int(tr.sum()), heldout_spectra=int(te.sum()),
                  heldout_accuracy=round(float((p == y[te]).mean()), 4),
                  confusion={str(a): {str(b): int(conf.loc[a, b]) for b in conf.columns} for a in conf.index},
                  model='sklearn HistGradientBoostingClassifier(max_iter=300, random_state=0)', seed=seed)
    return clf, report


def ce_columns(label):
    """(collision_energy_orig, collision_energy_ev, collision_energy_orig_units) of a class label, as the competition
    writes them for the Enveda spectra ('20,40,60' -> [20.0, 40.0, 60.0], eV)."""
    return label, [float(x) for x in label.split(',')], 'eV'


def pick_spectra(src, ok, picked, max_spec):
    """Row positions of the test spectra: per drawn structure the first max_spec eligible rows, ADDUCTS order, then
    file order. src rows are in file order (row position = file order)."""
    import numpy as np
    rank = {a: i for i, a in enumerate(ADDUCTS)}
    by = {}
    for i in np.where(ok)[0]:
        by.setdefault(src.ik14.iat[i], []).append((rank[src.adduct.iat[i]], int(i)))
    out = {}
    for ik in picked:
        rows = sorted(by.get(ik, []))[:max_spec]
        if not rows:
            raise ValueError(f'structure {ik} has no eligible spectrum')
        out[ik] = [i for _, i in rows]
    return out


def build_ext_set(src, out_dir, n, seed, max_spec, key_fn, mass_of, train_keys, pubchem_keys, other_keys, ce_fn,
                  train_keys_file, train_ik14=frozenset(), provenance=None):
    """Write the set into out_dir (see the module docstring) and return the VAL_SET.json record.

    src: source frame in file order (ik14, smiles, adduct, mode, precursor_mz, mzs, intensities); key_fn: smiles ->
    metric key or None; mass_of: smiles -> neutral monoisotopic mass; train_keys: set of every train metric key;
    pubchem_keys / other_keys: sets of keys (metric keys or InChIKey14) of the PubChem tier / the other candidate
    tables; ce_fn(frame of the eligible spectra, groups) -> CE class labels; train_keys_file: the file shipped as
    train_keys.parquet."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    src = src.reset_index(drop=True)
    st, dropped = structures(src, key_fn, train_keys, train_ik14)
    assert not set(st.answer_key) & set(train_keys), 'a kept structure has a train key'
    mass = {ik: mass_of(s) for ik, s in zip(st.inchikey14, st.smiles)}
    src = src[src.ik14.isin(set(st.inchikey14))].reset_index(drop=True)
    ok = eligible(src, mass)
    st = st[st.inchikey14.isin(set(src.ik14[ok]))].reset_index(drop=True)
    st['in_pubchem_tier'] = [k in pubchem_keys or ik in pubchem_keys for k, ik in zip(st.answer_key, st.inchikey14)]
    st['in_other_db'] = [k in other_keys or ik in other_keys for k, ik in zip(st.answer_key, st.inchikey14)]
    st['val_class'] = [stratum_of(a, b) for a, b in zip(st.in_pubchem_tier, st.in_other_db)]
    picked, drec = draw(dict(zip(st.answer_key, st.val_class)), n, seed)
    ik_of = dict(zip(st.answer_key, st.inchikey14))
    rows = pick_spectra(src, ok, [ik_of[k] for k, _ in picked], max_spec)
    # CE: inferred on every eligible spectrum of a drawn structure (its group context), then the picked rows taken
    elig = np.where(ok & src.ik14.isin(set(rows)).to_numpy())[0]
    labels = dict(zip(elig.tolist(), ce_fn(src.iloc[elig], (src.ik14.iloc[elig] + '|' + src.adduct.iloc[elig]).tolist())))
    mids = S._molecule_ids(['ext:' + k for k, _ in picked])
    mid_of = {ik_of[k]: mids['ext:' + k] for k, _ in picked}
    recs = []
    for k, _ in picked:
        ik = ik_of[k]
        for i in rows[ik]:
            r = src.iloc[i]
            orig, ev, units = ce_columns(labels[i])
            recs.append(dict(molecule_id=mid_of[ik], ms2_mzs=[float(x) for x in r.mzs],
                             ms2_normalized_intensities=[float(x) for x in r.intensities], base_peak_intensity=None,
                             adduct=r.adduct, ionization_mode='positive', instrument_type='timsTOF',
                             precursor_mz=float(r.precursor_mz), collision_energy_orig=orig, collision_energy_ev=ev,
                             collision_energy_orig_units=units, _ord=len(recs)))
    q = pd.DataFrame(recs).sort_values(['molecule_id', '_ord'], kind='stable').reset_index(drop=True)
    q['spectrum_id'] = ['s_' + hashlib.md5(f'ext:{seed}:{m}:{i}'.encode()).hexdigest()[:8] for i, m in enumerate(q.molecule_id)]
    assert q.spectrum_id.is_unique, 'spectrum id collision'
    os.makedirs(out_dir, exist_ok=True)
    table = pa.Table.from_pydict({c: q[c].tolist() for c in TEST_COLS}, schema=test_schema())
    pq.write_table(table, os.path.join(out_dir, 'ext_test.parquet'))
    ids = sorted(mids.values())
    pd.DataFrame({'molecule_id': ids, 'smiles': ';'.join(['CCO'] * 25)}).to_csv(os.path.join(out_dir, 'ext_sample_submission.csv'),
                                                                               index=False)
    cls = dict(picked)
    by = st.set_index('answer_key')
    nspec = q.groupby('molecule_id').size()
    lab = pd.DataFrame([dict(molecule_id=mids['ext:' + k], smiles=by.smiles[k], answer_key=k, source=SOURCE, val_class=cls[k],
                             inchikey14=by.inchikey14[k], n_spectra=int(nspec[mids['ext:' + k]]),
                             in_pubchem_tier=bool(by.in_pubchem_tier[k]), in_other_db=bool(by.in_other_db[k]))
                        for k, _ in picked]).sort_values('molecule_id').reset_index(drop=True)
    lab[LABEL_COLS].to_csv(os.path.join(out_dir, 'val_labels.csv'), index=False)
    if os.path.abspath(train_keys_file) != os.path.abspath(os.path.join(out_dir, 'train_keys.parquet')):
        shutil.copyfile(train_keys_file, os.path.join(out_dir, 'train_keys.parquet'))
    assert not set(lab.answer_key) & set(train_keys)
    rec = dict(design='ext: Enveda-180 structures whose metric key is no train key; positive [M+H]+ / [M+NH4]+; strata '
                      'pubchem : other_db : none = 0.7 : 0.2 : 0.1 (short strata filled from pubchem); train unchanged',
               n=n, seed=seed, max_spec=max_spec, source=SOURCE, adducts=list(ADDUCTS), max_ppm=MAX_PPM,
               molecules=int(len(lab)), spectra=int(len(q)), spectra_null_collision_energy=0,
               molecules_without_mh=int(len(set(lab.molecule_id) - set(q.molecule_id[q.adduct == '[M+H]+']))),
               adduct_counts={a: int(c) for a, c in q.adduct.value_counts().sort_index().items()},
               collision_energy_counts={a: int(c) for a, c in q.collision_energy_orig.value_counts().sort_index().items()},
               structures=dropped, eligible_structures=int(len(st)),
               eligible_strata={s: int((st.val_class == s).sum()) for s, _ in STRATA},
               draw=drec, groups={s: int((lab.val_class == s).sum()) for s, _ in STRATA},
               answer_keys_in_train=0, train_keys_checked=len(train_keys),
               ids={s: sorted(lab.molecule_id[lab.val_class == s]) for s, _ in STRATA},
               fill={'base_peak_intensity': 'null (the source has none; train leaves it null for every library without '
                                            'it; the chain does not read it)',
                     'collision_energy': 'inferred class (20, 40, 60 or 20,40,60 eV) per spectrum, see ce_inference',
                     'instrument_type': 'timsTOF', 'ionization_mode': 'positive',
                     'precursor_mz': 'as the source (one electron mass subtracted, the competition convention)'},
               provenance=provenance or {},
               files={f: sha256(os.path.join(out_dir, f)) for f in SHIPPED})
    with open(os.path.join(out_dir, 'VAL_SET.json'), 'w') as f:
        json.dump(rec, f, indent=1, sort_keys=False)
        f.write('\n')
    return rec


def _pc_hits(path, queries, chunk=10_000_000):
    """The subset of `queries` (InChIKey14 strings) present in the S14 array at `path` (the PubChem tier's pc_ik14)."""
    import numpy as np
    a = np.load(path, mmap_mode='r')
    q = np.array(sorted(queries), dtype='S14')
    hit = set()
    for i in range(0, len(a), chunk):
        c = np.asarray(a[i:i + chunk])
        hit |= set(c[np.isin(c, q)].tolist())
    return {h.decode() for h in hit}


def git_head():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=SOL, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_clean():
    try:
        out = subprocess.run(['git', 'status', '--porcelain', '--', 'solutions'], cwd=REPO, capture_output=True, text=True,
                             check=True).stdout
        return out.strip() == ''
    except (OSError, subprocess.CalledProcessError):
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    d = lambda *p: os.path.join(REPO, *p)
    ap.add_argument('--n', type=int, required=True, help='molecules (multiple of 10 keeps the strata exact)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-spec', type=int, default=4)
    ap.add_argument('--out', default=d('data', 'r0', 'upload', 'casmi26-r0-valext'))
    ap.add_argument('--source', default=os.path.join(SOURCE_DIR, 'e180_not_in_train.parquet'))
    ap.add_argument('--train', default=d('data', 'raw', 'train.parquet'))
    ap.add_argument('--train-keys', default=d('data', 'r0', 'xlib', 'train_keys.parquet'))
    ap.add_argument('--pc-ik14', default=d('data', 'external', 'dmitriigluzdov__casmi26-pubchem-popularity-prior', 'pc_ik14.npy'))
    ap.add_argument('--coconut', default=d('data', 'r0', 'coconut-casmi26-candidates', 'coco_meta.pkl'))
    ap.add_argument('--bio', default=d('data', 'r0', 'casmi-chebi-lmsd-structures', 'bio_meta.pkl'))
    ap.add_argument('--pubchemlite', default=d('data', 'r0', 'casmi26-pubchemlite-cc0-candidate-fingerprints', 'pubchemlite_meta.pkl'))
    ap.add_argument('--pool', default=d('data', 'input', 'datasets', 'ahmedberatozer', 'casmi26-v2-pool', 'pool_meta.parquet'))
    a = ap.parse_args(argv)
    import pickle
    import pandas as pd
    import pyarrow.parquet as pq
    import rdkit
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    sys.path.insert(0, os.path.join(SOL, 'tools'))
    from metric import ik14
    if rdkit.__version__ != '2026.03.3':
        raise SystemExit(f'RDKit {rdkit.__version__}: the metric pins 2026.03.3')
    t0 = time.time()
    src = pd.read_parquet(a.source)
    tk = pd.read_parquet(a.train_keys, columns=['normalized_smiles', 'key'])
    train_smiles = set(pq.read_table(a.train, columns=['normalized_smiles']).column(0).unique().to_pylist())
    unkeyed = train_smiles - set(tk.normalized_smiles)
    if unkeyed:
        raise SystemExit(f'{len(unkeyed)} train normalized_smiles have no key in {a.train_keys}')
    train_keys = set(tk.key[tk.normalized_smiles.isin(train_smiles)])
    train_ik14 = set(pq.read_table(a.train, columns=['inchikey14']).column(0).unique().to_pylist())
    keys_all = {s: ik14(s) for s in sorted(set(src.smiles))}
    print(f'source {len(src)} spectra, {src.ik14.nunique()} structures; train {len(train_smiles)} smiles, '
          f'{len(train_keys)} keys; {sum(k in train_keys for k in keys_all.values())} source smiles keyed into train', flush=True)
    queries = set(src.ik14) | {k for k in keys_all.values() if k}
    pc = _pc_hits(a.pc_ik14, queries)
    other, other_n = set(), {}
    for name, p in (('coconut', a.coconut), ('chebi_lmsd', a.bio), ('pubchemlite', a.pubchemlite)):
        ks = {str(x) for x in pickle.load(open(p, 'rb'))['keys']}
        other_n[name] = len(ks & queries)
        other |= ks
    pool = set(pd.read_parquet(a.pool, columns=['key']).key)
    other_n['pool'] = len(pool & queries)
    other |= pool
    print(f'PubChem tier hits {len(pc)}; other tables {other_n} ({time.time() - t0:.0f} s)', flush=True)
    model, ce_report = fit_ce_model(a.train, seed=0)
    print(f'CE classifier: held-out accuracy {ce_report["heldout_accuracy"]} on {ce_report["heldout_spectra"]} spectra', flush=True)
    ce_seen = {}

    def ce_fn(frame, groups):
        X = ce_frame(frame.mzs, frame.intensities, frame.precursor_mz, groups)
        p = model.predict(X).tolist()
        g4 = pd.Series(p).groupby(pd.Series(groups)).agg(lambda v: (len(v), sorted(v)))
        full = [v for v in g4 if v[0] == 4]
        ce_seen.update(groups_of_4=len(full), groups_of_4_with_the_four_classes=sum(v[1] == sorted(CE_CLASSES) for v in full),
                       predicted={c: p.count(c) for c in CE_CLASSES})
        return p

    def mass_of(s):
        return ExactMolWt(Chem.MolFromSmiles(s))
    files = {f: sha256(os.path.join(SOURCE_DIR, f)) for f in sorted(os.listdir(SOURCE_DIR)) if not f.startswith('.')}
    card = json.load(open(os.path.join(SOURCE_DIR, 'dataset-metadata.json')))['info']
    report = json.load(open(os.path.join(SOURCE_DIR, 'report.json')))
    prov = dict(dataset=SOURCE_DATASET, downloaded='2026-11-16', local_dir=os.path.relpath(SOURCE_DIR, REPO),
                kaggle_dataset_id=card.get('datasetId'), file_sha256=files,
                licence=[x.get('name') for x in card.get('licenses') or []],
                sources=card.get('userSpecifiedSources'), report_json=report,
                citation='Krettler C.A. et al., Enveda-180, Zenodo (2026), doi:10.5281/zenodo.20436851',
                pubchem_tier_keys=dict(file=os.path.relpath(a.pc_ik14, REPO), rule='answer metric key or source ik14 in pc_ik14 '
                                       '(InChIKey14 per row of the 105,875,489-row PubChem tier, aligned with '
                                       'ahmedberatozer/casmi26-pubchem-tier)', hits_any_source_structure=len(pc)),
                other_tables={k: os.path.relpath(v, REPO) for k, v in (('coconut', a.coconut), ('chebi_lmsd', a.bio),
                                                                       ('pubchemlite', a.pubchemlite), ('pool', a.pool))},
                other_table_hits=other_n,
                train_keys=dict(file=os.path.relpath(a.train_keys, REPO), sha256=sha256(a.train_keys),
                                train_smiles=len(train_smiles), train_keys=len(train_keys)),
                ce_inference=ce_report, rdkit=rdkit.__version__)
    out = os.path.join(a.out, FOLDER)
    rec = build_ext_set(src, out, a.n, a.seed, a.max_spec, keys_all.get, mass_of, train_keys, pc, other, ce_fn, a.train_keys,
                        train_ik14=train_ik14, provenance=prov)
    rec['provenance']['ce_inference']['source_check'] = ce_seen
    with open(os.path.join(out, 'VAL_SET.json'), 'w') as f:
        json.dump(rec, f, indent=1)
        f.write('\n')
    files = {}
    for dirpath, _, names in os.walk(out):
        for nm in sorted(names):
            p = os.path.join(dirpath, nm)
            files[os.path.relpath(p, a.out)] = dict(sha256=sha256(p), bytes=os.path.getsize(p))
    build = dict(dataset=DATASET, built_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), git_commit=git_head(),
                 git_clean=git_clean(), script='solutions/fusion-v4n/r0/val_set_ext.py',
                 command=['python', 'solutions/fusion-v4n/r0/val_set_ext.py'] + list(argv if argv is not None else sys.argv[1:]),
                 n=a.n, seed=a.seed, max_spec=a.max_spec, seconds=round(time.time() - t0, 1),
                 val_set_sha256=files[f'{FOLDER}/VAL_SET.json']['sha256'], files=files)
    with open(os.path.join(a.out, 'BUILD.json'), 'w') as f:
        json.dump(build, f, indent=1)
        f.write('\n')
    meta = dict(title='casmi26-r0-valext', id=DATASET, licenses=[{'name': 'CC-BY-4.0'}], isPrivate=True,
                subtitle='R0 unseen-structure validation set from Enveda-180; see BUILD.json')
    with open(os.path.join(a.out, 'dataset-metadata.json'), 'w') as f:
        json.dump(meta, f, indent=1)
        f.write('\n')
    print(json.dumps({k: rec[k] for k in ('molecules', 'spectra', 'adduct_counts', 'collision_energy_counts', 'structures',
                                          'eligible_strata', 'draw', 'groups', 'molecules_without_mh')}, indent=1))
    print(f'wrote {a.out} ({time.time() - t0:.0f} s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
