"""Kernel side of the unseen-structure validation set (build_r0.py --validation ext): install the shipped set as the validation competition folder and assert that no answer is a train structure.

build_r0.py pastes this file into the outer set cell of ext builds; it also imports locally (tests). Standard library
plus pandas and pyarrow, which the Kaggle image has before any wheel is installed (RDKit is not there yet, so the
train keys come with the set: valext/train_keys.parquet, normalized_smiles -> metric key, built with RDKit 2026.03.3).

install_ext_set(src_dir, comp_dir, out_dir, n, seed, max_spec):
  - checks the sha256 of every shipped file against valext/VAL_SET.json and the set's n / seed / max_spec against
    the build's;
  - copies ext_test.parquet, ext_sample_submission.csv (as test.parquet, sample_submission.csv), val_labels.csv and
    VAL_SET.json into out_dir and links the
    competition's own train.parquet there unchanged (a symlink; a copy where links fail): nothing is purged;
  - keys every distinct normalized_smiles of that train.parquet through train_keys.parquet (all must be keyed, else
    the train differs from the one the set was checked against) and asserts that no val_labels answer_key is among
    those keys, and that test, sample and labels hold the same molecule ids.
Returns a record for the notebook log.
"""
import hashlib
import json
import os
import shutil
import time

# shipped name -> name in the validation folder (ext_ prefix: a mounted test.parquet would be taken for the competition's)
EXT_COPIED = {'ext_test.parquet': 'test.parquet', 'ext_sample_submission.csv': 'sample_submission.csv',
              'val_labels.csv': 'val_labels.csv', 'VAL_SET.json': 'VAL_SET.json'}


def _ext_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def install_ext_set(src_dir, comp_dir, out_dir, n, seed, max_spec):
    import pandas as pd
    import pyarrow.parquet as pq
    t0 = time.time()
    rec = json.load(open(os.path.join(src_dir, 'VAL_SET.json')))
    for name, want in rec['files'].items():
        got = _ext_sha256(os.path.join(src_dir, name))
        assert got == want, f'R0 validation ext: {name} has sha256 {got}, VAL_SET.json says {want}'
    assert (rec['n'], rec['seed'], rec['max_spec']) == (n, seed, max_spec), \
        f"R0 validation ext: the shipped set is n={rec['n']} seed={rec['seed']} max_spec={rec['max_spec']}, the build says {n}/{seed}/{max_spec}"
    os.makedirs(out_dir, exist_ok=True)
    for name, dst_name in EXT_COPIED.items():
        shutil.copyfile(os.path.join(src_dir, name), os.path.join(out_dir, dst_name))
    train, dst = os.path.join(comp_dir, 'train.parquet'), os.path.join(out_dir, 'train.parquet')
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.symlink(train, dst)
        how = 'symlink'
    except OSError:
        shutil.copyfile(train, dst)
        how = 'copy'
    tk = pd.read_parquet(os.path.join(src_dir, 'train_keys.parquet'), columns=['normalized_smiles', 'key'])
    key_of = dict(zip(tk.normalized_smiles, tk.key))
    smiles = pq.read_table(train, columns=['normalized_smiles']).column(0).unique().to_pylist()
    unkeyed = [s for s in smiles if s not in key_of]
    assert not unkeyed, f'R0 validation ext: {len(unkeyed)} train smiles are not in train_keys.parquet, e.g. {unkeyed[:3]}'
    train_keys = {key_of[s] for s in smiles}
    lab = pd.read_csv(os.path.join(out_dir, 'val_labels.csv'), dtype=str)
    hit = sorted(set(lab.answer_key) & train_keys)
    assert not hit, f'R0 validation ext: {len(hit)} answer keys are train keys, e.g. {hit[:3]}'
    ids = set(lab.molecule_id)
    assert set(pd.read_csv(os.path.join(out_dir, 'sample_submission.csv'), dtype=str).molecule_id) == ids
    assert set(pd.read_parquet(os.path.join(out_dir, 'test.parquet'), columns=['molecule_id']).molecule_id) == ids
    return dict(mode='ext', n=rec['n'], seed=rec['seed'], max_spec=rec['max_spec'], molecules=len(ids),
                spectra=rec['spectra'], groups=rec['groups'], train=how, train_smiles=len(smiles),
                train_keys=len(train_keys), answer_keys_in_train=0, seconds=round(time.time() - t0, 1))
