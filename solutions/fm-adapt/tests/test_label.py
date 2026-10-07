"""tools/label.py step planning / output validation and the msp_shim bit packing, on synthetic files only."""
import importlib.util
import os
import sys

import label
import numpy as np
import pytest


def _touch(path, content='x'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(content)


@pytest.fixture
def done_dataset(tmp_path):
    """Dataset dir with every input and output present and a stamp recorded for every step."""
    d = str(tmp_path)
    for rel in (label.LABELS, label.SPEC_FILES, label.SUBFORM, label.MAGMA, label.INTEN):
        _touch(os.path.join(d, rel))
    recorded = {s: {'stamp': label.step_stamp(s, d)} for s in label.STEPS}
    return d, recorded


def _bump(path, content):
    _touch(path, content)
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))


def test_plan_skips_completed_steps(done_dataset):
    d, recorded = done_dataset
    assert label.plan_steps(d, recorded, {}) == []
    assert label.plan_steps(d, recorded, {}, force=True) == list(label.STEPS)


def test_plan_reruns_on_changed_input_and_downstream(done_dataset):
    d, recorded = done_dataset
    _bump(os.path.join(d, label.SPEC_FILES), 'new spectra')
    assert label.plan_steps(d, recorded, {}) == ['subform', 'magma', 'inten']


def test_plan_reruns_only_changed_output_step(done_dataset):
    d, recorded = done_dataset
    _bump(os.path.join(d, label.INTEN), 'partial write')
    assert label.plan_steps(d, recorded, {}) == ['inten']


def test_plan_reruns_invalid_or_unrecorded_steps(done_dataset):
    d, recorded = done_dataset
    assert label.plan_steps(d, recorded, {'magma': ['no trees']}) == ['magma', 'inten']
    del recorded['subform']
    assert label.plan_steps(d, recorded, {}) == ['subform', 'inten']


def test_plan_reruns_when_params_change(done_dataset):
    d, recorded = done_dataset
    recorded['magma']['stamp']['params'] = dict(recorded['magma']['stamp']['params'], max_peaks=20)
    assert label.plan_steps(d, recorded, {}) == ['magma', 'inten']


def test_plan_reruns_missing_output_even_with_stamp(done_dataset):
    d, recorded = done_dataset
    os.remove(os.path.join(d, label.SUBFORM))
    assert label.plan_steps(d, recorded, {}) == ['subform', 'inten']


def test_parse_entry_key():
    assert label.parse_entry_key('r12_collision 40.json') == ('r12', '40')
    assert label.parse_entry_key('r_7_collision nan') == ('r_7', 'nan')
    assert label.parse_entry_key('r12.ms') is None


def test_parse_magma_log():
    lines = ['MAGMa augmentation:  10%|#', 'Error with generating fragments for spec r1 (smiles=C): ValueError: x',
             'Skipping spec r2: no usable peaks after processing the spectrum',
             'Skipping spec r9: no SMILES found in labels (not in labels.tsv)']
    assert label.parse_magma_log(lines) == {'r1': 'fragmentation error',
                                            'r2': 'no peaks after ms-pred spectrum processing',
                                            'r9': 'spec not in labels.tsv'}


def test_report_subform_counts_drops_and_flags_foreign_specs():
    specs = {'r1', 'r2', 'r3'}
    inv = {'subform': {'keys': ['r1_collision 40.json', 'r2_collision 20.json'], 'empty': ['r2_collision 20.json']}}
    rep = label.report_subform(inv, specs)
    assert (rep['n_in'], rep['n_out'], rep['problems']) == (3, 1, [])
    assert rep['dropped'] == {'no peaks after ms-pred spectrum processing': 1,
                              'empty table after top-50 / 0.001 intensity filter': 1}
    inv['subform']['keys'].append('r4_collision 40.json')
    assert label.report_subform(inv, specs)['problems'] == ['1 specs not in labels.tsv']
    assert label.report_subform({'subform': {'error': 'OSError'}}, specs)['problems'] == ['unreadable: OSError']
    assert label.report_subform({}, specs)['problems'] == ['missing output']


def test_report_magma_attributes_missing_trees():
    specs = {'r1', 'r2', 'r3', 'r4'}
    inv = {'spec_files': ['r1', 'r2', 'r3', 'r4'], 'magma': {'trees': {'r1': ['40']}}}
    rep = label.report_magma(inv, specs, {'r2': 'fragmentation error'})
    assert (rep['n_in'], rep['n_out'], rep['n_entries'], rep['problems']) == (4, 1, 1, [])
    assert rep['dropped'] == {'fragmentation error': 1, label.MAGMA_UNMATCHED: 2}
    inv['magma']['trees']['r5'] = ['40']
    assert label.report_magma(inv, specs, {})['problems'] == ['1 trees for specs not in labels.tsv']
    assert label.report_magma({'magma': {'trees': {}}, 'spec_files': []}, specs, {})['problems'] == ['no trees']


def test_report_inten_attributes_drops_and_rejects_orphans():
    inv = {
        'subform': {'keys': ['r1_collision 40.json', 'r2_collision 40.json', 'r3_collision 40.json'],
                    'empty': ['r2_collision 40.json']},
        'magma': {'trees': {'r1': ['40'], 'r2': ['40'], 'r3': ['40'], 'r4': ['40']}},
        'inten': {'keys': ['r1_collision 40'], 'sample_problems': []},
    }
    rep = label.report_inten(inv)
    assert (rep['n_in'], rep['n_out'], rep['problems']) == (4, 1, [])
    assert rep['dropped'] == {'empty subformula table': 1, 'no subformula entry': 1, 'tree without fragments': 1}
    inv['inten']['keys'].append('r9_collision 40')
    inv['inten']['sample_problems'] = [('r1_collision 40', 'raw_spec empty or not [mz, intensity] pairs')]
    assert label.report_inten(inv)['problems'] == [
        '1 entries without a MAGMa tree', 'sample r1_collision 40: raw_spec empty or not [mz, intensity] pairs']


def test_check_tree_json():
    tree = {'root_canonical_smiles': 'CCO', 'adduct': '[M+H]+', 'collision_energy': 40.0,
            'frags': {'0': {'frag': 7}}, 'raw_spec': [[47.05, 1.0]]}
    assert label.check_tree_json(tree) is None
    assert label.check_tree_json(dict(tree, frags={})) == 'frags empty or without integer bitsets'
    assert label.check_tree_json(dict(tree, collision_energy='40')) == 'collision_energy missing or not a number'
    assert label.check_tree_json({k: v for k, v in tree.items() if k != 'raw_spec'}) == 'raw_spec missing or not list'


@pytest.fixture
def shim():
    spec = importlib.util.spec_from_file_location('msp_shim_sitecustomize', os.path.join(label.SHIM, 'sitecustomize.py'))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    before = list(sys.meta_path)
    spec.loader.exec_module(mod)
    yield mod
    sys.meta_path[:] = before


def test_shim_packs_least_significant_bit_first(shim):
    x = np.zeros((1, 10), dtype=bool)
    x[0, [0, 3, 8]] = True
    packed = shim.encode_bin_to_uint8(x)
    assert packed.dtype == np.uint8 and packed.tolist() == [[0b1001, 0b1]]
    rng = np.random.default_rng(0)
    bits = rng.random((4, 13)) < 0.5
    assert (shim.decode_bin_from_uint8(shim.encode_bin_to_uint8(bits), 13) == bits).all()

