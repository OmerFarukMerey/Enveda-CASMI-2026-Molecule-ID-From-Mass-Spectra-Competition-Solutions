"""Label an ms-pred dataset for GLACIER training: subformula tables, MAGMa fragment trees, trees with intensities.

Steps (arguments as in ms-pred data_scripts/dag/run_magma.sh and run_scripts/glacier/add_inten.sh at the pin):
  subform  data_scripts/forms/01_assign_subformulae.py --use-all          -> subformulae/no_subform.hdf5
  magma    src/ms_pred/magma/run_magma.py --max-peaks 50 --ppm-diff 20    -> magma_outputs/magma_tree.hdf5
  inten    data_scripts/dag/add_dag_intens.py --magma-output              -> magma_outputs/magma_tree_with_inten.hdf5
Each step is a subprocess of the ms-pred CPU env python (tools/msp_env.md) with tools/msp_shim on PYTHONPATH, cwd the
ms-pred checkout, stdout/stderr in <dataset>/labels_logs/<step>.log. A step is skipped when its stamp in
<dataset>/labels.manifest.json (params + size/mtime of its inputs and output) matches and its output validates;
re-running a step invalidates the steps that read its output. Output inventories are read by this same file run under
the ms-pred python (`--inventory`, needs h5py), so the driver itself only needs the standard library.

Usage: label.py [--dataset-dir DIR] [--workers N] [--force] [--mspred-python PY]
       label.py --inventory DIR   (internal; prints the output inventory of DIR as JSON)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

import paths
from fmadapt.constants import MSPRED_COMMIT

SHIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'msp_shim')
MANIFEST = 'labels.manifest.json'
LOG_DIR = 'labels_logs'
LABELS = 'labels.tsv'
SPEC_FILES = 'spec_files.hdf5'
SUBFORM = 'subformulae/no_subform.hdf5'
MAGMA = 'magma_outputs/magma_tree.hdf5'
INTEN = 'magma_outputs/magma_tree_with_inten.hdf5'
PREDSPEC_MANIFEST_GROUP = '__predspec_manifest__'  # ms-pred common/misc_utils.py _MANIFEST_GROUP
INTEN_SAMPLE = 200  # trees whose JSON is checked for the keys GLACIER's featurize_tree reads

# Step order, inputs and outputs (dataset-relative) and the fixed ms-pred arguments of the GLACIER MSG pipeline.
STEPS = ('subform', 'magma', 'inten')
STEP_IO = {
    'subform': ((LABELS, SPEC_FILES), SUBFORM),
    'magma': ((LABELS, SPEC_FILES), MAGMA),
    'inten': ((SUBFORM, MAGMA), INTEN),
}
STEP_PARAMS = {
    'subform': {'script': 'data_scripts/forms/01_assign_subformulae.py', 'use_all': True,
                'output_dir_name': 'no_subform.hdf5', 'mass_diff_type': 'ppm', 'mass_diff_thresh': 10.0,
                'inten_thresh': 0.001, 'max_formulae': 50, 'collision_source': 'raw'},
    'magma': {'script': 'src/ms_pred/magma/run_magma.py', 'max_peaks': 50, 'ppm_diff': 20},
    'inten': {'script': 'data_scripts/dag/add_dag_intens.py', 'magma_output': True},
}

ENTRY_KEY = re.compile(r'^(?P<spec>.+)_collision (?P<ce>\S+?)(?:\.json)?$')
MAGMA_LOG_REASONS = (
    ('fragmentation error', re.compile(r'^Error with generating fragments for spec (\S+) ')),
    ('no peaks after ms-pred spectrum processing', re.compile(r'^Skipping spec (\S+): no usable peaks')),
    ('spec not in labels.tsv', re.compile(r'^Skipping spec (\S+): no SMILES found')),
)
MAGMA_UNMATCHED = 'no peak within ppm of a fragment'


# ---------------------------------------------------------------- commands and stamps


def step_command(step, dataset_dir, python, workers):
    """argv of one ms-pred step on dataset_dir (absolute paths; run with cwd = the ms-pred checkout)."""
    d = os.path.abspath(dataset_dir)
    p = STEP_PARAMS[step]
    if step == 'subform':
        return [python, p['script'], '--data-dir', d, '--labels-file', os.path.join(d, LABELS), '--use-all',
                '--output-dir-name', p['output_dir_name'], '--mass-diff-type', p['mass_diff_type'],
                '--mass-diff-thresh', str(p['mass_diff_thresh']), '--inten-thresh', str(p['inten_thresh']),
                '--max-formulae', str(p['max_formulae']), '--collision-source', p['collision_source'],
                '--num-workers', str(workers)]
    if step == 'magma':
        return [python, p['script'], '--spectra-dir', os.path.join(d, SPEC_FILES),
                '--output-dir', os.path.join(d, os.path.dirname(MAGMA)), '--spec-labels', os.path.join(d, LABELS),
                '--max-peaks', str(p['max_peaks']), '--ppm-diff', str(p['ppm_diff']), '--workers', str(workers)]
    if step == 'inten':
        return [python, p['script'], '--pred-dag-path', os.path.join(d, MAGMA),
                '--true-dag-path', os.path.join(d, SUBFORM), '--out-dag-path', os.path.join(d, INTEN),
                '--num-workers', str(workers), '--magma-output']
    raise ValueError(f'unknown step {step!r}')


def file_fingerprint(path):
    """[size, mtime_ns] of a file, or None if it does not exist."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return [st.st_size, st.st_mtime_ns]


def step_stamp(step, dataset_dir):
    """What a completed step depends on: its params and the fingerprints of its inputs and output."""
    inputs, output = STEP_IO[step]
    return {
        'params': STEP_PARAMS[step],
        'mspred_commit': MSPRED_COMMIT,
        'inputs': {rel: file_fingerprint(os.path.join(dataset_dir, rel)) for rel in inputs},
        'output': file_fingerprint(os.path.join(dataset_dir, output)),
    }


def stamp_matches(previous, current):
    """A recorded stamp still describes the files on disk (all inputs and the output exist and are unchanged)."""
    if not previous or current['output'] is None or any(v is None for v in current['inputs'].values()):
        return False
    return previous == current


def plan_steps(dataset_dir, recorded, problems_by_step, force=False):
    """Steps to run, in order: forced, stale stamp, invalid output, or downstream of a step that runs."""
    to_run = []
    for step in STEPS:
        inputs, _ = STEP_IO[step]
        upstream = any(STEP_IO[s][1] in inputs for s in to_run)
        fresh = stamp_matches(recorded.get(step, {}).get('stamp'), step_stamp(step, dataset_dir))
        if force or upstream or not fresh or problems_by_step.get(step):
            to_run.append(step)
    return to_run


# ---------------------------------------------------------------- validation and drop accounting (pure)


def parse_entry_key(key):
    """(spec, ce) of an ms-pred entry key `<spec>_collision <ce>[.json]`, or None."""
    m = ENTRY_KEY.match(key)
    return (m.group('spec'), m.group('ce')) if m else None


def parse_magma_log(lines):
    """{spec: reason} for the spectra run_magma.py reported as skipped."""
    reasons = {}
    for line in lines:
        for reason, pattern in MAGMA_LOG_REASONS:
            m = pattern.match(line.strip())
            if m:
                reasons[m.group(1)] = reason
                break
    return reasons


def _count(values):
    out = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def report_subform(inv, label_specs):
    """Counts, drops and validation problems of subformulae/no_subform.hdf5."""
    sub = inv.get('subform')
    if sub is None:
        return {'problems': ['missing output']}
    if 'error' in sub:
        return {'problems': [f'unreadable: {sub["error"]}']}
    parsed = [parse_entry_key(k) for k in sub['keys']]
    problems = []
    if not sub['keys']:
        problems.append('no entries')
    if any(p is None for p in parsed):
        problems.append(f'{sum(p is None for p in parsed)} keys not `<spec>_collision <ce>.json`')
    specs = {p[0] for p in parsed if p}
    extra = specs - label_specs
    if extra:
        problems.append(f'{len(extra)} specs not in labels.tsv')
    empty = {parse_entry_key(k)[0] for k in sub['empty'] if parse_entry_key(k)}
    with_table = {p[0] for p in parsed if p and p[0] not in empty}
    dropped = {}
    if label_specs - specs:
        dropped['no peaks after ms-pred spectrum processing'] = len(label_specs - specs)
    if empty:
        dropped['empty table after top-50 / 0.001 intensity filter'] = len(empty)
    return {'n_in': len(label_specs), 'n_entries': len(sub['keys']), 'n_out': len(with_table & label_specs),
            'dropped': dropped, 'problems': problems}


def report_magma(inv, label_specs, log_reasons):
    """Counts, drops (by run_magma.py's log messages) and validation problems of magma_tree.hdf5."""
    mag = inv.get('magma')
    if mag is None:
        return {'problems': ['missing output']}
    if 'error' in mag:
        return {'problems': [f'unreadable: {mag["error"]}']}
    trees = mag['trees']
    problems = []
    if not trees:
        problems.append('no trees')
    extra = set(trees) - label_specs
    if extra:
        problems.append(f'{len(extra)} trees for specs not in labels.tsv')
    if any(not ces for ces in trees.values()):
        problems.append('trees without a collision entry')
    spec_files = inv.get('spec_files')
    if not isinstance(spec_files, list):
        problems.append('spec_files.hdf5 missing or unreadable')
    in_specs = set(spec_files) if isinstance(spec_files, list) else set()
    missing = (in_specs & label_specs) - set(trees)
    dropped = _count(log_reasons.get(s, MAGMA_UNMATCHED) for s in missing)
    return {'n_in': len(in_specs & label_specs), 'n_out': len(set(trees) & label_specs),
            'n_entries': sum(len(c) for c in trees.values()), 'dropped': dropped, 'problems': problems}


def report_inten(inv):
    """Counts, drops and validation problems of magma_tree_with_inten.hdf5 (the file GLACIER training reads)."""
    out = inv.get('inten')
    if out is None:
        return {'problems': ['missing output']}
    if 'error' in out:
        return {'problems': [f'unreadable: {out["error"]}']}
    mag = inv.get('magma') or {}
    sub = inv.get('subform') or {}
    if 'error' in mag or 'error' in sub:
        return {'problems': ['inputs unreadable']}
    tree_entries = {(s, ce) for s, ces in (mag.get('trees') or {}).items() for ce in ces}
    sub_entries = {parse_entry_key(k) for k in sub.get('keys', ())}
    sub_empty = {parse_entry_key(k) for k in sub.get('empty', ())}
    parsed = [parse_entry_key(k) for k in out['keys']]
    problems = []
    if not out['keys']:
        problems.append('no entries')
    if any(p is None for p in parsed):
        problems.append(f'{sum(p is None for p in parsed)} keys not `<spec>_collision <ce>`')
    got = {p for p in parsed if p}
    if got - tree_entries:
        problems.append(f'{len(got - tree_entries)} entries without a MAGMa tree')
    problems += [f'sample {k}: {msg}' for k, msg in out.get('sample_problems', ())]
    missing = tree_entries - got
    dropped = _count(
        'no subformula entry' if e not in sub_entries else
        'empty subformula table' if e in sub_empty else 'tree without fragments'
        for e in missing)
    return {'n_in': len(tree_entries), 'n_out': len(got & tree_entries), 'n_specs_out': len({e[0] for e in got}),
            'dropped': dropped, 'problems': problems}


def reports(inv, label_specs, log_reasons):
    return {'subform': report_subform(inv, label_specs),
            'magma': report_magma(inv, label_specs, log_reasons),
            'inten': report_inten(inv)}


def check_tree_json(tree):
    """Problem string if a magma_tree_with_inten JSON lacks what glacier/dataset.py featurize_tree reads, else None."""
    for key, kind in (('root_canonical_smiles', str), ('adduct', str), ('frags', dict), ('raw_spec', list)):
        if not isinstance(tree.get(key), kind):
            return f'{key} missing or not {kind.__name__}'
    if not isinstance(tree.get('collision_energy'), (int, float)):
        return 'collision_energy missing or not a number'
    if not tree['frags'] or not all(isinstance(f.get('frag'), int) for f in tree['frags'].values()):
        return 'frags empty or without integer bitsets'
    if not tree['raw_spec'] or not all(len(p) == 2 for p in tree['raw_spec']):
        return 'raw_spec empty or not [mz, intensity] pairs'
    return None


# ---------------------------------------------------------------- inventory (runs under the ms-pred python)


def inventory(dataset_dir):
    """Names and entry structure of the dataset's HDF5 files; None per missing file, {'error'} per unreadable one."""
    import h5py  # present in the ms-pred env this function runs in

    def opened(rel, fn):
        path = os.path.join(dataset_dir, rel)
        if not os.path.exists(path):
            return None
        try:
            with h5py.File(path, 'r') as f:
                return fn(f)
        except (OSError, KeyError, ValueError) as e:  # partial / corrupt file from an interrupted run
            return {'error': f'{type(e).__name__}: {e}'}

    def read_str(f, key):
        return f[key][0].decode('utf-8')

    def spec_files(f):
        return sorted(k.removesuffix('.ms') for k in f)

    def subform(f):
        keys = sorted(f)
        empty = [k for k in keys if json.loads(read_str(f, k))['output_tbl'] is None]
        return {'keys': keys, 'empty': empty}

    def magma(f):
        trees = {}
        for name in f:
            if name == PREDSPEC_MANIFEST_GROUP:
                continue
            trees[name] = sorted(k.split(' ', 1)[1] for k in f[name] if k.startswith('collision '))
        return {'trees': trees}

    def inten(f):
        keys = sorted(f)
        step = max(1, len(keys) // INTEN_SAMPLE)
        sample_problems = []
        for k in keys[::step]:
            msg = check_tree_json(json.loads(read_str(f, k)))
            if msg:
                sample_problems.append((k, msg))
        return {'keys': keys, 'sample_problems': sample_problems}

    return {'spec_files': opened(SPEC_FILES, spec_files), 'subform': opened(SUBFORM, subform),
            'magma': opened(MAGMA, magma), 'inten': opened(INTEN, inten)}


# ---------------------------------------------------------------- driver


def read_label_specs(dataset_dir):
    with open(os.path.join(dataset_dir, LABELS)) as f:
        header = f.readline().rstrip('\n').split('\t')
        col = header.index('spec')
        return {line.rstrip('\n').split('\t')[col] for line in f if line.strip()}


def subprocess_env():
    """Environment of the ms-pred subprocesses: shim on PYTHONPATH, single-threaded BLAS/torch, headless matplotlib."""
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'VIRTUAL_ENV', 'PYTHONHOME')}
    env.update(PYTHONPATH=SHIM, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
    return env


def run_inventory(python, dataset_dir):
    res = subprocess.run([python, os.path.abspath(__file__), '--inventory', os.path.abspath(dataset_dir)],
                         env=subprocess_env(), capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f'inventory failed:\n{res.stderr[-4000:]}')
    return json.loads(res.stdout.splitlines()[-1])


def mspred_head(mspred_dir):
    res = subprocess.run(['git', '-C', mspred_dir, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
    return res.stdout.strip()


def run_step(step, cmd, mspred_dir, log_path):
    """Run one ms-pred step, logging to log_path; returns wall seconds; raises with the log tail on failure."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    t0 = time.time()
    with open(log_path, 'w') as log:
        log.write(' '.join(cmd) + '\n')
        log.flush()
        rc = subprocess.run(cmd, cwd=mspred_dir, env=subprocess_env(), stdout=log, stderr=subprocess.STDOUT,
                            check=False).returncode
    seconds = time.time() - t0
    if rc != 0:
        with open(log_path) as f:
            tail = f.read()[-4000:]
        raise RuntimeError(f'{step} failed (exit {rc}, {seconds:.0f}s); log {log_path}:\n{tail}')
    return seconds


def load_manifest(dataset_dir):
    path = os.path.join(dataset_dir, MANIFEST)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def write_manifest(dataset_dir, manifest):
    path = os.path.join(dataset_dir, MANIFEST)
    with open(path + '.tmp', 'w') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    os.replace(path + '.tmp', path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset-dir', default=paths.MSP_DATASET)
    ap.add_argument('--workers', type=int, default=11)
    ap.add_argument('--force', action='store_true', help='re-run every step')
    ap.add_argument('--mspred-python', default=os.path.join(paths.MSPRED, '.venv', 'bin', 'python'))
    ap.add_argument('--inventory', metavar='DIR', help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.inventory:
        print(json.dumps(inventory(args.inventory)))
        return

    d = os.path.abspath(args.dataset_dir)
    for rel in (LABELS, SPEC_FILES):
        if not os.path.exists(os.path.join(d, rel)):
            sys.exit(f'missing {os.path.join(d, rel)}')
    head = mspred_head(paths.MSPRED)
    if not head.startswith(MSPRED_COMMIT):
        sys.exit(f'ms-pred checkout {paths.MSPRED} is at {head}, expected pin {MSPRED_COMMIT}')
    label_specs = read_label_specs(d)
    previous = load_manifest(d)
    recorded = previous.get('steps', {})
    log_reasons = parse_magma_log(_read_lines(os.path.join(d, LOG_DIR, 'magma.log')))

    t_all = time.time()
    inv = run_inventory(args.mspred_python, d)
    before = reports(inv, label_specs, log_reasons)
    to_run = plan_steps(d, recorded, {s: r['problems'] for s, r in before.items()}, args.force)
    print(f'{len(label_specs)} specs in {d}; run {to_run or "nothing"}; skip {[s for s in STEPS if s not in to_run]}',
          flush=True)

    steps = {}
    for step in STEPS:
        if step not in to_run:
            steps[step] = dict(recorded[step], skipped=True)
            continue
        cmd = step_command(step, d, args.mspred_python, args.workers)
        print(f'[{step}] {" ".join(cmd[1:3])} ...', flush=True)
        log_path = os.path.join(d, LOG_DIR, f'{step}.log')
        seconds = run_step(step, cmd, paths.MSPRED, log_path)
        if step == 'magma':
            log_reasons = parse_magma_log(_read_lines(log_path))
        inv = run_inventory(args.mspred_python, d)
        rep = reports(inv, label_specs, log_reasons)[step]
        if rep['problems']:
            sys.exit(f'[{step}] output failed validation: {rep["problems"]}; log {log_path}')
        steps[step] = dict(rep, cmd=cmd, seconds=round(seconds, 1), workers=args.workers, skipped=False,
                           seconds_per_spec=round(seconds / max(1, len(label_specs)), 4),
                           stamp=step_stamp(step, d))
        print(f'[{step}] {seconds:.0f}s ({seconds / max(1, len(label_specs)) * 1000:.1f} ms/spec wall, '
              f'{args.workers} workers): in {rep["n_in"]} out {rep["n_out"]} dropped {rep["dropped"]}', flush=True)

    manifest = {
        'dataset_dir': d,
        'mspred_dir': paths.MSPRED,
        'mspred_head': head,
        'mspred_python': args.mspred_python,
        'n_label_specs': len(label_specs),
        'steps': steps,
        'outputs': {s: STEP_IO[s][1] for s in STEPS},
        'seconds_labelling': round(sum(steps[s]['seconds'] for s in STEPS), 1),
        'seconds_this_invocation': round(time.time() - t_all, 1),
    }
    write_manifest(d, manifest)
    print(f'wrote {os.path.join(d, MANIFEST)}')


def _read_lines(path):
    if not os.path.exists(path):
        return []
    with open(path, errors='replace') as f:
        return f.read().splitlines()


if __name__ == '__main__':
    main()
