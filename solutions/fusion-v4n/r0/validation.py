"""Full-size validation mode of the R0 builder (build_r0.py --validation mix): the chain's scoring-rerun path on held-out
train molecules, inside the same notebook a submission would run.

A validation build is the preset's build (same manifest, same patches, guard active) plus:
  1. outer cell after the session cell (base cell 2): r0/val_set.py builds the set from the mounted train.parquet into
     /kaggle/working/val_comp (n molecules: 5/8 Enveda NP panel, 3/8 enveda-180; even draw positions purged, odd kept),
     then COMP -> that folder, IS_RERUN / RUN_PIPELINE = True, SHOW = False, SAMPLE_IDS from its sample file. It refuses
     to run on a scoring rerun or on any test but the visible one, so a validation notebook cannot be submitted.
  2. frozen cell 30 (the commit / rerun switch, read in the decoded payload): before its smoke branch, COMP -> the
     validation folder, IS_RERUN = True, E004_PREFLIGHT['input_ids'] = the validation ids (cells 50 and 54 compare the
     processed ids with them; runtime_input_path stays the competition mount, which frozen cell 28 asserts and cell 54
     hashes). The builder re-encodes the payload and re-pins FROZEN_SHA256. Frozen cell 28 runs before the switch, so
     its assert on the competition path is untouched.
  3. two one-line timing cells before the fragment check (base 12) and before the MIDX final layer (base 15); the second
     also keeps submission.csv as submission_pre_midx.csv (the pre-MIDX list).
  4. last cell: r0/val_dump.py (stage table, fallback counts, MRR@25 per class on the metric key, one archive), which
     removes submission.csv and every other file but val_dump.tar.gz and val_summary.json.
Default kernel slug: the preset's slug + '-val'; an explicit --slug must end in '-val'.

--val-pool-purge (default off: builds without it are byte-identical to those before it existed). The 'purged' answers
are made to behave like a hidden answer that is in PubChem but not in train, so that only the PubChem channel can list
them. They are already absent from every library (train copy). In addition (POOL_PURGE_PATCHES, r0/val_pool_purge.py):
  frozen 30   emulated keys (pool key, InChIKey14, metric key under RDKit 2026.03.3 of every purged answer) written to
              /kaggle/working/val_emu_keys.json and $R0_VAL_EMU_KEYS
  frozen 32   engine-2 lists lose rows with an emulated key (its COCONUT / ChEBI-LMSD / PubChemLite tables may hold them;
              its train structures come from the purged copy already)
  frozen 34   PubChem channel: the worker's pool exclusion (`_W['pool_keys']`, pool = train U COCONUT) loses the
              emulated keys, so their tier rows become listable; the runner's best_pool_fz (the `rel` of the slot
              choice and of the promotion gate) ignores pool rows with an emulated key
  frozen 39   engine-1 lists skip pool candidates (pid >= 0) with an emulated key; generated rows stay
  outer 15    MIDX layer: emulated keys get no pool_popularity entry (a PubChem-only answer has no pool row)
Not closable: the networks that trained on these structures (engine-1 FPNets and the channel's FPNet A+B, the engine-2
nets and rows, the neural scorer, ICEBERG / GLACIER), and per-window features computed before a row was dropped.
Default slug with it: <slug>-pc-val.

Read against the code (decoded notebooks scratch/r0/diag0445/nb/{midx,r0a}/): every read of the test, train and sample
files goes through COMP (frozen 30-54, outer 2, 11, 12, 14: parallax apply(ROOT, COMP)); eng_runner and the PubChem
runner get the paths as arguments; IS_RERUN switches the smoke subset (frozen 30), N1_BUDGET, the forced commit
exercises of cell 41, the smoke-only asserts of cells 50 / 54, and in the outer notebook only SHOW and the fallback assert.

--validation ext (2026-11-16): the same build (frozen cell-30 switch, timing cells, dump cell) on structures that are NOT
in train.parquet, so that no network of the chain, public or ours, has seen the answers. The set is built locally by
r0/val_set_ext.py and shipped as the private dataset EXT_DATASET (valext/: ext_test.parquet, ext_sample_submission.csv
(prefixed so that no competition-file lookup can take them), val_labels.csv with the strata pubchem / other_db / none
as val_class, train_keys.parquet, VAL_SET.json; BUILD.json at the root), which is attached and listed in the guard's manifest (ext_manifest: one '#v-' artifact per file, sha256 and
size from BUILD.json) only in ext builds. The set cell (id r0-val-ext-set, at the place of mix's r0-val-set) pastes
r0/val_ext_install.py: it checks the shipped files' sha256, copies them into VAL_DIR, links the competition's own
train.parquet there unchanged (nothing purged), and asserts that no answer key is the metric key of any train
normalized_smiles (keys from the shipped train_keys.parquet; RDKit is not installed yet at that cell). The dump cell
additionally recomputes the answer keys with the kernel's RDKit (val_ext_check.json in the archive). --val-pool-purge
is refused with ext. Default slug: the preset's slug + '-ext-val'; an explicit --slug must end in '-ext-val'.
"""
import os

R0 = os.path.dirname(os.path.abspath(__file__))
MODES = ('mix', 'ext')
VAL_DIR = '/kaggle/working/val_comp'
SLUG_SUFFIX = '-val'
EXT_SLUG = '-ext'             # default slug of an ext build: casmi26-<preset><variants>-ext-val
EXT_DATASET = 'ilkeryasin8/casmi26-r0-valext'
EXT_FOLDER = 'valext'
EXT_FILES = ('ext_test.parquet', 'ext_sample_submission.csv', 'val_labels.csv', 'train_keys.parquet', 'VAL_SET.json')
EXT_BUILD_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(R0))), 'data', 'r0', 'upload',
                             'casmi26-r0-valext')
SESSION_CELL = 2            # base outer cell that sets COMP, IS_RERUN, SAMPLE_IDS
PARALLAX_CELL = 12          # base outer cell: fragment check (Spectral Parallax)
MIDX_CELL = 15              # base outer cell: MIDX final layer (variant M + documentation prior + dedup)
FROZEN_SWITCH_ANCHOR = 'SMOKE_N = 12\nif not IS_RERUN:\n'
VISIBLE_SIGNATURE = '654e030e4173780e945252b4a5adf70b'


def _module(name):
    return open(os.path.join(R0, name), encoding='utf-8').read().rstrip('\n')


POOL_PURGE_PATCHES = [
    ('frozen:32', "    ENG = json.load(open('/kaggle/working/eng_lists.json'))\n",
     "    ENG = json.load(open('/kaggle/working/eng_lists.json'))\n"
     "    os.replace('/kaggle/working/eng_lists.json', '/kaggle/working/eng_lists_unfiltered.json')\n"
     "    ENG = {m: r0_val_drop_eng(v) for m, v in ENG.items()}   # R0 validation --val-pool-purge\n"
     "    json.dump(ENG, open('/kaggle/working/eng_lists.json', 'w'))   # the dump scores the lists the chain uses\n"
     "    print('R0 VALIDATION POOL PURGE | engine 2', json.dumps(R0_VAL_EMU_STATS), flush=True)\n",
     'validation pool purge: emulated answers dropped from the engine-2 lists'),
    ('frozen:34', "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)",
     "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH + R0_VAL_PC_PATCH)",
     'validation pool purge: the PubChem channel may list emulated answers (pool exclusion without them)'),
    ('frozen:34', "open('/kaggle/working/pc_runner.py', 'w').write(RUNNER)",
     "open('/kaggle/working/pc_runner.py', 'w').write(r0_val_runner(RUNNER))",
     'validation pool purge: best_pool_fz ignores pool rows of emulated answers'),
    ('frozen:39', "if k in seen: continue",
     "if k in seen or r0_val_skip_pool(C.pid[i], k): continue",
     'validation pool purge: engine-1 pool candidates of emulated answers skipped'),
    ('outer:15', "    pop_map, spec_map, np_map = _load_pop_prior(ROOT, INPUT)\n",
     "    pop_map, spec_map, np_map = _load_pop_prior(ROOT, INPUT)\n"
     "    for _k in json.load(open(ROOT / 'val_emu_keys.json')):   # R0 validation --val-pool-purge: no pool row\n"
     "        pop_map.pop(_k, None); spec_map.pop(_k, None); np_map.pop(_k, None)\n",
     'validation pool purge: emulated answers get no pool_popularity entry in the MIDX layer'),
]
POOL_PURGE_SLUG = '-pc'     # default slug casmi26-<preset><variants>-pc-val


def frozen_patch(pool_purge=False):
    """(scope, anchor, replacement, why) of the frozen cell 30 switch; with pool_purge also the helpers of
    r0/val_pool_purge.py and their setup (after the switch, so COMP is the validation folder)."""
    repl = ("SMOKE_N = 12\n"
            "# R0 validation build (solutions/fusion-v4n/r0/build_r0.py --validation): the outer notebook built a held-out\n"
            "# validation set from train.parquet; this run takes the scoring-rerun path on it. Not a submission.\n"
            f"VAL_COMP = {VAL_DIR!r}\n"
            "assert not os.getenv('KAGGLE_IS_COMPETITION_RERUN'), 'R0 validation notebook: never a submission'\n"
            "assert os.path.isfile(os.path.join(VAL_COMP, 'VAL_SET.json')), 'R0 validation: the outer cell did not build the set'\n"
            "COMP = VAL_COMP\n"
            "IS_RERUN = True\n"
            "E004_PREFLIGHT['input_ids'] = sorted(set(pd.read_parquet(os.path.join(COMP, 'test.parquet'), "
            "columns=['molecule_id']).molecule_id.astype(str)))\n"
            "assert set(pd.read_csv(os.path.join(COMP, 'sample_submission.csv'), dtype=str).molecule_id) == "
            "set(E004_PREFLIGHT['input_ids'])\n"
            "print('R0 VALIDATION | COMP', COMP, '| molecules', len(E004_PREFLIGHT['input_ids']), flush=True)\n"
            + (f"# R0 validation --val-pool-purge (solutions/fusion-v4n/r0/val_pool_purge.py)\n"
               f"{_module('val_pool_purge.py')}\n"
               f"print('R0 VALIDATION POOL PURGE |', json.dumps(r0_val_setup(COMP)), flush=True)\n" if pool_purge else '')
            + "if not IS_RERUN:\n")
    return ('frozen:30', FROZEN_SWITCH_ANCHOR, repl,
            'validation: frozen commit/rerun switch -> rerun path on the validation set, E004 ids = validation ids'
            + ('; purged answers emulate PubChem-only answers' if pool_purge else ''))


def set_cell(n, seed, max_spec):
    return (f"# R0 validation set (generated by solutions/fusion-v4n/r0/build_r0.py --validation; NOT a submission notebook)\n"
            f"{_module('val_set.py')}\n\n\n"
            f"import glob\n"
            f"assert not os.getenv('KAGGLE_IS_COMPETITION_RERUN'), 'R0 validation notebook: it must never be submitted'\n"
            f"assert TEST_SIGNATURE == {VISIBLE_SIGNATURE!r}, 'R0 validation notebook: runs only as a saved commit on the visible test'\n"
            f"VAL_DIR = {VAL_DIR!r}\n"
            f"VAL_T = {{'notebook_t0': NB_T0}}\n"
            f"_vt = time.time()\n"
            f"_pool = sorted(glob.glob(str(INPUT / '**/pool_meta.parquet'), recursive=True), key=len)\n"
            f"VAL_INFO = build_val_set(str(COMP / 'train.parquet'), os.path.join(os.path.dirname(_pool[0]), 'train_structs.parquet'),\n"
            f"                         VAL_DIR, n={int(n)}, seed={int(seed)}, max_spec={int(max_spec)})\n"
            f"VAL_T['set_seconds'] = round(time.time() - _vt, 1)\n"
            f"COMP = Path(VAL_DIR)\n"
            f"IS_RERUN, RUN_PIPELINE, SHOW = True, True, False\n"
            f"SAMPLE_IDS = pd.read_csv(COMP / 'sample_submission.csv', dtype=str).molecule_id.tolist()\n"
            f"MODE = 'Validation (scoring-rerun path on held-out train molecules)'\n"
            f"print('R0 VALIDATION SET', json.dumps({{k: v for k, v in VAL_INFO.items() if k != 'ids'}}), flush=True)\n")


def ext_set_cell(n, seed, max_spec):
    """Outer set cell of an ext build: install the shipped unseen-structure set (r0/val_ext_install.py)."""
    return (f"# R0 validation set, ext (generated by solutions/fusion-v4n/r0/build_r0.py --validation ext; NOT a submission notebook)\n"
            f"{_module('val_ext_install.py')}\n\n\n"
            f"import glob\n"
            f"assert not os.getenv('KAGGLE_IS_COMPETITION_RERUN'), 'R0 validation notebook: it must never be submitted'\n"
            f"assert TEST_SIGNATURE == {VISIBLE_SIGNATURE!r}, 'R0 validation notebook: runs only as a saved commit on the visible test'\n"
            f"VAL_DIR = {VAL_DIR!r}\n"
            f"VAL_T = {{'notebook_t0': NB_T0}}\n"
            f"_vt = time.time()\n"
            f"_ext = sorted(glob.glob(str(INPUT / '**/{EXT_DATASET.split('/')[1]}/{EXT_FOLDER}/VAL_SET.json'), recursive=True), key=len)\n"
            f"assert _ext, 'R0 validation ext: dataset {EXT_DATASET} is not mounted'\n"
            f"VAL_INFO = install_ext_set(os.path.dirname(_ext[0]), str(COMP), VAL_DIR, n={int(n)}, seed={int(seed)}, "
            f"max_spec={int(max_spec)})\n"
            f"VAL_T['set_seconds'] = round(time.time() - _vt, 1)\n"
            f"COMP = Path(VAL_DIR)\n"
            f"IS_RERUN, RUN_PIPELINE, SHOW = True, True, False\n"
            f"SAMPLE_IDS = pd.read_csv(COMP / 'sample_submission.csv', dtype=str).molecule_id.tolist()\n"
            f"MODE = 'Validation (scoring-rerun path on Enveda-180 structures absent from train)'\n"
            f"print('R0 VALIDATION SET', json.dumps(VAL_INFO), flush=True)\n")


def timing_cell(key, keep_pre_midx=False):
    line = f"VAL_T[{key!r}] = time.time()   # R0 validation timing\n"
    if keep_pre_midx:
        line += "shutil.copyfile(ROOT / 'submission.csv', ROOT / 'submission_pre_midx.csv')   # the pre-MIDX list\n"
    return line


def dump_cell(kernel, record, ext=False):
    state_keys = ('STAGES', 'STAGE_MARKS', 'FROZEN_STAGE', 'VAL_T', 'PIPELINE_DONE', 'NEURAL_OK', 'OUTSIDERS_OK',
                  'CONSENSUS_OK', 'SUBMITTED', 'PARALLAX_DIAGNOSTICS', 'MERGE_REPORT', 'NB_T0')
    return (f"# R0 validation dump (generated by solutions/fusion-v4n/r0/build_r0.py --validation)\n"
            f"{_module('val_dump.py')}\n\n\n"
            f"VAL_T['dump_start'] = time.time()\n"
            f"_vstate = {{k: globals().get(k) for k in {state_keys!r}}}\n"
            f"_vstate.update(KERNEL={kernel!r}, VAL_BUILD={record!r})\n"
            + (EXT_DUMP_CHECK if ext else '') +
            f"try:\n"
            f"    VAL_SUMMARY = val_dump(str(ROOT), str(COMP), _vstate)\n"
            f"except Exception:\n"
            f"    for _n in BULKY:\n"
            f"        shutil.rmtree(ROOT / _n, ignore_errors=True)\n"
            f"    for _p in (COMP / 'train.parquet', ROOT / 'submission.csv'):\n"
            f"        if _p.exists():\n"
            f"            _p.unlink()\n"
            f"    raise\n"
            f"print(compact(VAL_SUMMARY))\n")


def inserts(kernel, n, seed, max_spec, record, mode='mix'):
    """[(after base outer cell index or None for the end, cell id, source, why)]."""
    if mode == 'ext':
        first = (SESSION_CELL, 'r0-val-ext-set', ext_set_cell(n, seed, max_spec),
                 f'unseen-structure validation set ({n} molecules, seed {seed}, max {max_spec} spectra) installed from '
                 f'{EXT_DATASET}, train unchanged; COMP, IS_RERUN, SAMPLE_IDS switched to it')
    else:
        first = (SESSION_CELL, 'r0-val-set', set_cell(n, seed, max_spec),
                 f'validation set ({n} molecules, seed {seed}, max {max_spec} spectra) built in the kernel; COMP, IS_RERUN, '
                 f'SAMPLE_IDS switched to it')
    return [first,
            (PARALLAX_CELL - 1, 'r0-val-t-parallax', timing_cell('parallax_start'), 'validation timing'),
            (MIDX_CELL - 1, 'r0-val-pre-midx', timing_cell('midx_start', keep_pre_midx=True),
             'validation timing; submission_pre_midx.csv kept'),
            (None, 'r0-val-dump', dump_cell(kernel, record, ext=mode == 'ext'),
             'validation dump: val_dump.tar.gz + val_summary.json, submission.csv removed')]


# ext dump cell: the answer keys again under the kernel's RDKit (the set was keyed locally with the same version);
# written into /kaggle/working so that the archive carries it; never stops the dump
EXT_DUMP_CHECK = (
    "try:   # R0 validation ext: answer keys under the kernel's RDKit\n"
    "    _ek = pd.read_csv(COMP / 'val_labels.csv', dtype=str)\n"
    "    _ekk = [metric_key(s) for s in _ek.smiles]\n"
    "    VAL_EXT_CHECK = dict(answers=len(_ek), keys_equal=sum(a == b for a, b in zip(_ekk, _ek.answer_key)),\n"
    "                         differ=[m for m, a, b in zip(_ek.molecule_id, _ekk, _ek.answer_key) if a != b][:20])\n"
    "except Exception as _exc:\n"
    "    VAL_EXT_CHECK = dict(error=repr(_exc)[:300])\n"
    "(ROOT / 'val_ext_check.json').write_text(json.dumps(VAL_EXT_CHECK))\n"
    "print('R0 VALIDATION EXT | answer keys under the kernel RDKit', json.dumps(VAL_EXT_CHECK), flush=True)\n")


def load_ext_build(build_dir=None):
    """BUILD.json of the local valext dataset folder, after checking every file's sha256 and size against it."""
    import hashlib
    import json
    d = build_dir or EXT_BUILD_DIR
    b = json.load(open(os.path.join(d, 'BUILD.json'), encoding='utf-8'))
    if b.get('dataset') != EXT_DATASET:
        raise ValueError(f'{d}/BUILD.json is for {b.get("dataset")!r}, not {EXT_DATASET}')
    for rel, f in b['files'].items():
        p = os.path.join(d, rel)
        h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
        if h != f['sha256'] or os.path.getsize(p) != f['bytes']:
            raise ValueError(f'{p} differs from its BUILD.json entry')
    missing = [f for f in EXT_FILES if f'{EXT_FOLDER}/{f}' not in b['files']]
    if missing:
        raise ValueError(f'{d}/BUILD.json lacks {missing}')
    return b


def ext_manifest(m, build):
    """The manifest of an ext build: the valext dataset (attached) and one pinned '#v-' artifact per shipped file, so
    that the strict guard admits the mount and checks every file's sha256."""
    import copy
    m = copy.deepcopy(m)
    if any(d['id'] == EXT_DATASET for d in m['datasets']):
        raise ValueError(f'{EXT_DATASET} is already in the manifest')
    m['datasets'].append(dict(id=EXT_DATASET, why='ours: unseen-structure validation set (r0/val_set_ext.py); '
                                                  'attached only in --validation ext builds', planned=False,
                              frozen_inventory=False))
    prov = build.get('source') or 'aryanawasthiteykik/casmi26-e180-not-in-train (Enveda-180, Zenodo 20436851 + 21346580)'
    for f in EXT_FILES:
        e = build['files'][f'{EXT_FOLDER}/{f}']
        m['artifacts'].append(dict(
            id='#v-valext-' + f.replace('_', '-').replace('.', '-'), dataset=EXT_DATASET, path=f'{EXT_FOLDER}/{f}',
            sha256=e['sha256'], size=e['bytes'], status='pinned', origin='ours',
            producer=dict(script=build.get('script', 'solutions/fusion-v4n/r0/val_set_ext.py'), commit=build['git_commit'],
                          command=' '.join(build['command'])),
            inputs=[dict(name=prov, version='2026-11-13', sha256=None)],
            licence='CC BY 4.0 (Enveda-180, Krettler et al., Zenodo 20436851); train_keys.parquet: derived from the '
                    'competition train.parquet',
            evidence='solutions/fusion-v4n/EXPERIMENTS.md, 2026-11-16: "Unseen-structure validation (ext)"; '
                     'r0/val_set_ext.py, r0/val_ext_install.py',
            resolves=[dict(pattern=f'{EXT_DATASET.split("/")[1]}/{EXT_FOLDER}/{f}', rule='shortest')],
            role='check'))
    return m
