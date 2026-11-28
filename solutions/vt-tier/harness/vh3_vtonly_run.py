"""Run-2 conformance gate, VT window collection, and optional FRNet scoring for D."""
from pathlib import Path
import math
from itertools import zip_longest
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SMOKE = __SMOKE__
PART = __PART__
DEVICE = __DEVICE__
SOURCE = __RUN__
TIER = __TIER__
PRIOR = __PRIOR__
SELECTION_SHA = __SELECTION_SHA__
FR_BUDGET_S = 14400 if DEVICE == 'cpu' else 7200
INPUT = Path('/kaggle/input')
ROOT = VH_OUT.parent
NB_T0 = time.time()


def load_run2():
    """Rebuild all 420 IDs deterministically before taking the smoke or a half."""
    from shutil import copyfile
    original = vh_input_file(INPUT, ('notebooks', SOURCE), 'sub_j1_h3_after.csv').parent
    train, = (p for p in INPUT.rglob('train.parquet') if 'enveda-casmi26-molecule-id-mass-spectra' in str(p).lower())
    vh_build(train.parent, VH_COMP, VH_OUT, VH_SEL)
    test = pq.read_table(VH_COMP / 'test.parquet')
    assert test.equals(pq.read_table(original / 'test.parquet')), 'rebuilt test differs from run 2'
    answers = pd.read_csv(VH_OUT / 'answers.csv', dtype=str)
    assert answers.equals(pd.read_csv(original / 'answers.csv', dtype=str)), 'rebuilt answers differ from run 2'
    saved = json.loads((original / 'vt_settings.json').read_text())
    assert saved['VH_H3_TIER'] == 'poolhit' and saved['VH_VT_FOLD0_ONLY'] and saved['VH_LP_FILE'] == VH_LP_FILE
    assert VT_RULE == saved['VT_RULE']
    assert all(v == saved['VT_CFG'][k] for k, v in VT_CFG.items())
    assert len(answers) == 420
    if SMOKE:
        subset = {'nphard': 3, 'npref0': 1, 'e180': 3, 'h3': 5}
        smoke_keys = {g['name']: set(g['keys'][:subset[g['name']]]) for g in VH_SEL['groups']}
        answers = answers[[r.inchikey14 in smoke_keys[r.group] for r in answers.itertuples()]]
        assert len(answers) == 12
    elif PART:
        rows = json.loads((original / 'vt_lists.json').read_text())
        assert set(rows) == set(answers.molecule_id)
        ids_by_window = sorted(rows, key=lambda m: (-rows[m]['n_window'], m))
        answers = answers[answers.molecule_id.isin(ids_by_window[PART - 1::2])]
        assert len(answers) == 210
    if SMOKE or PART:
        test = test.filter(pc.is_in(test['molecule_id'], value_set=pa.array(answers.molecule_id.tolist())))
        pq.write_table(test, VH_COMP / 'test.parquet')
        pq.write_table(test, VH_OUT / 'test.parquet')
        answers.to_csv(VH_OUT / 'answers.csv', index=False)
    ids = set(answers.molecule_id)
    strata = set(json.loads((original / 'vt_strat.json').read_text())) & ids
    (VH_OUT / 'vt_strat.json').write_text(json.dumps(sorted(strata)))
    for source, dest in [('sub_j1_h3_after.csv', 'tower.csv'), ('sub_k_vt.csv', 'run2_vt.csv')]:
        table = pd.read_csv(original / source, dtype=str, keep_default_na=False)
        assert table.molecule_id.is_unique and ids <= set(table.molecule_id), source
        table[table.molecule_id.isin(ids)].to_csv(VH_OUT / dest, index=False)
    copyfile(original / 'h3_audit.json', VH_OUT / 'h3_audit.json')
    return original, answers, strata


def check_v0(records, strata, original, wide):
    """Merge using the frozen stratum and record exact list mismatches plus their upstream diagnostics."""
    from vt_core import merge
    tower = pd.read_csv(VH_OUT / 'tower.csv', dtype=str, keep_default_na=False)
    reference = pd.read_csv(VH_OUT / 'run2_vt.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    assert set(tower.molecule_id) == set(records) == set(reference.index)
    merged = [';'.join(merge([s for s in r.smiles.split(';') if s][:25], records[r.molecule_id], VT_RULE))
              if r.molecule_id in strata else r.smiles for r in tower.itertuples()]
    bad = {}
    for m, val in zip(tower.molecule_id, merged, strict=True):
        ref = reference[m]
        if val != ref:
            rank = next(i for i, (a, b) in enumerate(zip_longest(ref.split(';'), val.split(';')), 1) if a != b)
            bad[m] = dict(first_differing_rank=rank, reason='wide replay list differs from run 2')
    if bad:
        saved = json.loads((original / 'vt_lists.json').read_text())
        for m, info in bad.items():
            old, new = saved[m], wide[m]
            before = old.get('pre', old)
            info.update(window_rows=[old['n_window'], new['n_window']],
                        exported_candidates=[len(before['smiles']), len(new['smiles'])],
                        top40_features=new['neural_features_40'], spectra=new['neural_spectra'],
                        finite_logits=[[sum(v is not None for v in a[:40]) for a in r.get('nz', [])] for r in (old, new)],
                        same_pre50_keys=before['keys'] == new['keys'][:50],
                        same_pre50_s=before['s'] == new['s'][:50],
                        same_post50_keys=old['keys'] == records[m]['keys'],
                        same_tower_fz=old['tower_fz'] == records[m]['tower_fz'])
            if info['same_pre50_keys']:
                info['max_abs_top40_logit_delta'] = [
                    max((abs(a - b) for a, b in zip(x[:40], y[:40]) if a is not None and b is not None), default=None)
                    for x, y in zip(old.get('nz', []), new['nz'])
                ]
            print(f'[vtonly] parity mismatch {m}: {info}', flush=True)
    tower.assign(smiles=merged).to_csv(VH_OUT / 'sub_k_vt.csv', index=False)
    print(f'[vtonly] V0 matches run 2: {len(merged) - len(bad)}/{len(merged)}', flush=True)
    return bad


def fr_score(wide, test_path):
    """Use the stack's pinned FRNet logits, bounded batches, and a separate wall-time cap."""
    import torch
    start = time.monotonic()
    deadline = start + FR_BUDGET_S
    device = DEVICE
    if device == 'cpu':
        torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    completed = errors = n_scores = 0
    try:
        ff, nets, _ = _f3_load(_f3_find_assets(INPUT), device=device)
        assert len(nets) == 1, 'expected the single pinned FRNet'
        specs = _f3_spectra(pd.read_parquet(test_path))
        for m, row in wide.items():
            scores = []
            smis = row['smiles']
            for lo in range(0, len(smis), 32):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'FRNet exceeded its {FR_BUDGET_S} s wall-time budget')
                logits, _, failed = _f3_score_list(ff, nets, specs[m], smis[lo:lo + 32], device=device)
                scores.extend(float(v) if math.isfinite(v) else None for v in logits[0])
                errors += failed
            row['fr'] = scores
            completed += 1
            n_scores += sum(v is not None for v in scores)
            if completed % 25 == 0:
                print(f'[vtonly] FRNet {completed}/{len(wide)}', flush=True)
        reason = None if n_scores else 'FRNet produced no finite logits'
    except Exception as exc:
        reason = repr(exc)
        traceback.print_exc()
    return dict(complete=completed == len(wide) and reason is None, molecules=completed, scores=n_scores,
                feature_errors=errors, seconds=time.monotonic() - start, device=device, reason=reason)


from importlib.metadata import PackageNotFoundError, version
try:
    rdkit_version = version('rdkit')
except PackageNotFoundError:
    rdkit_version = None
if rdkit_version != '2026.3.3':
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    supported = set(sys_tags())
    wheel = min(p for p in INPUT.rglob('rdkit-2026.3.3-*.whl') if supported & parse_wheel_filename(p.name)[3])
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
assert rdkit.__version__ == '2026.03.3', rdkit.__version__
RDLogger.DisableLog('rdApp.*')

original, answers, strata = load_run2()
COMP = VH_COMP
VH_VT_DIR = vh_input_file(INPUT, ('notebooks', TIER), 'vt_tfmask.npy').parent
VH_LP_PATH = vh_input_file(INPUT, ('notebooks', PRIOR), VH_LP_FILE)
report_path = vh_input_file(INPUT, ('notebooks', PRIOR), 'vt_prior_report.json')
vh_check_prior(VH_VT_DIR, VH_LP_PATH, report_path, SELECTION_SHA)
os.environ['VH_VT_FOLD0_ONLY'] = '1'
os.environ['VH_H3_KEYS'] = str(original / 'h3_keys.json')
VT_CFG['EXTRA'] = [[str(original / 'h3_tier/h3_mass.npy'), str(original / 'h3_tier/h3_lp.npy')]]
tower_path = str(VH_OUT / 'tower.csv')

tautomer = rdMolStandardize.TautomerEnumerator()
truth = {r.molecule_id: [r.smiles, Chem.MolToInchiKey(tautomer.Canonicalize(Chem.MolFromSmiles(r.smiles)))[:14]]
         for r in answers.itertuples()}
truth_path = ROOT / 'd_truth.json'
truth_path.write_text(json.dumps({r.molecule_id: truth[r.molecule_id] for r in answers.itertuples()
                                 if SMOKE or r.group == 'h3'}))
wide_start = time.monotonic()
wide_path = ROOT / 'vt_wide_raw.json'
wide_records = _vt_score(tower_path, str(wide_path), dict(K=300, NEURAL_K=300, D_TRUTHS=str(truth_path),
                                                       D_NEURAL_DEVICE=DEVICE, BUDGET_S=19200))
wide_path.unlink()
truth_path.unlink()
timing_path = Path(str(wide_path) + '.timing.json')
timing = json.loads(timing_path.read_text())
timing_path.unlink()
assert set(wide_records) == set(truth), 'wide run incomplete'
from vt_core import neural_rerank

wide, baseline = {}, {}
answers_by_id = dict(zip(answers.molecule_id, answers.group, strict=True))
for m, row in wide_records.items():
    before = row.get('pre', row)
    n = len(before['smiles'])
    weights = row.get('nw', [])
    scores = row.get('nz', [[None] * n for _ in VT_CFG['NEURAL']])
    assert len(scores) == len(VT_CFG['NEURAL']) and all(len(x) == n for x in scores), m
    assert not weights or weights == [w for _, w in VT_CFG['NEURAL']], m
    sigma = row['fz_sd'] or 1.0
    target_key = truth[m][1]
    wide[m] = {k: before[k] for k in ('smiles', 'keys', 'fz', 'prior', 's', 'pc', 'nb')}
    wide[m].update(nz=scores, nw=weights, n_window=row['n_window'],
                   neural_features_40=row['neural_features_40'], neural_spectra=row['neural_spectra'],
                   truth_window_rank=row.get('truth_window_rank'),
                   truth_window_probed=SMOKE or answers_by_id[m] == 'h3',
                   truth_shortlist_rank=before['keys'].index(target_key) + 1 if target_key in before['keys'] else None,
                   tz=[(v - row['fz_mean']) / sigma if v is not None else -50.0 for v in row['tower_fz']])
    head = {k: v[:50] for k, v in wide[m].items() if k in ('smiles', 'keys', 'fz', 'prior', 's', 'pc', 'nb')}
    base = {k: row[k] for k in ('n_window', 'fz_mean', 'fz_sd', 'tower_keys', 'tower_fz')}
    base.update(head)
    # The original neural path is skipped when fewer than two valid feature rows remain.
    if weights and row['neural_features_40'] >= 2:
        base.update(pre=head, nz=[x[:40] for x in scores], nw=weights)
        neural_rerank(base, base['nz'], weights, 40)
    baseline[m] = base
wide_seconds = time.monotonic() - wide_start
del wide_records


def export_wide():
    (VH_OUT / 'vt_d_wide.json').write_text(json.dumps(wide, separators=(',', ':'), allow_nan=False))


def export_audit():
    audit['session_seconds'] = time.time() - NB_T0
    (VH_OUT / 'vt_d_report.json').write_text(json.dumps(audit, indent=1))


export_wide()
(VH_OUT / 'vt_lists.json').write_text(json.dumps(baseline, separators=(',', ':'), allow_nan=False))
(VH_OUT / 'vt_settings.json').write_text(json.dumps(dict(VT_RULE=VT_RULE, VT_CFG=VT_CFG), indent=1))
audit = dict(source=SOURCE, part=PART, n=len(baseline), baseline_matched=None, baseline_mismatches={},
             wide_seconds=wide_seconds, wide_timing=timing, fr=None)
export_audit()
base_start = time.monotonic()
bad = check_v0(baseline, strata, original, wide)
audit.update(baseline_matched=len(baseline) - len(bad), baseline_mismatches=bad,
             baseline_seconds=time.monotonic() - base_start)
export_audit()
assert len(bad) <= 2, f'VT-only parity failed: {len(bad)} lists differ: {list(bad)}'
if bad:
    print(f'[vtonly] Excluding {list(bad)} from every D comparison: wide replay differs from run 2', flush=True)
audit['fr'] = fr_score(wide, VH_COMP / 'test.parquet')
export_wide()
export_audit()
print('[vtonly]', audit, flush=True)
