"""Dump cell of an R0 validation notebook: stage health, silent-fallback counts, MRR@25 per class, one archive.

build_r0.py --validation pastes this file as the last code cell, followed by one call of val_dump() with the notebook's
state (stage records, overlay reports, flags). It also imports locally (tests, and the local analysis reuses
`metric_key`, `answer_ranks`, `mrr_table`). Standard library plus pandas; RDKit (the metric's 2026.03.3, installed by the
notebook's stage 0) only for the metric key.

What it writes into /kaggle/working:
  val_dump.tar.gz   every list under its file name in /kaggle/working (pre-MIDX = submission_pre_midx.csv, V2
                    control, variants/, public 0466, frozen 0.465 output, frozen fusion and reference, eng_lists.json,
                    pc_lists.json, e004_candidate_inputs.json with the merge (pre-fusion) lists) except the final MIDX
                    list, stored as lists/final_midx.csv; every report / audit / log / meta file the run left;
                    val_set/ (test.parquet, val_labels.csv, VAL_SET.json, sample_submission.csv); val_ranks.csv (rank
                    of the answer in every list, per molecule); val_summary.json
  val_summary.json  the same summary, readable without unpacking
and then removes everything else in /kaggle/working (submission.csv included: a validation run leaves no file that
looks like a submission; the final lists are lists/final_midx.csv inside the archive), so the output downloads as two files.

MRR@25 uses the metric's key: RDKit MolFromSmiles, RemoveStereochemistry, TautomerEnumerator().Canonicalize,
MolToInchiKey()[:14] (frozen cell 48 canonicalize_smiles_to_ik14, the scorer's own definition since 2026-10-07).
"""
import glob
import json
import os
import re
import shutil
import tarfile
import time

ARCHIVE = 'val_dump.tar.gz'
SUMMARY = 'val_summary.json'
# top-level names under /kaggle/working that are large and carry no result (spectrum cache, wheel site, code copies)
BULKY = ('work', 'ice_site', 'numba_cache', 'v43_v4code', 'p2s_code', 'eng', 'smoke_comp', '__pycache__', 'variants_check')
MAX_FILE = 64 << 20
# list name -> (file, kind); kind csv = molecule_id,smiles; eng / pc / e004 = the JSON layouts of the frozen pipeline
LISTS = (
    ('engine2', 'eng_lists.json', 'eng'),
    ('pubchem', 'pc_lists.json', 'pc'),
    ('merge', 'e004_candidate_inputs.json', 'e004'),
    ('frozen_fusion', 'baseline_submission.csv', 'csv'),
    ('frozen_0465', 'submission_baseline0465.csv', 'csv'),
    ('public0466', 'submission_public0466.csv', 'csv'),
    ('V1', 'variants/submission_V1.csv', 'csv'),
    ('V2', 'variants/submission_V2.csv', 'csv'),
    ('CUSTOM', 'variants/submission_CUSTOM.csv', 'csv'),
    ('control_V2', 'submission_control_V2.csv', 'csv'),
    ('pre_midx', 'submission_pre_midx.csv', 'csv'),
    ('final', 'submission.csv', 'csv'),
)
LOG_PATTERNS = {
    'error_logits': re.compile(r'ERROR logits'),
    'engine1_error': re.compile(r'^ERROR m_'),
    'failed': re.compile(r'FAILED'),
    'traceback': re.compile(r'Traceback'),
    'timeout': re.compile(r'[Tt]ime ?out|TimeoutExpired|budget'),
    'fallback': re.compile(r'fallback|restored|skipped|disabled', re.I),
}

_KEYS = {}
_TAUT = None


def metric_key(smiles):
    """Tautomer-canonical InChIKey14 of `smiles` as the metric computes it, or None."""
    global _TAUT
    if smiles in _KEYS:
        return _KEYS[smiles]
    k = None
    if isinstance(smiles, str) and smiles.strip():
        try:
            from rdkit import Chem, RDLogger
            from rdkit.Chem.MolStandardize import rdMolStandardize
            RDLogger.DisableLog('rdApp.*')
            if _TAUT is None:
                _TAUT = rdMolStandardize.TautomerEnumerator()
            m = Chem.MolFromSmiles(smiles)
            if m is not None:
                Chem.RemoveStereochemistry(m)
                k = Chem.MolToInchiKey(_TAUT.Canonicalize(m))[:14] or None
        except Exception:
            k = None
    _KEYS[smiles] = k
    return k


def read_lists(root, name, path, kind):
    """{molecule_id: [smiles, ...]} of one list file, or None when the file is missing."""
    import pandas as pd
    p = os.path.join(root, path)
    if not os.path.isfile(p):
        return None
    if kind == 'csv':
        f = pd.read_csv(p, dtype=str, keep_default_na=False)
        return {m: [x for x in s.split(';') if x] for m, s in zip(f.molecule_id, f.smiles)}
    d = json.load(open(p))
    if kind == 'eng':
        return {m: list(v.get('smiles') or []) for m, v in d.items()}
    if kind == 'pc':
        return {m: list(v.get('pc') or []) for m, v in d.items()}
    if kind == 'e004':
        return {m: [x for x in v if x and x != 'CCO'] for m, v in (d.get('prefusion') or {}).items()}
    raise ValueError(kind)


def answer_ranks(lists, answers, depth=25):
    """{molecule_id: rank of the first guess whose metric key equals the answer's (1-based), 0 if none in `depth`}."""
    out = {}
    for m, key in answers.items():
        r = 0
        for i, s in enumerate((lists.get(m) or [])[:depth], 1):
            if key is not None and metric_key(s) == key:
                r = i
                break
        out[m] = r
    return out


def mrr_table(ranks, groups):
    """{group: {n, mrr, top1, hit25}} for ranks {mid: rank} over groups {name: [mid, ...]} (plus 'all')."""
    out = {}
    for g, mids in [('all', sorted(ranks))] + sorted(groups.items()):
        rr = [1.0 / ranks[m] if ranks.get(m) else 0.0 for m in mids]
        n = len(rr)
        out[g] = dict(n=n, mrr=round(sum(rr) / n, 4) if n else None,
                      top1=round(sum(r == 1.0 for r in rr) / n, 4) if n else None,
                      hit25=round(sum(r > 0 for r in rr) / n, 4) if n else None)
    return out


def groups_of(labels):
    """Validation groups from the labels frame: source/class, source, class."""
    g = {}
    for col in (('source', 'val_class'), ('source',), ('val_class',)):
        for key, f in labels.groupby(list(col)):
            key = key if isinstance(key, tuple) else (key,)
            g['/'.join(map(str, key))] = sorted(f.molecule_id)
    return g


def scan_log(path, keep=200):
    """Pattern counts and the matching lines (at most `keep`) of one log file."""
    counts = {k: 0 for k in LOG_PATTERNS}
    lines = []
    if not os.path.isfile(path):
        return dict(present=False, counts=counts, lines=lines)
    with open(path, errors='replace') as f:
        for i, line in enumerate(f, 1):
            hit = [k for k, rx in LOG_PATTERNS.items() if rx.search(line)]
            for k in hit:
                counts[k] += 1
            if hit and len(lines) < keep:
                lines.append(f'{i}: {line.rstrip()[:400]}')
    return dict(present=True, counts=counts, lines=lines)


def _json(path):
    try:
        return json.load(open(path))
    except Exception as exc:
        return {'unreadable': repr(exc)[:200]} if os.path.exists(path) else None


def stage_table(state):
    """[{stage, seconds, status}] from the notebook's STAGES, the frozen cell marks and the validation timestamps."""
    rows = [dict(stage=s, seconds=round(float(t), 1), status=st) for s, t, st in state.get('STAGES') or []]
    marks = (state.get('STAGE_MARKS') or {}).get('Public 0.465 pipeline') or []
    names = state.get('FROZEN_STAGE') or {}
    start = {}
    for cell, kind, t in marks:
        if kind == 'START':
            start[cell] = t
        elif cell in start:
            rows.append(dict(stage=f'frozen {cell}: {names.get(cell, "")}'.rstrip(': '), seconds=round(t - start[cell], 1),
                             status='done', at_min=round(t / 60, 1)))
    open_cells = sorted(set(start) - {c for c, k, _ in marks if k == 'DONE'})
    for cell in open_cells:
        rows.append(dict(stage=f'frozen {cell}: {names.get(cell, "")}', seconds=None, status='started, never done'))
    vt = state.get('VAL_T') or {}
    for a, b, label in (('parallax_start', 'midx_start', 'outer: fragment check + provenance cells'),
                        ('midx_start', 'dump_start', 'outer: MIDX final layer + display cells')):
        if a in vt and b in vt:
            rows.append(dict(stage=label, seconds=round(vt[b] - vt[a], 1), status='done'))
    if 'set_seconds' in vt:
        rows.insert(0, dict(stage='validation set (outer)', seconds=vt['set_seconds'], status='done'))
    return rows


def health(root, comp, state, lists, labels):
    """Counts that reveal silent fallbacks."""
    import pandas as pd
    ids = list(labels.molecule_id)
    n = len(ids)
    h = dict(molecules=n)
    eng, pc = lists.get('engine2'), lists.get('pubchem')
    h['engine2_lists_present'] = eng is not None
    h['engine2_nonempty'] = sum(bool(eng.get(m)) for m in ids) if eng is not None else 0
    h['pubchem_lists_present'] = pc is not None
    h['pubchem_nonempty'] = sum(bool(pc.get(m)) for m in ids) if pc is not None else 0
    for name in ('merge', 'frozen_0465', 'final'):
        L = lists.get(name)
        h[f'{name}_rows_nonempty'] = sum(bool(L.get(m)) for m in ids) if L is not None else 0
        h[f'{name}_len_median'] = (float(pd.Series([len(L.get(m) or []) for m in ids]).median()) if L is not None else None)
    nf = os.path.join(root, 'neural_candidate_features.parquet')
    if os.path.isfile(nf):
        f = pd.read_parquet(nf)
        act = f[f.processed.astype(bool)] if 'processed' in f else f
        h['neural_candidates'] = int(len(act))
        h['neural_molecules'] = int(act.molecule_id.nunique())
        h['neural_molecules_all_ok'] = int(act.groupby('molecule_id').neural_ok.all().sum()) if 'neural_ok' in act else None
        h['neural_candidates_not_ok'] = int((~act.neural_ok.astype(bool)).sum()) if 'neural_ok' in act else None
    for name in ('neural_candidate_features.parquet.errors.json', 'outsider_neural_features.parquet.errors.json'):
        e = _json(os.path.join(root, name))
        h[name.split('.')[0] + '_errors'] = len(e) if isinstance(e, (list, dict)) else None
    op = os.path.join(root, 'outsider_neural_features.parquet')
    h['outsider_candidates'] = int(len(pd.read_parquet(op))) if os.path.isfile(op) else 0
    for k in ('PIPELINE_DONE', 'NEURAL_OK', 'OUTSIDERS_OK', 'CONSENSUS_OK', 'SUBMITTED'):
        h[k.lower()] = state.get(k)
    pd_ = state.get('PARALLAX_DIAGNOSTICS') or {}
    h['parallax'] = {k: pd_.get(k) for k in ('status', 'error', 'control_restored', 'changed_rows', 'top1_changed',
                                             'tail_changed', 'adjacent_swaps', 'time_budget_exceeded', 'elapsed_seconds')
                     if k in pd_}
    mr = state.get('MERGE_REPORT') or {}
    h['midx_layer'] = {k: mr.get(k) for k in ('status', 'exception', 'rows', 'leader_moves', 'ranks_reordered', 'dedup_swaps',
                                              'outsider_fills', 'old_leader_pinned', 'lib_hit_molecules', 'output_equals_custom')
                       if k in mr}
    for st in ('ice', 'gl'):
        meta = _json(os.path.join(root, f'{st}_work', f'{st}_out.json.meta.json'))
        h[st] = ({k: meta.get(k) for k in ('status', 'device', 'n_mols', 'n_mols_covered', 'n_mols_scored', 'n_cands',
                                           'n_scored', 'n_pred', 'n_pred_fail', 'n_feat_fail', 'errors', 'seconds')}
                 if isinstance(meta, dict) else meta)
    rec = _json(os.path.join(root, 'v43_execution_receipt.json'))
    if isinstance(rec, dict):
        h['receipt'] = {k: rec.get(k) for k in ('processed_molecules', 'main_errors', 'main_lists', 'engine2_lists',
                                                'pubchem_lists', 'engine2_nonempty', 'pubchem_nonempty', 'merge',
                                                'placeholder_rows', 'scoring_rerun', 'elapsed_seconds')}
    else:
        h['receipt'] = rec
    g = _json(os.path.join(root, 'provenance_report.json'))
    h['guard'] = ({k: g.get(k) for k in ('ok', 'strict', 'seconds', 'files_hashed')} | {'violations': len(g.get('violations') or [])}
                  if isinstance(g, dict) and 'ok' in g else g)
    vs = _json(os.path.join(comp, 'VAL_SET.json')) or {}
    h['spectra'] = vs.get('spectra')
    h['spectra_null_collision_energy'] = vs.get('spectra_null_collision_energy')
    h['molecules_without_mh'] = vs.get('molecules_without_mh')
    logs = {}
    for p in sorted(glob.glob(os.path.join(root, '*.log'))):
        logs[os.path.basename(p)] = scan_log(p)
    h['logs'] = {k: v['counts'] for k, v in logs.items()}
    pl = os.path.join(root, 'submission_pipeline.log')
    if os.path.isfile(pl):
        text = open(pl, errors='replace').read()
        for key, rx in (('engine_lists_line', r'^engine lists .*$'), ('pubchem_lists_line', r'^pubchem lists .*$'),
                        ('engine1_errors_line', r'^errors \d+ .*$'), ('merge_stats_line', r'^merge stats .*$'),
                        ('n1_coverage_line', r'^N1_CHALLENGER_COVERAGE .*$')):
            h[key] = re.findall(rx, text, re.M)[-3:]
    return h, logs


def val_dump(root, comp, state, cleanup=True):
    """Write the archive and summary (see the module docstring); returns the summary. Raises after cleanup when a
    required input is missing, so a broken run does not pass as a healthy one."""
    import pandas as pd
    t0 = time.time()
    labels = pd.read_csv(os.path.join(comp, 'val_labels.csv'), dtype=str)
    try:
        import rdkit
        rdkit_version = rdkit.__version__
    except Exception:
        rdkit_version = None
    answers = {m: metric_key(s) for m, s in zip(labels.molecule_id, labels.smiles)}
    groups = groups_of(labels)
    lists, ranks, mrr = {}, {}, {}
    for name, path, kind in LISTS:
        try:
            L = read_lists(root, name, path, kind)
        except Exception as exc:
            L, mrr[name] = None, {'unreadable': repr(exc)[:200]}
        lists[name] = L
        if L is not None:
            ranks[name] = answer_ranks(L, answers)
            mrr[name] = mrr_table(ranks[name], groups)
    rank_df = labels[['molecule_id', 'source', 'val_class']].copy()
    for name in ranks:
        rank_df[name] = rank_df.molecule_id.map(ranks[name]).fillna(0).astype(int)
    rank_df['answer_key'] = rank_df.molecule_id.map(answers)
    h, logs = health(root, comp, state, lists, labels)
    nb_t0 = state.get('NB_T0')
    summary = dict(
        kernel=state.get('KERNEL'), build=state.get('VAL_BUILD'), rdkit=rdkit_version,
        rdkit_ok=rdkit_version == '2026.03.3', answers_without_key=sum(v is None for v in answers.values()),
        notebook_seconds=round(t0 - nb_t0, 1) if nb_t0 else None,
        stages=stage_table(state), health=h, mrr=mrr,
        missing_lists=[n for n, _, _ in LISTS if lists.get(n) is None],
        fallback_lines={k: v['lines'] for k, v in logs.items() if v['lines']},
        val_set=_json(os.path.join(comp, 'VAL_SET.json')),
        note='validation answers are train structures: the public networks have seen them and the PubChem channel '
             'does not list pool structures; read as stage health and a paired measurement, not as an LB estimate')
    rank_df.to_csv(os.path.join(root, 'val_ranks.csv'), index=False)
    with open(os.path.join(root, SUMMARY), 'w') as f:
        json.dump(summary, f, indent=1, default=str)
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        top = rel.split(os.sep)[0]
        if top in BULKY or top == os.path.basename(os.path.normpath(comp)):
            dirnames[:] = []
            continue
        dirnames.sort()
        for fn in sorted(filenames):
            p = os.path.join(dirpath, fn)
            r = os.path.normpath(os.path.join(rel, fn))
            if r in (ARCHIVE, ARCHIVE + '.tmp'):
                continue
            if os.path.islink(p) or os.path.getsize(p) > MAX_FILE:
                continue
            files.append((p, r))
    arc_names = {'submission.csv': 'lists/final_midx.csv'}
    tmp = os.path.join(root, ARCHIVE + '.tmp')
    with tarfile.open(tmp, 'w:gz') as tar:
        for p, r in files:
            tar.add(p, arcname=arc_names.get(r, r))
        for p in (os.path.join(comp, 'test.parquet'), os.path.join(comp, 'val_labels.csv'), os.path.join(comp, 'VAL_SET.json'),
                  os.path.join(comp, 'sample_submission.csv')):
            if os.path.isfile(p):
                tar.add(p, arcname='val_set/' + os.path.basename(p))
    with tarfile.open(tmp, 'r:gz') as tar:
        n_members = len(tar.getmembers())
    os.replace(tmp, os.path.join(root, ARCHIVE))
    summary['archive'] = dict(file=ARCHIVE, members=n_members, bytes=os.path.getsize(os.path.join(root, ARCHIVE)),
                              seconds=round(time.time() - t0, 1))
    with open(os.path.join(root, SUMMARY), 'w') as f:
        json.dump(summary, f, indent=1, default=str)
    if cleanup:
        for name in os.listdir(root):
            if name in (ARCHIVE, SUMMARY):
                continue
            p = os.path.join(root, name)
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p, ignore_errors=True)
            else:
                try:
                    os.remove(p)
                except OSError:
                    pass
    for need in ('engine2', 'pubchem', 'merge', 'frozen_0465', 'final'):
        if lists.get(need) is None:
            raise RuntimeError(f'validation dump: list {need} missing (archive written: {ARCHIVE})')
    return summary


def compact(summary):
    """A short printable digest of the summary for the notebook log."""
    h = summary['health']
    lines = [f"VALIDATION DUMP {summary['archive']['file']} ({summary['archive']['bytes'] / 1e6:.1f} MB, "
             f"{summary['archive']['members']} files); rdkit {summary['rdkit']}; notebook {summary['notebook_seconds']} s",
             f"engine2 nonempty {h['engine2_nonempty']}/{h['molecules']}, pubchem nonempty {h['pubchem_nonempty']}/{h['molecules']}, "
             f"neural_ok {h.get('neural_ok')}, outsiders_ok {h.get('outsiders_ok')}, submitted {h.get('submitted')}, "
             f"parallax {h['parallax'].get('status', h['parallax'])}, midx {h['midx_layer'].get('status')}, logs {h['logs']}"]
    for name, t in summary['mrr'].items():
        if 'all' in t:
            lines.append(f"  MRR {name:<13} all {t['all']['mrr']}  " +
                         '  '.join(f"{g} {v['mrr']}" for g, v in t.items() if g != 'all' and '/' in g))
    return '\n'.join(lines)
