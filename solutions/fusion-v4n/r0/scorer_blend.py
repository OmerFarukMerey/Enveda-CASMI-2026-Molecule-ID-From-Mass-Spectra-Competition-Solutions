"""Second-scorer blend of the R0 chain (switch scorer=blend-s80): neural_score = 0.5 z(public) + 0.5 z(s80), leader pinned.

Pasted by r0/scorer_step.py into the outer cell `r0-scorer-blend` (after base cell 9, the stage machinery), so it uses
only the standard library, numpy and pandas. The chain consumes the scorer through two files and nothing else:
neural_candidate_features.parquet (the final lists: the public 0.466 file, consensus, fragment check, provenance
reranker, MIDX layer) and outsider_neural_features.parquet (the tail candidates: consensus rescue, the fragment
check's tail slot, the MIDX outsider fill). The blend is applied to both files where they are written, right after
the public scorer, so every reader downstream sees the blended score and no reader is patched.

Per molecule over the candidates of its final list (the set the scorer scores; molecules where either scorer is not
neural_ok keep the public values):
  zp = clip((pub - mean pub) / sd pub, +-5), zo likewise for s80 (sd with ddof 0, floored at 1e-6, as in
  kaggle_jobs/scorer/accept_job.py), b = 0.5 zp + 0.5 zo, neural_score = mean pub + sd pub * b
so the score stays in the public scorer's units (the chain's constants were set on that scale). The public scorer's
leader (first argmax of its score in file order, which is the order the consumers break ties in) is pinned: if the
blend puts another candidate level with or above it, the leader's value is raised to the next representable number
above the best other one. Ranks 2-25 of the neural order are the blend's order. Outsider candidates of a molecule
are mapped with the same molecule's final-list means and sds (no pin), so a list score and an outsider score stay
comparable, as the fragment check and the MIDX fill compare them. neural_cos, neural_fp and neural_std stay the
public scorer's. The two raw outputs are kept as <file>.public.parquet and <file>.s80.parquet; the counts go to
neural_blend_s80.json and one `NEURAL BLEND s80 |` line per stage. On any error the public file stays as written
and the line says FAILED.
"""
import glob
import hashlib
import json
import os
import shutil

import numpy as np
import pandas as pd

S2_W = 0.5                 # weight of the public scorer's z
S2_CLIP = 5.0
S2_SD_FLOOR = 1e-6
S2_FILES = ('features.py', 'model.py', 'config.json', 'final_model.pt')
S2_STAGES = {'final': ('neural_candidate_features.parquet', 'frozen_candidate_evidence.parquet', 'submission_neural_s80.log',
                       'Neural scorer s80 · final lists'),
             'outside': ('outsider_neural_features.parquet', 'outsider_evidence.parquet', 'outsiders_neural_s80.log',
                         'Neural scorer s80 · outside candidates')}
S2_REPORT = 'neural_blend_s80.json'


def s2_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def s2_find_bundle(input_root, pattern, pins):
    """Directory of the shortest match of **/<pattern> (the guard's `shortest` rule); its four files must carry the
    pinned sha256."""
    hits = sorted(glob.glob(os.path.join(str(input_root), '**', pattern), recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(f'no {pattern} under {input_root}')
    d = os.path.dirname(hits[0])
    for name, want in pins.items():
        got = s2_sha256(os.path.join(d, name))
        if got != want:
            raise ValueError(f'{d}/{name}: sha256 {got}, pinned {want}')
    return d


def s2_z(x, mean=None, sd=None):
    """Clipped z-scores of x (ddof 0), with the given mean / sd or x's own; returns (z, mean, sd)."""
    x = np.asarray(x, float)
    if mean is None:
        mean, sd = float(x.mean()), max(float(x.std(ddof=0)), S2_SD_FLOOR)
    return np.clip((x - mean) / sd, -S2_CLIP, S2_CLIP), mean, sd


def s2_pin_leader(values, lead, dtype):
    """values cast to dtype, with values[lead] strictly above every other value (raised to the next number if not)."""
    v = np.asarray(values, float).astype(dtype)
    if len(v) > 1:
        top = np.delete(v, lead).max()
        if not v[lead] > top:
            v[lead] = np.nextafter(top, np.array(np.inf, dtype=v.dtype))
    return v


def s2_blend_molecule(pub, ours, w=S2_W, stats=None):
    """Blend of one molecule's scores in the public scorer's units. Without stats: z over these candidates and the
    public leader pinned (returned as lead); with stats (mp, sp, mo, so of the molecule's final list): mapped with
    them, nothing pinned (lead None). Returns (scores as float64, lead, stats)."""
    if stats is None:
        zp, mp, sp = s2_z(pub)
        zo, mo, so = s2_z(ours)
        stats, lead = dict(mp=mp, sp=sp, mo=mo, so=so), int(np.argmax(np.asarray(pub, float)))
    else:
        zp = s2_z(pub, stats['mp'], stats['sp'])[0]
        zo = s2_z(ours, stats['mo'], stats['so'])[0]
        lead = None
    return stats['mp'] + stats['sp'] * (w * zp + (1 - w) * zo), lead, stats


def s2_blend_frames(pub, ours, stats=None, w=S2_W):
    """pub, ours: the two scorers' outputs over the same evidence (same rows in the same order). Returns
    (blended copy of pub, {molecule: stats}, counts). stats given = outsider mode (see s2_blend_molecule)."""
    if len(pub) != len(ours) or not (pub.molecule_id.astype(str).values == ours.molecule_id.astype(str).values).all() \
            or not (pub.smiles.values == ours.smiles.values).all():
        raise ValueError('the two scorer outputs do not list the same candidates in the same order')
    out = pub.copy()
    col = out['neural_score'].to_numpy().copy()
    dtype = col.dtype if np.issubdtype(col.dtype, np.floating) else np.float64
    col = col.astype(dtype)
    new_stats, counts = {}, dict(molecules=0, blended=0, kept_public=0, no_final_stats=0, leader_raised=0,
                                 neural_order_changed=0, candidates=int(len(pub)))
    ok_p, ok_o = pub.neural_ok.astype(bool).to_numpy(), ours.neural_ok.astype(bool).to_numpy()
    p_all, o_all = pd.to_numeric(pub.neural_score).to_numpy(float), pd.to_numeric(ours.neural_score).to_numpy(float)
    for mid, idx in pub.groupby(pub.molecule_id.astype(str), sort=False).indices.items():
        counts['molecules'] += 1
        idx = np.asarray(idx)
        p, o = p_all[idx], o_all[idx]
        if not (ok_p[idx].all() and ok_o[idx].all() and np.isfinite(p).all() and np.isfinite(o).all()):
            counts['kept_public'] += 1
            continue
        if stats is not None and mid not in stats:
            counts['no_final_stats'] += 1
            continue
        b, lead, st = s2_blend_molecule(p, o, w, None if stats is None else stats[mid])
        if lead is None:
            v = b.astype(dtype)
        else:
            v = s2_pin_leader(b, lead, dtype)
            counts['leader_raised'] += int(v[lead] != b.astype(dtype)[lead])
            new_stats[mid] = st
            counts['neural_order_changed'] += int((np.argsort(-v, kind='stable') != np.argsort(-p, kind='stable')).any())
        col[idx] = v
        counts['blended'] += 1
    out['neural_score'] = col
    return out, new_stats, counts


def s2_stage(kind, run_stage, python, code, root, input_root, pattern, pins, state):
    """Score `kind` ('final' or 'outside') with our bundle and blend it into the public file. Never raises: on error
    the public file stays and the report says FAILED."""
    import traceback
    target, evidence, log, name = S2_STAGES[kind]
    root = str(root)
    rep = dict(stage=kind, status=None)
    try:
        if kind == 'outside' and 'final_stats' not in state:
            rep['status'] = 'skipped: final lists not blended, outsiders keep the public scores (one scale)'
        else:
            bundle = state.get('bundle') or s2_find_bundle(input_root, pattern, pins)
            state['bundle'] = bundle
            ours_path = os.path.join(root, target.replace('.parquet', '.s80.parquet'))
            run_stage([python, os.path.join(str(code), 'neural_scores.py'), bundle, 'final_model.pt',
                       os.path.join(root, evidence), os.path.join(root, 'effective_query_spectra.parquet'), ours_path, 'cuda'],
                      os.path.join(root, log), name)
            pub_path = os.path.join(root, target)
            shutil.copyfile(pub_path, os.path.join(root, target.replace('.parquet', '.public.parquet')))
            pub, ours = pd.read_parquet(pub_path), pd.read_parquet(ours_path)
            blended, stats, counts = s2_blend_frames(pub, ours, state.get('final_stats') if kind == 'outside' else None)
            tmp = pub_path + '.s2.tmp'
            blended.to_parquet(tmp, index=False)
            os.replace(tmp, pub_path)
            if kind == 'final':
                state['final_stats'] = stats
            rep.update(status='applied', bundle=bundle, **counts)
    except Exception as exc:
        traceback.print_exc()
        rep.update(status=f'FAILED, {target} keeps the public scores', exception=repr(exc)[:600])
        tmp = os.path.join(root, target) + '.s2.tmp'
        if os.path.exists(tmp):
            os.remove(tmp)
    state.setdefault('stages', {})[kind] = rep
    with open(os.path.join(root, S2_REPORT), 'w') as f:
        json.dump(dict(weight_public=S2_W, clip=S2_CLIP, pattern=pattern, pins=pins,
                       stages=state['stages']), f, indent=1, default=str)
    print('NEURAL BLEND s80 |', json.dumps(rep, default=str), flush=True)
    return rep
