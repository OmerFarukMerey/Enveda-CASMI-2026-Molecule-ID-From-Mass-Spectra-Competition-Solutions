"""Diagnostic C scorer: differential forward-model evidence between same-formula isomers on vh3's core-engine lists.

Inputs: scratch/isodiff/out/{ice,gl}_pred.jsonl (kernel casmi26-isodiff-dump), scratch/isodiff/data/items.json, the vh3
run's answers.csv / sub_a_pre_network.csv / sub_k_vt.csv. Rule and gates: ../EXPERIMENTS.md, "2026-12-02: diagnostic C".
Usage: python isodiff_score.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extlib_conflict import REPO, to_k14  # noqa: E402

VH = REPO / 'scratch/vt-tier/own/vh'
ISO = REPO / 'scratch/isodiff'
TOL, PPM = 0.01, 20.0
PRED_REL, QUERY_REL, MARGIN = 0.05, 0.01, 2


def near(a, b):
    """For each value of a: is some value of b within 0.01 Da or 20 ppm."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(a), bool)
    b = np.sort(b)
    i = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
    d = np.minimum(np.abs(a - b[i - 1]), np.abs(a - b[i]))
    return d <= np.maximum(TOL, a * PPM * 1e-6)


def load():
    pred, query = {}, {}
    for model in ('ice', 'gl'):
        path = ISO / f'out/{model}_pred.jsonl'
        for line in path.read_text().splitlines():
            r = json.loads(line)
            pred[(model, r['mid'], r['cand'], r['k'])] = (np.array(r['pm']), np.array(r['pp']))
            qm, qp = np.array(r['qm']), np.array(r['qp'])
            query[(model, r['mid'], r['k'])] = qm[qp >= QUERY_REL * qp.max()] if len(qp) else qm
    return pred, query


def support(pred, query, mid, a, b):
    """Observed a-exclusive and b-exclusive predicted peaks, summed over shared (model, spectrum) conditions."""
    sa = sb = shared = 0
    for (model, m, k), q in query.items():
        if m != mid or (model, mid, a, k) not in pred or (model, mid, b, k) not in pred:
            continue
        shared += 1
        am, ap = pred[(model, mid, a, k)]
        bm, bp = pred[(model, mid, b, k)]
        ea = am[(ap >= PRED_REL * ap.max()) & ~near(am, bm)] if len(ap) else am
        eb = bm[(bp >= PRED_REL * bp.max()) & ~near(bm, am)] if len(bp) else bm
        sa += int(near(ea, q).sum())
        sb += int(near(eb, q).sum())
    return sa, sb, shared


def main():
    pred, query = load()
    items = {i['mid']: i['cands'] for i in json.loads((ISO / 'data/items.json').read_text())}
    ans = pd.read_csv(VH / 'answers.csv')
    truth = {m: to_k14(s) for m, s in zip(ans.molecule_id, ans.smiles)}
    core = {m: s.split(';') for m, s in pd.read_csv(VH / 'sub_a_pre_network.csv').itertuples(index=False)}
    final = {m: s.split(';') for m, s in pd.read_csv(VH / 'sub_k_vt.csv').itertuples(index=False)}
    decided, callable_mols, swaps = [], set(), {}
    for mid, cands in items.items():
        lead, chal = cands[0], cands[1:]
        t = truth[mid]
        best = None
        for rank, c in enumerate(chal):
            s_c, s_l, shared = support(pred, query, mid, c, lead)
            if not shared:
                continue
            if t in (to_k14(c), to_k14(lead)) and abs(s_c - s_l) >= MARGIN:
                callable_mols.add(mid)
                truth_is_c = to_k14(c) == t
                decided.append(dict(mid=mid, favours_truth=(s_c > s_l) == truth_is_c))
            if s_c - s_l >= MARGIN and (best is None or s_c - s_l > best[0]):
                best = (s_c - s_l, c)
        if best is not None:
            swaps[mid] = best[1]

    def leaders(lists, mids):
        before = after = 0
        wins = losses = 0
        for m in mids:
            lst = lists[m]
            new = [swaps[m]] + [s for s in lst if s != swaps[m]] if m in swaps else lst
            b, a = to_k14(lst[0]) == truth[m], to_k14(new[0]) == truth[m]
            before += b
            after += a
            wins += a and not b
            losses += b and not a
        return dict(right_before=int(before), right_after=int(after), wins=int(wins), losses=int(losses))

    mids = list(items)
    core_res, final_res = leaders(core, mids), leaders(final, mids)
    acc = float(np.mean([d['favours_truth'] for d in decided])) if decided else 0.0
    gates = dict(callable_ge12=len(callable_mols) >= 12, accuracy_ge75=acc >= 0.75,
                 net_core_ge3=core_res['wins'] - core_res['losses'] >= 3)
    by_mol = defaultdict(int)
    for d in decided:
        by_mol[d['mid']] += 1
    summary = dict(molecules=len(mids), predictions=len(pred), swaps=len(swaps), callable=len(callable_mols),
                   decided_pairs=len(decided), accuracy=round(acc, 3), core=core_res, final_no_gate=final_res,
                   gates=gates, PASS=all(gates.values()))
    print(json.dumps(summary, indent=2))
    (ISO / 'result.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
