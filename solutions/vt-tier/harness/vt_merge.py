"""VT's merge, verbatim: the three functions of vt_core.py (ishankarnick's casmi26-lb-0-509 notebook, Apache 2.0) the offline replay needs.

zs, neural_rerank and merge are copied unchanged from the module the notebook embeds; build_vh3.py asserts that each function's source
occurs exactly once in the notebook's decoded vt_core.py, so the replay cannot drift from the kernel's merge.
"""
import numpy as np


def zs(x, bad=-5.0):
    x = np.asarray(x, np.float64); ok = np.isfinite(x); out = np.full(len(x), bad)
    if ok.sum() > 1:
        out[ok] = (x[ok] - x[ok].mean()) / (x[ok].std() or 1.0)
    return out


def neural_rerank(d, scores, weights, kn):
    """Re-order the first kn channel candidates of record d in place by s + sum_m weights[m] * zs(scores[m]).
    scores[m]: (>= n,) scorer m's raw score per candidate (non-finite = no fingerprint). Every candidate keeps its own s
    (so d['s'] is no longer sorted: the 'score' merge rule then asks for scorer preference AND a high f.z score, which
    separated true novel structures from wrong inserts better than rank-matched or combined scores on the specbench
    simulation, scripts/gold/sbn_c_eval.py); the combined score goes to d['sn']."""
    n = min(int(kn), len(d['smiles']))
    if n < 2 or not scores:
        return
    comb = np.asarray(d['s'][:n], np.float64).copy()
    for sc, w in zip(scores, weights):
        comb += float(w) * zs(np.asarray(sc, np.float64)[:n])
    o = [int(i) for i in np.argsort(-comb, kind='stable')]
    for k in ('smiles', 'keys', 'fz', 'prior', 'pc', 's', 'nb'):
        if len(d.get(k) or []) >= n:
            d[k] = [d[k][i] for i in o] + list(d[k][n:])
    d['sn'] = [float(comb[i]) for i in o]


def merge(tower, d, rule):
    """New answer list (<= 25 SMILES) from the pipeline's list `tower` and the channel record `d` (score_one output).

    rule['mode']:
      'vonly'  the channel's own top 25 (diagnostic probe; 'C' when the channel has no candidate)
      'vnew'   the channel candidates whose metric key is not in the pipeline list, channel ranks rule['lo']..rule['hi'] of
               those (default 1..25; diagnostic probe: the score is the ceiling of what any merge rule can add)
      'pos'    the i-th new channel candidate is inserted at 1-based rank rule['positions'][i]
      'score'  channel candidate j (score s_j) goes in front of the first pipeline answer i at rank >= rule['pmin'] with
               zn_i + rule['c'] < s_j, zn_i = (f.z_i - window mean) / window sd; at most rule['kmax'] inserts;
               optional rule['c1'] replaces c for the rank-1 slot; optional rule['fill'] = [r, n]: afterwards the first n new
               channel candidates that are not above rank r are placed from rank r on (pipeline ranks >= 3 carry ~0.004 on the LB)
    Candidates whose metric key is already in the pipeline list are never inserted twice.
    """
    mode = rule['mode']
    if mode == 'vonly':
        return list(d['smiles'][:25]) or ['C']
    tk = d.get('tower_keys') or []; have = set(k for k in tk if k)
    new = [(s, sc) for s, k, sc in zip(d['smiles'], d['keys'], d['s']) if k not in have]
    if mode == 'vnew':                         # probe: what the channel holds beyond the pipeline's own answers
        lo, hi = rule.get('lo', 1), rule.get('hi', 25)
        return [s for s, _ in new[lo - 1:hi]][:25] or ['C']
    L = list(tower)
    if not new or len(tk) != len(L):
        return L[:25]
    if mode == 'pos':
        for p, (s, _) in zip(rule['positions'], new):
            L.insert(min(p - 1, len(L)), s)
        return L[:25]
    if mode == 'score':
        sd = d['fz_sd'] or 1.0
        tz = [((f - d['fz_mean']) / sd if f is not None else -50.0) for f in d['tower_fz']]
        out = []; i = j = n = 0
        while (i < len(L) or j < len(new)) and len(out) < 25:
            c = rule.get('c1', rule['c']) if not out else rule['c']
            if j < len(new) and n < rule['kmax'] and len(out) + 1 >= rule['pmin'] and (i >= len(L) or new[j][1] > tz[i] + c):
                out.append(new[j][0]); j += 1; n += 1
            elif i < len(L):
                out.append(L[i]); i += 1
            else:
                break
        if rule.get('fill'):                   # [first rank, n]: the first n new channel candidates not already above `first rank` take the ranks from there
            f0, fn = rule['fill']; cut = f0 - 1
            for x in L[:2]:                    # the pipeline's own ranks 1-2 (they carry almost all of its score) stay above the block
                if x in out:
                    cut = max(cut, out.index(x) + 1)
            head = out[:cut]; hs = set(head)
            block = [x for x, _ in new[:fn] if x not in hs]; bs = set(block)
            out = (head + block + [x for x in out[cut:] + L if x not in bs and x not in hs])
            seen = set(); out = [x for x in out if not (x in seen or seen.add(x))][:25]
        return out
    raise ValueError(mode)
