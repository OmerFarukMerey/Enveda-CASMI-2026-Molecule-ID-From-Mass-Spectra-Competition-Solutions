"""D100+FR scores and merge for the vt9 submission's final VT cell."""


def _vt_d100_merge(tower, d, fr, core, rule):
    """Reorder by s + VT neural z + 3 FR z; merge using each candidate's original s."""
    columns = ('smiles', 'keys', 'fz', 'prior', 'pc', 's', 'nb')
    n = len(d['s'])
    if n < 2:
        return core.merge(tower, d, rule)
    assert n <= 100 and len(fr) == n
    combined = np.array(d['s'])
    for scores, weight in zip(d.get('d_nz', ()), d.get('d_nw', ()), strict=True):
        assert len(scores) == n
        combined += weight * core.zs(scores)
    fr = np.asarray(fr, dtype=float)
    finite = np.isfinite(fr)
    if finite.any():
        sd = fr[finite].std()
        if sd >= 1e-8:
            combined[finite] += 3.0 * (fr[finite] - fr[finite].mean()) / sd
    order = np.argsort(-combined, kind='stable').tolist()
    ranked = dict(d, **{c: [d[c][i] for i in order] for c in columns})
    return core.merge(tower, ranked, rule)


def _vt_d100_fr(specs, smiles, deadline):
    """Reuse the pinned CPU model and the same 32-candidate batching as the D probe."""
    scores = []
    for lo in range(0, len(smiles), 32):
        if time.time() >= deadline:
            raise TimeoutError('VT FRNet deadline')
        per, _, errors = _f3_score_list(_f3_ff, _f3_nets, specs, smiles[lo:lo + 32], device='cpu')
        assert not errors and len(per) == 1 and len(per[0]) == min(32, len(smiles) - lo), errors
        scores.extend(per[0])
    return scores
