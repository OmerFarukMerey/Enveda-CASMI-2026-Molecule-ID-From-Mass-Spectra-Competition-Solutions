"""Locate a truth's first metric-key match in the full, stable VT score order."""


def truth_rank(smiles, scores, order, truth, chem, checked=None):
    """Rank physical rows before pool exclusion and metric-key deduplication.

    Matching connectivity cannot change the multiset of heavy elements. Use that
    invariant to avoid expensive tautomer enumeration on unrelated formulas.
    """
    from collections import Counter
    from math import isfinite
    from rdkit import Chem

    def signature(mol):
        return Counter(a.GetAtomicNum() for a in mol.GetAtoms() if a.GetAtomicNum() != 1)

    truth_smiles, key = truth
    ref = Chem.MolFromSmiles(truth_smiles)
    assert ref is not None and key, truth
    sig = signature(ref)
    checked = checked or {}
    for rank, i in enumerate(order, 1):
        if not isfinite(scores[i]):
            break
        ii = int(i)
        if ii in checked:
            if checked[ii] == key:
                return rank
            continue
        s = smiles[ii]
        # The heavy-atom multiset needs parsing, not sanitization or aromaticity.
        mol = Chem.MolFromSmiles(s, sanitize=False)
        if mol is not None and signature(mol) == sig and chem.score_key(s) == key:
            return rank
    return None