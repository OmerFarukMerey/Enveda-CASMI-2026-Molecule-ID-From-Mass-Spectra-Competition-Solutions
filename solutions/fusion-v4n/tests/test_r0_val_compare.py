"""Tests of r0/val_compare.py's gate-item-4 arithmetic: rank-1 wins and losses come from the in-kernel rank tables and
never from locally computed metric keys (which are None without RDKit and made every change invisible)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from r0 import val_compare as VC  # noqa: E402


def _ranks(d):
    return pd.DataFrame({'molecule_id': list(d), 'final': list(d.values())}).set_index('molecule_id')


def test_rank1_from_ranks_counts_wins_and_losses_by_molecule():
    a = _ranks({'m1': 1, 'm2': 3, 'm3': 1, 'm4': 0, 'm5': 2})
    b = _ranks({'m1': 2, 'm2': 1, 'm3': 1, 'm4': 0, 'm5': 4})
    gain, loss = VC.rank1_from_ranks(a, b.loc[a.index])
    assert gain == ['m1']            # A first, B not
    assert loss == ['m2']            # B first, A not
    # m3 both first, m4 both absent (0), m5 neither first: no change at rank 1


def test_rank1_from_ranks_is_empty_for_identical_tables():
    a = _ranks({'m1': 1, 'm2': 0, 'm3': 5})
    gain, loss = VC.rank1_from_ranks(a, a.copy())
    assert gain == [] and loss == []


def test_rank1_from_ranks_aligns_on_molecule_id_not_position():
    a = _ranks({'m1': 1, 'm2': 2})
    b = _ranks({'m2': 1, 'm1': 1})    # same molecules, other order
    gain, loss = VC.rank1_from_ranks(a, b.loc[a.index])
    assert gain == [] and loss == ['m2']


def test_keys_available_matches_rdkit_import():
    try:
        import rdkit  # noqa: F401
        have = True
    except ImportError:
        have = False
    assert VC.keys_available() is have
