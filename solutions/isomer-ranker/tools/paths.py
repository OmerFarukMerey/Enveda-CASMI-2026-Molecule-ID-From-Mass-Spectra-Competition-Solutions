"""Paths shared by this solution's tools: repo data/ (git-ignored), the raw competition files and the isoranker outputs.

Overrides: $CASMI_DATA (data root), $CASMI_TRAIN (train.parquet), $ISORANKER_OUT (output root).
"""
import os
import sys

SOLUTION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(SOLUTION))
DATA = os.environ.get('CASMI_DATA', os.path.join(REPO, 'data'))
TRAIN = os.environ.get('CASMI_TRAIN', os.path.join(DATA, 'raw', 'train.parquet'))
VALIDATION_MANIFEST = os.path.join(DATA, 'analysis', 'validation.json')
POOL_SOURCE = os.path.join(DATA, 'pool', 'train-coconut-2026-09', 'pool.parquet')
OUT = os.environ.get('ISORANKER_OUT', os.path.join(DATA, 'isoranker'))

if SOLUTION not in sys.path:
    sys.path.insert(0, SOLUTION)
