"""Pytest setup: make the fmadapt package, tools and the isoranker package importable; tests never read competition data."""
import os
import sys

SOLUTION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISORANKER = os.path.join(os.path.dirname(SOLUTION), 'isomer-ranker')
for p in (SOLUTION, os.path.join(SOLUTION, 'tools'), ISORANKER):
    if p not in sys.path:
        sys.path.insert(0, p)
