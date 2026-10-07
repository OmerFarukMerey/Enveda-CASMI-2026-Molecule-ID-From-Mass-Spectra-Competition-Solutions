"""Pytest setup: make the isoranker package and tools importable; tests never read competition data."""
import os
import sys

SOLUTION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (SOLUTION, os.path.join(SOLUTION, 'tools')):
    if p not in sys.path:
        sys.path.insert(0, p)
