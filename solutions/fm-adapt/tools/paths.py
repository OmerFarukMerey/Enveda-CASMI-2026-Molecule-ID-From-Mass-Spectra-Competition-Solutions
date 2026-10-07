"""Paths shared by this solution's tools: repo data/ (git-ignored), the isoranker inputs and the fm-adapt outputs.

Overrides: $CASMI_DATA (data root), $ISORANKER_OUT (isoranker input root), $FMADAPT_OUT (output root),
$MSPRED_DIR (pinned ms-pred checkout).
"""
import os
import sys

SOLUTION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(SOLUTION))
DATA = os.environ.get('CASMI_DATA', os.path.join(REPO, 'data'))
ISORANKER = os.environ.get('ISORANKER_OUT', os.path.join(DATA, 'isoranker'))
OUT = os.environ.get('FMADAPT_OUT', os.path.join(DATA, 'fm-adapt'))
MSPRED = os.environ.get('MSPRED_DIR', os.path.join(OUT, 'ms-pred'))
MSP_DATASET = os.path.join(OUT, 'msp')
PANELS = os.path.join(OUT, 'panels')
CKPT = os.path.join(OUT, 'ckpt')
NIST14_MGF = os.path.join(OUT, 'external', 'GNPS-NIST14-MATCHES.mgf')

if SOLUTION not in sys.path:
    sys.path.insert(0, SOLUTION)
