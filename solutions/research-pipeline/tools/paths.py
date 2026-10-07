"""Paths for the research pipeline: repo-root data/ (override with $CASMI_DATA) and the competition files.

Competition files are read from data/input/competitions/<slug>/ (team layout, mirrors /kaggle/input) when present,
else from data/raw/ (the layout this pipeline was built with). Derived artefacts live in data/<stage>/ folders.
"""

from __future__ import annotations

import os
from pathlib import Path

SOLUTION = Path(__file__).resolve().parents[1]
REPO = SOLUTION.parents[1]
DATA = Path(os.environ.get("CASMI_DATA", REPO / "data")).resolve()
COMPETITION_SLUG = "enveda-CASMI26-molecule-id-mass-spectra"
_TEAM_LAYOUT = DATA / "input" / "competitions" / COMPETITION_SLUG
RAW = _TEAM_LAYOUT if (_TEAM_LAYOUT / "train.parquet").exists() else DATA / "raw"
