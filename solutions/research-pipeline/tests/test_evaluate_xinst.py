"""Cross-instrument library rule: panel structures keep only non-Enveda rows."""

from scripts.evaluate_xinst import xinst_filter

MANIFEST = {
    "input": {"rows": 100},
    "excluded_invalid_identity_aliases": ["BADAAAAAAAAAAA"],
    "structure_holdout": [{"identity_aliases": ["HOLDOUTAAAAAAA"]}],
    "class1_single_spectrum": [{"identity_aliases": ["CLASSONEAAAAAA"], "reference": {"row_index": 7}}],
}


def test_panel_aliases_lose_enveda_rows_only() -> None:
    allowed = xinst_filter(MANIFEST, frozenset({"PANELAAAAAAAAA", "PANELTAUTOMERA"}))
    assert not allowed(1, "PANELAAAAAAAAA", "enveda-180")
    assert not allowed(2, "PANELTAUTOMERA", "enveda-np-examples")  # alias of the same structure
    assert allowed(3, "PANELAAAAAAAAA", "gnps")
    assert allowed(4, "OTHERAAAAAAAAA", "enveda-180")  # non-panel timsTOF rows stay
    # Stage A exclusions still apply.
    assert not allowed(5, "HOLDOUTAAAAAAA", "riken")
    assert not allowed(6, "BADAAAAAAAAAAA", "riken")
    assert not allowed(8, "CLASSONEAAAAAA", "enveda-np-examples")
    assert allowed(9, "CLASSONEAAAAAA", "riken")
