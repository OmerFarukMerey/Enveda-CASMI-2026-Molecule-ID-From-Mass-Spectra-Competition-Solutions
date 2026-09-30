"""Candidate-only reranking on small, synthetic catalog and pool snapshots."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from scripts.build_catalog import build
from scripts.build_validation import build_validation
from scripts.evaluate_reranking import _panel_entries, _prediction, run
from src.adducts import ELECTRON_MASS, ELEMENT_MASSES
from src.metric import canonicalize_smiles_to_ik14

PROTON = ELEMENT_MASSES["H"] - ELECTRON_MASS


def _key(smiles: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]


def _mass(smiles: str) -> float:
    return rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles))


def _row(smiles: str, source: str, peak: float) -> dict:
    return {
        "ingest_lib": source, "inchikey14": _key(smiles), "normalized_smiles": smiles,
        "adduct": "[M+H]+", "precursor_mz": _mass(smiles) + PROTON,
        "ms2_mzs": [peak], "ms2_normalized_intensities": [1.0],
    }


def answer_scorer(
    smiles: list[str], precursor_mz: float, mzs: list[float],
    intensities: list[float], adduct: str | None,
) -> list[float]:
    answer = "CCO" if precursor_mz > 47 else "CCN"
    return [1.0 if value == answer else 0.0 for value in smiles]


def _write_gz(path: Path, lines: list[str]) -> None:
    with gzip.open(path, "wt") as handle:
        handle.write("".join(f"{line}\n" for line in lines))


def _fixture(tmp_path: Path) -> dict[str, Path]:
    data = tmp_path / "data"
    raw = data / "raw"
    raw.mkdir(parents=True)
    train = raw / "train.parquet"
    # The class-1 query has an independent reference; the holdout has none.
    rows = [
        _row("CCO", "enveda-np-examples", 30.0),
        _row("CCO", "riken", 31.0),
        _row("CCN", "riken", 32.0),
        _row("CNC", "mona", 33.0),
    ]
    pq.write_table(pa.Table.from_pylist(rows), train, row_group_size=2)
    manifest = build_validation(train)
    assert len(manifest["class1_single_spectrum"]) == 1
    assert [entry["query"]["row_index"] for entry in manifest["structure_holdout"]] == [2]
    manifest_path = data / "analysis" / "validation.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps(manifest))

    pubchem = data / "external" / "pubchem"
    pubchem.mkdir(parents=True)
    structures = {20: "CCO", 30: "COC", 40: "CCN", 50: "CNC"}
    _write_gz(pubchem / "CID-Mass.gz", [
        f"{cid}\tX\t{_mass(smiles)}\t{_mass(smiles)}" for cid, smiles in structures.items()
    ])
    _write_gz(pubchem / "CID-InChI-Key.gz", [
        f"{cid}\tInChI=1S/x\t{Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))}"
        for cid, smiles in structures.items()
    ])
    smiles_path = pubchem / "CID-SMILES.gz"
    _write_gz(smiles_path, [f"{cid}\t{smiles}" for cid, smiles in structures.items()])
    _write_gz(pubchem / "CID-PMID.gz", [
        *[f"30\t{pmid}\t1" for pmid in range(4)],
        *[f"50\t{pmid}\t1" for pmid in range(4)],
    ])
    coconut = data / "external" / "coconut.zip"
    with zipfile.ZipFile(coconut, "w") as archive:
        archive.writestr("coconut.csv", "identifier,standard_inchi_key\nCNP1,"
                         + Chem.MolToInchiKey(Chem.MolFromSmiles("CCN")) + "\n")
    catalog = data / "catalog" / "pubchem"
    build(pubchem, coconut, catalog)
    return {"train": train, "manifest": manifest_path, "catalog": catalog,
            "smiles": smiles_path, "data": data}


def _run(
    paths: dict[str, Path], source: str = "pubchem", k: int | None = None,
    output: Path | None = None, cache_dir: Path | None = None,
) -> dict:
    return run(
        train=paths["train"], manifest_path=paths["manifest"],
        catalog=paths["catalog"], smiles=paths["smiles"],
        pool=paths["data"] / "pool" / "pool.parquet",
        cache_dir=cache_dir or paths["data"] / "stage_d" / "cache",
        output=output or paths["data"] / "stage_d" / f"reranking_{source}.json",
        source=source, k=k, workers=1, scorer=answer_scorer,
    )


def _pool(paths: dict[str, Path], coconut_copy: bool) -> Path:
    records = [
        (_mass("CCN"), _key("CCN"), _key("CCN"), "CCN", True, False),
        (_mass("CNC"), _key("CNC"), _key("CNC"), "CNC", True, False),
        (_mass("CCO"), _key("CCO"), _key("CCO"), "CCO", True, False),
    ]
    if coconut_copy:
        records.append((_mass("CCN"), _key("CCN"), _key("CCN"), "CCN", False, True))
    records.sort(key=lambda item: item[0])
    path = paths["data"] / "pool" / "pool.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({
        name: [record[i] for record in records]
        for i, name in enumerate(("mass", "key14", "canonical14", "smiles", "in_train", "coconut"))
    }), path)
    return path


def test_pubchem_reranking_full_rank_curve_and_k_truncation(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    report = _run(paths, k=2)
    for panel in ("np", "holdout", "holdout_riken"):
        result = report["results"][panel]
        assert result["first_stage"]["top1"] == 0.0
        assert result["first_stage"]["mrr_at_25"] == 0.5
        assert result["fragmentation"]["top1"] == 1.0
        assert result["fragmentation"]["mrr_at_25"] == 1.0
        assert result["answer_in_candidates"] == {"count": 1, "fraction": 1.0}
        assert result["first_stage_recall_curve"]["25"] == 1.0
    assert report["results"]["holdout_gnps"]["first_stage"]["count"] == 0
    metadata = next((paths["data"] / "stage_d" / "cache").glob("*.json"))
    assert set(json.loads(metadata.read_text())["ranks"].values()) == {2}
    assert "CCN" not in (paths["data"] / "stage_d" / "reranking_pubchem.json").read_text()

    truncated = _run(paths, k=1)
    holdout = truncated["results"]["holdout"]
    assert holdout["answer_in_candidates"]["count"] == 0
    assert holdout["first_stage_recall_curve"]["25"] == 1.0
    assert holdout["fragmentation"]["mrr_at_25"] == 0.0


def test_pool_excludes_holdout_training_but_accepts_coconut_copy(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    _pool(paths, coconut_copy=False)
    without = _run(paths, source="pool", k=3)
    assert without["results"]["holdout"]["answer_in_candidates"]["count"] == 0
    assert without["results"]["np"]["answer_in_candidates"]["count"] == 1
    assert without["results"]["np"]["fragmentation"]["top1"] == 1.0

    _pool(paths, coconut_copy=True)
    with_copy = _run(paths, source="pool", k=3, cache_dir=paths["data"] / "other_cache")
    assert with_copy["results"]["holdout"]["answer_in_candidates"]["count"] == 1
    assert with_copy["results"]["holdout"]["fragmentation"]["top1"] == 1.0


def test_official_key_dedup_in_top_25() -> None:
    keto, enol = "CC(C)=O", "CC(O)=C"
    assert canonicalize_smiles_to_ik14(keto) == canonicalize_smiles_to_ik14(enol)
    items = [(keto, _key(keto)), (enol, _key(enol)), ("CCO", _key("CCO"))]
    assert _prediction(items, [0, 1, 2]) == [keto, "CCO"]
    assert _prediction(items, [1, 0, 2]) == [enol, "CCO"]


def test_holdout_sampling_is_seeded_and_stratified(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    train = raw / "train.parquet"
    rows = [_row("C" * length, "gnps" if length % 2 else "riken", 30.0)
            for length in range(1, 81)]
    pq.write_table(pa.Table.from_pylist(rows), train, row_group_size=16)
    manifest = build_validation(train, seed=41)
    first = _panel_entries(manifest, 4)
    second = _panel_entries(manifest, 4)
    assert list(first) == list(second)
    selected_sources = [entry[1]["source"] for entry in first.values()]
    assert selected_sources.count("gnps") <= 2
    assert selected_sources.count("riken") <= 2
    assert set(selected_sources) == {"gnps", "riken"}
    for source in ("gnps", "riken"):
        expected = sorted(
            (entry for entry in manifest["structure_holdout"] if entry["query"]["source"] == source),
            key=lambda entry: __import__("hashlib").sha256(
                f"{manifest['seed']}:{entry['query']['row_index']}".encode()
            ).digest(),
        )[:2]
        assert {item["query"]["row_index"] for item in expected} == {
            row for row, item in first.items() if item[1]["source"] == source
        }


def test_cache_reuse_after_source_is_removed(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    first = _run(paths, k=2)
    paths["smiles"].unlink()
    second = _run(paths, k=2)
    assert not first["cache_hit"] and second["cache_hit"]
    assert first["results"] == second["results"]


def test_output_and_cache_locations_are_validated(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    with pytest.raises(ValueError, match="data/"):
        _run(paths, output=tmp_path / "elsewhere.json")
    with pytest.raises(ValueError, match="data/"):
        _run(paths, cache_dir=tmp_path / "elsewhere")
