"""Small, explicit analog index cases with a synthetic training parquet."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.analogs import AnalogIndex, AnalogSettings


def _train(path: Path) -> None:
    # A's non-TOF row has more peaks, but its TOF row must represent it.
    rows = [
        ("AAAAAAAAAAAAAA", "CCO", "[M+H]+", 101.0, "orbitrap", [20, 30, 40, 45], [1, 1, 1, 1]),
        ("AAAAAAAAAAAAAA", "CCO", "[M+H]+", 101.0, "timsTOF", [20, 30, 40], [1, 1, 1]),
        ("AAAAAAAAAAAAAA", "CCO", "[M+H]+", 101.0, "QTOF", [20, 30, 40], [1, 1, 1]),
        ("BBBBBBBBBBBBBB", "CCC", "[M+H]+", 126.0, "QTOF", [45, 55, 65], [1, 1, 1]),
        ("CCCCCCCCCCCCCC", "CCN", "[M-H]-", 99.0, "QTOF", [20, 30, 40], [1, 1, 1]),
        ("DDDDDDDDDDDDDD", "c1ccccc1", "[M+H]+", 401.0, "QTOF", [20, 30, 40], [1, 1, 1]),
        ("EEEEEEEEEEEEEE", "CCCl", "[M+H]+", 101.0, "QTOF", [20, 30, 40], [1, 1, 1]),
        ("FFFFFFFFFFFFFF", "CCF", "unsupported", 101.0, "QTOF", [20, 30, 40], [1, 1, 1]),
        ("GGGGGGGGGGGGGG", "CCBr", "[M+H]+", 101.0, "QTOF", [20, 30], [1, 1]),
    ]
    pq.write_table(pa.table({
        "ingest_lib": ["source"] * len(rows),
        "inchikey14": [row[0] for row in rows],
        "normalized_smiles": [row[1] for row in rows],
        "adduct": [row[2] for row in rows],
        "precursor_mz": [row[3] for row in rows],
        "instrument_type": [row[4] for row in rows],
        "ms2_mzs": pa.array([row[5] for row in rows], type=pa.list_(pa.float64())),
        "ms2_normalized_intensities": pa.array([row[6] for row in rows],
                                               type=pa.list_(pa.float64())),
    }), path)


def test_selection_restrictions_and_propagation(tmp_path: Path) -> None:
    train = tmp_path / "train.parquet"
    _train(train)
    index = AnalogIndex.build(train, lambda row, key, source: row != 6,
                              AnalogSettings(max_mass_shift=30.0), workers=1)
    assert index.representative_rows == [1, 3, 4, 5]
    assert "EEEEEEEEEEEEEE" not in index.keys
    assert "FFFFFFFFFFFFFF" not in index.keys
    assert "GGGGGGGGGGGGGG" not in index.keys

    query = (101.0, "[M+H]+", [20.0, 30.0, 40.0], [1.0, 1.0, 1.0])
    analogs = index.analogs(*query)
    assert analogs[0] == (index.keys.index("AAAAAAAAAAAAAA"), pytest.approx(1.0))
    assert index.score_candidates(analogs, ["CCO"])[0] == pytest.approx(1.0)
    assert index.score_candidates(analogs, ["not_smiles"]) == [-1.0]
    assert index.score_candidates([], ["CCO", "not_smiles"]) == [0.0, -1.0]
    assert all(index.keys[sid] != "CCCCCCCCCCCCCC" for sid, _ in analogs)
    assert all(index.keys[sid] != "DDDDDDDDDDDD" for sid, _ in analogs)

    without_a = index.analogs(*query, exclude_keys=frozenset({"AAAAAAAAAAAAAA"}))
    assert without_a == [(index.keys.index("BBBBBBBBBBBBBB"), pytest.approx(1.0))]
    assert index.score_candidates(without_a, ["CCC"])[0] == pytest.approx(1.0)
    assert index.analogs(101.0, "[M+H]+", [20, 30, 40], [1, 1, 1],
                         frozenset({"AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"})) == []

    narrow = AnalogIndex.build(train, lambda row, key, source: row != 6,
                               AnalogSettings(max_mass_shift=10.0), workers=1)
    assert narrow.analogs(*query, exclude_keys=frozenset({"AAAAAAAAAAAAAA"})) == []


def test_saved_index_is_self_contained(tmp_path: Path) -> None:
    train = tmp_path / "train.parquet"
    _train(train)
    index = AnalogIndex.build(train, lambda row, key, source: row != 6,
                              AnalogSettings(max_mass_shift=30.0), workers=1)
    directory = tmp_path / "index"
    index.save(directory)
    train.unlink()
    restored = AnalogIndex.load(directory)
    query = (101.0, "[M+H]+", [20.0, 30.0, 40.0], [1.0, 1.0, 1.0])
    original = index.analogs(*query)
    loaded = restored.analogs(*query)
    assert loaded == original
    assert restored.score_candidates(loaded, ["CCO", "CCC", "bad_smiles"]) == (
        index.score_candidates(original, ["CCO", "CCC", "bad_smiles"])
    )
