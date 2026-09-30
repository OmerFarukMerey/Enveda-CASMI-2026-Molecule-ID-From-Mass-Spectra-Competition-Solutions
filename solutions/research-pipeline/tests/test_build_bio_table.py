"""ChEBI + LIPID MAPS table rebuild: record rules, key definition, precedence, exclusions and the engine's schema."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import pickle
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdkit import Chem

from src.metric import canonicalize_smiles_to_ik14
from tools.build_bio_table import build, standardize

PRENYLPHENOL = "CC(C)=CCc1ccccc1O"
PYRROLONE = "CCCCCCCCCCCC1=CC(=O)CN1"  # plain InChIKey14 differs from the tautomer-canonical one
PHE_L, PHE_D = "N[C@@H](Cc1ccccc1)C(=O)O", "N[C@H](Cc1ccccc1)C(=O)O"


def _block(smiles: str) -> str:
    return Chem.MolToMolBlock(Chem.MolFromSmiles(smiles))


def _capped_block(smiles: str) -> str:
    """Hydroxyl H drawn as the crossing atom of a polymer SRU group (as in ChEBI polymer records): RDKit keeps it."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    hydrogen = next(atom for atom in mol.GetAtoms() if atom.GetSymbol() == "H" and atom.GetNeighbors()[0].GetSymbol() == "O")
    oxygen = hydrogen.GetNeighbors()[0].GetIdx()
    group = Chem.CreateMolSubstanceGroup(mol, "SRU")
    group.AddAtomWithIdx(oxygen)
    group.AddBondWithIdx(mol.GetBondBetweenAtoms(oxygen, hydrogen.GetIdx()).GetIdx())
    return Chem.MolToMolBlock(mol)


def _key(smiles: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]


def _sdf(records: list[tuple[str, str, str]]) -> str:
    return "".join(f"{block}> <{field}>\n{record_id}\n\n$$$$\n" for field, record_id, block in records)


@pytest.mark.parametrize(("smiles", "status"), [
    ("C[N+](C)(C)CC(=O)O.[Cl-]", "charge"),       # largest fragment is a cation
    ("CC[Sn](CC)(CC)Cl", "element"),
    ("CCCO", "heavy_atoms"),
    ("CCCCC", "mass"),                           # 72 Da
    ("C" * 100, "mass"),                         # 1,403 Da
])
def test_rejected_records(smiles: str, status: str) -> None:
    assert standardize(_block(smiles))[0] == status


def test_kept_records_use_largest_fragment_implicit_h_and_plain_inchikey() -> None:
    assert standardize(_block("C[N+](C)(C)CC(=O)[O-]")) == ("ok", _key("C[N+](C)(C)CC(=O)[O-]"), "C[N+](C)(C)CC(=O)[O-]")
    assert standardize(_block(f"{PRENYLPHENOL}.Cl.O")) == ("ok", _key(PRENYLPHENOL), PRENYLPHENOL)
    assert "[H]" in Chem.MolToSmiles(Chem.MolFromMolBlock(_capped_block(PRENYLPHENOL)))
    assert standardize(_capped_block(PRENYLPHENOL))[2] == PRENYLPHENOL
    status, key, _ = standardize(_block(PYRROLONE))
    assert status == "ok" and key == _key(PYRROLONE) != canonicalize_smiles_to_ik14(PYRROLONE)


def test_build_precedence_exclusions_and_engine_schema(tmp_path: Path) -> None:
    chebi = tmp_path / "chebi.sdf.gz"
    with gzip.open(chebi, "wt") as handle:
        handle.write(_sdf([("ChEBI ID", "CHEBI:1", _block(PHE_L)), ("ChEBI ID", "CHEBI:2", _block("CCCCCCCCO")),
                           ("ChEBI ID", "CHEBI:3", _block("CC[Sn](CC)(CC)Cl")),
                           ("ChEBI ID", "CHEBI:4", _block(PRENYLPHENOL))]))
    lmsd = tmp_path / "lmsd.zip"
    with zipfile.ZipFile(lmsd, "w") as archive:
        archive.writestr("structures.sdf", _sdf([("LM_ID", "LMFA1", _block(PHE_D)),
                                                 ("LM_ID", "LMFA2", _block("CCCCCCCCCCCCCCCC(=O)O")),
                                                 ("LM_ID", "LMFA3", _block(PYRROLONE))]))
    coconut = tmp_path / "coco_meta.pkl"
    coconut.write_bytes(pickle.dumps({"keys": np.array([_key("CCCCCCCCO")], dtype=object)}))
    train = tmp_path / "train.parquet"
    pq.write_table(pa.table({"inchikey14": [_key(PRENYLPHENOL), None]}), train)
    bits = tmp_path / "fp_bits.npy"
    np.save(bits, np.arange(6930, dtype=np.int64) + 1000)
    output = tmp_path / "data" / "bio"

    summary = build(chebi, lmsd, coconut, train, bits, output, workers=1)

    meta = pickle.loads((output / "bio_meta.pkl").read_bytes())
    fp, mass = np.load(output / "bio_fp.npy"), np.load(output / "bio_mass.npy")
    assert sorted(meta) == ["keys", "nbits", "smiles"] and meta["nbits"] == 6930
    assert meta["keys"].dtype == object and meta["smiles"].dtype == object
    assert fp.dtype == np.uint8 and fp.shape == (3, 867) and mass.dtype == np.float64
    assert list(mass) == sorted(mass)
    rows = dict(zip(meta["keys"], meta["smiles"]))
    assert rows == {_key(PHE_L): PHE_L, _key("CCCCCCCCCCCCCCCC(=O)O"): "CCCCCCCCCCCCCCCC(=O)O",
                    _key(PYRROLONE): PYRROLONE}                      # ChEBI record wins the shared key
    sources = pq.read_table(output / "bio_sources.parquet").to_pydict()
    assert dict(zip(sources["key"], sources["record_id"]))[_key(PHE_L)] == "CHEBI:1"
    assert summary["excluded_keys"] == {"coconut": 1, "train_not_coconut": 1}
    assert summary["duplicate_records"] == {"lmsd": 1} and summary["records"]["chebi"]["rejected_element"] == 1
    manifest = json.loads((output / "manifest.json").read_text())
    assert set(manifest["outputs"]) == {"bio_fp.npy", "bio_mass.npy", "bio_meta.pkl", "bio_sources.parquet"}
    with pytest.raises(ValueError, match="data/"):
        build(chebi, lmsd, coconut, train, bits, tmp_path / "elsewhere", workers=1)
