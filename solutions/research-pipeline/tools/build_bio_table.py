"""ChEBI + LIPID MAPS candidate table rebuilt from the upstream SDFs (drop-in for prvsiyan/chebi-lipidmaps-casmi26).

The fusion-v4n engine (`casmi_engine.build_pool`) appends this table to the COCONUT pool. The Kaggle dataset is
CC BY-NC-SA 4.0, its sources are CC BY 4.0 (ChEBI, LIPID MAPS LMSD), so the table is rebuilt from the sources with
the rules inferred from the original table:

1. molblock -> RDKit mol -> canonical SMILES -> parsed again (drops explicit H, re-perceives stereo);
2. largest fragment by heavy-atom count (first in canonical-SMILES order on ties);
3. keep net formal charge 0, elements within ELEMENTS, 5-120 heavy atoms, exact mass 100-1300 Da;
4. key = first block of the standard InChIKey (not tautomer-canonical, like the COCONUT table); the first record
   per key wins, ChEBI before LMSD, each in file order;
5. keys already in the COCONUT table (coco_meta.pkl) or in train.parquet `inchikey14` are dropped;
6. fingerprint and mass = the engine's `fp_and_mass` (ECFP4 4096 | ECFP6 4096 | RDKitFP 2048 | MACCS 167, the
   fp_bits.npy selection, packed) on the output SMILES; rows sorted by mass.

Writes bio_fp.npy, bio_mass.npy and bio_meta.pkl (same schema and dtypes as the original), bio_sources.parquet
(winning record per row) and manifest.json into --output, which must be under data/.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
from pathlib import Path
import pickle
import re
import sys
from time import perf_counter
from typing import IO
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.paths import DATA, RAW

ELEMENTS = frozenset({"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B", "Se"})
HEAVY_ATOMS = (5, 120)
MASS_DA = (100.0, 1300.0)
NBITS = 6930
SOURCES = {"chebi": "ChEBI ID", "lmsd": "LM_ID"}
CHUNK = 2000
LICENCES = {
    "chebi": {"licence": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/",
              "terms": "https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/LICENSE"},
    "lmsd": {"licence": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/",
             "terms": "https://www.lipidmaps.org/terms-of-use",
             "citation": "Conroy et al., Nucleic Acids Res. 52(D1):D1677 (2024), "
                         "https://academic.oup.com/nar/article/52/D1/D1677/7321986"},
    "fp_bits": {"licence": "CC BY 4.0", "url": "https://www.kaggle.com/datasets/prvsiyan/coconut-casmi26-candidates"},
}

_BITS: np.ndarray | None = None
_GENERATORS: tuple | None = None


def _under_data(path: Path) -> None:
    if "data" not in path.resolve().parts:
        raise ValueError("Bio table outputs must be under data/")


@contextmanager
def _open_sdf(path: Path) -> Iterator[IO[str]]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".sdf")]
            if len(members) != 1:
                raise ValueError(f"{path} must hold exactly one .sdf member, found {members}")
            with io.TextIOWrapper(archive.open(members[0]), encoding="utf-8", errors="replace") as handle:
                yield handle
    elif path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            yield handle
    else:
        with path.open(encoding="utf-8", errors="replace") as handle:
            yield handle


def sdf_records(path: Path, id_field: str) -> Iterator[tuple[str, str]]:
    """(record id, molblock) per SDF record, in file order."""
    pattern = re.compile(rf"^> +<{re.escape(id_field)}>[^\n]*\n([^\n]*)", re.M)
    with _open_sdf(path) as handle:
        lines: list[str] = []
        for line in handle:
            if not line.startswith("$$$$"):
                lines.append(line)
                continue
            record = "".join(lines)
            lines = []
            end = record.find("M  END")
            match = pattern.search(record, max(end, 0))
            yield (match.group(1).strip() if match else ""), (record[:end + 6] if end >= 0 else "")


def standardize(molblock: str) -> tuple[str, str, str]:
    """(status, key, smiles); status is "ok" or the first rule the record fails."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    try:
        mol = Chem.MolFromMolBlock(molblock) if molblock else None
        mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol)) if mol is not None else None
        if mol is None or mol.GetNumAtoms() == 0:
            return "parse", "", ""
        mol = max(Chem.GetMolFrags(mol, asMols=True), key=lambda fragment: fragment.GetNumHeavyAtoms())
        if Chem.GetFormalCharge(mol) != 0:
            return "charge", "", ""
        if any(atom.GetSymbol() not in ELEMENTS for atom in mol.GetAtoms()):
            return "element", "", ""
        if not HEAVY_ATOMS[0] <= mol.GetNumHeavyAtoms() <= HEAVY_ATOMS[1]:
            return "heavy_atoms", "", ""
        if not MASS_DA[0] <= rdMolDescriptors.CalcExactMolWt(mol) <= MASS_DA[1]:
            return "mass", "", ""
        key = Chem.MolToInchiKey(mol)[:14]
        if len(key) != 14:
            return "inchikey", "", ""
        return "ok", key, Chem.MolToSmiles(mol)
    except (RuntimeError, ValueError):
        return "parse", "", ""


def _standardize_chunk(molblocks: list[str]) -> list[tuple[str, str, str]]:
    from rdkit import rdBase

    rdBase.DisableLog("rdApp.*")
    return [standardize(block) for block in molblocks]


def _init_fingerprints(bits_path: str) -> None:
    global _BITS, _GENERATORS
    from rdkit import rdBase
    from rdkit.Chem import rdFingerprintGenerator

    rdBase.DisableLog("rdApp.*")
    _BITS = np.load(bits_path)
    _GENERATORS = (rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096),
                   rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096),
                   rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6))


def fingerprint_and_mass(smiles: str) -> tuple[np.ndarray, float] | None:
    """casmi_engine.fp_and_mass: packed selected bits of ECFP4|ECFP6|RDKitFP|MACCS and exact mass, None on failure.

    Descriptors.ExactMolWt and MACCSkeys.GenMACCSKeys are thin wrappers of the rdMolDescriptors calls used here.
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    if _BITS is None or _GENERATORS is None:
        raise RuntimeError("Fingerprint worker was not initialised")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        morgan2, morgan3, rdkit_fp = _GENERATORS
        bits = np.concatenate([morgan2.GetFingerprintAsNumPy(mol).astype(np.uint8),
                               morgan3.GetFingerprintAsNumPy(mol).astype(np.uint8),
                               rdkit_fp.GetFingerprintAsNumPy(mol).astype(np.uint8),
                               np.array(rdMolDescriptors.GetMACCSKeysFingerprint(mol), dtype=np.uint8)])[_BITS]
        return np.packbits(bits), float(rdMolDescriptors.CalcExactMolWt(mol))
    except (RuntimeError, ValueError):
        return None


def _fingerprint_chunk(smiles: list[str]) -> list[tuple[np.ndarray, float] | None]:
    return [fingerprint_and_mass(value) for value in smiles]


def _chunks(records: Iterator[tuple[str, str]], size: int) -> Iterator[tuple[list[str], list[str]]]:
    ids: list[str] = []
    blocks: list[str] = []
    for record_id, block in records:
        ids.append(record_id)
        blocks.append(block)
        if len(blocks) == size:
            yield ids, blocks
            ids, blocks = [], []
    if blocks:
        yield ids, blocks


def _standardize_source(executor: ProcessPoolExecutor, path: Path, id_field: str, workers: int,
                        ) -> list[tuple[str, str, str, str]]:
    """(record id, status, key, smiles) per record in file order, at most 2 × workers chunks in flight."""
    out: list[tuple[str, str, str, str]] = []
    pending: deque[tuple[list[str], Future]] = deque()
    for ids, blocks in _chunks(sdf_records(path, id_field), CHUNK):
        pending.append((ids, executor.submit(_standardize_chunk, blocks)))
        while len(pending) >= 2 * workers:
            done_ids, future = pending.popleft()
            out += [(record_id, *result) for record_id, result in zip(done_ids, future.result())]
    while pending:
        done_ids, future = pending.popleft()
        out += [(record_id, *result) for record_id, result in zip(done_ids, future.result())]
    return out


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _provenance(path: Path) -> dict:
    """Input description; provenance.json next to the input (written at download time) is embedded when present."""
    info: dict = {"path": str(path.resolve().relative_to(DATA.resolve()) if path.resolve().is_relative_to(
        DATA.resolve()) else path), "sha256": _sha256(path), "bytes": path.stat().st_size}
    record = path.parent / "provenance.json"
    if record.exists():
        info["provenance"] = json.loads(record.read_text())
    return info


def build(chebi: Path, lmsd: Path, coconut_meta: Path, train: Path, fp_bits: Path, output: Path,
          workers: int) -> dict:
    from rdkit import rdBase

    _under_data(output)
    started = perf_counter()
    bits = np.load(fp_bits)
    if bits.shape != (NBITS,):
        raise ValueError(f"{fp_bits} holds {bits.shape} bits, expected ({NBITS},)")
    with coconut_meta.open("rb") as handle:
        coconut_keys = set(pickle.load(handle)["keys"])
    train_keys = set(pq.read_table(train, columns=["inchikey14"]).column(0).drop_null().to_pylist())

    rows: dict[str, tuple[str, str, str]] = {}
    status: dict[str, Counter] = {}
    duplicates: Counter = Counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for source, path in (("chebi", chebi), ("lmsd", lmsd)):
            counts: Counter = Counter()
            for record_id, state, key, smiles in _standardize_source(executor, path, SOURCES[source], workers):
                counts["records"] += 1
                if state != "ok":
                    counts[f"rejected_{state}"] += 1
                elif key in rows:
                    duplicates[source] += 1
                else:
                    rows[key] = (smiles, source, record_id)
            status[source] = counts
    passed = {source: sum(1 for _, src, _ in rows.values() if src == source) for source in SOURCES}
    keys = [key for key in rows if key not in coconut_keys and key not in train_keys]
    excluded = {"coconut": sum(key in coconut_keys for key in rows),
                "train_not_coconut": sum(key in train_keys and key not in coconut_keys for key in rows)}
    smiles = [rows[key][0] for key in keys]
    chunks = [smiles[i:i + CHUNK] for i in range(0, len(smiles), CHUNK)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_fingerprints,
                             initargs=(str(fp_bits),)) as executor:
        results = [result for part in executor.map(_fingerprint_chunk, chunks) for result in part]

    kept = [(key, value, result) for key, value, result in zip(keys, smiles, results) if result is not None]
    mass = np.array([result[1] for _, _, result in kept], dtype=np.float64)
    order = np.argsort(mass, kind="stable")
    fp = np.stack([kept[i][2][0] for i in order]) if kept else np.zeros((0, (NBITS + 7) // 8), np.uint8)
    out_keys = np.asarray([kept[i][0] for i in order], dtype=object)
    out_smiles = np.asarray([kept[i][1] for i in order], dtype=object)

    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "bio_fp.npy", fp)
    np.save(output / "bio_mass.npy", mass[order])
    with (output / "bio_meta.pkl").open("wb") as handle:
        pickle.dump({"keys": out_keys, "smiles": out_smiles, "nbits": NBITS}, handle, protocol=4)
    pq.write_table(pa.table({"key": out_keys.tolist(), "source": [rows[k][1] for k in out_keys],
                             "record_id": [rows[k][2] for k in out_keys]}), output / "bio_sources.parquet")

    written = ["bio_fp.npy", "bio_mass.npy", "bio_meta.pkl", "bio_sources.parquet"]
    summary = {
        "rows": len(out_keys),
        "rows_by_source": dict(Counter(rows[k][1] for k in out_keys)),
        "records": {source: dict(counts) for source, counts in status.items()},
        "duplicate_records": dict(duplicates),
        "unique_keys_passing_filters": {"total": len(rows), **passed},
        "excluded_keys": excluded,
        "fingerprint_failed": len(keys) - len(kept),
        "mass_range": [float(mass.min()), float(mass.max())] if len(mass) else None,
        "seconds": round(perf_counter() - started, 1),
    }
    manifest = {
        "summary": summary,
        "rules": {"parse": "molblock -> MolToSmiles -> MolFromSmiles", "fragment": "largest by heavy atoms",
                  "net_charge": 0, "elements": sorted(ELEMENTS), "heavy_atoms": list(HEAVY_ATOMS),
                  "exact_mass_da": list(MASS_DA), "key": "standard InChIKey first block (not tautomer-canonical)",
                  "dedup": "first record per key: ChEBI then LMSD, file order",
                  "exclude": "keys in coco_meta.pkl or train.parquet inchikey14",
                  "fingerprint": "casmi_engine.fp_and_mass (ECFP4 4096|ECFP6 4096|RDKitFP 2048 maxPath 6|MACCS)"
                                 " -> fp_bits.npy, np.packbits", "order": "exact mass, stable"},
        "inputs": {"chebi": _provenance(chebi), "lmsd": _provenance(lmsd), "fp_bits": _provenance(fp_bits),
                   "coconut_meta": _provenance(coconut_meta), "train": _provenance(train)},
        "licences": LICENCES,
        "versions": {"rdkit": rdBase.rdkitVersion, "numpy": np.__version__, "python": sys.version.split()[0]},
        "outputs": {name: {"sha256": _sha256(output / name), "bytes": (output / name).stat().st_size}
                    for name in written},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chebi", type=Path, default=DATA / "external/chebi-2026-09-09/chebi.sdf.gz")
    parser.add_argument("--lmsd", type=Path, default=DATA / "external/lmsd-2026-09-30/LMSD.sdf.zip")
    parser.add_argument("--coconut-meta", type=Path,
                        default=DATA / "external/coconut-casmi26-prvsiyan/coco_meta.pkl")
    parser.add_argument("--fp-bits", type=Path, default=DATA / "external/coconut-casmi26-prvsiyan/fp_bits.npy")
    parser.add_argument("--train", type=Path, default=RAW / "train.parquet")
    parser.add_argument("--output", type=Path, default=DATA / "external/bio-rebuild-2026-10-01")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(build(args.chebi, args.lmsd, args.coconut_meta, args.train, args.fp_bits, args.output,
                           args.workers), sort_keys=True))


if __name__ == "__main__":
    main()
