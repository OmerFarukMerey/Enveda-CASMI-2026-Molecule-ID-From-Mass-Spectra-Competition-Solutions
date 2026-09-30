"""Sparse spectrum to structure-fingerprint logits and candidate scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn

from src.adducts import neutral_mass
from src.fingerprints import FP_BITS, FP_BYTES
from src.library_search import positive_float

FRAGMENT_BIN = 0.1
FRAGMENT_MAX = 1500.0
LOSS_BIN = 0.1
LOSS_MAX = 500.0
MAX_PEAKS = 64
N_FRAGMENT = int(FRAGMENT_MAX / FRAGMENT_BIN)
N_LOSS = int(LOSS_MAX / LOSS_BIN)
ADDUCTS: tuple[str, ...] = (
    "[M+H]+", "[M-H]-", "[2M+Na]+", "[M+Na]+", "[2M+H]+",
    "[M+CH2O2-H]-", "[2M-H]-", "[M+NH4]+", "[M+Cl]-",
    "[M-H2O+H]+", "[M+K]+", "[M]+", "[M+C2H4O2-H]-",
    "[M-2H2O+H]+", "[M+2H]2+", "[2M+Na-2H]-",
    "[2M+CH2O2-H]-", "[M-H2O]+", "[M-CH3]-", "[M-2H]-",
)
DENSE_DIM = 1 + len(ADDUCTS) + 1 + 1 + 16 + 1
_SCALES = np.geomspace(10.0, 1000.0, 8)


def featurize(
    precursor_mz: float | None, adduct: str | None, mzs: object, intensities: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Keep the strongest valid peaks and bin fragments and neutral losses."""
    precursor = positive_float(precursor_mz)
    if precursor_mz is not None and precursor is None:
        return None
    try:
        mz = np.asarray(mzs, dtype=np.float64)
        intensity = np.asarray(intensities, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if mz.ndim != 1 or intensity.ndim != 1 or mz.size != intensity.size:
        return None
    valid = np.flatnonzero(
        np.isfinite(mz) & (mz > 0) & (mz <= FRAGMENT_MAX)
        & np.isfinite(intensity) & (intensity > 0)
        & (mz <= precursor - 0.5 if precursor is not None else True)
    )
    if valid.size == 0:
        return None
    order = np.lexsort((valid, mz[valid], -intensity[valid]))
    kept = valid[order[:MAX_PEAKS]]
    weights = np.sqrt(intensity[kept] / np.max(intensity[kept])).astype(np.float32)
    bins: dict[int, float] = {}
    for peak, weight in zip(mz[kept], weights):
        fragment = min(int(peak / FRAGMENT_BIN), N_FRAGMENT - 1)
        bins[fragment] = max(bins.get(fragment, 0.0), float(weight))
        if precursor is not None:
            loss = precursor - peak
            if 0 < loss < LOSS_MAX:
                index = N_FRAGMENT + int(loss / LOSS_BIN)
                bins[index] = max(bins.get(index, 0.0), float(weight))
    indices = np.fromiter(sorted(bins), dtype=np.int32)
    values = np.asarray([bins[int(i)] for i in indices], dtype=np.float32)
    dense = np.zeros(DENSE_DIM, dtype=np.float32)
    if isinstance(adduct, str):
        dense[0] = float(adduct.endswith("+")) - float(adduct.endswith("-"))
    dense[1 + (ADDUCTS.index(adduct) if adduct in ADDUCTS else len(ADDUCTS))] = 1.0
    mass = 0.0
    if precursor is not None and isinstance(adduct, str):
        try:
            mass = neutral_mass(precursor, adduct)
        except ValueError:
            pass
    dense[1 + len(ADDUCTS) + 1] = mass / 1000.0
    phases = mass / _SCALES
    dense[1 + len(ADDUCTS) + 2:-1:2] = np.sin(phases)
    dense[1 + len(ADDUCTS) + 3:-1:2] = np.cos(phases)
    dense[-1] = kept.size / MAX_PEAKS
    return indices, values, dense


class _ResidualBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class FPNet(nn.Module):
    def __init__(self, hidden: int = 1024, blocks: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.hidden = hidden
        self.blocks_count = blocks
        self.dropout = dropout
        self.peaks = nn.EmbeddingBag(N_FRAGMENT + N_LOSS, hidden, mode="sum")
        self.dense = nn.Linear(DENSE_DIM, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.blocks = nn.Sequential(*[_ResidualBlock(hidden, dropout) for _ in range(blocks)])
        self.output = nn.Linear(hidden, FP_BITS)

    def forward(
        self, indices: torch.Tensor, offsets: torch.Tensor,
        values: torch.Tensor, dense: torch.Tensor,
    ) -> torch.Tensor:
        x = self.peaks(indices, offsets, per_sample_weights=values) + self.dense(dense)
        return self.output(self.blocks(torch.nn.functional.gelu(self.norm(x))))


def _collate(
    features: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    items = list(features)
    lengths = np.asarray([len(item[0]) for item in items], dtype=np.int64)
    offsets = np.empty(len(items), dtype=np.int64)
    if len(items):
        offsets[0] = 0
        offsets[1:] = np.cumsum(lengths[:-1])
    indices = np.concatenate([item[0] for item in items])
    values = np.concatenate([item[1] for item in items])
    dense = np.stack([item[2] for item in items])
    return (
        torch.as_tensor(indices.astype(np.int64), device=device),
        torch.as_tensor(offsets, device=device),
        torch.as_tensor(values, device=device),
        torch.as_tensor(dense, device=device),
    )


class FPNetPredictor:
    def __init__(self, model: FPNet, device: str = "cpu") -> None:
        self.model = model.to(device).eval()
        self.device = device

    @classmethod
    def load(cls, directory: Path, device: str = "cpu") -> FPNetPredictor:
        config = json.loads((directory / "config.json").read_text())
        model = FPNet(config["hidden"], config["blocks"], config["dropout"])
        model.load_state_dict(torch.load(directory / "model.pt", map_location=device, weights_only=True))
        return cls(model, device)

    def logits(
        self, spectra: list[tuple[float | None, str | None, object, object]],
        batch_size: int = 512,
    ) -> np.ndarray:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        result = np.zeros((len(spectra), FP_BITS), dtype=np.float32)
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(spectra), batch_size):
                features = [featurize(*item) for item in spectra[start:start + batch_size]]
                rows = [i for i, feature in enumerate(features) if feature is not None]
                if not rows:
                    continue
                usable = [features[i] for i in rows]
                batch = _collate((f for f in usable if f is not None), self.device)
                logits = self.model(*batch).cpu().numpy().astype(np.float32)
                result[np.asarray(rows) + start] = logits
        return result


def fp_scores(z: np.ndarray, packed: np.ndarray) -> np.ndarray:
    """The candidate-dependent term of the Bernoulli log likelihood."""
    weights = np.asarray(z, dtype=np.float32)
    candidates = np.asarray(packed, dtype=np.uint8)
    if weights.shape != (FP_BITS,) or candidates.ndim != 2 or candidates.shape[1] != FP_BYTES:
        raise ValueError("Expected one logit vector and (candidates, FP_BYTES) packed bits")
    # A 256-entry lookup per packed byte avoids materializing dense candidate bits.
    bit_values = (np.arange(256, dtype=np.uint8)[:, None] >> np.arange(7, -1, -1)) & 1
    padded = np.zeros(FP_BYTES * 8, dtype=np.float32)
    padded[:FP_BITS] = weights
    lookup = bit_values.astype(np.float32) @ padded.reshape(FP_BYTES, 8).T
    scores = np.zeros(candidates.shape[0], dtype=np.float32)
    for byte in range(FP_BYTES):
        scores += lookup[candidates[:, byte], byte]
    return scores


def save_model(model: FPNet, directory: Path, config: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    torch.save({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}, directory / "model.pt")
    (directory / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
