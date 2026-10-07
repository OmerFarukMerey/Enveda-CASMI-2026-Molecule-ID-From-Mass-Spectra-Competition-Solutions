"""Fast CPU checks for sparse features, inference, and fingerprint ranking."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from src.fingerprints import FP_BITS, FP_BYTES, pack, unpack
from src.fpnet import (
    ADDUCTS, DENSE_DIM, FRAGMENT_BIN, MAX_PEAKS, N_FRAGMENT,
    FPNet, FPNetPredictor, featurize, fp_scores, save_model,
)


def test_featurize_filters_bins_and_dense_layout() -> None:
    feature = featurize(100.0, "[M+H]+", [20.01, 20.04, 60.0, 99.4, 99.6, 120.0],
                        [1.0, 4.0, 9.0, 16.0, 30.0, 40.0])
    assert feature is not None
    indices, values, dense = feature
    assert indices.dtype == np.int32 and values.dtype == np.float32
    assert int(20.01 / FRAGMENT_BIN) in indices
    assert values[np.where(indices == int(20.01 / FRAGMENT_BIN))[0][0]] == pytest.approx(0.5)
    assert N_FRAGMENT + int((100.0 - 60.0) / 0.1) in indices
    assert int(99.6 / FRAGMENT_BIN) not in indices
    assert dense.shape == (DENSE_DIM,)
    assert dense[0] == 1.0
    assert dense[1 + ADDUCTS.index("[M+H]+")] == 1.0
    assert dense[-1] == pytest.approx(4 / MAX_PEAKS)
    assert dense[1 + len(ADDUCTS) + 1] == pytest.approx((100 - 1.007276) / 1000, abs=1e-5)


def test_featurize_top_n_and_unusable_inputs() -> None:
    peaks = np.arange(1, MAX_PEAKS + 11, dtype=np.float64)
    feature = featurize(None, None, peaks, peaks)
    assert feature is not None
    indices, _, dense = feature
    assert int(1 / FRAGMENT_BIN) not in indices
    assert int((MAX_PEAKS + 10) / FRAGMENT_BIN) in indices
    assert dense[-1] == 1.0
    assert dense[0] == 0.0 and dense[1 + len(ADDUCTS)] == 1.0
    assert featurize(50.0, "[M+H]+", [49.6], [1.0]) is None
    assert featurize(None, None, [1.0], [0.0]) is None
    assert featurize(None, None, [1.0], []) is None
    assert featurize(None, None, [float("nan")], [1.0]) is None


def test_model_eval_and_save_load(tmp_path) -> None:
    torch.manual_seed(3)
    model = FPNet(hidden=24, blocks=1, dropout=0.25).eval()
    spectra: list[tuple[float | None, str | None, object, object]] = [
        (200.0, "[M+H]+", [51.0, 81.0], [1.0, 0.5]),
        (None, None, [], []), (150.0, "[M-H]-", [41.0], [1.0]),
    ]
    predictor = FPNetPredictor(model)
    first = predictor.logits(spectra, batch_size=2)
    second = predictor.logits(spectra, batch_size=1)
    assert first.shape == (3, FP_BITS) and first.dtype == np.float32
    np.testing.assert_allclose(first, second, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(first[1], 0)
    save_model(model, tmp_path, {"hidden": 24, "blocks": 1, "dropout": 0.25})
    restored = FPNetPredictor.load(tmp_path).logits(spectra, batch_size=2)
    np.testing.assert_array_equal(first, restored)


def test_fp_scores_matches_dot_product() -> None:
    rng = np.random.default_rng(42)
    bits = rng.integers(0, 2, size=(7, FP_BITS), dtype=np.uint8)
    logits = rng.normal(size=FP_BITS).astype(np.float32)
    packed = pack(bits)
    assert packed.shape == (7, FP_BYTES)
    expected = (unpack(packed) * logits).sum(axis=1)
    np.testing.assert_allclose(fp_scores(logits, packed), expected, rtol=2e-5, atol=5e-4)


def test_tiny_synthetic_task_ranks_true_fingerprint() -> None:
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        model = FPNet(hidden=32, blocks=1, dropout=0.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        bits = np.zeros((3, FP_BITS), dtype=np.uint8)
        for label in range(3):
            bits[label, label * 240: (label + 1) * 240] = 1
        packed = pack(bits)
        mzs = [41.0, 71.0, 101.0]
        for _ in range(140):
            labels = rng.integers(0, 3, size=12)
            indices = torch.tensor([int(mzs[i] / FRAGMENT_BIN) for i in labels], dtype=torch.long)
            offsets = torch.arange(12, dtype=torch.long)
            values = torch.ones(12)
            dense = torch.zeros((12, DENSE_DIM))
            target = torch.as_tensor(bits[labels].astype(np.float32))
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(indices, offsets, values, dense), target)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            for label, mz in enumerate(mzs):
                z = model(torch.tensor([int(mz / FRAGMENT_BIN)]), torch.tensor([0]),
                          torch.ones(1), torch.zeros((1, DENSE_DIM)))[0].numpy()
                assert int(np.argmax(fp_scores(z, packed))) == label
    finally:
        torch.set_num_threads(old_threads)
