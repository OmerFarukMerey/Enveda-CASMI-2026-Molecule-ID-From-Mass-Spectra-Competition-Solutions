"""Behavioural tests of the isomer ranker network: set pooling invariances, empty spectra, losses, masking, checkpoints."""
import numpy as np
import pytest
import torch
from isoranker import dataset, model
from isoranker.constants import FP_BITS

SMALL = {'d': 32, 'layers': 1, 'heads': 4, 'ff': 64, 'emb': 16, 'dropout': 0.0, 'n_freq': 8}


def _spectrum(rng, n_peaks, adduct=0, ce=20.0):
    prec = float(rng.uniform(200, 400))
    mz = np.sort(rng.uniform(50, prec, n_peaks)).astype(np.float32)
    it = rng.uniform(0.01, 1, n_peaks).astype(np.float16)
    return mz, it, prec, adduct, 1, 0, ce, 1


def _batch(rng, n=4, k=3, ikeys=None, fp_density=0.1):
    spectra = [[_spectrum(rng, int(rng.integers(3, 12)), adduct=int(rng.integers(0, 10)))
                for _ in range(int(rng.integers(1, 4)))] for _ in range(n)]
    batch = dataset.spectra_tensors(spectra)
    batch['pos_fp'] = torch.from_numpy((rng.random((n, FP_BITS)) < fp_density).astype(np.float32))
    batch['neg_fp'] = torch.from_numpy((rng.random((n, k, FP_BITS)) < fp_density).astype(np.float32))
    batch['pos_ikey'] = ikeys or [f'K{i}' for i in range(n)]
    return batch


@pytest.mark.parametrize('mode', ['attention', 'mean'])
def test_set_pool_permutation_and_padding_invariant(mode):
    torch.manual_seed(0)
    pool = model.SetPool(16, mode).eval()
    x = torch.randn(2, 3, 16)
    mask = torch.tensor([[True, True, True], [True, True, False]])
    out = pool(x, mask)
    perm = torch.tensor([2, 0, 1])
    perm_out = pool(x[:, perm], mask[:, perm])
    assert torch.allclose(out, perm_out, atol=1e-6)
    padded = torch.cat([x, torch.randn(2, 1, 16) * 100], dim=1)
    pad_mask = torch.cat([mask, torch.zeros(2, 1, dtype=torch.bool)], dim=1)
    assert torch.allclose(out, pool(padded, pad_mask), atol=1e-6)
    # Slot 2 of molecule 1 is padding: its content must not matter.
    x2 = x.clone()
    x2[1, 2] = 1e3
    assert torch.allclose(out, pool(x2, mask), atol=1e-6)


def test_spectrum_encoder_zero_peak_spectrum():
    torch.manual_seed(0)
    enc = model.SpectrumEncoder(d=32, layers=1, heads=4, ff=64, dropout=0.0, n_freq=8).eval()
    rng = np.random.default_rng(0)
    empty = (np.empty(0, np.float32), np.empty(0, np.float16), 300.0, 2, 0, 1, float('nan'), 0)
    t = dataset.spectra_tensors([[empty], [_spectrum(rng, 5)]])
    args = [t[k][:, 0] for k in model.SPECTRUM_KEYS]
    out = enc(*args)
    assert out.shape == (2, 32)
    assert torch.isfinite(out).all()
    alone = enc(*[a[:1] for a in args])
    assert torch.allclose(out[:1], alone, atol=1e-5)


@pytest.mark.parametrize('mode', ['contrastive', 'bce'])
def test_loss_decreases_when_overfitting(mode):
    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    batch = _batch(rng, n=6, k=4)
    net = model.IsoRanker({**SMALL, 'mode': mode})
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    first, last = None, None
    for _ in range(30):
        loss, stats = net.loss(batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = stats['loss'] if first is None else first
        last = stats['loss']
    assert last < 0.7 * first
    assert 0.0 <= stats['top1'] <= 1.0


def test_in_batch_duplicate_positive_is_masked():
    torch.manual_seed(0)
    rng = np.random.default_rng(2)
    k = 3
    batch = _batch(rng, n=3, k=k, ikeys=['SAME', 'SAME', 'OTHER'])
    net = model.IsoRanker(SMALL).eval()
    logits = net.contrastive_logits(batch)
    assert logits.shape == (3, 1 + k + 3)
    cross = logits[:, 1 + k:]
    expected_masked = torch.tensor([[True, True, False], [True, True, False], [False, False, True]])
    assert torch.equal(torch.isinf(cross), expected_masked)
    assert torch.isfinite(logits[:, :1 + k]).all()
    loss, _ = net.loss(batch)
    assert torch.isfinite(loss)
    # The duplicate's positive fingerprint never acts as a negative for instance 0.
    other = dict(batch, pos_fp=batch['pos_fp'].clone())
    other['pos_fp'][1] = 1.0
    assert torch.equal(net.contrastive_logits(other)[0, :1 + k], logits[0, :1 + k])
    assert torch.isinf(net.contrastive_logits(other)[0, 1 + k + 1])


@pytest.mark.parametrize('mode', ['contrastive', 'bce'])
def test_score_ranks_candidates_per_molecule(mode):
    torch.manual_seed(0)
    rng = np.random.default_rng(3)
    batch = _batch(rng, n=2, k=3)
    net = model.IsoRanker({**SMALL, 'mode': mode}).eval()
    fp = torch.cat([batch['pos_fp'].unsqueeze(1), batch['neg_fp']], dim=1)
    with torch.no_grad():
        scores = net.score(batch, fp)
        single = net.score({k: v[1:] if torch.is_tensor(v) else v for k, v in batch.items()}, fp[1:])
    assert scores.shape == (2, 4)
    assert torch.allclose(scores[1:], single, atol=1e-4)


def test_save_load_round_trip(tmp_path, monkeypatch):
    torch.manual_seed(0)
    rng = np.random.default_rng(4)
    batch = _batch(rng, n=2, k=3)
    net = model.IsoRanker({**SMALL, 'pool': 'mean'}).eval()
    fp = batch['neg_fp']
    with torch.no_grad():
        before = net.score(batch, fp)
    path = tmp_path / 'm.pt'
    model.save(path, net, net.config, {'step': 7})
    loaded, config, extra = model.load(path)
    assert config['pool'] == 'mean' and extra == {'step': 7}
    with torch.no_grad():
        assert torch.equal(loaded.score(batch, fp), before)
    monkeypatch.setattr(model, 'MAX_PEAKS', 64)
    with pytest.raises(ValueError, match='constants'):
        model.load(path)
