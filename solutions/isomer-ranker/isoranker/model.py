"""Isomer ranker network: per-spectrum transformer, permutation-invariant set pooling, fingerprint MLP, losses, checkpoints.

Scores: 'contrastive' = scaled cosine between the spectrum-set and molecule embeddings; 'bce' = log-likelihood of the
candidate fingerprint under fingerprint logits predicted from the spectrum set.
"""
import math
from itertools import pairwise

import torch
import torch.nn.functional as F
from torch import nn

from .constants import FP_BITS, MAX_PEAKS, TEST_ADDUCTS

DEFAULTS = {'d': 256, 'layers': 4, 'heads': 8, 'ff': 1024, 'dropout': 0.1, 'emb': 256, 'pool': 'attention',
            'mode': 'contrastive', 'lambda_bce': 0.5, 'n_freq': 64}
MAX_LOGIT_SCALE = math.log(100.0)
SPECTRUM_KEYS = ('mz', 'it', 'peak_mask', 'precursor', 'adduct', 'mode', 'instr', 'ce', 'ce_missing')


class Fourier(nn.Module):
    """[sin, cos](2π x / λ) for wavelengths λ = 10**linspace(lo, hi, n_freq); output (..., 2 * n_freq)."""

    def __init__(self, n_freq=64, lo=-2.0, hi=3.0):
        super().__init__()
        self.register_buffer('omega', 2 * math.pi / torch.logspace(lo, hi, n_freq), persistent=False)

    def forward(self, x):
        a = x.float().unsqueeze(-1) * self.omega
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


class SpectrumEncoder(nn.Module):
    """Transformer over [global token, peak tokens] of each spectrum; returns the final-LayerNorm global token [N, d]."""

    def __init__(self, d=256, layers=4, heads=8, ff=1024, dropout=0.1, n_freq=64):
        super().__init__()
        self.fourier = Fourier(n_freq)
        self.peak_in = nn.Linear(4 * n_freq + 2, d)
        self.prec_in = nn.Linear(2 * n_freq, d)
        self.adduct = nn.Embedding(len(TEST_ADDUCTS), d)
        self.mode = nn.Embedding(2, d)
        self.instr = nn.Embedding(4, d)
        self.ce_in = nn.Linear(2, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, mz, it, peak_mask, precursor, adduct, mode, instr, ce, ce_missing):
        """Inputs [N, P] (mz, it, peak_mask) and [N] (the rest); padded peaks have peak_mask False."""
        neutral_loss = (precursor.unsqueeze(-1) - mz).clamp(min=0)
        it = it.float()
        peaks = self.peak_in(torch.cat([self.fourier(mz), self.fourier(neutral_loss), it.sqrt().unsqueeze(-1),
                                        it.unsqueeze(-1)], dim=-1))
        glob = (self.prec_in(self.fourier(precursor)) + self.adduct(adduct) + self.mode(mode) + self.instr(instr)
                + self.ce_in(torch.stack([ce.float() / 100, ce_missing.float()], dim=-1)))
        x = torch.cat([glob.unsqueeze(1), peaks], dim=1)
        pad = torch.cat([torch.zeros_like(peak_mask[:, :1]), ~peak_mask], dim=1)
        return self.norm(self.encoder(x, src_key_padding_mask=pad)[:, 0])


class SetPool(nn.Module):
    """Permutation-invariant pooling of [B, S, d] spectrum embeddings; padded slots (spec_mask False) are ignored."""

    def __init__(self, d, mode='attention', heads=4):
        super().__init__()
        if mode not in ('attention', 'mean'):
            raise ValueError(f'unknown pool mode {mode!r}')
        self.kind = mode
        if mode == 'attention':
            self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.attn = nn.MultiheadAttention(d, heads, batch_first=True)

    def forward(self, x, spec_mask):
        if self.kind == 'mean':
            m = spec_mask.unsqueeze(-1).to(x.dtype)
            return (x * m).sum(1) / m.sum(1).clamp(min=1)
        q = self.query.expand(x.shape[0], -1, -1).to(x.dtype)
        return self.attn(q, x, x, key_padding_mask=~spec_mask, need_weights=False)[0][:, 0]


class MoleculeEncoder(nn.Module):
    """MLP from a 0/1 fingerprint to a d_out embedding."""

    def __init__(self, in_bits=FP_BITS, d_out=256, hidden=(1024, 512), dropout=0.1):
        super().__init__()
        dims, parts = (in_bits, *hidden), []
        for a, b in pairwise(dims):
            parts += [nn.Linear(a, b), nn.GELU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*parts, nn.Linear(dims[-1], d_out))

    def forward(self, fp):
        return self.net(fp)


class IsoRanker(nn.Module):
    """Spectrum-set ↔ molecule ranker; see DEFAULTS for the config keys."""

    def __init__(self, config=None):
        super().__init__()
        unknown = set(config or {}) - set(DEFAULTS)
        if unknown:
            raise ValueError(f'unknown config keys {sorted(unknown)}')
        self.config = c = {**DEFAULTS, **(config or {})}
        if c['mode'] not in ('contrastive', 'bce'):
            raise ValueError(f"unknown mode {c['mode']!r}")
        d, emb, dropout = int(c['d']), int(c['emb']), float(c['dropout'])
        self.lambda_bce = float(c['lambda_bce'])
        self.spectrum = SpectrumEncoder(d, int(c['layers']), int(c['heads']), int(c['ff']), dropout, int(c['n_freq']))
        self.pool = SetPool(d, str(c['pool']))
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, emb))
        self.molecule = MoleculeEncoder(FP_BITS, emb, dropout=dropout)
        self.fp_head = nn.Sequential(nn.Linear(d, 1024), nn.GELU(), nn.Linear(1024, FP_BITS))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def scale(self):
        return self.logit_scale.clamp(max=MAX_LOGIT_SCALE).exp()

    def encode_spectra(self, batch):
        """(z_spec [B, emb] L2-normalised, h [B, d]) from padded [B, S, P] spectra tensors."""
        spec_mask = batch['spec_mask']
        b, s = spec_mask.shape
        flat = spec_mask.reshape(-1).nonzero().squeeze(1)
        args = [batch[k].reshape(b * s, *batch[k].shape[2:])[flat] for k in SPECTRUM_KEYS]
        e = self.spectrum(*args)
        x = e.new_zeros(b * s, e.shape[-1]).index_copy(0, flat, e).view(b, s, -1)
        h = self.pool(x, spec_mask)
        return self.embed(h), h

    def embed(self, h):
        return F.normalize(self.proj(h).float(), dim=-1)

    def encode_molecules(self, fp):
        """L2-normalised molecule embeddings [M, emb] from 0/1 fingerprints [M, FP_BITS]."""
        return F.normalize(self.molecule(fp).float(), dim=-1)

    def fp_logits(self, h):
        return self.fp_head(h)

    def score_pairs(self, h, owner, fp):
        """Score [M] of fingerprints fp [M, FP_BITS] against set embeddings h[owner] (h [B, d], owner long [M])."""
        if self.config['mode'] == 'contrastive':
            return self.scale() * (self.embed(h)[owner] * self.encode_molecules(fp)).sum(-1)
        logits = self.fp_logits(h).float()[owner]
        return (fp.float() * logits).sum(-1) - F.softplus(logits).sum(-1)

    def score(self, batch_or_h, fp):
        """Scores [B, C] of candidate fingerprints fp [B, C, FP_BITS] for a spectra batch dict or h [B, d]."""
        h = self.encode_spectra(batch_or_h)[1] if isinstance(batch_or_h, dict) else batch_or_h
        b, c = fp.shape[:2]
        owner = torch.arange(b, device=fp.device).repeat_interleave(c)
        return self.score_pairs(h, owner, fp.reshape(b * c, -1)).view(b, c)

    def contrastive_logits(self, batch, z=None):
        """[B, 1 + k_neg + B] logits: positive, own negatives, in-batch positives (-inf for self and same pos_ikey)."""
        if z is None:
            z = self.encode_spectra(batch)[0]
        b, k = batch['neg_fp'].shape[:2]
        z_pos = self.encode_molecules(batch['pos_fp'])
        z_neg = self.encode_molecules(batch['neg_fp'].reshape(b * k, -1)).view(b, k, -1)
        scale = self.scale()
        own = scale * torch.cat([(z * z_pos).sum(-1, keepdim=True), torch.einsum('be,bke->bk', z, z_neg)], dim=1)
        ids = {key: i for i, key in enumerate(dict.fromkeys(batch['pos_ikey']))}
        ids = torch.tensor([ids[key] for key in batch['pos_ikey']], device=z.device)
        cross = (scale * z @ z_pos.T).masked_fill(ids[:, None] == ids[None, :], float('-inf'))
        return torch.cat([own, cross], dim=1)

    def loss(self, batch):
        """(loss, stats) for a training batch from dataset.collate."""
        z, h = self.encode_spectra(batch)
        target = batch['pos_fp']
        bce = F.binary_cross_entropy_with_logits(self.fp_logits(h).float(), target)
        k = batch['neg_fp'].shape[1]
        if self.config['mode'] == 'contrastive':
            logits = self.contrastive_logits(batch, z)
            ce = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=logits.device))
            loss = ce + self.lambda_bce * bce
            own = logits[:, :1 + k]
            stats = {'ce': float(ce.detach())}
        else:
            loss = bce
            own = self.score(h, torch.cat([target.unsqueeze(1), batch['neg_fp']], dim=1))
            stats = {}
        own = own.detach()
        top1 = (own[:, 0] > own[:, 1:].max(1).values).float().mean()
        stats.update(loss=float(loss.detach()), bce=float(bce.detach()), top1=float(top1),
                     logit_scale=float(self.scale().detach()))
        return loss, stats


def _constants():
    return {'FP_BITS': FP_BITS, 'MAX_PEAKS': MAX_PEAKS, 'TEST_ADDUCTS': list(TEST_ADDUCTS)}


def save(path, model, config, extra=None):
    """Write a checkpoint {state_dict, config, extra, constants}."""
    torch.save({'state_dict': model.state_dict(), 'config': dict(config), 'extra': extra or {},
                'constants': _constants()}, path)


def load(path, map_location='cpu'):
    """(model in eval mode, config, extra) from a checkpoint; ValueError if its constants differ from this code's."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if ckpt['constants'] != _constants():
        raise ValueError(f"checkpoint constants {ckpt['constants']} differ from {_constants()}")
    model = IsoRanker(ckpt['config'])
    model.load_state_dict(ckpt['state_dict'])
    return model.eval(), ckpt['config'], ckpt['extra']
