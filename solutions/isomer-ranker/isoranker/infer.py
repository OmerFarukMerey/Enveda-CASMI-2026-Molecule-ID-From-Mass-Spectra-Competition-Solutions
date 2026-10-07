"""Inference: score packed candidate fingerprints against a molecule's spectra with a trained IsoRanker checkpoint."""
import contextlib

import numpy as np
import torch

from . import model as model_lib
from .dataset import spectra_tensors, unpack_bits

MAX_SPECTRA = 16
CHUNK = 4096


def pick_device(name=None):
    """torch.device for 'cuda'|'mps'|'cpu', or the best available (cuda > mps > cpu) for None/'auto'."""
    if name in (None, 'auto'):
        name = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    return torch.device(name)


def autocast(device):
    """fp16 autocast on CUDA, a no-op context elsewhere."""
    if device.type == 'cuda':
        return torch.autocast('cuda', dtype=torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def score_items(net, items, device, batch=64, chunk=CHUNK):
    """Scores (float32 [C] per item) for (spectra, cand_fp_packed uint8 [C, FP_BYTES]) items; NaN when no spectra."""
    was_training = net.training
    net.eval()
    out = [None] * len(items)
    try:
        for a in range(0, len(items), batch):
            part = list(range(a, min(a + batch, len(items))))
            live = [i for i in part if len(items[i][0])]
            for i in part:
                if not len(items[i][0]):
                    out[i] = np.full(len(items[i][1]), np.nan, np.float32)
            if not live:
                continue
            t = spectra_tensors([list(items[i][0])[:MAX_SPECTRA] for i in live])
            t = {k: v.to(device) for k, v in t.items()}
            fps = [np.asarray(items[i][1], dtype=np.uint8) for i in live]
            sizes = [len(f) for f in fps]
            packed = torch.from_numpy(np.concatenate(fps)) if sum(sizes) else torch.empty(0, 0, dtype=torch.uint8)
            owner = torch.repeat_interleave(torch.arange(len(live)), torch.tensor(sizes))
            scores = []
            with autocast(device):
                h = net.encode_spectra(t)[1]
                for c in range(0, len(owner), chunk):
                    fp = unpack_bits(packed[c:c + chunk].to(device))
                    scores.append(net.score_pairs(h, owner[c:c + chunk].to(device), fp).float().cpu())
            flat = torch.cat(scores).numpy() if scores else np.empty(0, np.float32)
            for i, piece in zip(live, np.split(flat, np.cumsum(sizes)[:-1])):
                out[i] = piece.astype(np.float32)
    finally:
        net.train(was_training)
    return out


class Scorer:
    """A loaded checkpoint on a device; scores candidate fingerprints for spectrum-tuple lists (≤ 16 spectra used)."""

    def __init__(self, checkpoint_path, device=None):
        self.device = pick_device(device)
        net, self.config, self.extra = model_lib.load(checkpoint_path, map_location='cpu')
        self.model = net.to(self.device).eval()

    def score_molecule(self, spectra, cand_fp_packed):
        return self.score_many([(spectra, cand_fp_packed)])[0]

    def score_many(self, items, batch=64):
        return score_items(self.model, items, self.device, batch)
