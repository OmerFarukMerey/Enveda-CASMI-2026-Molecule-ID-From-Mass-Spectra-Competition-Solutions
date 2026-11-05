"""Mount guard, checkpoint export and log parsing for the engine-2 network jobs (ours; embedded in the Kaggle kernels).

* check_mounts: every file under the input root must sit below a directory named after an allowed dataset slug.
* export_checkpoint: trainer checkpoint {model, opt, step, nbits, d, layers} -> the runtime layout
  {model, nbits, d, layers, step} that pv_fp.load_fp_models reads (design 5.2); the optimizer state is dropped.
* parse_log: the trainers' own validation lines ("VAL step S bce B hardneg-top1 T  <- best"), the selected step
  (the trainer saves step S+1 when T improves) and whether the wall-clock cap stopped the run.
* runtime_check: loads exported files with the runtime loader and returns logits statistics on a few spectra.
"""
import os
import re

RUNTIME_KEYS = ('model', 'nbits', 'd', 'layers', 'step')
LAYOUT = dict(nbits=6930, d=512, layers=6)
VAL_RE = re.compile(r'^\s*VAL step (\d+) bce ([0-9.naninf+-]+) hardneg-top1 ([0-9.]+)(\s+<- best)?')


def check_mounts(root, allowed):
    allowed = set(allowed); seen, bad = set(), []
    for dp, dns, fns in os.walk(root):
        for f in fns:
            rel = os.path.relpath(os.path.join(dp, f), root)
            parts = rel.split(os.sep)
            hit = [p for p in parts[:-1] if p in allowed]
            if hit:
                seen.add(hit[0])
            else:
                bad.append(rel)
    if bad:
        raise SystemExit(f'unexpected inputs under {root} (allowed datasets {sorted(allowed)}): {bad[:10]}')
    missing = allowed - seen
    if missing:
        raise SystemExit(f'expected inputs not mounted: {sorted(missing)}')
    return sorted(seen)


def export_checkpoint(src, dst, expect=LAYOUT):
    import torch
    ck = torch.load(src, map_location='cpu', weights_only=True)
    need = {'model', 'step', 'nbits', 'd', 'layers'}
    if not need <= set(ck):
        raise SystemExit(f'{src}: trainer checkpoint lacks {sorted(need - set(ck))}')
    for k, v in (expect or {}).items():
        if ck[k] != v:
            raise SystemExit(f'{src}: {k}={ck[k]} but the runtime expects {v}')
    out = {'model': {k: v.detach().clone().contiguous() for k, v in ck['model'].items()},
           'nbits': int(ck['nbits']), 'd': int(ck['d']), 'layers': int(ck['layers']), 'step': int(ck['step'])}
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    torch.save(out, dst)
    return {k: out[k] for k in RUNTIME_KEYS if k != 'model'}


def parse_log(lines):
    vals = []
    for ln in lines:
        m = VAL_RE.match(ln)
        if m:
            vals.append(dict(step=int(m.group(1)), bce=float(m.group(2)), top1=float(m.group(3)), best=bool(m.group(4))))
    best = [v for v in vals if v['best']]
    return dict(val=vals, n_val=len(vals), best_top1=best[-1]['top1'] if best else None,
                selected_step=best[-1]['step'] + 1 if best else None,
                time_cap=any('time budget reached' in ln for ln in lines),
                finished=any(ln.startswith('done. best hardneg-top1') for ln in lines),
                nonfinite_skips=sum('non-finite loss' in ln for ln in lines))


def runtime_check(pv_fp, paths, spectra, device='cpu'):
    """spectra: list of (mz, it, prec, adduct, instrument, ce, mode). Returns group sizes and logits stats per view."""
    import numpy as np
    single, merged, nbits = pv_fp.load_fp_models(paths, device)
    specs = [(np.asarray(s[0], np.float32), np.asarray(s[1], np.float32)) for s in spectra]
    prec = np.array([s[2] for s in spectra], np.float32)
    ad = [s[3] for s in spectra]; ins = [s[4] for s in spectra]
    ce = np.array([s[5] for s in spectra], np.float32); mode = np.array([s[6] for s in spectra], np.float32)
    out = dict(nbits=int(nbits), n_single=len(single), n_merged=len(merged))
    for name, grp in (('single', (single, [], device)), ('merged', ([], merged, device)), ('mean', (single, merged, device))):
        if not (grp[0] or grp[1]):
            continue
        z = pv_fp.molecule_logits(grp, specs, prec, ad, ins, ce, mode)
        if z is None or z.shape != (nbits,) or not np.isfinite(z).all():
            raise SystemExit(f'runtime check failed for the {name} view: {None if z is None else z.shape}')
        out[name] = dict(mean=round(float(z.mean()), 4), std=round(float(z.std()), 4))
    return out
