"""Convert a GLACIER Lightning checkpoint (or the official GLACIER_checkpoint.zip) to the plain inference file the
casmi26-glacier runner loads with `--ckpt FILE`: {'hyper_parameters': dict of primitives, 'state_dict': tensors}.

Usage: export_glacier_ckpt.py SRC OUT [--manifest PATH] [--compare REF.pt] [--zip-sha SHA]
  SRC         Lightning .ckpt, or a .zip holding best.ckpt (the official zip's sha256 is checked against
              fmadapt.constants.GLACIER_ZIP_SHA256 unless --zip-sha overrides it)
  OUT         written with torch.save; floating tensors cast to float32 (other dtypes kept), hyper-parameters reduced
              to plain dict / list / str / int / float / bool / None, keys starting with '_' dropped (the runner drops
              them too). Verified by reloading OUT with torch.load(weights_only=True) and comparing every tensor and
              every hyper-parameter.
  --manifest  default OUT with suffix .manifest.json: source + out sha256, tensor / parameter counts, casts, drops
  --compare   also compare the state_dict with REF's (e.g. a third-party glacier.pt); exit 1 on any difference
The source is read with weights_only=True as well: no pickled code is executed.
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time
import zipfile
from collections.abc import Mapping
from pathlib import PurePath

import paths  # noqa: F401  (puts the solution root on sys.path)
import torch
from fmadapt.constants import GLACIER_ZIP_SHA256


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def plain(v, where='hyper_parameters'):
    """v as nested dict / list / tuple of str, int, float, bool, None (what torch.load(weights_only=True) accepts
    without allow-listed globals). numpy scalars and paths are converted; anything else raises TypeError."""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        return float(v)
    if isinstance(v, PurePath):
        return str(v)
    if hasattr(v, 'item') and getattr(v, 'ndim', None) == 0 and not isinstance(v, torch.Tensor):   # numpy scalar
        return plain(v.item(), where)
    if isinstance(v, Mapping):
        return {str(k): plain(x, f'{where}.{k}') for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        out = [plain(x, f'{where}[{i}]') for i, x in enumerate(v)]
        return tuple(out) if isinstance(v, tuple) else out
    raise TypeError(f'{where}: {type(v).__name__} is not a plain value')


def load_source(src, zip_sha=GLACIER_ZIP_SHA256):
    """(checkpoint dict, info) from a Lightning .ckpt or a zip holding best.ckpt; zip_sha None skips the check."""
    info = {'source': os.path.abspath(src), 'source_sha256': sha256_file(src)}
    if zipfile.is_zipfile(src) and src.endswith('.zip'):
        if zip_sha is not None and info['source_sha256'] != zip_sha:
            raise ValueError(f'{src} sha256 {info["source_sha256"]} != expected {zip_sha}')
        with zipfile.ZipFile(src) as zf:
            member = next(n for n in zf.namelist() if n.endswith('best.ckpt'))
            raw = zf.read(member)
        info.update(zip_member=member, member_sha256=hashlib.sha256(raw).hexdigest())
        return torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True), info
    return torch.load(src, map_location='cpu', weights_only=True), info


def convert(ckpt):
    """(plain checkpoint, stats): float32 state_dict + primitive hyper-parameters."""
    hp_src = dict(ckpt['hyper_parameters'])
    dropped = sorted(str(k) for k in hp_src if str(k).startswith('_'))
    hp = plain({k: v for k, v in hp_src.items() if not str(k).startswith('_')})
    sd, cast = {}, []
    for k, t in ckpt['state_dict'].items():
        t = t.detach().to('cpu')
        if t.is_floating_point() and t.dtype != torch.float32:
            cast.append(f'{k}:{str(t.dtype).replace("torch.", "")}')
            t = t.to(torch.float32)
        sd[str(k)] = t.contiguous().clone()
    stats = {'n_tensors': len(sd), 'n_params': int(sum(t.numel() for t in sd.values())), 'cast_to_float32': cast,
             'hp_dropped': dropped, 'dtypes': sorted({str(t.dtype).replace('torch.', '') for t in sd.values()})}
    for k in ('epoch', 'global_step'):
        if isinstance(ckpt.get(k), int):
            stats[k] = ckpt[k]
    return {'hyper_parameters': hp, 'state_dict': sd}, stats


def state_dict_diff(a, b):
    """Differences between two state_dicts: missing / extra keys and keys whose dtype, shape or values differ."""
    diff = {'only_a': sorted(set(a) - set(b)), 'only_b': sorted(set(b) - set(a)), 'differ': []}
    for k in sorted(set(a) & set(b)):
        if a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or not torch.equal(a[k], b[k]):
            diff['differ'].append(k)
    diff['equal'] = not (diff['only_a'] or diff['only_b'] or diff['differ'])
    return diff


def export(src, out, manifest=None, compare=None, zip_sha=GLACIER_ZIP_SHA256):
    """Convert src -> out, verify the reload, write the manifest; return it."""
    t0 = time.time()
    ckpt, info = load_source(src, zip_sha)
    plain_ckpt, stats = convert(ckpt)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(plain_ckpt, out)
    back = torch.load(out, map_location='cpu', weights_only=True)
    if set(back) != {'hyper_parameters', 'state_dict'} or back['hyper_parameters'] != plain_ckpt['hyper_parameters']:
        raise RuntimeError(f'{out}: reloaded hyper_parameters differ')
    rt = state_dict_diff(back['state_dict'], plain_ckpt['state_dict'])
    if not rt['equal']:
        raise RuntimeError(f'{out}: reloaded state_dict differs: {rt}')
    src_sd = {k: (t.to(torch.float32) if t.is_floating_point() else t) for k, t in ckpt['state_dict'].items()}
    if not state_dict_diff(back['state_dict'], src_sd)['equal']:
        raise RuntimeError(f'{out}: reloaded state_dict differs from the source')
    man = dict(info, out=os.path.abspath(out), out_sha256=sha256_file(out), out_bytes=os.path.getsize(out),
               **stats, verified_weights_only_reload=True)
    if compare:
        ref = torch.load(compare, map_location='cpu', weights_only=True)
        d = state_dict_diff(back['state_dict'], ref['state_dict'])
        hp_ref = {k: v for k, v in dict(ref.get('hyper_parameters', {})).items() if not str(k).startswith('_')}
        hp_diff = {k: [plain_ckpt['hyper_parameters'].get(k), hp_ref.get(k)]
                   for k in sorted(set(hp_ref) | set(plain_ckpt['hyper_parameters']))
                   if plain_ckpt['hyper_parameters'].get(k) != hp_ref.get(k)}
        man['compare'] = {'ref': os.path.abspath(compare), 'ref_sha256': sha256_file(compare),
                          'state_dict_equal': d['equal'], 'only_out': d['only_a'], 'only_ref': d['only_b'],
                          'differ': d['differ'], 'hyper_parameters_differ': hp_diff}
    man['seconds'] = round(time.time() - t0, 1)
    with open(manifest or os.path.splitext(out)[0] + '.manifest.json', 'w') as f:
        json.dump(man, f, indent=2)
    return man


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--manifest')
    ap.add_argument('--compare')
    ap.add_argument('--zip-sha', default=GLACIER_ZIP_SHA256)
    a = ap.parse_args(argv)
    man = export(a.src, a.out, a.manifest, a.compare, a.zip_sha)
    print(f"{a.src} -> {a.out}: {man['n_tensors']} tensors, {man['n_params']:,} params, dtypes {man['dtypes']}, "
          f"cast {len(man['cast_to_float32'])}, sha256 {man['out_sha256'][:16]}, weights_only reload verified")
    if 'compare' in man:
        c = man['compare']
        print(f"vs {c['ref']}: state_dict_equal={c['state_dict_equal']} only_out={len(c['only_out'])} "
              f"only_ref={len(c['only_ref'])} differ={len(c['differ'])}; hyper_parameters differ: "
              f"{c['hyper_parameters_differ'] or 'none'}")
        return 0 if c['state_dict_equal'] else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
