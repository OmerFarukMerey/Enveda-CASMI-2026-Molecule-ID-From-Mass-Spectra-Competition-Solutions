"""Seed-first launcher for the vendored legacy trainers train_fp3.py / train_fp4.py (ours; the trainers run unchanged).

The published trainers build FPNet before calling torch.manual_seed, so their initial weights are not fixed by --seed.
This wrapper checks the vendored source hashes, seeds Python, NumPy and Torch (CPU and CUDA) with the trainer's own
--seed BEFORE the trainer starts, then runs the trainer file with runpy under its original argv. It does not switch on
deterministic kernels (unlike cubres' opt-in deterministic_training_launcher.py, which also rejects any machine with MPS
and forces math-only attention and one CPU thread): the GPU kernels, speed and memory stay those of the historical run.
--cpu hides CUDA and MPS from the trainer (its dev_of() then returns 'cpu'); it is for local smoke runs only.

    PYTHONHASHSEED=202 python nets_launch.py --trainer train_fp3.py --seed 202 -- --spec ds/spec.npz ... --seed 202 --out x.pt
"""
import argparse
import hashlib
import os
import random
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SOURCES = os.path.join(HERE, 'legacy', 'checkpoint_lineage', 'original_sources')
PINS = {   # = cubres PUBLIC_CHECKPOINT_BINDINGS.json source_sha256 (and deterministic_training_launcher.PINS)
    'train_fp3.py': '43bb618dd512def4ccb1119f813aabce2b9f9bcbfa681c9d2db5adfa05e66840',
    'train_fp4.py': 'e2eaef630c5f09f157eea3652095b8b9780cbe7fdffa6f0652ae5845d7b18c8a',
    'fpmodel.py': '69f2656778a08233e22235bf4853f0b3d2420b431390a32d6c8ed453cde85c76',
}


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], allow_abbrev=False)
    ap.add_argument('--trainer', choices=['train_fp3.py', 'train_fp4.py'], required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--sources', default=DEFAULT_SOURCES, help='directory holding the trainer and fpmodel.py')
    ap.add_argument('--cpu', action='store_true', help='hide CUDA/MPS (local smoke runs)')
    ap.add_argument('trainer_args', nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.trainer_args[:1] != ['--']:
        ap.error('separate the trainer argv with --')
    targs = a.trainer_args[1:]
    if '--seed' not in targs or targs[targs.index('--seed') + 1] != str(a.seed):
        ap.error('the trainer argv must carry the same explicit --seed')
    if '--out' not in targs:
        ap.error('the trainer argv must carry --out')
    out = targs[targs.index('--out') + 1]
    if os.path.lexists(out):
        ap.error(f'--out {out} exists: use a new file (the trainer would resume from it)')
    return a, targs


def check_sources(src, trainer):
    for name in (trainer, 'fpmodel.py'):
        h = hashlib.sha256(open(os.path.join(src, name), 'rb').read()).hexdigest()
        if h != PINS[name]:
            raise SystemExit(f'vendored source changed: {name} sha256 {h} != {PINS[name]}')


def main(argv=None):
    a, targs = parse(sys.argv[1:] if argv is None else argv)
    check_sources(a.sources, a.trainer)
    import numpy as np
    import torch
    if a.cpu:
        import functools
        def _no(orig):
            @functools.wraps(orig)          # keeps __wrapped__, which torch._dynamo reads at import
            def f(*_, **__):
                return False
            return f
        torch.cuda.is_available = _no(torch.cuda.is_available)
        torch.backends.mps.is_available = _no(torch.backends.mps.is_available)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    print(f'nets_launch: {a.trainer} seed {a.seed} seeded before init; PYTHONHASHSEED={os.environ.get("PYTHONHASHSEED")}; '
          f'torch {torch.__version__}; cuda {torch.cuda.is_available()}', flush=True)
    sys.path.insert(0, os.path.abspath(a.sources))
    trainer = os.path.join(os.path.abspath(a.sources), a.trainer)
    sys.argv = [trainer] + targs
    runpy.run_path(trainer, run_name='__main__')


if __name__ == '__main__':
    main()
