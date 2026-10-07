"""Import shim that lets ms-pred's labelling scripts run in the macOS arm64 CPU env (no dgl / torch_scatter wheels).

tools/label.py puts this directory on PYTHONPATH of its ms-pred subprocesses only, so Python imports this file at
start-up in the driver process and in every multiprocess spawn worker. A meta-path finder then serves lite stand-ins
for modules that `import ms_pred.common` needs at module scope but the three labelling scripts
(forms/01_assign_subformulae.py, magma/run_magma.py, dag/add_dag_intens.py) never call into:

- `ms_pred.nn_utils` (always): the real package imports dgl, torch_scatter and einops. Labelling only reaches
  `encode_bin_to_uint8` / `decode_bin_from_uint8` (PredSpecDB fragment bitsets, common/misc_utils.py), implemented
  here with the semantics of ms-pred @ 708148c2a8eb nn_utils/dgl_graph_ops.py: bit k of byte j holds element
  8*j + k of the last axis (least significant bit first); decoding returns booleans truncated to `bits`.
- `pytorch_lightning` (only when not installed): misc_utils imports `Logger`, `rank_zero_experiment` and
  `rank_zero_only` to define ConsoleLogger. Provided with PyTorch Lightning's behaviour (rank 0 from RANK /
  LOCAL_RANK / SLURM_PROCID / JSM_NAMESPACE_RANK; non-zero ranks get a dummy experiment).
- `ms_pred.common.plot_utils` (only when matplotlib or seaborn is not installed): the three plotting functions
  common/__init__ re-exports raise RuntimeError.

Every other attribute of a served module raises AttributeError and every other submodule is not found, so a code path
that needs the real package (training, dgl graphs, plotting) fails loudly instead of running on a stand-in.
"""
import abc
import functools
import importlib.abc
import importlib.util
import math
import os
import sys

import numpy as np

NN_UTILS = 'ms_pred.nn_utils'
PLOT_UTILS = 'ms_pred.common.plot_utils'
LIGHTNING = 'pytorch_lightning'


# ---------------------------------------------------------------- ms_pred.nn_utils


def _torch_tensor(x):
    """`torch` if x is a torch tensor (torch is only consulted when the caller already imported it), else None."""
    torch = sys.modules.get('torch')
    return torch if torch is not None and torch.is_tensor(x) else None


def encode_bin_to_uint8(x, bits=None):
    """Pack a binary array (..., bits) into bytes (..., ceil(bits / 8)), least significant bit first."""
    if bits is None:
        bits = x.shape[-1]
    n_bytes = math.ceil(bits / 8)
    torch = _torch_tensor(x)
    if torch is not None:
        chunk = x[..., :n_bytes * 8].to(torch.uint8)
        pad = n_bytes * 8 - chunk.shape[-1]
        if pad:
            chunk = torch.nn.functional.pad(chunk, (0, pad))
        weights = 2 ** torch.arange(8, device=x.device, dtype=torch.int64)
        packed = (chunk.reshape(*chunk.shape[:-1], n_bytes, 8).to(torch.int64) * weights).sum(-1)
        return packed.to(torch.uint8)
    if not isinstance(x, np.ndarray):
        raise TypeError(f'Unsupported type {type(x)}; expected torch.Tensor or numpy.ndarray')
    return np.packbits(x[..., :n_bytes * 8].astype(bool), axis=-1, bitorder='little')


def decode_bin_from_uint8(x, bits):
    """Unpack bytes (..., n_bytes) into a boolean array (..., bits), least significant bit first."""
    torch = _torch_tensor(x)
    if torch is not None:
        mask = 2 ** torch.arange(8, device=x.device, dtype=torch.int64)
        bins = (x.to(torch.int64).unsqueeze(-1) & mask).ne(0)
        return bins.reshape(*x.shape[:-1], -1)[..., :bits]
    if not isinstance(x, np.ndarray):
        raise TypeError(f'Unsupported type {type(x)}; expected torch.Tensor or numpy.ndarray')
    return np.unpackbits(x.astype(np.uint8), axis=-1, bitorder='little')[..., :bits].astype(bool)


# ---------------------------------------------------------------- pytorch_lightning


def _global_rank():
    for key in ('RANK', 'LOCAL_RANK', 'SLURM_PROCID', 'JSM_NAMESPACE_RANK'):
        if key in os.environ:
            return int(os.environ[key])
    return 0


RANK = _global_rank()


def rank_zero_only(fn):
    """Call fn only on global rank 0 (RANK); other ranks get None."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if RANK == 0:
            return fn(*args, **kwargs)
        return None
    return wrapped


class _DummyExperiment:
    """Experiment of non-zero ranks: every attribute is a callable that does nothing."""

    def nop(self, *args, **kwargs):
        return None

    def __getattr__(self, _):
        return self.nop

    def __getitem__(self, _):
        return self


def rank_zero_experiment(fn):
    """Return the experiment from rank 0 and a dummy experiment elsewhere."""
    @functools.wraps(fn)
    def experiment(self):
        @rank_zero_only
        def get_experiment():
            return fn(self)
        return get_experiment() or _DummyExperiment()
    return experiment


class Logger(abc.ABC):
    """Lightning logger interface: subclasses implement name, version, log_metrics and log_hyperparams."""

    @property
    @abc.abstractmethod
    def name(self):
        ...

    @property
    @abc.abstractmethod
    def version(self):
        ...

    @abc.abstractmethod
    def log_metrics(self, metrics, step=None):
        ...

    @abc.abstractmethod
    def log_hyperparams(self, params, *args, **kwargs):
        ...

    def save(self):
        return None

    def finalize(self, status):
        self.save()

    def after_save_checkpoint(self, checkpoint_callback):
        return None


# ---------------------------------------------------------------- ms_pred.common.plot_utils


def _plotting_unavailable(name):
    def fn(*args, **kwargs):
        raise RuntimeError(f'ms_pred.common.{name} needs matplotlib and seaborn, which this labelling env lacks')
    fn.__name__ = name
    return fn


# ---------------------------------------------------------------- finder

LITE = {
    NN_UTILS: {'encode_bin_to_uint8': encode_bin_to_uint8, 'decode_bin_from_uint8': decode_bin_from_uint8},
    LIGHTNING: {},
    LIGHTNING + '.loggers': {},
    LIGHTNING + '.loggers.logger': {'Logger': Logger, 'rank_zero_experiment': rank_zero_experiment},
    LIGHTNING + '.utilities': {'rank_zero_only': rank_zero_only},
    PLOT_UTILS: {name: _plotting_unavailable(name) for name in ('plot_mol_as_vector', 'plot_compare_ms', 'plot_ms')},
}
PACKAGES = {LIGHTNING, LIGHTNING + '.loggers'}


def _installed(name, finder):
    """A finder other than ours can locate top-level module `name`."""
    return any(f is not finder and hasattr(f, 'find_spec') and f.find_spec(name, None) is not None
               for f in sys.meta_path)


class _LiteLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__doc__ = f'Lite stand-in served by {__file__}; see that docstring.'
        if module.__name__ in PACKAGES:
            module.__path__ = []
        for attr, value in LITE[module.__name__].items():
            setattr(module, attr, value)


class _LiteFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in LITE or not self._serves(fullname):
            return None
        return importlib.util.spec_from_loader(fullname, _LiteLoader(), origin=__file__,
                                               is_package=fullname in PACKAGES)

    def _serves(self, fullname):
        if fullname == NN_UTILS:
            return True
        if fullname == PLOT_UTILS:
            return not (_installed('matplotlib', self) and _installed('seaborn', self))
        return not _installed(LIGHTNING, self)


if not any(isinstance(f, _LiteFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _LiteFinder())
