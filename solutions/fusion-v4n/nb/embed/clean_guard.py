"""CLEAN-run guards (C0 contract §7): Kaggle-input whitelist, blocker-path denylist on every loader, atomic submission writer.

whitelist   `check_inputs()` asserts that every dataset / competition mounted under /kaggle/input is one of `WHITELIST` (both
            mount layouts: /kaggle/input/<slug> and /kaggle/input/{datasets/<owner>,competitions}/<slug>). Our own datasets
            (`OURS`) are matched by slug: the kernel does not know the Kaggle user that attached them. With the C1a seen chain
            (CFG SEEN_NET) the list is `whitelist(seen=True)` = WHITELIST + `SEEN` (all-data FPNet + its ranker).
denylist    `install()` wraps builtins.open, torch.load, numpy.load, pickle.load and lightgbm.Booster: a path that `denied()`
            names raises PermissionError before anything is read (blocker weights of the public line, see DENY_*).
submission  `write_submission()` is the only writer of submission.csv: validate, write a temporary file next to it, rename.
tools/build_notebook.py imports this module for the kernel's dataset list, so the whitelist lives in one place.
"""
import builtins
import os

COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
PUBLIC = (                                  # owner/slug, code or host-approved data only (C0 contract, whitelist)
    'ahmedberatozer/casmi26-v4b-models',    # casmi + fe_v4 code (MIT); its weights are denied below
    'ahmedberatozer/casmi26-v3-models',     # PubChem-channel code (MIT); its fpnet_0/1.pt are denied below
    'ahmedberatozer/casmi26-v2-pool',       # pool tables built by the MIT casmi/build.py
    'ahmedberatozer/casmi26-pubchem-tier',
    'dmitriigluzdov/casmi26-fold-safe-fpnet',             # fpnet_fold0.pt (Apache-2.0 training code + split + log)
    'dmitriigluzdov/casmi26-pubchem-popularity-prior',    # counts, host-approved
    'metric/rdkit-2026-3-3-wheel',
)
RANKERS = ('casmi26-clean-ranker-c0', 'casmi26-clean-ranker-c1b')   # our fitted rankers (CFG OUR_RANKER_DS); a build attaches one
OURS = RANKERS + ('casmi26-clean-fe-res',)                          # <user>/<slug>: our rankers and fe_v4 res tables (Lane C)
SEEN = ('casmi26-clean-fpnet-all', 'casmi26-clean-ranker-seen')   # C1a seen chain only (SEEN_NET): our all-data FPNet + its ranker
WHITELIST = PUBLIC + tuple('{user}/' + s for s in ('casmi26-clean-ranker-c0', 'casmi26-clean-fe-res'))
WHITELIST_SEEN = WHITELIST + tuple('{user}/' + s for s in SEEN)

DENY_NAMES = {'fe_a.pt', 'fe_b.pt', 'fe_d.pt', 'ranker_v4b.pkl', 'fpnet_full1.pt', 'fpnet_0.pt', 'fpnet_1.pt', 'rank_train.npz'}
DENY_PARTS = ('fp-models-v2', 'coconut-casmi26-candidates', 'chebi-lipidmaps-casmi26', 'casmi26-fpnet-full1')
MOUNT_DIRS = ('datasets', 'competitions', 'models', 'notebooks', 'kernels')


def whitelist(seen=False, ranker=None):
    """The CLEAN whitelist: C0's, plus the two seen-chain datasets when the seen chain is on (CFG SEEN_NET); `ranker` (one of
    RANKERS, CFG OUR_RANKER_DS) replaces the C0 ranker. None = C0's."""
    w = WHITELIST_SEEN if seen else WHITELIST
    if ranker is None or ranker == RANKERS[0]:
        return w
    assert ranker in RANKERS, (ranker, RANKERS)
    return tuple(('{user}/' + ranker) if d == '{user}/' + RANKERS[0] else d for d in w)


def dataset_sources(user, seen=False, ranker=None):
    """The kernel's dataset_sources for a CLEAN build (owner/slug, ours under `user`)."""
    return [d.format(user=user) for d in whitelist(seen, ranker)]


def mounted(root='/kaggle/input'):
    """[(owner or None, slug)] of everything mounted under root."""
    out = []
    if not os.path.isdir(root):
        return out
    for e in sorted(os.listdir(root)):
        p = os.path.join(root, e)
        if e == 'datasets' and os.path.isdir(p):
            out += [(o, s) for o in sorted(os.listdir(p)) if os.path.isdir(os.path.join(p, o)) for s in sorted(os.listdir(os.path.join(p, o)))]
        elif e in MOUNT_DIRS and os.path.isdir(p):
            out += [(e, s) for s in sorted(os.listdir(p))]
        else:
            out.append((None, e))
    return out


def allowed(owner, slug, whitelist=WHITELIST):
    """True when (owner, slug) is on the whitelist. owner None = flat mount (slug only); owner 'competitions' = the competition."""
    slug_l = slug.lower()
    if owner in (None, 'competitions') and slug_l == COMPETITION.lower():
        return True
    if owner in MOUNT_DIRS:                          # a mounted model / notebook / other competition is never on the list
        return False
    for w in whitelist:
        wo, ws = w.split('/', 1)
        if ws.lower() != slug_l:
            continue
        if owner is None or wo == '{user}' or wo.lower() == owner.lower():
            return True
    return False


def check_inputs(root='/kaggle/input', whitelist=WHITELIST):
    """Raise AssertionError naming every mounted input that is not on the whitelist; returns the mounted list."""
    m = mounted(root)
    bad = [f'{o}/{s}' if o else s for o, s in m if not allowed(o, s, whitelist)]
    assert not bad, f'CLEAN: inputs outside the whitelist are attached: {bad}'
    return m


def denied(path, prefixes=()):
    """The reason a path must never be read, or None."""
    try:
        p = os.fspath(path)
    except TypeError:
        return None
    if isinstance(p, bytes):
        p = p.decode(errors='replace')
    if not isinstance(p, str):
        return None
    if os.path.basename(p).lower() in DENY_NAMES:
        return 'blocker file ' + os.path.basename(p)
    pl = p.replace(os.sep, '/').lower()
    for d in DENY_PARTS:
        if d in pl:
            return 'blocker dataset ' + d
    ap = os.path.abspath(p)
    for q in prefixes:
        q = os.path.abspath(q)
        if ap == q or ap.startswith(q.rstrip(os.sep) + os.sep):
            return 'denied folder ' + q
    return None


_STATE = dict(prefixes=(), installed=False, blocked=[])


def _check(path):
    r = denied(path, _STATE['prefixes'])
    if r:
        _STATE['blocked'].append(str(path))
        raise PermissionError(f'CLEAN: {r} must never be opened: {path}')


def _arg(args, kw, *names):
    if args:
        return args[0]
    for n in names:
        if n in kw:
            return kw[n]
    return None


def install(prefixes=()):
    """Wrap the loaders of this process (and of forked children). Idempotent; a second call only replaces the prefixes."""
    _STATE['prefixes'] = tuple(prefixes)
    if _STATE['installed']:
        return
    _STATE['installed'] = True
    _open = builtins.open

    def g_open(file, *a, **k):
        if not isinstance(file, int):
            _check(file)
        return _open(file, *a, **k)
    builtins.open = g_open
    import io
    io.open = g_open
    import pickle
    _pl = pickle.load

    def g_pickle_load(f, *a, **k):
        _check(getattr(f, 'name', None))
        return _pl(f, *a, **k)
    pickle.load = g_pickle_load
    try:
        import numpy as np
        _nl = np.load

        def g_np_load(file, *a, **k):
            _check(getattr(file, 'name', file))
            return _nl(file, *a, **k)
        np.load = g_np_load
    except ImportError:
        pass
    try:
        import torch
        _tl = torch.load

        def g_torch_load(f, *a, **k):
            _check(getattr(f, 'name', f))
            return _tl(f, *a, **k)
        torch.load = g_torch_load
    except ImportError:
        pass
    try:
        import lightgbm as lgb
        _bi = lgb.Booster.__init__

        def g_booster(self, *a, **k):
            mf = k.get('model_file') if 'model_file' in k else (a[1] if len(a) > 1 else None)
            if mf is not None:
                _check(mf)
            return _bi(self, *a, **k)
        lgb.Booster.__init__ = g_booster
    except ImportError:
        pass


def blocked():
    """Paths a wrapped loader refused in this process (a refused load raises; this is for the log)."""
    return list(_STATE['blocked'])


def write_submission(sub, sample_ids, path, validate):
    """The only writer of submission.csv: validate(sub, sample_ids) first, then a temporary file in the same folder and an
    atomic rename. Any failure raises and leaves no submission file (a stale one is removed)."""
    tmp = path + '.tmp'
    try:
        validate(sub, list(sample_ids))
        sub[['molecule_id', 'smiles']].to_csv(tmp, index=False)
        os.replace(tmp, path)
    except BaseException:
        for f in (tmp, path):
            if os.path.exists(f):
                os.remove(f)
        raise
    return path


def remove_stale(path):
    """First thing of every run: a submission.csv left over from an earlier session must not survive a failed run."""
    if os.path.exists(path):
        os.remove(path)
        return True
    return False
