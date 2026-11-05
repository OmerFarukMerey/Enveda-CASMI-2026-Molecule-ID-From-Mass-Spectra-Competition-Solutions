"""All-data fingerprint network (C1a): train_fpnet.py --holdout none / --device / --max_hours and its export, without competition data.

Pinned: the defaults are unchanged (hold-out 'hold,np', CUDA, no wall budget); with no hold-out SpecData trains on every
structure and never reads split.parquet, and the evaluation is one in-sample set; a tiny CPU run of the trainer end to end
(subprocess: the trainer ends with os._exit) writes a final checkpoint in the reference field layout that loads with
weights_only through clean/fpnet.load_ckpt and, when the upstream code of ahmedberatozer/casmi26-v4b-models is present
locally, through casmi.fpnet.ModelBank (the engine's loader), whose logits equal ours; --max_hours stops the loop and
still writes the checkpoint; the Kaggle job generator writes a script that parses and a private T4 kernel without internet.
usage: python tests/test_fpnet_all.py   (or pytest)
"""
import ast, json, os, subprocess, sys, tempfile

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(SOL))
sys.path.insert(0, os.path.join(SOL, 'clean')); sys.path.insert(0, os.path.join(SOL, 'tests'))
import numpy as np
import torch
import fpnet, specdata
from test_own_fpnet import _items, _toy

UPSTREAM = os.path.join(ROOT, 'data', 'input', 'datasets', 'ahmedberatozer', 'casmi26-v4b-models', 'code')


def _train(t, out, *extra):
    cmd = [sys.executable, os.path.join(SOL, 'clean', 'train_fpnet.py'), '--work', t, '--out', out, '--tag', 'own_all', '--holdout', 'none',
           '--device', 'cpu', '--workers', '0', '--bs', '8', '--d', '32', '--layers', '1', '--warmup', '1', '--eval_groups', '6',
           '--duty', '1', '--game_duty', '1', '--yield_gb', '0', *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def test_defaults_unchanged():
    import train_fpnet
    a = train_fpnet.get_args(['--work', 'w', '--out', 'o'])
    assert a.holdout == 'hold,np' and a.device == 'cuda' and a.max_hours == 0.0 and a.max_steps == 82855


def test_no_holdout_specdata_and_eval_sets():
    import train_fpnet
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        _toy(t, twin=True); os.remove(os.path.join(t, 'split.parquet'))         # never read without a hold-out
        D = specdata.SpecData(t, K=7, holdout=(), log=lambda *a: None)
        assert D.leak == 0 and D.n_twin == 0 and (D.fold == 'train').all()
        assert set(D.sid[D.tr].tolist()) == set(range(40))                     # every structure trains, the held-out ones too
        S = train_fpnet.eval_sets(D, 1000, np.random.default_rng(0))
        assert list(S) == ['train in-sample (no hold-out)'] and len(S['train in-sample (no hold-out)']) > 0


def test_cpu_run_export_and_upstream_load():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        _toy(t); os.remove(os.path.join(t, 'split.parquet')); out = os.path.join(t, 'run')
        log = _train(t, out, '--max_steps', '3', '--d', '512')               # the engine's class fixes the head widths of d = 512
        assert 'LEAK CHECK: 0 held-out structures ()' in log and 'ALL_DONE' in log
        p = os.path.join(out, 'own_all_final.pt'); ck = torch.load(p, map_location='cpu', weights_only=True)
        assert ck['step'] == 3 and ck['holdout'] == [] and ck['wall_stop'] is False and ck['nbits'] == 40
        assert {'step', 'nbits', 'd', 'layers', 'heads', 'model'} <= set(ck) and not os.path.exists(os.path.join(out, 'own_all_resume.pt'))
        ours = fpnet.load_ckpt(p); inp = fpnet.collate(_items(np.random.default_rng(1), 4))
        with torch.no_grad():
            z = ours(*inp)[0].numpy()
        assert z.shape == (4, 40) and np.isfinite(z).all()
        if os.path.isdir(UPSTREAM):                                             # the engine's loader (local parity only, never shipped)
            sys.path.insert(0, UPSTREAM)
            from casmi import fpnet as ref
            bank = ref.ModelBank([p], device='cpu')
            zr = bank.logits(_items(np.random.default_rng(1), 4))
            assert zr.shape == (4, 40) and float(np.abs(zr - z).max()) < 1e-4, float(np.abs(zr - z).max())


def test_wall_stop_still_exports():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        _toy(t); out = os.path.join(t, 'run')
        log = _train(t, out, '--max_steps', '1000', '--max_hours', '1e-9')
        assert 'WALL STOP' in log
        ck = torch.load(os.path.join(out, 'own_all_final.pt'), map_location='cpu', weights_only=True)
        assert ck['wall_stop'] is True and ck['step'] < 1000
        assert json.loads(open(os.path.join(out, 'ledger.jsonl')).read().splitlines()[-1])['wall_stop'] is True


def test_kaggle_job_generator():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        r = subprocess.run([sys.executable, os.path.join(SOL, 'kaggle_jobs', 'fpnet_all', 'build_job.py'), '--out', t],
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-2000:]
        meta = json.load(open(os.path.join(t, 'kernel-metadata.json')))
        assert meta['is_private'] is True and meta['enable_gpu'] is True and meta['enable_internet'] is False
        assert meta['machine_shape'] == 'NvidiaTeslaT4' and meta['competition_sources'] == ['enveda-CASMI26-molecule-id-mass-spectra']
        assert sorted(meta['dataset_sources']) == ['ahmedberatozer/casmi26-v2-pool', 'metric/rdkit-2026-3-3-wheel']
        src = open(os.path.join(t, meta['code_file'])).read(); ast.parse(src)
        assert 'fpnet_own_all.pt' in src and "USER = 'ilkeryasin8'" in src and "DATASET = 'casmi26-clean-fpnet-all'" in src
        assert "'--holdout', 'none'" in src and 'STEPS = 16000' in src and "licenses=[dict(name='other')]" in src
        for bad in ('fe_A.pt', 'fpnet_full1', 'ranker_v4b', 'import casmi', 'from casmi'):
            assert bad not in src


if __name__ == '__main__':
    for k, f in sorted(globals().items()):
        if k.startswith('test_') and callable(f):
            f()
    print('fpnet all OK: defaults unchanged, no hold-out data path, CPU run + export loads (ours, upstream ModelBank), wall stop exports, job generator')
