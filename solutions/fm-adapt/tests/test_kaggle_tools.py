"""tools/package_data.py and tools/build_kaggle.py on synthetic inputs: dataset layout + metadata, kernel metadata and
notebooks that parse."""
import ast
import hashlib
import json
import os
import subprocess
import zipfile

import build_kaggle
import package_data
import pytest


def _git_repo(path):
    os.makedirs(os.path.join(path, 'src', 'pkg'))
    with open(os.path.join(path, 'src', 'pkg', 'mod.py'), 'w') as f:
        f.write('X = 1\n')
    env = dict(os.environ, GIT_AUTHOR_NAME='t', GIT_AUTHOR_EMAIL='t@t', GIT_COMMITTER_NAME='t',
               GIT_COMMITTER_EMAIL='t@t')
    for cmd in (['init', '-q'], ['add', '-A'], ['commit', '-qm', 'pin']):
        subprocess.run(['git', '-C', path, *cmd], check=True, env=env)
    return subprocess.run(['git', '-C', path, 'rev-parse', 'HEAD'], check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def out_dir(tmp_path):
    out = tmp_path / 'fm'
    commit = _git_repo(str(out / 'ms-pred'))
    (out / 'ckpt').mkdir()
    zpath = out / 'ckpt' / 'GLACIER_checkpoint.zip'
    with zipfile.ZipFile(zpath, 'w') as zf:
        zf.writestr('best.ckpt', b'weights')
    (out / 'panels').mkdir()
    (out / 'panels' / 'np_b.queries.parquet').write_bytes(b'q')
    (out / 'panels' / 'manifest.json').write_text('{}')
    (out / 'msp' / 'splits').mkdir(parents=True)
    (out / 'msp' / 'labels.tsv').write_text('spec\n')
    (out / 'msp' / 'splits' / 'split.tsv').write_text('name\tsplit\n')
    return out, commit, hashlib.sha256(zpath.read_bytes()).hexdigest()


def test_package_layout_metadata_and_manifest(out_dir, tmp_path):
    out, commit, zsha = out_dir
    dest = tmp_path / 'ds'
    man = package_data.package(str(out), str(dest), commit=commit, zip_sha256=zsha)
    meta = json.loads((dest / 'dataset-metadata.json').read_text())
    assert meta['id'] == 'ilkeryasin8/casmi26-fmadapt-data' and meta['licenses'] == [{'name': 'other'}]
    assert (dest / 'ms-pred' / 'src' / 'pkg' / 'mod.py').read_text() == 'X = 1\n'
    assert (dest / 'ckpt' / 'best.ckpt').read_bytes() == b'weights'
    assert (dest / package_data.PATCH).is_file()
    for rel in ('src/fmadapt/score.py', 'src/fmadapt/gate.py', 'src/fmadapt/constants.py', 'src/tools/gate1.py',
                'src/isoranker/evaluate.py', 'src/isoranker/identity.py', 'src/isoranker/spectra.py',
                'src/isoranker/constants.py', 'panels/np_b.queries.parquet', 'msp/labels.tsv'):
        assert (dest / rel).is_file(), rel
    on_disk = json.loads((dest / 'manifest.json').read_text())
    assert on_disk == man and man['id'] == meta['id'] and man['mspred_commit'] == commit
    assert man['glacier_zip_sha256'] == zsha
    entry = {e['path']: e for e in man['files']}
    assert entry['ckpt/best.ckpt']['sha256'] == hashlib.sha256(b'weights').hexdigest()
    assert man['msp_files'] == ['labels.tsv', 'splits/split.tsv'] and man['msp_trainable'] is False
    msp = out / 'msp'
    for rel in ('magma_outputs/magma_tree_with_inten.hdf5', 'magma_outputs/magma_tree.hdf5', 'spec_files.hdf5',
                'subformulae/no_subform.hdf5'):
        (msp / rel).parent.mkdir(parents=True, exist_ok=True)
        (msp / rel).write_bytes(b'h5')
    (msp / 'manifest.json').write_text('{}')
    (msp / 'magma_outputs' / 'manifest.json').write_text('{}')
    man = package_data.package(str(out), str(dest), commit=commit, zip_sha256=zsha)
    assert man['msp_files'] == ['labels.tsv', 'splits/split.tsv', 'magma_outputs/magma_tree_with_inten.hdf5',
                                'magma_outputs/manifest.json', 'manifest.json']
    assert man['msp_trainable'] is True
    for rel in ('spec_files.hdf5', 'subformulae', 'magma_outputs/magma_tree.hdf5'):
        assert not (dest / 'msp' / rel).exists(), rel
    man2 = package_data.package(str(out), str(dest), commit=commit, zip_sha256=zsha, include_msp=False)
    assert man2['msp_files'] == [] and not (dest / 'msp').exists()


def test_package_rejects_wrong_checkpoint_zip(out_dir, tmp_path):
    out, commit, _ = out_dir
    with pytest.raises(SystemExit):
        package_data.package(str(out), str(tmp_path / 'ds'), commit=commit, zip_sha256='0' * 64)


def _cells(nb):
    return {c['id']: ''.join(c['source']) for c in nb['cells']}


@pytest.mark.parametrize('argv, sources', [
    (['smoke'], []),
    (['train'], ['ilkeryasin8/casmi26-fmadapt-smoke']),                      # base scores attached by default
    (['train', '--base-from', ''], []),
    (['train', '--resume-from', 'casmi26-fmadapt-train', '--base-from', 'casmi26-fmadapt-smoke'],
     ['ilkeryasin8/casmi26-fmadapt-train', 'ilkeryasin8/casmi26-fmadapt-smoke']),
    (['score', '--ckpt-from', 'casmi26-fmadapt-train', '--base-from', 'casmi26-fmadapt-train'],
     ['ilkeryasin8/casmi26-fmadapt-train']),
])
def test_build_kernel_metadata_and_notebook(tmp_path, argv, sources):
    out = tmp_path / 'k'
    assert build_kaggle.main([*argv, '--out', str(out)]) == 0
    meta = json.loads((out / 'kernel-metadata.json').read_text())
    mode = argv[0]
    assert meta['id'] == f'ilkeryasin8/casmi26-fmadapt-{mode}'
    assert meta['is_private'] is True and meta['enable_gpu'] is True and meta['enable_internet'] is True
    assert meta['machine_shape'] == 'NvidiaTeslaT4' and meta['code_file'] == 'notebook.ipynb'
    assert meta['dataset_sources'] == ['ilkeryasin8/casmi26-fmadapt-data'] and meta['competition_sources'] == []
    assert meta['kernel_sources'] == sources
    nb = json.loads((out / 'notebook.ipynb').read_text())
    cells = _cells(nb)
    assert list(cells) == ['setup', 'data', 'install', mode, 'summary']
    for cid, src in cells.items():
        ast.parse(src, filename=cid)
    embed = ast.literal_eval(next(n.value for n in ast.parse(cells['setup']).body
                                  if isinstance(n, ast.Assign) and n.targets[0].id == 'EMBED'))
    assert {'fmadapt/score.py', 'fmadapt/gate.py', 'tools/gate1.py', 'isoranker/evaluate.py',
            build_kaggle.PATCH} <= set(embed)
    assert embed[build_kaggle.PATCH].startswith('diff --git a/src/ms_pred/glacier/train_joint.py')


def test_build_train_config_reaches_notebook(tmp_path):
    out = tmp_path / 'k'
    build_kaggle.main(['train', '--lr', '5e-5', '--batch-size', '4', '--max-hours', '7.5', '--val-check-interval',
                       '1000', '--gpus', '1', '--panels', 'np_b,holdout_b', '--out', str(out)])
    train = _cells(json.loads((out / 'notebook.ipynb').read_text()))['train']
    call = next(n.value for n in ast.parse(train).body if isinstance(n, ast.Assign) and n.targets[0].id == 'CFG')
    cfg = json.loads(ast.literal_eval(call.args[0]))
    assert cfg['lr'] == 5e-5 and cfg['batch_size'] == 4 and cfg['val_check_interval'] == 1000
    assert cfg['max_hours'] == 7.5 and cfg['gpus'] == 1 and cfg['panels'] == ['np_b', 'holdout_b']
    defaults = build_kaggle.parse(['train'])
    assert (defaults.batch_size, defaults.gpus, defaults.max_hours) == (8, 2, 10.5)
    with pytest.raises(SystemExit):
        build_kaggle.main(['score', '--panels', 'np_b,bogus', '--out', str(out)])
