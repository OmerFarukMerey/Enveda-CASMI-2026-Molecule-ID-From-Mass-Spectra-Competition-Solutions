"""Tests for the Kaggle tooling: package_data (private dataset folder) and build_kaggle_train (GPU kernel)."""
import json
import os

import build_kaggle_train
import package_data
import pytest


def _fake_data(root):
    for rel in package_data.FILES + ('panels/np_b.parquet',):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'{}' if rel.endswith('.json') else rel.encode())
    (root / 'pool' / 'manifest.json').write_text(json.dumps({'outputs': {'fp.npy': 'a' * 64}}))
    return root


def test_package_links_files_and_writes_private_metadata(tmp_path):
    data = _fake_data(tmp_path / 'data')
    dest = tmp_path / 'out'
    (dest / 'stale').mkdir(parents=True)
    assert package_data.main(['--data', str(data), '--dest', str(dest), '--slug', 'x-data']) == 0
    assert not (dest / 'stale').exists()
    for rel in package_data.FILES + ('panels/np_b.parquet',):
        assert (dest / rel).read_bytes() == (data / rel).read_bytes()
        assert os.stat(dest / rel).st_ino == os.stat(data / rel).st_ino   # hard link, not a copy
    meta_text = (dest / 'dataset-metadata.json').read_text()
    assert json.loads(meta_text)['id'] == 'ilkeryasin8/x-data'
    assert 'isPrivate' not in meta_text and 'public' not in meta_text.lower()
    pkg = json.loads((dest / 'PACKAGE.json').read_text())
    by_path = {e['path']: e for e in pkg['files']}
    assert by_path['pool/fp.npy']['sha256'] == 'a' * 64
    assert pkg['total_bytes'] == sum(e['bytes'] for e in pkg['files'])
    assert not set(package_data.OPTIONAL) & set(by_path)


def test_package_includes_neighbors_when_present(tmp_path):
    data = _fake_data(tmp_path / 'data')
    (data / 'pool' / 'neighbors.npy').write_bytes(b'n' * 10)
    (data / 'pool' / 'neighbors.manifest.json').write_text(json.dumps({'inputs': {'pool': {'sha256': 'c' * 64}},
                                                                       'sha256': {'neighbors.npy': 'b' * 64}}))
    dest = tmp_path / 'out'
    assert package_data.main(['--data', str(data), '--dest', str(dest)]) == 0
    by_path = {e['path']: e for e in json.loads((dest / 'PACKAGE.json').read_text())['files']}
    assert by_path['pool/neighbors.npy']['sha256'] == 'b' * 64
    assert 'pool/neighbors.manifest.json' in by_path and (dest / 'pool' / 'neighbors.npy').read_bytes() == b'n' * 10


@pytest.mark.parametrize('missing', ['peaks/mz.npy', 'split.manifest.json'])
def test_package_missing_file_fails_naming_it(tmp_path, missing, capsys):
    data = _fake_data(tmp_path / 'data')
    (data / missing).unlink()
    with pytest.raises(SystemExit) as e:
        package_data.main(['--data', str(data), '--dest', str(tmp_path / 'out')])
    assert e.value.code != 0 and missing in str(e.value.code)


def test_kernel_metadata_and_notebook(tmp_path):
    out = tmp_path / 'k'
    assert build_kaggle_train.main(['--out', str(out), '--run', 'b1=--mode bce', '--run', 'c1=--mode contrastive',
                                    '--max-minutes-each', '100']) == 0
    meta = json.loads((out / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'ilkeryasin8/casmi26-isoranker-train' and meta['code_file'] == 'notebook.ipynb'
    assert meta['is_private'] is True and meta['enable_gpu'] is True and meta['enable_internet'] is False
    assert meta['dataset_sources'] == ['ilkeryasin8/casmi26-isoranker-data'] and meta['competition_sources'] == []
    text = (out / 'notebook.ipynb').read_text()
    nb = json.loads(text)
    assert nb['nbformat'] == 4
    code = [''.join(c['source']) for c in nb['cells']]
    ns = {}
    exec(code[0].split('\nfor rel')[0], ns)  # noqa: S102  the EMBED/GIT_COMMIT definitions, without writing files
    expected = build_kaggle_train.sources()
    assert set(expected) >= {'tools/train.py', 'tools/score_panels.py', 'tools/paths.py', 'isoranker/model.py'}
    assert ns['EMBED'] == expected
    assert "[('b1', '--mode bce'), ('c1', '--mode contrastive')]" in code[2]
    assert build_kaggle_train.SOLUTION not in text and os.path.expanduser('~') not in text


def test_bad_run_spec_rejected():
    with pytest.raises(SystemExit):
        build_kaggle_train.parse_runs(['nameonly'])
    with pytest.raises(SystemExit):
        build_kaggle_train.parse_runs(['a=x', 'a=y'])
