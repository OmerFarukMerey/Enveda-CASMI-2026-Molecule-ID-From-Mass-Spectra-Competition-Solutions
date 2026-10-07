"""tools/export_glacier_ckpt.py and tools/package_glacier_weights.py on synthetic Lightning-style checkpoints."""
import json
import os
import zipfile
from pathlib import PurePosixPath

import export_glacier_ckpt as ex
import numpy as np
import package_glacier_weights as pkg
import pytest
import torch


def lightning_ckpt(path, hp_extra=None):
    hp = dict(hidden_size=8, lr=0.5, dataset='/x/msp', ce=(10, 20), _instantiator='pkg.Model', **(hp_extra or {}))
    sd = {'w': torch.arange(6, dtype=torch.float64).reshape(2, 3) / 7, 'h': torch.ones(3, dtype=torch.float16),
          'idx': torch.tensor([1, 2], dtype=torch.int64), 'b': torch.zeros(2)}
    torch.save({'epoch': 3, 'global_step': 40, 'state_dict': sd, 'hyper_parameters': hp,
                'optimizer_states': [{'state': {}}]}, path)
    return sd


def test_plain_values():
    v = ex.plain({'a': np.int64(8), 'b': np.float32(0.5), 'p': PurePosixPath('/x'), 't': (1, [np.bool_(True)]), 1: None})
    assert v == {'a': 8, 'b': 0.5, 'p': '/x', 't': (1, [True]), '1': None}
    assert type(v['a']) is int and type(v['b']) is float and type(v['t'][1][0]) is bool
    with pytest.raises(TypeError, match=r'hyper_parameters.m'):
        ex.plain({'m': torch.ones(2)})


def test_export_plain_float32_verified(tmp_path):
    src, out = str(tmp_path / 'last.ckpt'), str(tmp_path / 'o' / 'glacier.pt')
    sd = lightning_ckpt(src)
    man = ex.export(src, out, zip_sha=None)
    back = torch.load(out, map_location='cpu', weights_only=True)
    assert set(back) == {'hyper_parameters', 'state_dict'}
    assert back['hyper_parameters'] == {'hidden_size': 8, 'lr': 0.5, 'dataset': '/x/msp', 'ce': (10, 20)}
    assert type(back['hyper_parameters']['lr']) is float and type(back['hyper_parameters']['ce']) is tuple
    assert back['state_dict']['w'].dtype == torch.float32 and back['state_dict']['h'].dtype == torch.float32
    assert back['state_dict']['idx'].dtype == torch.int64
    assert torch.equal(back['state_dict']['w'], sd['w'].float())
    assert sorted(man['cast_to_float32']) == ['h:float16', 'w:float64']
    assert man['hp_dropped'] == ['_instantiator'] and man['n_tensors'] == 4 and man['n_params'] == 13
    assert (man['epoch'], man['global_step']) == (3, 40)
    assert man['out_sha256'] == ex.sha256_file(out) and man['source_sha256'] == ex.sha256_file(src)
    assert json.loads((tmp_path / 'o' / 'glacier.manifest.json').read_text()) == man


def test_non_plain_hyper_parameter_rejected(tmp_path):
    src = str(tmp_path / 'last.ckpt')
    lightning_ckpt(src, {'model': torch.ones(2)})
    with pytest.raises(TypeError, match='hyper_parameters.model'):
        ex.export(src, str(tmp_path / 'o.pt'), zip_sha=None)


def test_zip_source_sha_checked_and_compare(tmp_path):
    ck = str(tmp_path / 'best.ckpt')
    lightning_ckpt(ck)
    z = str(tmp_path / 'GLACIER_checkpoint.zip')
    with zipfile.ZipFile(z, 'w') as zf:
        zf.write(ck, 'best.ckpt')
    with pytest.raises(ValueError, match='sha256'):
        ex.export(z, str(tmp_path / 'a.pt'), zip_sha='0' * 64)
    man = ex.export(z, str(tmp_path / 'a.pt'), zip_sha=ex.sha256_file(z))
    assert man['zip_member'] == 'best.ckpt'
    ref = torch.load(str(tmp_path / 'a.pt'), weights_only=True)
    ref['state_dict']['b'] = ref['state_dict']['b'] + 1
    del ref['state_dict']['idx']
    torch.save(ref, str(tmp_path / 'ref.pt'))
    c = ex.export(ck, str(tmp_path / 'b.pt'), compare=str(tmp_path / 'ref.pt'), zip_sha=None)['compare']
    assert not c['state_dict_equal'] and c['differ'] == ['b'] and c['only_out'] == ['idx'] and c['only_ref'] == []
    assert ex.main([ck, str(tmp_path / 'c.pt'), '--compare', str(tmp_path / 'a.pt')]) == 0
    assert ex.main([ck, str(tmp_path / 'c.pt'), '--compare', str(tmp_path / 'ref.pt')]) == 1


def test_package_layout(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    lightning_ckpt(str(run / 'last.ckpt'))
    (run / 'gate1.json').write_text(json.dumps({'pass': True}))
    dest = str(tmp_path / 'kaggle_glacier')
    os.makedirs(os.path.join(dest, 'stale'))
    man = pkg.package(str(run / 'last.ckpt'), dest)
    assert sorted(os.listdir(dest)) == ['README.md', 'dataset-metadata.json', 'glacier_ft.pt', 'manifest.json']
    meta = json.loads((tmp_path / 'kaggle_glacier' / 'dataset-metadata.json').read_text())
    assert meta['id'] == 'ilkeryasin8/casmi26-fmadapt-glacier' and meta['title'] == 'CASMI26 fm-adapt GLACIER weights'
    assert [f['path'] for f in man['files']] == ['README.md', 'glacier_ft.pt']
    assert man['export']['out_sha256'] == ex.sha256_file(os.path.join(dest, 'glacier_ft.pt'))
    assert man['source_gate1']['pass'] is True
    assert 'MIT' in (tmp_path / 'kaggle_glacier' / 'README.md').read_text()
