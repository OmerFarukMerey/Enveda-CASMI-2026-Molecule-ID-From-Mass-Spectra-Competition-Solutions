"""Stage the private Kaggle dataset with our fine-tuned GLACIER weights for the fusion pipeline's GL_CKPT flag.

Usage: package_glacier_weights.py --ckpt RUN/last.ckpt [--out DIR] [--dest DIR] [--slug casmi26-fmadapt-glacier]
Recreates <dest>/ (default <out>/kaggle_glacier) with:
  glacier_ft.pt            tools/export_glacier_ckpt.py output (plain dict, float32, weights_only-loadable): the file
                           casmi26-glacier's gl_runner.py loads with `--ckpt`
  manifest.json            id, the export manifest (source + out sha256, tensor counts), the source run's gate1.json
                           summary when present, files with bytes + sha256
  README.md                provenance and licence note
  dataset-metadata.json    id ilkeryasin8/<slug>; the dataset stays private (never pass -u/--public)
Nothing is uploaded here.
"""
import argparse
import json
import os
import shutil
import sys
import time

import paths
from export_glacier_ckpt import export, sha256_file
from fmadapt.constants import MSPRED_COMMIT

USER = 'ilkeryasin8'
SLUG = 'casmi26-fmadapt-glacier'
TITLE = 'CASMI26 fm-adapt GLACIER weights'
WEIGHTS = 'glacier_ft.pt'
README = """# {title}

`{weights}`: GLACIER (`ms_pred.glacier.joint_model.JointModel`, ms-pred commit `{commit}`) weights fine-tuned by us
(fm-adapt, Enveda CASMI 2026) from the MIT-licensed ms-pred MassSpecGym GLACIER checkpoint
(`GLACIER_checkpoint.zip`, coleygroup/ms-pred) on spectra of the competition's `train.parquet`.

Format: `torch.save({{'hyper_parameters': dict, 'state_dict': float32 tensors}})`, loadable with
`torch.load(path, weights_only=True)`; drop-in for the `--ckpt` option of the casmi26-glacier runner.
Provenance (source checkpoint sha256, output sha256, tensor counts): `manifest.json`.

Licence: the base weights and ms-pred are MIT (Copyright (c) 2023 Samuel Goldman, coleygroup/ms-pred); these derived
weights are distributed under the same MIT terms, with that copyright notice retained. Competition data was used only
as training input; no competition data is contained in this dataset.
"""


def package(ckpt, dest, slug=SLUG, title=TITLE):
    """Recreate dest; return the dataset manifest (also written to dest/manifest.json)."""
    t0 = time.time()
    if not os.path.isfile(ckpt):
        sys.exit(f'package_glacier_weights: missing {ckpt}')
    if os.path.lexists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    tmp_manifest = os.path.join(dest, '.export.manifest.json')
    exp = export(ckpt, os.path.join(dest, WEIGHTS), manifest=tmp_manifest, zip_sha=None)
    os.remove(tmp_manifest)
    meta = {'title': title, 'id': f'{USER}/{slug}', 'licenses': [{'name': 'other'}]}
    with open(os.path.join(dest, 'dataset-metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(dest, 'README.md'), 'w') as f:
        f.write(README.format(title=title, weights=WEIGHTS, commit=MSPRED_COMMIT))
    gate = os.path.join(os.path.dirname(ckpt), 'gate1.json')
    gate1 = None
    if os.path.isfile(gate):
        with open(gate) as f:
            g = json.load(f)
        gate1 = {'sha256': sha256_file(gate), 'pass': g.get('pass')}
    files = [{'path': n, 'bytes': os.path.getsize(os.path.join(dest, n)), 'sha256': sha256_file(os.path.join(dest, n))}
             for n in sorted(os.listdir(dest)) if n not in ('dataset-metadata.json', 'manifest.json')]
    manifest = {'id': meta['id'], 'weights': WEIGHTS, 'mspred_commit': MSPRED_COMMIT, 'export': exp,
                'source_gate1': gate1, 'files': files, 'total_bytes': sum(e['bytes'] for e in files),
                'seconds': round(time.time() - t0, 1)}
    with open(os.path.join(dest, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--ckpt', required=True, help='Lightning checkpoint of the fine-tuned model (e.g. runs/ft/last.ckpt)')
    ap.add_argument('--out', default=paths.OUT)
    ap.add_argument('--dest')
    ap.add_argument('--slug', default=SLUG)
    ap.add_argument('--title', default=TITLE)
    a = ap.parse_args(argv)
    dest = a.dest or os.path.join(a.out, 'kaggle_glacier')
    man = package(a.ckpt, dest, a.slug, a.title)
    e = man['export']
    print(f"{a.ckpt} -> {dest}/{WEIGHTS}: {e['n_tensors']} tensors, {e['n_params']:,} params, "
          f"sha256 {e['out_sha256'][:16]} (source {e['source_sha256'][:16]}); id {man['id']} (private)")
    print('first upload (private by default; never add -u/--public):')
    print(f'  kaggle datasets create -p {dest}')
    print('new versions:')
    print(f'  kaggle datasets version -p {dest} -m "<message>"')
    return 0


if __name__ == '__main__':
    sys.exit(main())
