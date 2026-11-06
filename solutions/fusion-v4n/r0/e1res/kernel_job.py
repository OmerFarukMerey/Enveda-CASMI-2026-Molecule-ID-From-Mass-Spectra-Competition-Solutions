"""Stage the private upload dataset and the private CPU comparison kernel for the fragnet / derivation acceptance.

  python solutions/fusion-v4n/r0/e1res/kernel_job.py [--user ilkeryasin8]

Writes data/r0/e1res/upload/ (dataset ilkeryasin8/casmi26-e1res-compare, private): fragnet/{sets.pkl,countsA.npz,
stageA.npz,featB.npz,stageB.txt} plus any fragnet rec_*.npy whose bytes differ from MANIFEST.json, derivation/
prior_tables.pkl, our spec_meta.parquet and split.parquet and e1res_upload.json (sha256 of every uploaded file); and data/r0/e1res/kernel/
(kernel ilkeryasin8/casmi26-e1res-compare-kernel: compare_kernel.py, accelerator none, internet off, inputs
ahmedberatozer/casmi26-v4b-models, ahmedberatozer/casmi26-spec-cache, metric/rdkit-2026-3-3-wheel and the upload).
Then:  kaggle datasets create -p data/r0/e1res/upload -r zip  (private by default; later: datasets version)
       kaggle kernels push -p data/r0/e1res/kernel
"""
import argparse, hashlib, json, os, shutil

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
E1 = os.path.join(REPO, 'data', 'r0', 'e1res')
RES = os.path.join(E1, '_root', 'work', 'analysis', 'fe_v4', 'res')
V4B = os.path.join(REPO, 'data', 'input', 'datasets', 'ahmedberatozer', 'casmi26-v4b-models')
SLUG = 'casmi26-e1res-compare'


def sha256(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(bs), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--user', default='ilkeryasin8'); a = ap.parse_args()
    man = json.load(open(os.path.join(V4B, 'MANIFEST.json')))['files']
    up = os.path.join(E1, 'upload')
    if os.path.isdir(up):
        shutil.rmtree(up)
    files = [f'fragnet/{f}' for f in ('sets.pkl', 'countsA.npz', 'stageA.npz', 'featB.npz', 'stageB.txt')]
    for nm in ('ok', 'aoff', 'atom', 'boff', 'bond'):
        rel = f'fragnet/rec_{nm}.npy'
        if sha256(os.path.join(RES, rel)) != man[f'code/fe_v4/res/{rel}']:
            files.append(rel)
    files.append('derivation/prior_tables.pkl')
    rec = {}
    for rel in files:
        d = os.path.join(up, rel); os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copyfile(os.path.join(RES, rel), d); rec[rel] = sha256(d)
    spl = os.path.join(E1, '_root', 'work', 'split.parquet')
    shutil.copyfile(spl, os.path.join(up, 'split.parquet')); rec['split.parquet'] = sha256(spl)
    sm = os.path.join(E1, '_root', 'work', 'spec_meta.parquet')
    shutil.copyfile(os.path.realpath(sm), os.path.join(up, 'spec_meta.parquet')); rec['spec_meta.parquet'] = sha256(sm)
    json.dump(dict(files=rec, note='rebuilt by solutions/fusion-v4n/r0/e1res (author code, MIT)'),
              open(os.path.join(up, 'e1res_upload.json'), 'w'), indent=1)
    json.dump(dict(title=SLUG, id=f'{a.user}/{SLUG}', licenses=[dict(name='other')], isPrivate=True),
              open(os.path.join(up, 'dataset-metadata.json'), 'w'), indent=1)
    kd = os.path.join(E1, 'kernel'); os.makedirs(kd, exist_ok=True)
    shutil.copyfile(os.path.join(os.path.dirname(__file__), 'compare_kernel.py'), os.path.join(kd, 'compare_kernel.py'))
    json.dump(dict(id=f'{a.user}/{SLUG}-kernel', title=f'{SLUG}-kernel', code_file='compare_kernel.py', language='python', kernel_type='script',
                   is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                   dataset_sources=['ahmedberatozer/casmi26-v4b-models', 'ahmedberatozer/casmi26-spec-cache',
                                    'metric/rdkit-2026-3-3-wheel', f'{a.user}/{SLUG}'],
                   competition_sources=[], kernel_sources=[], model_sources=[]),
              open(os.path.join(kd, 'kernel-metadata.json'), 'w'), indent=1)
    print('upload files:', json.dumps(rec, indent=1))


if __name__ == '__main__':
    main()
