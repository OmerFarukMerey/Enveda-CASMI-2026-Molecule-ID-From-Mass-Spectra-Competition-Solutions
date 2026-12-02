"""Diagnostic C builder: runner input for the vh3 core-engine isomer pairs, and the Kaggle kernel that dumps predictions.

Pre-registration: ../EXPERIMENTS.md, "2026-12-02: diagnostic C". Candidates per molecule = core-engine leader
(`sub_a_pre_network.csv` rank 1) + same-formula candidates at ranks 2-6. The kernel runs the shipped ICEBERG and GLACIER
runners unchanged except for one injected call that writes every prepared predicted spectrum to a JSONL file.
Usage: python isodiff_build.py   ->   scratch/isodiff/{data/items.json, kernel/}
"""
import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extlib_conflict import REPO  # noqa: E402

VH = REPO / 'scratch/vt-tier/own/vh'
OUT = REPO / 'scratch/isodiff'
GROUPS = ('nphard', 'npref0')
OWNER = 'ilkeryasin8'
DATA_SLUG = 'casmi26-isodiff-items'
KERNEL_SLUG = 'casmi26-isodiff-dump'
# The runners ship cp312 wheels: pin the image of the public 0.512 notebook (Python 3.12), not Kaggle's latest.
DOCKER = 'gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'

DUMP_FN = '''

def _isodiff_dump(mid, plan, cands, cache, path=os.environ.get('ISODIFF_DUMP')):
    """Diagnostic C: write the prepared predicted spectrum of every (candidate, query spectrum) pair."""
    if not path:
        return
    sum_cache = {}
    with open(path, 'a') as f:
        for c in cands:
            for k, (qm, qp, ad, ins, ceb) in enumerate(plan):
                if np.isfinite(ceb):
                    pr = cache.get((c, ad, ins, ceb))
                else:
                    sk = (c, ad, ins)
                    if sk not in sum_cache:
                        parts = [cache.get((c, ad, ins, ce)) for ce in SUM_CE]
                        parts = [p for p in parts if p is not None]
                        sum_cache[sk] = merge(parts) if len(parts) == len(SUM_CE) else None
                    pr = sum_cache[sk]
                if pr is None:
                    continue
                pm, pp = prep_query(pr[0], pr[1], FLOOR, TOPK, POWER, ENTW)
                f.write(json.dumps(dict(mid=mid, cand=c, k=k, qm=[float(x) for x in qm], qp=[float(x) for x in qp],
                                        pm=[float(x) for x in pm], pp=[float(x) for x in pp])) + '\\n')

'''

KERNEL = r'''
import glob, os, re, shutil, subprocess, sys
OUTD = '/kaggle/working'
items = sorted(glob.glob('/kaggle/input/**/items.json', recursive=True), key=len)[0]
SITE = '/kaggle/temp/ice_site'
ice_pkg = os.path.dirname(sorted(glob.glob('/kaggle/input/**/ice_runner.py', recursive=True), key=len)[0])


def preseed(pkg, site):
    """The frozen 0.465 pipeline's cp313 fix (_claw_preseed_site): the package's wheels except its cp312 RDKit, plus the
    same RDKit 2025.3.6 built for this interpreter; the marker lists the package wheels so both runners skip pip."""
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    ok = set(sys_tags())
    rd = [p for p in sorted(glob.glob('/kaggle/input/**/rdkit-2025.3.6-*.whl', recursive=True))
          if ok.intersection(parse_wheel_filename(os.path.basename(p))[3])]
    assert rd, 'no RDKit 2025.3.6 wheel for this interpreter'
    srcs = sorted(glob.glob(os.path.join(pkg, 'wheels', '*.whl.ice'))) + glob.glob(os.path.join(pkg, 'wheels', '*.whl'))
    keep = [w for w in srcs if not os.path.basename(w).lower().startswith('rdkit')] + rd[:1]
    wdir = os.path.join(site, '.wheels')
    os.makedirs(wdir, exist_ok=True)
    whl = []
    for w in keep:
        dst = os.path.join(wdir, os.path.basename(w)[:-4] if w.endswith('.ice') else os.path.basename(w))
        shutil.copyfile(w, dst)
        whl.append(dst)
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--no-compile',
                        '--disable-pip-version-check', '--upgrade', '--target', site] + whl,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print('preseed rc', r.returncode, r.stdout[-400:], flush=True)
    assert r.returncode == 0
    shutil.rmtree(wdir, ignore_errors=True)
    with open(os.path.join(site, '.ice_site_ok'), 'w') as f:
        f.write('\n'.join(os.path.basename(w) for w in srcs))


preseed(ice_pkg, SITE)
for name, runner in (('ice', 'ice_runner.py'), ('gl', 'gl_runner.py')):
    src = sorted(glob.glob(f'/kaggle/input/**/{runner}', recursive=True), key=len)[0]
    pkg = os.path.dirname(src)
    work = f'/kaggle/temp/{name}'
    shutil.copytree(pkg, work, dirs_exist_ok=True)
    text = open(src).read()
    call = '                        sc = score_molecule(plans[mid], cands, pred.cache)\n'
    assert text.count(call) == 1, runner
    text = text.replace(call, call + '                        _isodiff_dump(mid, plans[mid], cands, pred.cache)\n')
    text = text.replace('\ndef score_molecule(', DUMP_FN + '\ndef score_molecule(', 1)
    open(os.path.join(work, runner), 'w').write(text)
    extra = ['--wheels', os.path.join(ice_pkg, 'wheels')] if name == 'gl' else []
    env = dict(os.environ, ISODIFF_DUMP=f'{OUTD}/{name}_pred.jsonl')
    r = subprocess.run([sys.executable, os.path.join(work, runner), work, items, f'{OUTD}/{name}_scores.json',
                        '--device', 'cuda', '--site', SITE] + extra, env=env)
    print(name, 'exit', r.returncode, flush=True)
    meta = f'{OUTD}/{name}_scores.json.meta.json'
    if os.path.exists(meta):
        print(open(meta).read()[:2000])
'''


def formula(s):
    m = Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m is not None else None


def main():
    sys.path.insert(0, str(REPO / 'data/input/datasets/casmi26-iceberg'))
    from fuse import build_ice_input
    ans = pd.read_csv(VH / 'answers.csv')
    mids = ans[ans.group.isin(GROUPS)].molecule_id.tolist()
    core = {m: s.split(';') for m, s in pd.read_csv(VH / 'sub_a_pre_network.csv').itertuples(index=False)}
    cands = {}
    for m in mids:
        lst = core[m][:6]
        f0 = formula(lst[0])
        cands[m] = [lst[0]] + [s for s in lst[1:] if formula(s) == f0]
    te = pd.read_parquet(VH / 'test.parquet')
    items = build_ice_input(te, cands)
    (OUT / 'data').mkdir(parents=True, exist_ok=True)
    (OUT / 'data/items.json').write_text(json.dumps(items))
    (OUT / 'data/dataset-metadata.json').write_text(json.dumps(
        dict(title=DATA_SLUG, id=f'{OWNER}/{DATA_SLUG}', licenses=[dict(name='CC0-1.0')]), indent=1))
    (OUT / 'kernel').mkdir(parents=True, exist_ok=True)
    code = 'DUMP_FN = ' + repr(DUMP_FN) + '\n' + KERNEL
    (OUT / f'kernel/{KERNEL_SLUG}.py').write_text(code)
    (OUT / 'kernel/kernel-metadata.json').write_text(json.dumps(dict(
        id=f'{OWNER}/{KERNEL_SLUG}', title=KERNEL_SLUG, code_file=f'{KERNEL_SLUG}.py', language='python',
        kernel_type='script', is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
        dataset_sources=[f'{OWNER}/{DATA_SLUG}', 'ahmedberatozer/casmi26-iceberg', 'ahmedberatozer/casmi26-glacier',
                         'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'],
        competition_sources=[], kernel_sources=[], model_sources=[], docker_image=DOCKER,
        machine_shape='NvidiaTeslaT4'), indent=1))
    n_pairs = sum(len(v) - 1 for v in cands.values())
    covered = sum(bool(i['spectra']) for i in items)
    print(f'{len(items)} molecules, {covered} with a covered spectrum, {n_pairs} challengers')


if __name__ == '__main__':
    main()
