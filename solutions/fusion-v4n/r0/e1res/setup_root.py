"""Restore the author's repository layout (README section 4) in a scratch ROOT so his fe_v4 / class3_v2 producers run unchanged.

  python solutions/fusion-v4n/r0/e1res/setup_root.py [--root data/r0/e1res/_root]

Code folders of ahmedberatozer/casmi26-training-code (MIT) are COPIED (not symlinked) into the layout, so the script
files that run can be hashed; data inputs are symlinked into ROOT/work. Two path lines are rewritten, nothing else:
  class3_v2/priors_build.py   R = 'C:/Users/omen/Desktop/envedaCasmi'   -> R = '<ROOT>'
  class3_v2/priors.py         _R = 'C:/Users/omen/Desktop/envedaCasmi'  -> _R = '<ROOT>'
and one resource line:
  class3_v2/priors_build.py   MPool(6, ...)                            -> MPool(4, ...)   (4-process cap on this Mac;
                              rows are aggregated by sums, so the tables do not depend on the worker count)
work/split.parquet is rebuilt by running the unchanged scripts/04_make_split.py in ROOT (it fails afterwards at the
fingerprint-bit step for lack of work/train_fp_raw.npy; split.parquet is written before that).
Writes ROOT/layout.json: every copied file and input with sha256, and the edits.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
PKG = os.path.join(REPO, 'data', 'external', 'ahmedberatozer__casmi26-training-code')
POOL = os.path.join(REPO, 'data', 'input', 'datasets', 'ahmedberatozer', 'casmi26-v2-pool')
SPEC = os.path.join(REPO, 'data', 'r0', 'kernel-out', 'r0a', 'work')
SPLIT_SHA = '10c4829073ec30945bbe2699b4b49fd59cf96dc9b1aa482e82630df2a87bec8a'

CODE = {'casmi': 'src/casmi', 'scripts': 'scripts', 'fe_v4': 'work/analysis/fe_v4',
        'engine_v6_casmi': 'work/analysis/engine_v6/code/casmi', 'v1fe_code_casmi': 'work/analysis/v1fe/code/casmi',
        'class3_v2': 'work/analysis/class3_v2'}
INPUTS = {f: os.path.join(POOL, f) for f in ('pool_meta.parquet', 'pool_fp.npy', 'fp_bits.npy', 'train_structs.parquet',
                                             'pool_frag_off.npy', 'pool_frag_mass.npy', 'train_fp_sel.npy')}
INPUTS.update({f: os.path.join(SPEC, f) for f in ('spec_mz.npy', 'spec_it.npy', 'spec_off.npy', 'spec_meta.parquet')})
OLD_R = "'C:/Users/omen/Desktop/envedaCasmi'"
EDITS = [('class3_v2/priors_build.py', "R = 'C:/Users/omen/Desktop/envedaCasmi'; os.chdir(R)", "R = {root!r}; os.chdir(R)"),
         ('class3_v2/priors.py', "_R = 'C:/Users/omen/Desktop/envedaCasmi'", "_R = {root!r}"),
         ('class3_v2/priors_build.py', "with MPool(6, initializer=init,", "with MPool(4, initializer=init,")]


def sha256(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(bs), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.path.join(REPO, 'data', 'r0', 'e1res', '_root'))
    a = ap.parse_args(); root = os.path.abspath(a.root)
    os.makedirs(os.path.join(root, 'work'), exist_ok=True)
    rec = dict(root=root, package=PKG, code={}, inputs={}, edits=[])
    for src, dst in CODE.items():
        d = os.path.join(root, dst)
        if os.path.isdir(d):
            shutil.rmtree(d)
        shutil.copytree(os.path.join(PKG, src), d, ignore=shutil.ignore_patterns('__pycache__', '*.log'))
    for rel, old, new in EDITS:
        p = os.path.join(root, 'work', 'analysis', rel)
        s = open(p, encoding='utf-8').read(); new = new.format(root=root)
        assert s.count(old) == 1, (rel, old)
        open(p, 'w', encoding='utf-8', newline='').write(s.replace(old, new))
        rec['edits'].append(dict(file=f'work/analysis/{rel}', old=old, new=new,
                                 sha256_original=sha256(os.path.join(PKG, rel)), sha256_edited=sha256(p)))
    for dst in CODE.values():
        for dp, _, fs in os.walk(os.path.join(root, dst)):
            for f in fs:
                p = os.path.join(dp, f)
                rec['code'][os.path.relpath(p, root)] = sha256(p)
    for f, src in INPUTS.items():
        d = os.path.join(root, 'work', f)
        if os.path.lexists(d):
            os.remove(d)
        os.symlink(src, d)
        rec['inputs'][f'work/{f}'] = dict(source=os.path.relpath(src, REPO), sha256=sha256(src), size=os.path.getsize(src))
    sp = os.path.join(root, 'work', 'split.parquet')
    if not os.path.exists(sp) or sha256(sp) != SPLIT_SHA:
        r = subprocess.run([sys.executable, 'scripts/04_make_split.py'], cwd=root, capture_output=True, text=True)
        rec['split_run'] = dict(returncode=r.returncode, stdout=r.stdout[-2000:], stderr_tail=r.stderr[-600:])
    rec['inputs']['work/split.parquet'] = dict(source='scripts/04_make_split.py (unchanged) in ROOT', sha256=sha256(sp),
                                               size=os.path.getsize(sp), expected_sha256=SPLIT_SHA)
    assert rec['inputs']['work/split.parquet']['sha256'] == SPLIT_SHA, 'split.parquet differs from the expected rebuild'
    json.dump(rec, open(os.path.join(root, 'layout.json'), 'w'), indent=1)
    print(f'layout ready in {root}: {len(rec["code"])} code files, {len(rec["inputs"])} inputs, split ok')


if __name__ == '__main__':
    main()
