"""Byte and content comparison of our rebuilt fe_v4 res tables with the published ones that are available locally.

  python solutions/fusion-v4n/r0/e1res/compare_local.py [--table analog_struct|frag2|fragnet|derivation ...] --out FILE.json

For every output file: sha256 and size against the per-file sha256 in ahmedberatozer/casmi26-v4b-models MANIFEST.json,
and the tree digest of the directory (guard_cell rule: sha256 over "relpath\\tsha256\\n" lines of the sorted files)
against the one the r0b manifest plans. Where the published file is local (upstream_res/analog_struct, upstream_res/frag2)
and the bytes differ, the content is compared: .npy arrays by dtype/shape/values, text files after newline
normalisation.
"""
import argparse, hashlib, json, os

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
V4B = os.path.join(REPO, 'data', 'input', 'datasets', 'ahmedberatozer', 'casmi26-v4b-models')
ROOT = os.path.join(REPO, 'data', 'r0', 'e1res', '_root')
OUTRES = os.path.join(ROOT, 'work', 'analysis', 'fe_v4', 'res')
R0B = os.path.join(REPO, 'solutions', 'fusion-v4n', 'r0', 'manifest.r0b.json')


def sha256(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(bs), b''):
            h.update(b)
    return h.hexdigest()


def tree_digest(rows):
    return hashlib.sha256(''.join(f'{r}\t{h}\n' for r, h in sorted(rows)).encode()).hexdigest()


def content_cmp(a, b):
    if a.endswith('.npy'):
        x, y = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
        r = dict(dtype_pub=str(x.dtype), dtype_ours=str(y.dtype), shape_pub=list(x.shape), shape_ours=list(y.shape))
        r['values_equal'] = bool(x.shape == y.shape and np.array_equal(x, y))
        r['dtype_equal'] = x.dtype == y.dtype
        return r
    ta, tb = open(a, 'rb').read(), open(b, 'rb').read()
    na, nb = ta.replace(b'\r\n', b'\n'), tb.replace(b'\r\n', b'\n')
    return dict(text_equal_after_newline_normalisation=na == nb, crlf_pub=ta.count(b'\r\n'), crlf_ours=tb.count(b'\r\n'))


def compare(table, outdir=None):
    man = json.load(open(os.path.join(V4B, 'MANIFEST.json')))['files']
    plan = {e['id']: e for e in json.load(open(R0B))['artifacts'] if e['id'].startswith('#10-res-')} \
        if 'artifacts' in json.load(open(R0B)) else {}
    pre = f'code/fe_v4/res/{table}/'
    pub = {k[len(pre):]: v for k, v in man.items() if k.startswith(pre)}
    od = outdir or os.path.join(OUTRES, table)
    ours = sorted(os.listdir(od)) if os.path.isdir(od) else []
    files = {}
    for f in sorted(set(pub) | set(ours)):
        p = os.path.join(od, f)
        r = dict(sha256_pub=pub.get(f), sha256_ours=sha256(p) if os.path.exists(p) else None,
                 size_ours=os.path.getsize(p) if os.path.exists(p) else None)
        r['identical'] = r['sha256_pub'] is not None and r['sha256_pub'] == r['sha256_ours']
        local = os.path.join(V4B, 'upstream_res', table, f)
        if os.path.exists(local):
            r['size_pub'] = os.path.getsize(local)
            assert sha256(local) == pub[f], f'local upstream copy {local} does not match MANIFEST.json'
            if not r['identical'] and r['sha256_ours']:
                r['content'] = content_cmp(local, p)
        files[f] = r
    ours_rows = [(f, files[f]['sha256_ours']) for f in ours]
    planned = next((e for e in plan.values() if e['id'] == f'#10-res-{table}'), None)
    out = dict(table=table, outdir=od, files=files, n_identical=sum(r['identical'] for r in files.values()),
               n_files_pub=len(pub), n_files_ours=len(ours), tree_sha256_pub=tree_digest(pub.items()),
               tree_sha256_ours=tree_digest(ours_rows) if ours else None,
               tree_size_ours=sum(files[f]['size_ours'] for f in ours),
               tree_sha256_r0b=planned['sha256'] if planned else None, tree_size_r0b=planned['size'] if planned else None)
    out['all_identical'] = out['n_identical'] == len(pub) == len(ours)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--table', nargs='+', default=['analog_struct', 'frag2', 'fragnet', 'derivation'])
    ap.add_argument('--out'); a = ap.parse_args()
    res = {t: compare(t) for t in a.table}
    for t, r in res.items():
        print(f'{t}: {r["n_identical"]}/{r["n_files_pub"]} files byte-identical; tree ours {str(r["tree_sha256_ours"])[:16]} '
              f'pub {r["tree_sha256_pub"][:16]} r0b {str(r["tree_sha256_r0b"])[:16]}')
        for f, x in r['files'].items():
            if not x['identical']:
                print('   ', f, {k: v for k, v in x.items() if k not in ('sha256_pub', 'sha256_ours')})
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
