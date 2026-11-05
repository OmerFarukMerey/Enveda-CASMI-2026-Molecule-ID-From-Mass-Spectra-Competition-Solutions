"""Shared helpers of the r0/priors builders: file digests, git commit and the BUILD.json record each builder writes."""
import hashlib, json, os, platform, subprocess, sys, time


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.run(['git', '-C', here, 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def file_record(path):
    return dict(path=os.path.abspath(path), size=os.path.getsize(path), sha256=sha256(path))


def write_build(out_dir, script, args, inputs, outputs, result, t0):
    """Write <out_dir>/BUILD.json: what ran, on which inputs (size + sha256), what it wrote, and the comparison result."""
    rec = dict(script=os.path.relpath(script, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(script))))))), commit=git_commit(), argv=sys.argv, args=args,
        python=platform.python_version(), started=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(t0)),
        seconds=round(time.time() - t0, 1),
        inputs={k: file_record(v) for k, v in inputs.items()},
        outputs={k: file_record(v) for k, v in outputs.items()}, result=result)
    try:
        import rdkit
        rec['rdkit'] = rdkit.__version__
    except ImportError:
        pass
    p = os.path.join(out_dir, 'BUILD.json')
    with open(p + '.tmp', 'w') as f:
        json.dump(rec, f, indent=1)
    os.replace(p + '.tmp', p)
    return rec
