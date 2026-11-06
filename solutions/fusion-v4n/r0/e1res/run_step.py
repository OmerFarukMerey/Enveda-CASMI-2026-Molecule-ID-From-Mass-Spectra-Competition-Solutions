"""Run one author producer command inside the restored ROOT, tee its output to a log and record wall time and exit code.

  python solutions/fusion-v4n/r0/e1res/run_step.py --name analog_struct.rec -- python work/analysis/fe_v4/res_analog_struct.py --step rec --procs 4

Writes ROOT/steps/<name>.log and ROOT/steps/<name>.json (command, cwd, start/end UTC, wall seconds, return code,
peak RSS of the child processes as reported by getrusage). The command runs with cwd = ROOT, OMP/MKL threads 1 unless
already set, and the current interpreter as `python`.
"""
import argparse, datetime, json, os, resource, subprocess, sys, time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True)
    ap.add_argument('--root', default=os.path.join(REPO, 'data', 'r0', 'e1res', '_root'))
    ap.add_argument('cmd', nargs=argparse.REMAINDER); a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == '--' else a.cmd
    cmd = [sys.executable if c == 'python' else c for c in cmd]
    os.makedirs(os.path.join(a.root, 'steps'), exist_ok=True)
    log = os.path.join(a.root, 'steps', f'{a.name}.log')
    env = dict(os.environ); env.setdefault('OMP_NUM_THREADS', '1'); env.setdefault('MKL_NUM_THREADS', '1')
    env.pop('PYTHONPATH', None)
    t0 = time.time(); start = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    with open(log, 'w') as fh:
        p = subprocess.Popen(cmd, cwd=a.root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            fh.write(line); fh.flush(); sys.stdout.write(line); sys.stdout.flush()
        rc = p.wait()
    wall = time.time() - t0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    rec = dict(name=a.name, command=' '.join(['python' if c == sys.executable else c for c in cmd]), cwd=a.root,
               python=sys.executable, start_utc=start,
               end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
               wall_s=round(wall, 1), returncode=rc, child_cpu_s=round(ru.ru_utime + ru.ru_stime, 1),
               child_maxrss_mb=round(ru.ru_maxrss / 2 ** 20, 1), log=os.path.relpath(log, a.root))
    json.dump(rec, open(os.path.join(a.root, 'steps', f'{a.name}.json'), 'w'), indent=1)
    print(f'[run_step] {a.name}: rc {rc}, {wall:.0f} s', flush=True)
    sys.exit(rc)


if __name__ == '__main__':
    main()
