"""Provenance guard of the R0 notebook: whitelist of mounts by owner/slug, sha256 pins, and the pipeline's own path resolution.

build_r0.py pastes this file (standard library only) as the first code cell of the notebook, followed by the embedded
manifest and one call to guard_run(). It runs before any stage and checks:
  (a) every mount under /kaggle/input (datasets/<owner>/<slug>, competitions/<slug>, notebooks/..., models/..., or a
      legacy top-level <slug>) is listed in the manifest, and every listed, attached dataset is mounted;
  (b) every pinned artifact exists at <mount>/<path> and its sha256 and size match (a directory artifact is compared by
      its tree digest: sha256 over sorted 'relpath<TAB>sha256' lines);
  (c) every `resolves` entry, evaluated with the pipeline's own rule, lands on the manifest's file, so a stray mounted
      dataset can never win silently; `forbidden` patterns match nothing;
  (d) provenance_report.json: resolved path, dataset, sha256, size and origin of every artifact, plus all findings.
  (e) strict=True raises GuardError on any violation; otherwise violations are printed and recorded.

Resolution rules (copied from the code that does the loading):
  shortest  sorted(glob(f'{root}/**/{pattern}', recursive=True), key=len)[0]: frozen cell 26 `find()`, cell 5
            `dataset_dir()`, eng_runner `casmi_engine.find()`. Two different winners of the same minimal length count
            as ambiguous (the base order is the file system's).
  sorted    sorted(glob(...))[0]: outer cell 15 (pool_popularity.csv)
  unique    glob(...)[0] without sorting (frozen cell 37 fpnet_full1): exactly one match is required
  all       every match is used (eng_runner fp_*.pt, PubChem runner fpnet_*.pt, rdkit wheels): the set of matches
            must equal the set of manifest artifacts that share this entry
  bundle    outer bundle.py find_bundle(): directories with final_model.pt and config.json (pathlib rglob) whose four
            files match MODEL_PINS; exactly one, and it must be the manifest's directory
  within    the search starts in the parent of the shortest match of `within` (raised by within_up levels) instead of
            under /kaggle/input/**; `up` raises the matched path itself (e.g. up=2 from casmi/engine.py is the code dir);
            `contains` keeps matches containing that substring; '{pytag}' in a pattern becomes e.g. cp312.
"""
import glob
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class GuardError(RuntimeError):
    """Raised in strict mode when any provenance check fails."""


def guard_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def guard_tree_files(path, exclude=()):
    """Files below directory `path` as sorted relative paths, without the excluded prefixes."""
    out = []
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames.sort()
        for name in filenames:
            rel = os.path.relpath(os.path.join(dirpath, name), path).replace(os.sep, '/')
            if not any(rel.startswith(x.rstrip('/') + '/') or rel == x.rstrip('/') for x in exclude):
                out.append(rel)
    return sorted(out)


def guard_mounts(root):
    """Every mount under `root`: dicts with path, kind, owner (None when the layout does not show it), slug."""
    out = []
    if not os.path.isdir(root):
        return out
    kinds = {'datasets': 'dataset', 'notebooks': 'notebook', 'models': 'model'}
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if not os.path.isdir(p):
            out.append(dict(path=p, kind='file', owner=None, slug=name))
        elif name in kinds:
            for owner in sorted(os.listdir(p)):
                po = os.path.join(p, owner)
                if not os.path.isdir(po):
                    out.append(dict(path=po, kind='file', owner=None, slug=owner))
                    continue
                for slug in sorted(os.listdir(po)):
                    out.append(dict(path=os.path.join(po, slug), kind=kinds[name], owner=owner, slug=slug))
        elif name == 'competitions':
            for slug in sorted(os.listdir(p)):
                out.append(dict(path=os.path.join(p, slug), kind='competition', owner=None, slug=slug))
        else:
            out.append(dict(path=p, kind='legacy', owner=None, slug=name))
    return out


def guard_match(mount, dataset_id, competition):
    """True when `mount` is the dataset `dataset_id` ('owner/slug' or 'competitions/<slug>')."""
    owner, slug = dataset_id.split('/', 1)
    if owner == 'competitions':
        return mount['kind'] in ('competition', 'legacy') and mount['slug'].lower() == slug.lower()
    if mount['kind'] == 'dataset':
        return mount['owner'] == owner and mount['slug'] == slug
    return mount['kind'] == 'legacy' and mount['slug'] == slug


def guard_up(path, n):
    for _ in range(n):
        path = os.path.dirname(path)
    return path


def guard_candidates(root, entry, pytag):
    """(matches, base_problem) of one resolves entry, matches already raised by entry['up']."""
    pattern = entry['pattern'].replace('{pytag}', pytag)
    if entry.get('within'):
        anchors = sorted(glob.glob(f"{root}/**/{entry['within'].replace('{pytag}', pytag)}", recursive=True), key=len)
        if not anchors:
            return [], f"anchor {entry['within']} not found"
        base = guard_up(os.path.dirname(anchors[0]), entry.get('within_up', 0))
        hits = glob.glob(os.path.join(base, pattern), recursive=True)
    else:
        hits = glob.glob(f'{root}/**/{pattern}', recursive=True)
    if entry.get('contains'):
        hits = [h for h in hits if entry['contains'] in h]
    return [guard_up(h, entry.get('up', 0)) for h in hits], None


def guard_pick(rule, matches):
    """(winners, problem) under the pipeline rule; winners is a list (one element except for 'all')."""
    if not matches:
        return [], 'no match'
    if rule == 'shortest':
        s = sorted(matches, key=len)
        tied = sorted({m for m in s if len(m) == len(s[0])})
        if len(tied) > 1:
            return [s[0]], 'ambiguous: equal-length matches ' + ', '.join(tied)
        return [s[0]], None
    if rule == 'sorted':
        return [sorted(matches)[0]], None
    if rule == 'unique':
        u = sorted(set(matches))
        return u[:1], None if len(u) == 1 else 'not unique: ' + ', '.join(u)
    if rule == 'all':
        return sorted(set(matches)), None
    raise ValueError(rule)


def guard_run(manifest, strict=False, input_root='/kaggle/input', report_path='/kaggle/working/provenance_report.json',
              workers=8):
    """Run every check, write the report, and raise GuardError in strict mode if anything is wrong."""
    t0 = time.time()
    root = os.path.normpath(input_root)
    pytag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    competition = 'competitions/' + manifest['competition']
    violations = []

    def flag(code, subject, detail):
        violations.append(dict(code=code, subject=subject, detail=detail))

    # (a) mounts against the whitelist
    attached = {d['id'] for d in manifest['datasets'] if not d['planned']}
    listed = attached | {competition}
    mounts = guard_mounts(root)
    where = {}
    for m in mounts:
        ids = sorted(i for i in listed if guard_match(m, i, competition))
        m['id'] = ids[0] if len(ids) == 1 else None
        m['owner_verified'] = m['kind'] == 'dataset'
        if not ids:
            flag('extra_mount', m['path'], f"{m['kind']} mount not in the manifest")
        elif len(ids) > 1:
            flag('ambiguous_mount', m['path'], 'matches ' + ', '.join(ids))
        elif ids[0] in where:
            flag('duplicate_mount', m['path'], f'{ids[0]} is also mounted at {where[ids[0]]}')
        else:
            where[ids[0]] = m['path']
    for i in sorted(listed - set(where)):
        flag('missing_mount', i, 'listed and attached, but not mounted')

    def dataset_of(path):
        best = None
        for i, p in where.items():
            if (path == p or path.startswith(p + os.sep)) and (best is None or len(p) > len(where[best])):
                best = i
        return best

    arts = manifest['artifacts']
    expected = {}
    for a in arts:
        base = where.get(a['dataset'])
        expected[a['id']] = os.path.normpath(os.path.join(base, a['path'])) if base else None

    # (c) resolution with the pipeline's rules
    groups = {}
    for a in arts:
        for e in a['resolves']:
            key = json.dumps([e['pattern'], e.get('rule', 'shortest'), e.get('within'), e.get('within_up', 0),
                              e.get('up', 0), e.get('contains')])
            groups.setdefault(key, []).append(a)
    pin_of = {a['pin'].split('/', 1)[1]: a for a in arts if a.get('pin', '').startswith('model_pins/')}
    hashes = {}

    def file_hash(path):
        if path not in hashes:
            hashes[path] = (guard_sha256(path), os.path.getsize(path))
        return hashes[path]

    resolved = {a['id']: [] for a in arts}
    bundle_needed = []
    for key, members in groups.items():
        pattern, rule, within, within_up, up, contains = json.loads(key)
        entry = dict(pattern=pattern, within=within, within_up=within_up, up=up, contains=contains)
        if rule == 'bundle':
            bundle_needed.append(members)
            continue
        matches, problem = guard_candidates(root, entry, pytag)
        winners, pick_problem = guard_pick(rule, matches) if problem is None else ([], problem)
        want = sorted({expected[a['id']] for a in members if expected[a['id']]})
        for a in members:
            ok = pick_problem is None and (winners == want if rule == 'all' else
                                           bool(winners) and winners[0] == expected[a['id']])
            rec = dict(pattern=pattern, rule=rule, within=within, contains=contains, winners=winners,
                       winner_datasets=[dataset_of(w) for w in winners], ok=ok, detail=pick_problem)
            resolved[a['id']].append(rec)
            if not ok:
                code = 'resolve_ambiguous' if pick_problem and pick_problem.startswith(('ambiguous', 'not unique')) else (
                    'resolve_missing' if not winners else 'resolve_mismatch')
                flag(code, a['id'], f"{pattern} ({rule}) -> {winners or pick_problem}; manifest expects "
                                    f"{want if rule == 'all' else expected[a['id']]}")

    # (b) existence and hashes (files and directory trees), in parallel
    todo = set()
    tree_files = {}
    for a in arts:
        p = expected[a['id']]
        if p and os.path.isdir(p):
            tree_files[a['id']] = guard_tree_files(p, a.get('exclude', ()))
            todo.update(os.path.join(p, r) for r in tree_files[a['id']])
        elif p and os.path.isfile(p):
            todo.add(p)
        for rec in resolved[a['id']]:
            for w in rec['winners']:
                if os.path.isfile(w):
                    todo.add(w)
    roots = []
    for members in bundle_needed:
        roots = sorted({str(q.parent) for q in Path(root).rglob('final_model.pt') if (q.parent / 'config.json').is_file()})
        for r in roots:
            todo.update(os.path.join(r, n) for n in pin_of if os.path.isfile(os.path.join(r, n)))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(file_hash, sorted(todo)))

    def digest(a):
        p = expected[a['id']]
        if a['id'] in tree_files:
            lines = ''.join(f'{r}\t{hashes[os.path.join(p, r)][0]}\n' for r in tree_files[a['id']])
            return hashlib.sha256(lines.encode()).hexdigest(), sum(hashes[os.path.join(p, r)][1] for r in tree_files[a['id']])
        return hashes[p]

    for members in bundle_needed:
        pins = {}
        for n, a in pin_of.items():
            if a['sha256']:
                pins[n] = a['sha256']
            elif expected[a['id']] and os.path.isfile(expected[a['id']]):
                pins[n] = hashes[expected[a['id']]][0]
        matching = [r for r in roots if len(pins) == len(pin_of) and
                    all(os.path.isfile(os.path.join(r, n)) and hashes[os.path.join(r, n)][0] == h for n, h in pins.items())]
        for a in members:
            want = os.path.dirname(expected[a['id']]) if expected[a['id']] else None
            ok = len(matching) == 1 and matching[0] == want
            resolved[a['id']].append(dict(pattern='final_model.pt', rule='bundle', within=None, contains=None,
                                          winners=matching, winner_datasets=[dataset_of(w) for w in matching], ok=ok,
                                          detail=None if ok else f'{len(matching)} bundles match the pins among {roots}'))
            if not ok:
                flag('resolve_mismatch', a['id'], f'bundle -> {matching}; manifest expects {want}')

    records = []
    for a in arts:
        p = expected[a['id']]
        present = bool(p) and os.path.exists(p)
        sha = size = None
        if present:
            sha, size = digest(a)
        rec = dict(id=a['id'], status=a['status'], origin=a['origin'], dataset=a['dataset'], expected_path=p,
                   present=present, sha256=sha, size=size, manifest_sha256=a['sha256'], manifest_size=a['size'],
                   resolves=resolved[a['id']])
        first = next((r for r in resolved[a['id']] if r['winners']), None)
        if first:
            w = first['winners'][0]
            rec['resolved_path'] = w
            rec['resolved_dataset'] = first['winner_datasets'][0]
            if w in hashes:
                rec['resolved_sha256'], rec['resolved_size'] = hashes[w]
            elif w == p and present:
                rec['resolved_sha256'], rec['resolved_size'] = sha, size
        records.append(rec)
        if a['status'] == 'planned' and not present:
            flag('planned_not_mounted', a['id'], f"planned in {a['dataset']}:{a['path']}")
        elif not present:
            flag('missing_artifact', a['id'], f'{p} not found' if p else f"dataset {a['dataset']} not mounted")
        elif a.get('variable'):
            continue
        elif a['sha256'] is None:
            flag('unhashed', a['id'], f'manifest has no sha256; found {sha}')
        elif sha != a['sha256'] or (a['size'] is not None and size != a['size']):
            flag('hash_mismatch', a['id'], f"found {sha} ({size} B), manifest {a['sha256']} ({a['size']} B)")

    forbidden = []
    for f in manifest['forbidden']:
        hits = sorted(glob.glob(f"{root}/**/{f['pattern'].replace('{pytag}', pytag)}", recursive=True))
        forbidden.append(dict(pattern=f['pattern'], hits=hits))
        if hits:
            flag('forbidden_present', f['pattern'], ', '.join(hits[:5]))

    report = dict(preset=manifest['preset'], strict=bool(strict), input_root=root, python_tag=pytag,
                  seconds=round(time.time() - t0, 1), files_hashed=len(hashes),
                  bytes_hashed=sum(s for _, s in hashes.values()), mounts=mounts, artifacts=records,
                  forbidden=forbidden, violations=violations, ok=not violations)
    if report_path:
        os.makedirs(os.path.dirname(report_path) or '.', exist_ok=True)
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=1)
    counts = {}
    for v in violations:
        counts[v['code']] = counts.get(v['code'], 0) + 1
    print(f"R0 GUARD {manifest['preset']}: {len(mounts)} mounts, {len(arts)} artifacts, {len(hashes)} files hashed "
          f"({report['bytes_hashed'] / 1e9:.2f} GB) in {report['seconds']} s; violations {counts or 'none'}", flush=True)
    for v in violations[:80]:
        print(f"  {v['code']:<20} {v['subject']}: {v['detail'][:300]}", flush=True)
    if strict and violations:
        raise GuardError(f'{len(violations)} provenance violations (strict): ' +
                         '; '.join(f"{v['code']} {v['subject']}" for v in violations[:20]))
    return report
