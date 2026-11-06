"""Assemble upload-ready private Kaggle dataset folders for R0 from data/r0/, and pin a manifest to them (nothing is uploaded).

usage: python solutions/fusion-v4n/r0/datasets.py assemble [--rows-variant n200] [--nets DIR] [--data data/r0] [--out data/r0/upload]
                                                           [--owner ilkeryasin8] [--only engine2|priors|xlib] [--force]
       python solutions/fusion-v4n/r0/datasets.py pin --manifest solutions/fusion-v4n/r0/manifest.r0a.json [--out data/r0/upload]

assemble -> <out>/<slug>/ with the folder names the pipeline's lookups need:
  casmi26-r0-engine2/ (manifest #17-#22; rows built with the public prvsiyan nets) or, with --nets,
  casmi26-r0-e2own/ (same content, rows built with the nets in DIR):
    coconut-casmi26-candidates/     coco_fp.npy coco_mass.npy coco_meta.pkl fp_bits.npy    from <data>/coconut-casmi26-candidates/
    casmi-chebi-lmsd-structures/    bio_fp.npy bio_mass.npy bio_meta.pkl                   from <data>/casmi-chebi-lmsd-structures/
    casmi26-pubchemlite-cc0-candidate-fingerprints/  pubchemlite_{fp,mass}.npy pubchemlite_meta.pkl   from <data>/<same>/
    casmi26-ranker-features/        rank_train.npz                                         from <data>/rows/<variant>/
    casmi26-simulated-ranker-rows/  sim_rank_rows_nofp.npz                                 from <data>/rows/<variant>/
  casmi26-r0-e2nets/ (manifest #20 ours; only with --nets, assembled together with casmi26-r0-e2own)
    fp-models/                      fp_*.pt ACCEPTANCE.md logs/TRAINING_*.md               from DIR
  casmi26-r0-priors/ (manifest #13 own masks, switch spectral_library_bit=own-mask)
    casmi26-pubchem-popularity-prior/  pc_src_mask.npy pool_src_mask.npy pool_popularity.csv SOURCE_GROUPS.csv
                                       from <data>/casmi26-pubchem-popularity-prior/
  casmi26-r0-xlib/ (manifest #14-own-xlib-*, switch xlib_promote=strict|primary; only with --only xlib)
    xlib/                           xlib_compact.parquet train_keys.parquet LIBRARY_BUILD.json PROVENANCE.<source>.json
                                    from <data>/xlib/compact/ (r0/xlib/compact.py; its BUILD.json travels as the sidecar)
Nets and rows go together: the rows' BUILD.json names the nets they were built with (inputs.nets, sha256 per file).
Without --nets they must be the public pair (PUBLIC_NETS) and the rows go to casmi26-r0-engine2; with --nets they must
be exactly the fp_*.pt in DIR and the rows go to casmi26-r0-e2own. Anything else is refused, so neither dataset can
carry rows built on the other nets. The nets folder is not named casmi26-fp-models-v2 (the public folder name), so a
forbidden pattern on that name catches any public copy; the training logs (logs/train_*.log) stay out: no code reads them.
Every input folder must hold its BUILD.json (else the assembly is refused); it is copied next to the files, with
VERIFY.json where present. Each dataset root gets dataset-metadata.json (isPrivate true) and BUILD.json: sha256 and size
of every included file, the sha256 and content of each input BUILD.json, the command and git commit. Files are hard
links when possible, copies otherwise.

pin: for every artifact of the manifest whose dataset is an assembled one, set status pinned, sha256 and size from the
assembled BUILD.json and the producer (script, commit, command) from the input BUILD.json; an input of the artifact named
after another artifact of the manifest (e.g. #21's '#20-fp-single-s2') gets the sha256 the rows' BUILD.json records for
that file. The assemblies the manifest's datasets use are recorded under `assembled`. Artifacts whose file is not in the
assembly are left alone and listed.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ENGINE2_SLUG = 'casmi26-r0-engine2'
ENGINE2_OWN_SLUG = 'casmi26-r0-e2own'   # no longer than ENGINE2_SLUG: every shortest-match lookup it won on Kaggle still wins
NETS_SLUG = 'casmi26-r0-e2nets'
PRIORS_SLUG = 'casmi26-r0-priors'
XLIB_SLUG = 'casmi26-r0-xlib'
XLIB_FOLDER = 'xlib'
XLIB_FILES = ('xlib_compact.parquet', 'train_keys.parquet', 'LIBRARY_BUILD.json', 'PROVENANCE.gnps.json',
              'PROVENANCE.massbank.json', 'PROVENANCE.msnlib.json')
TABLES = {'coconut-casmi26-candidates': ('coco_fp.npy', 'coco_mass.npy', 'coco_meta.pkl', 'fp_bits.npy'),
          'casmi-chebi-lmsd-structures': ('bio_fp.npy', 'bio_mass.npy', 'bio_meta.pkl'),
          'casmi26-pubchemlite-cc0-candidate-fingerprints': ('pubchemlite_fp.npy', 'pubchemlite_mass.npy', 'pubchemlite_meta.pkl')}
ROWS = {'casmi26-ranker-features': 'rank_train.npz', 'casmi26-simulated-ranker-rows': 'sim_rank_rows_nofp.npz'}
NETS_FOLDER = 'fp-models'
NETS_EXTRAS = ('ACCEPTANCE.md',)        # plus logs/TRAINING_*.md; BUILD.json travels as the folder's sidecar
# the public engine-2 nets (prvsiyan/casmi26-fp-models-v2, manifest.r0a.json #20): rows built with them go to ENGINE2_SLUG
PUBLIC_NETS = {'fp_single_s2.pt': 'c19aa29016ed4d7a67bac38105b8fa5076c696c29eb66a504558c9b2e52b614a',
               'fp_merged_m1.pt': '261529c823825cbe2028684bbf7214a95a7e631ca9f656336d577c507cce8294'}
PRIORS = {'casmi26-pubchem-popularity-prior': ('pc_src_mask.npy', 'pool_src_mask.npy', 'pool_popularity.csv', 'SOURCE_GROUPS.csv')}
SIDECARS = ('BUILD.json', 'VERIFY.json')
# files of an input folder written by another script than the folder's BUILD.json names (that BUILD.json lists them as inputs)
OTHER_PRODUCER = {'coconut-casmi26-candidates/fp_bits.npy': ('solutions/fusion-v4n/r0/tables/select_bits.py',
                                                             'python solutions/fusion-v4n/r0/tables/select_bits.py')}
NETS_LAUNCHER = 'solutions/fusion-v4n/r0/eng2/nets_launch.py'
SUBTITLES = {ENGINE2_SLUG: 'R0 rebuilds for CASMI26 engine 2; provenance in BUILD.json',
             ENGINE2_OWN_SLUG: 'R0 engine-2 rebuilds, rows built with our own FP nets; see BUILD.json',
             NETS_SLUG: 'R0 engine-2 FP nets retrained from published code; provenance in BUILD.json',
             PRIORS_SLUG: 'R0 NIST-free depositor masks for the CASMI26 popularity prior',
             XLIB_SLUG: 'R0 reference MS2 library from MassBank, GNPS and MSnLib; see BUILD.json'}
SUBTITLE_LEN = (20, 80)  # Kaggle rejects a dataset whose subtitle is outside this range (checked server-side only)


class AssemblyError(RuntimeError):
    """An input is missing or incomplete; nothing is written."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _need(folder, names):
    if not os.path.isfile(os.path.join(folder, 'BUILD.json')):
        raise AssemblyError(f'{folder} has no BUILD.json (build not finished or not ours)')
    missing = [n for n in names if not os.path.isfile(os.path.join(folder, n))]
    if missing:
        raise AssemblyError(f'{folder} lacks {missing}')


def nets_files(nets):
    """{fp_*.pt name: sha256} of a nets folder, after checking it holds one single and one merged net and its BUILD.json."""
    if not os.path.isdir(nets):
        raise AssemblyError(f'{nets} is not a directory')
    pts = sorted(n for n in os.listdir(nets) if n.startswith('fp_') and n.endswith('.pt'))
    _need(nets, pts)
    if not any('merged' in n for n in pts) or all('merged' in n for n in pts):
        raise AssemblyError(f'{nets}: need at least one single and one merged fp_*.pt (eng_runner picks the role by name), got {pts}')
    return {n: sha256(os.path.join(nets, n)) for n in pts}


def rows_nets(rows):
    """{file name: sha256} of the nets the rows in folder `rows` were built with (their BUILD.json inputs.nets)."""
    b = json.load(open(os.path.join(rows, 'BUILD.json')))
    nets = (b.get('inputs') or {}).get('nets')
    if not nets:
        raise AssemblyError(f'{rows}/BUILD.json names no nets (inputs.nets): cannot tell which nets built these rows')
    return {n: v['sha256'] for n, v in sorted(nets.items())}


def plan_engine2(data, rows_variant, nets=None):
    """[(source folder, target folder, file names)], after checking every input. The rows must have been built with the
    public nets (nets=None) or with exactly the nets in folder `nets`."""
    plan = []
    for folder, names in TABLES.items():
        src = os.path.join(data, folder)
        _need(src, names)
        plan.append((src, folder, list(names)))
    rows = os.path.join(data, 'rows', rows_variant)
    _need(rows, ROWS.values())
    built_with = rows_nets(rows)
    want, which = (PUBLIC_NETS, 'the public prvsiyan nets') if nets is None else (nets_files(nets), f'the nets in {nets}')
    if built_with != want:
        hint = ' (pass --nets with the folder of the nets that built them)' if nets is None else ''
        raise AssemblyError(f'rows {rows_variant} were built with {built_with}, not with {which} {want}{hint}')
    for folder, name in ROWS.items():
        plan.append((rows, folder, [name]))
    return plan


def plan_nets(nets):
    """The nets dataset: fp_*.pt, ACCEPTANCE.md and logs/TRAINING_*.md of `nets` (training logs left out)."""
    pts = sorted(nets_files(nets))
    logs = os.path.join(nets, 'logs')
    training = sorted(f'logs/{n}' for n in (os.listdir(logs) if os.path.isdir(logs) else [])
                      if n.startswith('TRAINING_') and n.endswith('.md'))
    if not training:
        raise AssemblyError(f'{nets}/logs has no TRAINING_*.md')
    names = pts + list(NETS_EXTRAS) + training
    _need(nets, names)
    return [(nets, NETS_FOLDER, names)]


def plan_priors(data):
    plan = []
    for folder, names in PRIORS.items():
        src = os.path.join(data, folder)
        _need(src, names)
        plan.append((src, folder, list(names)))
    return plan


def plan_xlib(data):
    """The library dataset: the compact copy of r0/xlib/compact.py, with its BUILD.json."""
    src = os.path.join(data, 'xlib', 'compact')
    _need(src, XLIB_FILES)
    return [(src, XLIB_FOLDER, list(XLIB_FILES))]


def _place(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def assemble(plan, out, owner, slug, command, force=False, notes=None):
    root = os.path.join(out, slug)
    if os.path.exists(root):
        if not force:
            raise AssemblyError(f'{root} exists (use --force to replace it)')
        shutil.rmtree(root)
    files, inputs = {}, {}
    os.makedirs(root)
    for src, folder, names in plan:
        dst = os.path.join(root, folder)
        os.makedirs(dst, exist_ok=True)
        for n in list(names) + [s for s in SIDECARS if os.path.isfile(os.path.join(src, s))]:
            os.makedirs(os.path.dirname(os.path.join(dst, n)), exist_ok=True)      # names may carry a subfolder (logs/...)
            _place(os.path.join(src, n), os.path.join(dst, n))
            files[f'{folder}/{n}'] = dict(sha256=sha256(os.path.join(dst, n)), bytes=os.path.getsize(os.path.join(dst, n)))
        b = os.path.join(src, 'BUILD.json')
        inputs[folder] = dict(source=os.path.relpath(src, REPO), build_sha256=sha256(b), build=json.load(open(b)))
    subtitle = SUBTITLES.get(slug, 'R0 rebuild; provenance in BUILD.json')
    if not SUBTITLE_LEN[0] <= len(subtitle) <= SUBTITLE_LEN[1]:
        raise AssemblyError(f'subtitle of {slug} has {len(subtitle)} characters; Kaggle accepts {SUBTITLE_LEN[0]}-{SUBTITLE_LEN[1]}')
    meta = {'title': slug, 'id': f'{owner}/{slug}', 'licenses': [{'name': 'other'}], 'isPrivate': True,
            'subtitle': subtitle}
    with open(os.path.join(root, 'dataset-metadata.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    build = dict(dataset=f'{owner}/{slug}', built_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                 command=command, git_commit=git_commit(), notes=notes or {}, files=dict(sorted(files.items())), inputs=inputs)
    with open(os.path.join(root, 'BUILD.json'), 'w') as f:
        json.dump(build, f, indent=1)
    return root, build


def producer_of(input_build, name=None):
    """(script, commit, command) from an input BUILD.json of r0/tables, r0/eng2/rows.py or r0/priors, or, for file
    `name` of a nets folder (schema r0-eng2-nets), from its per-file training record."""
    b = input_build
    if str(b.get('schema', '')).startswith('r0-eng2-nets') and name in (b.get('files') or {}):
        t = b['files'][name].get('training') or {}
        return NETS_LAUNCHER, (b.get('git') or {}).get('commit_at_placement'), t.get('command_as_run')
    cmd = b.get('command')
    if isinstance(cmd, list):
        cmd = ' '.join(cmd)
    if cmd is None and b.get('argv'):
        cmd = 'python ' + ' '.join(b['argv'])
    git = b.get('git') or {}
    commit = git.get('commit') if isinstance(git, dict) else None
    commit = commit or b.get('commit')
    dirty = isinstance(git, dict) and any(v is True for k, v in git.items() if 'dirty' in k)
    script = b.get('script')
    if script is None and cmd:
        script = next((t for t in cmd.split() if t.endswith('.py')), None)
    if commit and dirty:
        commit += ' (builder files uncommitted or modified at build time)'
    return script, commit, cmd


def pin(manifest_path, out):
    m = json.load(open(manifest_path))
    builds = {}
    for slug in (ENGINE2_SLUG, ENGINE2_OWN_SLUG, NETS_SLUG, PRIORS_SLUG, XLIB_SLUG):
        p = os.path.join(out, slug, 'BUILD.json')
        if os.path.isfile(p):
            b = json.load(open(p))
            builds[b['dataset']] = (b, sha256(p))
    by_id = {a['id']: a for a in m['artifacts']}
    pinned, missing = [], []
    for a in m['artifacts']:
        if a['dataset'] not in builds:
            continue
        b, _ = builds[a['dataset']]
        f = b['files'].get(a['path'])
        if f is None:
            missing.append(a['id'])
            continue
        folder = a['path'].split('/', 1)[0]
        source = b['inputs'][folder]['build']
        script, commit, cmd = producer_of(source, a['path'].rsplit('/', 1)[-1])
        if a['path'] in OTHER_PRODUCER:
            script, cmd = OTHER_PRODUCER[a['path']]
        a.update(status='pinned', origin='ours', sha256=f['sha256'], size=f['bytes'])
        a['producer'] = {'script': script, 'commit': commit, 'command': cmd,
                         'build_json': f'{b["inputs"][folder]["source"]}/BUILD.json (sha256 {b["inputs"][folder]["build_sha256"]})'}
        nets = (source.get('inputs') or {}).get('nets') or {}
        for x in a['inputs']:                     # e.g. #21's '#20-fp-single-s2': the net the rows were built with
            ref = by_id.get(x['name'])
            if ref is not None and ref['path'].rsplit('/', 1)[-1] in nets:
                x['sha256'] = nets[ref['path'].rsplit('/', 1)[-1]]['sha256']
        pinned.append(a['id'])
    for d in m['datasets']:
        if d['id'] in builds:
            d['planned'] = False
    used = {d['id'] for d in m['datasets']}
    m['assembled'] = {i: dict(build_sha256=h, built_utc=b['built_utc'], git_commit=b['git_commit'], notes=b.get('notes', {}),
                              files=len(b['files'])) for i, (b, h) in sorted(builds.items()) if i in used}
    with open(manifest_path, 'w') as f:
        json.dump(m, f, indent=1)
        f.write('\n')
    return pinned, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=['assemble', 'pin'])
    ap.add_argument('--data', default=os.path.join(REPO, 'data', 'r0'))
    ap.add_argument('--rows-variant', default='n200', help='subfolder of <data>/rows/ (n200 ships; n80 selectable)')
    ap.add_argument('--nets', default=None, help=f'folder with our fp_*.pt networks and their BUILD.json: the rows were built with '
                                                  f'them; assembles {ENGINE2_OWN_SLUG} and {NETS_SLUG} instead of {ENGINE2_SLUG}')
    ap.add_argument('--out', default=None, help='default <data>/upload')
    ap.add_argument('--owner', default='ilkeryasin8')
    ap.add_argument('--only', choices=['engine2', 'priors', 'xlib'], help='xlib is assembled only when named here')
    ap.add_argument('--manifest', help='pin: manifest to update')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.data, 'upload')
    cmd = ['python', 'solutions/fusion-v4n/r0/datasets.py'] + list(argv if argv is not None else sys.argv[1:])
    if a.what == 'pin':
        if not a.manifest:
            raise SystemExit('pin needs --manifest')
        pinned, missing = pin(a.manifest, out)
        print(f'pinned {len(pinned)} artifacts of {a.manifest}: {pinned}')
        if missing:
            print(f'not in the assembly (left as they are): {missing}')
        return 0
    jobs = []
    try:
        if a.only in (None, 'engine2'):
            nets_rel = os.path.relpath(a.nets, REPO) if a.nets else None
            plan = plan_engine2(a.data, a.rows_variant, a.nets)
            rows_notes = dict(rows_variant=a.rows_variant, nets=nets_rel,
                              rows_nets=rows_nets(os.path.join(a.data, 'rows', a.rows_variant)))
            jobs.append((ENGINE2_OWN_SLUG if a.nets else ENGINE2_SLUG, plan, rows_notes))
            if a.nets:
                jobs.append((NETS_SLUG, plan_nets(a.nets), dict(nets=nets_rel, rows_variant=a.rows_variant)))
        if a.only in (None, 'priors'):
            jobs.append((PRIORS_SLUG, plan_priors(a.data), {}))
        if a.only == 'xlib':
            jobs.append((XLIB_SLUG, plan_xlib(a.data), {}))
        done = [assemble(plan, out, a.owner, slug, cmd, force=a.force, notes=notes) for slug, plan, notes in jobs]
    except AssemblyError as e:
        raise SystemExit(f'refused: {e}')
    for root, build in done:
        print(f'assembled {root}: {len(build["files"])} files, {sum(f["bytes"] for f in build["files"].values()) / 1e9:.3f} GB')
        for rel, f in build['files'].items():
            print(f'  {f["sha256"]}  {f["bytes"]:>12}  {rel}')
    print('not uploaded. Private datasets (no --public); --dir-mode zip uploads each subfolder as an archive that Kaggle')
    print('unpacks into a folder of the same name (skip would drop the subfolders the lookups need):')
    for root, _ in done:
        print(f'  kaggle datasets create -p {root} --dir-mode zip')
    targets = (('variant.own-engine2.json', 'manifest.r0b.json') if a.nets else
               ('manifest.r0a.json', 'manifest.r0b.json') if a.only == 'xlib' else ('manifest.r0a.json',))
    for t in targets:
        print(f'then: python solutions/fusion-v4n/r0/datasets.py pin --manifest solutions/fusion-v4n/r0/{t}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
