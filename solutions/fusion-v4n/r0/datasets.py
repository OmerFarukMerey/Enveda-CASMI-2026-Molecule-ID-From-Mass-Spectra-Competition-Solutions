"""Assemble upload-ready private Kaggle dataset folders for R0 from data/r0/, and pin a manifest to them (nothing is uploaded).

usage: python solutions/fusion-v4n/r0/datasets.py assemble [--rows-variant n200] [--nets DIR] [--data data/r0] [--out data/r0/upload]
                                                           [--owner ilkeryasin8] [--only engine2|priors|xlib|engine1] [--force]
       python solutions/fusion-v4n/r0/datasets.py assemble --only engine1 [--e1nets <data>/e1nets/weights] [--v4b DIR] [--pool DIR] [--ranker DIR]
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
  casmi26-r0-xlib/ (manifest #14-own-xlib-*, switch xlib_promote=strict|primary|overlay; only with --only xlib)
    xlib/                           xlib_compact.parquet train_keys.parquet LIBRARY_BUILD.json PROVENANCE.<source>.json
                                    from <data>/xlib/compact/ (r0/xlib/compact.py; its BUILD.json travels as the sidecar);
                                    xlib_raw.parquet RAW_BUILD.json from the same folder (r0/xlib/raw.py, for overlay)
  casmi26-r0-engine1/ (manifest.r0b.json #2, #5-#10; only with --only engine1)
    casmi26-v4b-models/             fe_A.pt fpnet_0.pt (our A), fe_B.pt (our B); code/ (with fe_v4/res/), fe_D.pt and
                                    LICENSE-NOTICE.txt as byte copies of ahmedberatozer/casmi26-v4b-models (--v4b: its download,
                                    every file checked against its MANIFEST.json); with --ranker also ranker_v4b.pkl and our
                                    MANIFEST.json (the public one with our fe_A / fe_B / fpnet_0 / ranker hashes and sources)
    casmi26-v3-models/              fpnet_0.pt (our A), fpnet_1.pt (our B)
    casmi26-fpnet-full1/            fpnet_full1.pt
    casmi26-fold-safe-fpnet/        fpnet_fold0.pt, MODEL_INPUTS.json (ours: the public contract's keys for our checkpoint),
                                    fp_bits.npy (byte copy of the v2-pool bit list, --pool)
    training/<net>/                 TRAINING.md run.json of each training kernel output; training/ACCEPT.json
  The nets come from the four kernel outputs (--e1nets <dir>/<net>/casmi26-r0-e1-net-<net>/): refused unless run.json says
  complete, its output sha256 / size equal the file and <data>/e1nets/ACCEPT.json passes the net. Without --ranker the
  ranker and MANIFEST.json are left out (#9 and #2-v4b-manifest stay planned; frozen cell 26 cannot run without them).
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
assembly are left alone and listed. Directory artifacts (path ending in '/') get the guard's tree digest over the
assembled files below them (minus `exclude`). Byte copies of third-party files (engine1: code/, fe_D.pt, fp_bits.npy) keep
their origin and must have the sha256 the manifest already pins, else pin refuses.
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
ENGINE1_SLUG = 'casmi26-r0-engine1'
XLIB_FOLDER = 'xlib'
XLIB_FILES = ('xlib_compact.parquet', 'train_keys.parquet', 'LIBRARY_BUILD.json', 'PROVENANCE.gnps.json',
              'PROVENANCE.massbank.json', 'PROVENANCE.msnlib.json', 'xlib_raw.parquet', 'RAW_BUILD.json')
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
# files of an input folder written by another script than the folder's BUILD.json names (that BUILD.json lists them as
# inputs): (script, command) or (script, command, record): record = that script's own record file, assembled next to
# the file, whose commit and command the pin then takes
OTHER_PRODUCER = {'coconut-casmi26-candidates/fp_bits.npy': ('solutions/fusion-v4n/r0/tables/select_bits.py',
                                                             'python solutions/fusion-v4n/r0/tables/select_bits.py'),
                  'xlib/xlib_raw.parquet': ('solutions/fusion-v4n/r0/xlib/raw.py', 'python solutions/fusion-v4n/r0/xlib/raw.py',
                                            'RAW_BUILD.json')}
NETS_LAUNCHER = 'solutions/fusion-v4n/r0/eng2/nets_launch.py'
SUBTITLES = {ENGINE2_SLUG: 'R0 rebuilds for CASMI26 engine 2; provenance in BUILD.json',
             ENGINE2_OWN_SLUG: 'R0 engine-2 rebuilds, rows built with our own FP nets; see BUILD.json',
             NETS_SLUG: 'R0 engine-2 FP nets retrained from published code; provenance in BUILD.json',
             PRIORS_SLUG: 'R0 NIST-free depositor masks for the CASMI26 popularity prior',
             XLIB_SLUG: 'R0 reference MS2 library from MassBank, GNPS and MSnLib; see BUILD.json'}
SUBTITLES[ENGINE1_SLUG] = 'R0b engine-1 FPNets retrained from published code; see BUILD.json'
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


# engine 1 (r0b): the four FPNets of kaggle_jobs/e1_nets, written by build_job.py at E1_COMMIT into kernels pushed as v1
E1_SCRIPT = 'solutions/fusion-v4n/kaggle_jobs/e1_nets/build_job.py'
E1_COMMIT = '255447908dd37c19cd8f9021fe57be8b6d52b6d6'
E1_NETS = {   # net: (trained file, targets in the dataset, build_job.py arguments of its kernel)
    'a': ('fpnet_a.pt', ('casmi26-v4b-models/fe_A.pt', 'casmi26-v4b-models/fpnet_0.pt', 'casmi26-v3-models/fpnet_0.pt'),
          '--nets a,b,full1 --precision fp16'),
    'b': ('fpnet_b.pt', ('casmi26-v4b-models/fe_B.pt', 'casmi26-v3-models/fpnet_1.pt'), '--nets a,b,full1 --precision fp16'),
    'full1': ('fpnet_full1.pt', ('casmi26-fpnet-full1/fpnet_full1.pt',), '--nets a,b,full1 --precision fp16'),
    'fold0': ('fpnet_fold0.pt', ('casmi26-fold-safe-fpnet/fpnet_fold0.pt',), '--nets fold0'),
}
V4B_DATASET = 'ahmedberatozer/casmi26-v4b-models'
V4B_MANIFEST_SHA = 'e64b960037769971e146a35932e29ed3f042de1716e4dbe281ebd84a7cfc3b6a'   # manifest.r0a.json #2-v4b-manifest
V4B_COPIES = ('fe_D.pt', 'LICENSE-NOTICE.txt')                                              # plus code/ (every file)
POOL_DATASET = 'ahmedberatozer/casmi26-v2-pool'
POOL_BITS_SHA = 'c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677'          # v2 pool fp_bits.npy (10,226 bits)
FOLD_CONTRACT = {   # keys of dmitriigluzdov/casmi26-fold-safe-fpnet MODEL_INPUTS.json that hold for our checkpoint; only
    'output_bits': 10226, 'fp_bits': 'fp_bits.npy',   # output_bits is read (display cell, inside try)
    'architecture_source': 'ahmedberatozer/casmi26-v3-models', 'fingerprint_bits_source': POOL_DATASET,
    'fpnet_code_sha256': '0ea6e372d1f045a877d350234c2ccf5d93fdd98cb23bd4c22376bf7e99547608',
    'query_preprocessing': 'casmi.fpnet.prep_peaks + collate; single-spectrum and merged-polarity means are protocol-specific; see panel replay'}
RANKER_FILES = ('ranker_v4b.pkl', 'run.json', 'ACCEPT.json')   # --ranker: the fit kernel's output folder plus the acceptance
# summary (kaggle_jobs/e1_ranker/accept_job.py summarize); TRAINING.md and ranker_v4b.json travel too


def _e1_net(e1nets, accept, net):
    """(folder, run.json dict) of one training kernel output, after its checks."""
    file = E1_NETS[net][0]
    d = os.path.join(e1nets, net, f'casmi26-r0-e1-net-{net}')
    for n in (file, 'run.json', 'TRAINING.md'):
        if not os.path.isfile(os.path.join(d, n)):
            raise AssemblyError(f'{d} lacks {n} (kaggle kernels output ilkeryasin8/casmi26-r0-e1-train-{net})')
    run = json.load(open(os.path.join(d, 'run.json')))
    out = run.get('output') or {}
    if run.get('status') != 'complete' or out.get('file') != file:
        raise AssemblyError(f'{d}/run.json: status {run.get("status")!r}, output {out.get("file")!r} (need complete, {file})')
    got = sha256(os.path.join(d, file))
    if got != out.get('sha256') or os.path.getsize(os.path.join(d, file)) != out.get('size'):
        raise AssemblyError(f'{d}/{file}: sha256 {got} / size differ from run.json {out.get("sha256")} / {out.get("size")}')
    if not ((accept.get('nets') or {}).get(net) or {}).get('pass'):
        raise AssemblyError(f'net {net} has not passed its acceptance (ACCEPT.json)')
    return d, run


def _e1_record(key, schema, source, build):
    return dict(key=key, source=source, build=dict(build, schema=schema))


def plan_engine1(data, e1nets, v4b, pool, ranker=None, gen=None):
    """Plan of casmi26-r0-engine1. Generated files (MODEL_INPUTS.json, with --ranker MANIFEST.json) are written to `gen`."""
    accept_p = os.path.join(data, 'e1nets', 'ACCEPT.json')
    if not os.path.isfile(accept_p):
        raise AssemblyError(f'{accept_p} missing (kaggle_jobs/e1_nets/accept_job.py summarize)')
    accept = json.load(open(accept_p))
    plan, shas = [], {}
    for net, (file, targets, args) in E1_NETS.items():
        d, run = _e1_net(e1nets, accept, net)
        shas[net] = run['output']['sha256']
        rec = _e1_record(f'net-{net}', 'r0-e1-net', d, dict(
            script=E1_SCRIPT, commit=E1_COMMIT, kernel=f'ilkeryasin8/{run["net"]["kernel"]}', kernel_version=1,
            command=(f'python {E1_SCRIPT} {args} && kaggle kernels push -p data/r0/e1nets/jobs/{run["net"]["kernel"]} '
                     f'(ilkeryasin8/{run["net"]["kernel"]} v1, {run.get("gpu")}, {run.get("job_hours", 0):.2f} h); trainer: '
                     f'PYTHONHASHSEED={run["net"]["seed"]} ' + ' '.join(repr(c) if c == '' else c for c in run['command'])),
            run_sha256=sha256(os.path.join(d, 'run.json')), precision=run.get('precision'), output=run['output'],
            acceptance=accept['nets'][net]))
        plan.append((d, None, [(file, t) for t in targets] + [('run.json', f'training/{net}/run.json'),
                                                             ('TRAINING.md', f'training/{net}/TRAINING.md')], rec))
    plan.append((os.path.dirname(accept_p), None, [('ACCEPT.json', 'training/ACCEPT.json')],
                 _e1_record('acceptance', 'r0-e1-accept', accept_p, dict(script='solutions/fusion-v4n/kaggle_jobs/e1_nets/accept_job.py',
                                                                         rule=accept.get('rule')))))
    # byte copies of the public v4b files the chain needs next to our nets (checked against the author's MANIFEST.json)
    man_p = os.path.join(v4b, 'MANIFEST.json')
    if not os.path.isfile(man_p) or sha256(man_p) != V4B_MANIFEST_SHA:
        raise AssemblyError(f'{man_p}: not the public {V4B_DATASET} MANIFEST.json ({V4B_MANIFEST_SHA[:12]})')
    man = json.load(open(man_p))
    code = []
    for dp, dns, fns in os.walk(os.path.join(v4b, 'code')):
        dns[:] = sorted(x for x in dns if x != '__pycache__')
        code += [os.path.relpath(os.path.join(dp, f), v4b).replace(os.sep, '/') for f in fns if not f.endswith('.pyc')]
    names = sorted(code) + list(V4B_COPIES)
    for n in names:
        h = man['files'].get(n)
        if n in man['files'] and sha256(os.path.join(v4b, n)) != h:
            raise AssemblyError(f'{v4b}/{n} differs from the author\'s MANIFEST.json')
    missing = [n for n in man['files'] if (n.startswith('code/') or n in V4B_COPIES) and n not in names]
    if missing:
        raise AssemblyError(f'{v4b} lacks {missing}')
    plan.append((v4b, None, [(n, f'casmi26-v4b-models/{n}') for n in names],
                 _e1_record('v4b-copy', 'r0-copy', v4b, dict(copy_of=V4B_DATASET, manifest_sha256=V4B_MANIFEST_SHA))))
    bits = os.path.join(pool, 'fp_bits.npy')
    if not os.path.isfile(bits) or sha256(bits) != POOL_BITS_SHA:
        raise AssemblyError(f'{bits}: not the {POOL_DATASET} bit list ({POOL_BITS_SHA[:12]})')
    plan.append((pool, None, [('fp_bits.npy', 'casmi26-fold-safe-fpnet/fp_bits.npy')],
                 _e1_record('pool-bits', 'r0-copy', pool, dict(copy_of=POOL_DATASET))))
    # generated: the fold-0 slot's input contract and, with our ranker, the v4b MANIFEST.json
    gen = gen or os.path.join(data, 'e1nets', 'generated')
    os.makedirs(gen, exist_ok=True)
    contract = dict(checkpoint='fpnet_fold0.pt', checkpoint_sha256=shas['fold0'], **FOLD_CONTRACT, fp_bits_sha256=POOL_BITS_SHA,
                    checkpoint_source=f'ilkeryasin8/{ENGINE1_SLUG} (kernel ilkeryasin8/casmi26-r0-e1-train-fold0 v1)',
                    trainer='dmitriigluzdov/casmi26-fold-safe-fpnet train_fpnet.py and its published fold-0 split.parquet, '
                            'byte copies in ilkeryasin8/casmi26-r0-e1-train-code (kaggle_jobs/e1_nets)',
                    licence='checkpoint: ours, trained on the competition train.parquet only (competition terms); '
                            'fingerprint bits and fpnet code: their authors\' terms')
    gen_names = ['MODEL_INPUTS.json']
    with open(os.path.join(gen, 'MODEL_INPUTS.json'), 'w') as f:
        json.dump(contract, f, indent=2)
    plan_gen = [('MODEL_INPUTS.json', 'casmi26-fold-safe-fpnet/MODEL_INPUTS.json')]
    if ranker:
        for n in RANKER_FILES:
            if not os.path.isfile(os.path.join(ranker, n)):
                raise AssemblyError(f'{ranker} lacks {n}')
        rr = json.load(open(os.path.join(ranker, 'run.json')))
        out = rr.get('output') or {}
        rk = os.path.join(ranker, 'ranker_v4b.pkl')
        if rr.get('status') != 'complete' or out.get('sha256') != sha256(rk):
            raise AssemblyError(f'{ranker}/run.json: status {rr.get("status")!r} / output sha256 do not match ranker_v4b.pkl')
        racc = json.load(open(os.path.join(ranker, 'ACCEPT.json')))
        if not racc.get('pass') or racc.get('ranker_sha256') != out.get('sha256'):
            raise AssemblyError(f'{ranker}/ACCEPT.json: the ranker {str(out.get("sha256"))[:12]} has not passed its acceptance '
                                f'(kaggle_jobs/e1_ranker/accept_job.py summarize)')
        used = {k: v for k, v in (rr.get('inputs') or {}).items() if k in ('fpnet_a.pt', 'fpnet_b.pt')}
        if used != {'fpnet_a.pt': shas['a'], 'fpnet_b.pt': shas['b']}:
            raise AssemblyError(f'{ranker}: rows built with nets {used}, not with our A / B {shas["a"][:12]} / {shas["b"][:12]}')
        extra = [n for n in ('TRAINING.md', 'ranker_v4b.json') if os.path.isfile(os.path.join(ranker, n))]
        plan.append((ranker, None, [('ranker_v4b.pkl', 'casmi26-v4b-models/ranker_v4b.pkl'), ('run.json', 'training/ranker/run.json'),
                                    ('ACCEPT.json', 'training/ranker/ACCEPT.json')]
                     + [(n, f'training/ranker/{n}') for n in extra],
                     _e1_record('ranker', 'r0-e1-ranker', ranker, dict(script=rr.get('script'), commit=rr.get('commit'),
                                                                    command=rr.get('command'), run_sha256=sha256(os.path.join(ranker, 'run.json')),
                                                                    output=out, acceptance=racc))))
        ours = dict(man, dataset=f'ilkeryasin8/{ENGINE1_SLUG}', created=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S'),
                    fe_models=[dict(file='fe_A.pt', source='ilkeryasin8/casmi26-r0-e1-train-a v1 fpnet_a.pt'),
                               dict(file='fe_B.pt', source='ilkeryasin8/casmi26-r0-e1-train-b v1 fpnet_b.pt'),
                               dict(file='fe_D.pt', source=f'{V4B_DATASET} fe_D.pt (byte copy)')],
                    ranker=dict(man['ranker'], source=rr.get('kernel') or ranker),
                    files=dict(man['files'], **{'fe_A.pt': shas['a'], 'fpnet_0.pt': shas['a'], 'fe_B.pt': shas['b'],
                                                'ranker_v4b.pkl': out['sha256']}))
        with open(os.path.join(gen, 'MANIFEST.json'), 'w') as f:
            json.dump(ours, f, indent=1)
        gen_names.append('MANIFEST.json')
        plan_gen.append(('MANIFEST.json', 'casmi26-v4b-models/MANIFEST.json'))
    plan.append((gen, None, plan_gen, _e1_record('generated', 'r0-generated', gen, dict(script='solutions/fusion-v4n/r0/datasets.py',
                                                                                         files=gen_names))))
    return plan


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
    for entry in plan:
        src, folder, names = entry[:3]
        record = entry[3] if len(entry) > 3 else None
        if record is None:                     # an r0 build folder: its BUILD.json (and VERIFY.json) travel as sidecars
            pairs = [(n, f'{folder}/{n}') for n in list(names) + [s for s in SIDECARS if os.path.isfile(os.path.join(src, s))]]
        else:                                  # explicit (source name, dataset path) pairs and a provenance record
            pairs = list(names)
        for n, rel in pairs:
            d = os.path.join(root, rel)
            os.makedirs(os.path.dirname(d), exist_ok=True)      # names may carry a subfolder (logs/...)
            _place(os.path.join(src, n), d)
            files[rel] = dict(sha256=sha256(d), bytes=os.path.getsize(d))
            if record is not None:
                files[rel]['input'] = record['key']
        if record is None:
            b = os.path.join(src, 'BUILD.json')
            inputs[folder] = dict(source=os.path.relpath(src, REPO), build_sha256=sha256(b), build=json.load(open(b)))
        else:
            inputs[record['key']] = dict(source=os.path.relpath(record['source'], REPO), build=record['build'])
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
    if b.get('schema') in ('r0-e1-net', 'r0-e1-ranker', 'r0-e1-accept', 'r0-generated'):
        return b.get('script'), b.get('commit'), b.get('command')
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


def M_is_tree(path):
    return path.endswith('/')


def tree_entry(files, a):
    """{sha256, bytes, input} of directory artifact `a` from an assembled BUILD.json `files` map: the guard's tree digest
    (sorted relative paths, 'rel<TAB>sha256' lines) over the files below a['path'] minus a['exclude']; None if empty."""
    p = a['path']
    rels = sorted(r[len(p):] for r in files if r.startswith(p))
    rels = [r for r in rels if not any(r.startswith(x.rstrip('/') + '/') or r == x.rstrip('/') for x in a.get('exclude', ()))]
    if not rels:
        return None
    lines = ''.join(f'{r}\t{files[p + r]["sha256"]}\n' for r in rels)
    return dict(sha256=hashlib.sha256(lines.encode()).hexdigest(), bytes=sum(files[p + r]['bytes'] for r in rels),
                input=files[p + rels[0]].get('input'))


def pin(manifest_path, out):
    m = json.load(open(manifest_path))
    builds = {}
    for slug in (ENGINE2_SLUG, ENGINE2_OWN_SLUG, NETS_SLUG, PRIORS_SLUG, XLIB_SLUG, ENGINE1_SLUG):
        p = os.path.join(out, slug, 'BUILD.json')
        if os.path.isfile(p):
            b = json.load(open(p))
            builds[b['dataset']] = (b, sha256(p))
    by_id = {a['id']: a for a in m['artifacts']}
    pinned, missing = [], []
    for a in m['artifacts']:
        if a['dataset'] not in builds:
            continue
        b, bsha = builds[a['dataset']]
        bcmd = ' '.join(b['command']) if isinstance(b['command'], list) else b['command']
        f = tree_entry(b['files'], a) if M_is_tree(a['path']) else b['files'].get(a['path'])
        if f is None:
            missing.append(a['id'])
            continue
        key = f.get('input') or a['path'].split('/', 1)[0]
        inp = b['inputs'][key]
        source = inp['build']
        if source.get('schema') == 'r0-copy':      # a byte copy of a third-party file: it must be the file already pinned
            if a.get('sha256') not in (None, f['sha256']) or (a['origin'] != 'ours' and a.get('sha256') is None):
                raise SystemExit(f'refused: {a["id"]}: the assembled copy has sha256 {f["sha256"]}, the manifest pins {a.get("sha256")}')
            a.update(status='pinned', sha256=f['sha256'], size=f['bytes'])
            if a['origin'] == 'ours':              # e.g. #5-fold-safe-bits: the bit list, copied by the assembler
                a['producer'] = {'script': 'solutions/fusion-v4n/r0/datasets.py', 'commit': b['git_commit'], 'command': bcmd,
                                 'copy_of': source['copy_of'], 'build_json': f'{a["dataset"]} BUILD.json (sha256 {bsha})'}
            else:
                a['producer'] = dict(a['producer'], copied_by=f'solutions/fusion-v4n/r0/datasets.py (BUILD.json sha256 {bsha})')
            pinned.append(a['id'])
            continue
        script, commit, cmd = producer_of(source, a['path'].rsplit('/', 1)[-1])
        if a['path'] in OTHER_PRODUCER:
            other = OTHER_PRODUCER[a['path']]
            script, cmd = other[:2]
            if len(other) > 2:
                rec_rel = a['path'].rsplit('/', 1)[0] + '/' + other[2]
                if rec_rel not in b['files']:
                    raise SystemExit(f'refused: {a["id"]}: its producer record {rec_rel} is not in the assembly')
                rec = json.load(open(os.path.join(out, a['dataset'].split('/', 1)[1], rec_rel)))
                if rec.get('script') != script or rec.get('files', {}).get(a['path'].rsplit('/', 1)[-1], {}).get('sha256') != f['sha256']:
                    raise SystemExit(f'refused: {a["id"]}: {rec_rel} does not record this script and this file')
                commit, cmd = rec.get('commit'), rec.get('command') or cmd
        if source.get('schema') == 'r0-generated':
            commit, cmd = b['git_commit'], bcmd
        a.update(status='pinned', origin='ours', sha256=f['sha256'], size=f['bytes'])
        a['producer'] = {'script': script, 'commit': commit, 'command': cmd,
                         'build_json': (f'{inp["source"]}/BUILD.json (sha256 {inp["build_sha256"]})' if 'build_sha256' in inp else
                                        f'{a["dataset"]} BUILD.json (sha256 {bsha}), inputs.{key}')}
        if source.get('schema') in ('r0-e1-net', 'r0-e1-ranker'):
            a['producer'].update(kernel=source.get('kernel'), run_json_sha256=source.get('run_sha256'))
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
    ap.add_argument('--only', choices=['engine2', 'priors', 'xlib', 'engine1'], help='xlib and engine1 are assembled only when named here')
    ap.add_argument('--e1nets', default=None, help='engine1: folder of the four training kernel outputs (default <data>/e1nets/weights)')
    ap.add_argument('--v4b', default=os.path.join(REPO, 'data', 'external', 'ahmedberatozer__casmi26-v4b-models-2026-11-09', 'x'),
                    help=f'engine1: unpacked download of {V4B_DATASET} (code/, fe_D.pt, LICENSE-NOTICE.txt are copied)')
    ap.add_argument('--pool', default=os.path.join(REPO, 'data', 'input', 'datasets', 'ahmedberatozer', 'casmi26-v2-pool'),
                    help=f'engine1: {POOL_DATASET} folder (fp_bits.npy is copied)')
    ap.add_argument('--ranker', default=None, help='engine1: output folder of our ranker (kaggle_jobs/e1_ranker); adds ranker_v4b.pkl and MANIFEST.json')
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
        if a.only == 'engine1':
            e1 = a.e1nets or os.path.join(a.data, 'e1nets', 'weights')
            jobs.append((ENGINE1_SLUG, plan_engine1(a.data, e1, a.v4b, a.pool, a.ranker, gen=os.path.join(out, '.generated-' + ENGINE1_SLUG)),
                         dict(e1nets=os.path.relpath(e1, REPO), v4b=os.path.relpath(a.v4b, REPO), ranker=a.ranker and os.path.relpath(a.ranker, REPO))))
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
               ('manifest.r0a.json', 'manifest.r0b.json') if a.only == 'xlib' else
               ('manifest.r0b.json',) if a.only == 'engine1' else ('manifest.r0a.json',))
    for t in targets:
        print(f'then: python solutions/fusion-v4n/r0/datasets.py pin --manifest solutions/fusion-v4n/r0/{t}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
