"""GL_EXTRA: GLACIER scores from our fine-tuned weights for molecules the GLACIER channel cannot score.

The casmi26-glacier runner scores positive [M+H]+ / [M+Na]+ spectra only (gl_runner.is_covered). With GL_EXTRA='gap',
molecules without such a spectrum get GLACIER scores from the fm-adapt fine-tune (ilkeryasin8/casmi26-fmadapt-glacier)
on every spectrum whose adduct is in GLACIER's adduct table, in both ion modes. Molecules that already have GLACIER
input keep their scores untouched.

As a script this file wraps the unmodified runner:
    python gl_extra.py <casmi26-glacier dir> <in.json> <out.json> [gl_runner.py options]
It imports gl_runner from that dir, replaces gl_runner.is_covered with covered() below and calls gl_runner.main() with
the same arguments, so input format, prediction, scoring, budget and checkpointing are the runner's own.
"""
import json, os, subprocess, sys, time

# test.parquet adduct names that ms-pred spells differently; every other test adduct has the same name in both
RENAME = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M-H4O2+H]+'}
# adduct names of GLACIER's one-hot table (ms_pred.common.ion2onehot_pos of the casmi26-glacier package)
VOCAB = frozenset((
    '[M+H]+', '[M+Na]+', '[M+K]+', '[M-H2O+H]+', '[M+H-H2O]+', '[M+H3N+H]+', '[M+NH4]+', '[M]+', '[M-H4O2+H]+',
    '[M+H-2H2O]+', '[M+H-H3N]+', '[M-H3N+H]+', '[M-NH3+H]+', '[M+H-NH3]+', '[M+H-CH2O2]+',
    '[M+CHO2]-', '[M-H]-', '[M+Cl]-', '[M-H2O-H]-', '[M-H-H2O]-', '[M-H-CO2]-'))
POS, NEG = ('positive', 'pos', '+', '1'), ('negative', 'neg', '-', '-1')


def covered(sp):
    """Replacement for gl_runner.is_covered: adduct in VOCAB and ion mode matching the adduct's charge sign."""
    ad, md = sp.get('adduct'), sp.get('mode')
    if ad not in VOCAB:
        return False
    md = str(md).lower() if isinstance(md, (str, int)) and not isinstance(md, bool) else None
    return md in (POS if ad.endswith('+') else NEG)


def gap_mids(gl_items, mids):
    """Molecules of mids without a single spectrum in the GLACIER channel's own input."""
    has = {str(it['mid']) for it in gl_items or [] if it.get('spectra')}
    return [str(m) for m in mids if str(m) not in has]


def build_items(all_items, gap):
    """Runner items for the gap molecules: all_items = fuse.build_ice_input(te, cands, covered_only=False); adducts
    renamed to ms-pred names, spectra outside VOCAB (or with a mode that contradicts the adduct) dropped."""
    gap = set(map(str, gap))
    out = []
    for it in all_items:
        if str(it['mid']) not in gap or not it.get('cands'):
            continue
        sp = [s for s in (dict(s, adduct=RENAME.get(s.get('adduct'), s.get('adduct'))) for s in it['spectra'])
              if covered(s)]
        if sp:
            out.append(dict(it, spectra=sp))
    return out


def _scored(sc):
    return isinstance(sc, dict) and any(v is not None for v in sc.values())


def merge(gl_scores, extra, gap):
    """(new score dict, molecules added): extra scores enter only for gap molecules without a GLACIER score."""
    out = dict(gl_scores or {})
    n = 0
    for m in map(str, gap):
        if _scored(extra.get(m)) and not _scored(out.get(m)):
            out[m] = extra[m]; n += 1
    return out, n


def run(pkg_dir, items, ckpt, workdir, budget_s, site, wheels=None, device='cuda', grace_s=300.0, log=print):
    """This file as the runner (subprocess) on items with --ckpt ckpt -> {mid: {smiles: score | None}}; {} on failure."""
    os.makedirs(workdir, exist_ok=True)
    fin, fout = os.path.join(workdir, 'gl_in.json'), os.path.join(workdir, 'gl_out.json')
    for p in (fout, fout + '.meta.json'):
        if os.path.exists(p):
            os.remove(p)
    with open(fin, 'w') as f:
        json.dump(items, f)
    cmd = [sys.executable, os.path.abspath(__file__), pkg_dir, fin, fout, '--device', device,
           '--budget', str(float(budget_s)), '--site', site, '--ckpt', ckpt] + (['--wheels', wheels] if wheels else [])
    t0 = time.time()
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=budget_s + grace_s)
        log(r.stdout[-3000:])
    except subprocess.TimeoutExpired as e:
        log(f'GL_EXTRA runner TIMEOUT after {time.time() - t0:.0f}s', str(e.stdout or '')[-2000:])
    if os.path.exists(fout + '.meta.json'):
        m = json.load(open(fout + '.meta.json'))
        log('GL_EXTRA meta', {k: m.get(k) for k in ('status', 'n_mols', 'n_mols_covered', 'n_mols_scored', 'n_cands',
                                                    'n_scored', 'seconds', 'device', 'errors')})
    return json.load(open(fout)) if os.path.exists(fout) else {}


def patch(runner):
    runner.is_covered = covered
    return runner


def main(argv):
    sys.dont_write_bytecode = True                 # the package dir is read-only on Kaggle
    sys.path.insert(0, os.path.abspath(argv[0]))
    import gl_runner
    return patch(gl_runner).main(argv)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
