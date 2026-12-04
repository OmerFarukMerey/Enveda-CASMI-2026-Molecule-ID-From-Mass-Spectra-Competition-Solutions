"""Diagnostic D: measured library spectra of each candidate's structural neighbours as same-formula isomer evidence.

Pre-registration and result: ../EXPERIMENTS.md, "2026-12-04: diagnostic D". Inputs: the vh3 own run
(scratch/vt-tier/own/vh/: test.parquet, answers.csv, sub_k_vt.csv) and the analog library cache (../analog/common.py).
Usage: python nbr_isomer.py   ->   scratch/nbr/nbr_isomer.json, scratch/nbr/scores.parquet
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'analog'))
import common as C  # noqa: E402
from analog_core import FRAG_TOL, MIN_MATCH, MAX_QUERY_SPECTRA, modcos  # noqa: E402
from extlib_conflict import to_k14  # noqa: E402

RDLogger.DisableLog('rdApp.*')
VH = C.REPO / 'scratch/vt-tier/own/vh'
OUT = C.REPO / 'scratch/nbr'
TOPN, K_NB, SIM_MIN, LEAK_SIM = 5, 5, 0.6, 0.999
S_MIN, MARGIN, NEED_RR = 0.5, 0.15, 2.1
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(smi):
    m = Chem.MolFromSmiles(smi)
    return GEN.GetFingerprint(m) if m is not None else None


def formula(smi):
    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m is not None else ''


def scaffold(smi):
    try:
        return MurckoScaffoldSmiles(smiles=smi)
    except Exception:  # noqa: BLE001 - unparsable answer keeps its own scaffold bucket
        return smi


class Evidence:
    """S(X) for candidates of one query, against a library with leaks removed."""

    def __init__(self, lib, lib_fps, rows_of):
        self.lib, self.fps, self.rows_of = lib, lib_fps, rows_of
        self.ik = lib.structs.ik14.to_numpy()

    def ev(self, s, q):
        best = 0.0
        for adduct, p, qm, qi in q[:MAX_QUERY_SPECTRA]:
            a = self.lib.add_codes.get(adduct)
            for r in self.rows_of.get(s, ()):
                if self.lib.adduct[r] != a:
                    continue
                lm, li = self.lib.peaks(r)
                sc, nm = modcos(qm, qi, lm, li, p - self.lib.prec[r], FRAG_TOL)
                if nm >= MIN_MATCH and sc > best:
                    best = sc
        return best

    def score(self, smi, q, banned):
        f = fp(smi)
        if f is None:
            return 0.0, 0
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(f, self.fps))
        sims[banned] = -1
        sims[self.ik == C.ac.ik14(smi)] = -1
        top = np.argsort(-sims)[:K_NB]
        top = top[sims[top] >= SIM_MIN]
        return max((sims[s] * self.ev(int(s), q) for s in top), default=0.0), len(top)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ans = pd.read_csv(VH / 'answers.csv')
    final = {m: s.split(';') for m, s in pd.read_csv(VH / 'sub_k_vt.csv').itertuples(index=False)}
    te = pd.read_parquet(VH / 'test.parquet')
    lib = C.without(C.load_library(), set(ans.inchikey14))
    fps = [fp(s) or GEN.GetFingerprint(Chem.MolFromSmiles('C')) for s in lib.structs.smiles]
    order = np.argsort(lib.struct, kind='stable')
    bounds = np.searchsorted(lib.struct[order], np.arange(len(lib.structs) + 1))
    rows_of = {s: order[bounds[s]:bounds[s + 1]] for s in range(len(lib.structs)) if bounds[s + 1] > bounds[s]}
    E = Evidence(lib, fps, rows_of)
    recs, swaps = [], {}
    for n, r in enumerate(ans.itertuples(index=False)):
        cands = final.get(r.molecule_id, [])[:25]
        q = C.qspecs_of(te[te.molecule_id == r.molecule_id])
        af = fp(r.smiles)
        banned = (np.asarray(DataStructs.BulkTanimotoSimilarity(af, fps)) >= LEAK_SIM) if af is not None else \
            np.zeros(len(fps), bool)
        truth = to_k14(r.smiles)
        keys = [to_k14(c) for c in cands]
        lead_f = formula(cands[0]) if cands else ''
        S = {}
        for i, c in enumerate(cands[:TOPN]):
            if i == 0 or formula(c) == lead_f:
                S[i] = E.score(c, q, banned)
                recs.append(dict(mol=r.molecule_id, group=r.group, rank=i + 1, S=S[i][0], n_nb=S[i][1],
                                 iso=formula(c) == lead_f, truth=keys[i] == truth))
        best = max((i for i in S if i > 0), key=lambda i: S[i][0], default=None)
        if best is not None and S[best][0] >= S_MIN and S[best][0] - S[0][0] >= MARGIN:
            new = [keys[best]] + [k for j, k in enumerate(keys) if j != best]
            old_rr = 1 / (keys.index(truth) + 1) if truth in keys else 0.0
            new_rr = 1 / (new.index(truth) + 1) if truth in new else 0.0
            swaps[r.molecule_id] = dict(rank=best + 1, old=old_rr, new=new_rr, scaffold=scaffold(r.smiles),
                                        group=r.group)
        if n % 50 == 0:
            print(f'  {n}/{len(ans)}', flush=True)
    df = pd.DataFrame(recs)
    df.to_parquet(OUT / 'scores.parquet')
    sw = pd.DataFrame.from_dict(swaps, orient='index')
    fixes = sw[sw.new > sw.old] if len(sw) else sw
    breaks = sw[sw.new < sw.old] if len(sw) else sw
    net = float((sw.new - sw.old).sum()) if len(sw) else 0.0
    # pairwise accuracy: truth vs wrong same-formula candidates of the same molecule, both with evidence
    pairs = []
    for mol, g in df[df.iso | (df['rank'] == 1)].groupby('mol'):
        t = g[g.truth & (g.S > 0)]
        w = g[~g.truth & (g.S > 0)]
        for st in t.S:
            pairs += [st > sw_ for sw_ in w.S]
    rep = dict(
        molecules=len(ans), scored_candidates=len(df), with_evidence=int((df.S > 0).sum()),
        swaps=len(sw), fixes=len(fixes), breaks=len(breaks), net_rr=round(net, 3),
        fix_scaffolds=int(fixes.scaffold.nunique()) if len(fixes) else 0,
        pairwise=dict(n=len(pairs), truth_higher=round(float(np.mean(pairs)), 3) if pairs else None),
        by_group=sw.groupby('group').apply(lambda g: round(float((g.new - g.old).sum()), 3)).to_dict() if len(sw) else {},
        gate=dict(net_rr=net >= NEED_RR, scaffolds=(fixes.scaffold.nunique() if len(fixes) else 0) >= 3,
                  breaks=len(breaks) <= len(fixes) / 3),
    )
    print(json.dumps(rep, indent=2))
    (OUT / 'nbr_isomer.json').write_text(json.dumps(rep, indent=2))
    sw.to_csv(OUT / 'swaps.csv')


if __name__ == '__main__':
    main()
