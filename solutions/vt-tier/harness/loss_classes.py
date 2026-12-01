"""Diagnostic B: where the vh3 run loses held-out natural-product answers (rank 1 / 2 / 3-25 / missed in window / missed by mass).

Pre-registration and result: ../EXPERIMENTS.md, section "2026-12-02: diagnostic B, where NP answers are lost".
Input: the vh3 own run (scratch/vt-tier/own/vh/: test.parquet, answers.csv, sub_k_vt.csv). Usage: python loss_classes.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extlib_conflict import ADDUCT_DELTA, OUT, REPO, exact_mw, to_k14  # noqa: E402

VH = REPO / 'scratch/vt-tier/own/vh'
GROUPS = ('nphard', 'npref0')
PPM = 10.0


def main():
    te = pd.read_parquet(VH / 'test.parquet', columns=['molecule_id', 'adduct', 'ionization_mode', 'precursor_mz'])
    ans = pd.read_csv(VH / 'answers.csv')
    final = {m: s.split(';') for m, s in pd.read_csv(VH / 'sub_k_vt.csv').itertuples(index=False)}
    rows = []
    for r in ans[ans.group.isin(GROUPS)].itertuples(index=False):
        keys = [to_k14(s) for s in final[r.molecule_id][:25]]
        truth = to_k14(r.smiles)
        rank = keys.index(truth) + 1 if truth in keys else 0
        if rank:
            cls = 'R1' if rank == 1 else 'R2' if rank == 2 else 'R3'
        else:
            mw = exact_mw(r.smiles)
            q = te[te.molecule_id == r.molecule_id]
            nms = [p - ADDUCT_DELTA.get(a, 1.007276 * (1 if 'pos' in str(mo).lower() else -1))
                   for p, a, mo in zip(q.precursor_mz, q.adduct, q.ionization_mode)]
            cls = 'MISS-WIN' if mw is not None and any(abs(mw - n) / n <= PPM * 1e-6 for n in nms) else 'MISS-MASS'
        rows.append(dict(mol=r.molecule_id, group=r.group, rank=rank, cls=cls))
    df = pd.DataFrame(rows)
    table = df.groupby(['group', 'cls']).size().unstack(fill_value=0)
    total = df.cls.value_counts().to_dict()
    n = len(df)
    decisions = dict(
        isdb_build=total.get('MISS-WIN', 0) + total.get('R3', 0) >= 19,
        mass_repair_build=total.get('MISS-MASS', 0) >= 3,
        r2_ceiling=total.get('R2', 0),
    )
    summary = dict(n=n, by_class=total, by_group=table.to_dict(orient='index'), decisions=decisions)
    print(table)
    print(json.dumps(summary, indent=2))
    (OUT / 'loss_classes.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
