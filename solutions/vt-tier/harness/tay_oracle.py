"""Astra's round-15 gate: do Tay et al.'s 67M generated natural products hold answers no current source proposes?

Pre-registration and result: ../EXPERIMENTS.md, "Round 15" / "Tay stage 1". Source: figshare 22639369
(`67M_generated_analysed.json`, CC0, a columnar pandas JSON of 67,064,204 rows). Only two byte ranges are read:
the InChIKey column (the file's last column, from byte 56.5e9) for presence, and the InChI column (bytes 45.5e9-56.7e9,
streamed, not stored) for per-formula counts. Keys are compared on the InChIKey connectivity block (14 characters).
Panels (truth structures from train.parquet, none supplied to any generator):
  NP   = the 250 enveda-np-examples structures;
  NPX  = those of NP with no catalogue row in the v2 pool (src 2/3): the class-3-like part;
  TRX  = every train structure whose only pool row is its own train row (src 1), for scale.
Presence is an upper bound on new recall (the VT tier is not excluded). Gate: NPX in Tay >= 8 %. Rankability: for each
hit, how many Tay structures share its formula.
Usage: python tay_oracle.py   ->   scratch/tay/{tay_oracle.json, formula_counts.json}   (needs curl)
"""
from __future__ import annotations

import collections
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / 'scratch/tay'
URL = 'https://ndownloader.figshare.com/files/40181170'
POOL_DIR = REPO / 'data/input/datasets/ahmedberatozer/casmi26-v2-pool'
TRAIN = REPO / 'data/raw/train.parquet'
IK_RANGE, INCHI_RANGE = '56500000000-', '45500000000-56700000000'
GATE = 0.08


def panels() -> dict[str, set[str]]:
    pool = pd.read_parquet(POOL_DIR / 'pool_meta.parquet', columns=['key', 'src'])
    catalogue = set(pool.key[pool.src.isin([2, 3])])
    np_keys = set(pq.read_table(TRAIN, columns=['inchikey14'],
                                filters=[('ingest_lib', '=', 'enveda-np-examples')]).column(0).to_pylist())
    return {'NP': np_keys, 'NPX': {k for k in np_keys if k not in catalogue},
            'TRX': set(pool.key[pool.src == 1]) - catalogue}


def present(keys: set[str]) -> set[str]:
    """Panel keys found in the InChIKey column, streamed; only panel keys are kept (no 67M-key set)."""
    pat = re.compile(rb'"\d+":"([A-Z]{14})-')
    want, found, buf, started = {k.encode() for k in keys}, set(), b'', False
    with subprocess.Popen(['curl', '-sL', '-r', IK_RANGE, URL], stdout=subprocess.PIPE) as p:
        while chunk := p.stdout.read(1 << 24):
            buf += chunk
            cut = buf.rfind(b',')
            part, buf = buf[:cut], buf[cut:]
            if not started:
                i = part.find(b'"InChIKey":{')
                if i < 0:
                    continue
                started, part = True, part[i:]
            found.update(k for k in pat.findall(part) if k in want)
        found.update(k for k in pat.findall(buf) if k in want)
    return {k.decode() for k in found}


def formula_counts() -> collections.Counter:
    pat = re.compile(rb'"(\d+)":"InChI=1S\\/([A-Za-z0-9]+)')
    counts, buf, started = collections.Counter(), b'', False
    with subprocess.Popen(['curl', '-sL', '-r', INCHI_RANGE, URL], stdout=subprocess.PIPE) as p:
        while chunk := p.stdout.read(1 << 24):
            buf += chunk
            cut = buf.rfind(b',')
            part, buf = buf[:cut], buf[cut:]
            if not started:
                i = part.find(b'"InChI":{')
                if i < 0:
                    continue
                started, part = True, part[i:]
            for m in pat.finditer(part):
                counts[m.group(2).decode()] += 1
    return counts


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P = panels()
    hits = present(set().union(*P.values()))
    counts = formula_counts()
    (OUT / 'formula_counts.json').write_text(json.dumps(counts))
    ts = pd.read_parquet(POOL_DIR / 'train_structs.parquet', columns=['inchikey14', 'formula'])
    fm = dict(zip(ts.inchikey14, ts.formula))
    rep = dict(gate=GATE, tay_rows=sum(counts.values()), tay_formulas=len(counts))
    for name, keys in P.items():
        h = sorted(keys & hits)
        d = np.array([counts.get(fm.get(k, ''), 0) for k in h])
        rep[name] = dict(n=len(keys), in_tay=len(h), share=round(len(h) / max(1, len(keys)), 4),
                         same_formula_median=int(np.median(d)) if len(d) else None,
                         share_le_100=round(float((d <= 100).mean()), 3) if len(d) else None)
    rep['PASS_presence'] = rep['NPX']['share'] >= GATE
    print(json.dumps(rep, indent=2))
    (OUT / 'tay_oracle.json').write_text(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()
