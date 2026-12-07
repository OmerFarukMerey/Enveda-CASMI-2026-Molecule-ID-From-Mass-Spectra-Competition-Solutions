"""Build the a ∪ strict-b probe on sanpier's public 0.531 (neural rank-1 swap): the swap also runs on ICE/GL-covered lists.

The 0.531 cell (arm a) lets a same-formula challenger take rank 1 on ICE-blind lists when all four of jnliang's scorers
(V10, V9, V7 CrossPhys, V11) rank it above the leader, top 15 lists by agreed margin. Its arm b (covered lists) is unused.
This build keeps arm a byte-for-byte and adds arm b with one extra condition (strict): on a covered list every simulator
that covers it (ICEBERG and/or GLACIER) must also score the challenger above the leader, both finite. Each arm keeps its own
cap of 15; the two arms never share a list (ICE-blind vs covered). Plan and reading rule: ../EXPERIMENTS.md, "C2AB".
Usage: python build_c2ab.py   ->   scratch/probes/casmi26-sub-c2ab/
"""
from __future__ import annotations

from pathlib import Path

from build_swap import REPO, build

SRC = REPO / 'scratch/land1207/nb/casmi26-lb-0-531-neural-rank-1-swap'
STRICT = '''            if not all(_c2m.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):
                continue
            if arm == 'b':   # ours (C2AB): the covering simulators must agree too (finite, challenger above leader)
                sims = [d for d, h in ((di, has_i), (dg, has_g)) if h]
                vs = [(_c2_f(d.get(c)), _c2_f(d.get(lead))) for d in sims]
                if not vs or not all(_c2m.isfinite(x) and _c2m.isfinite(y) and x > y for x, y in vs):
                    continue
'''
PATCHES = [
    "C2_ARM = 'a'=>C2_ARM = 'ab'   # ours (C2AB): arm a unchanged + strict arm b on ICE/GL-covered lists",
    "C2_CAP = {'a': 15, 'b': 15, 'c': 25}.get(C2_ARM, 25)=>C2_CAP = {'a': 15, 'b': 15, 'ab': 15, 'c': 25}.get(C2_ARM, 25)",
    "            if not all(_c2m.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):\n                continue\n=>"
    + STRICT,
    "        assert C2_ARM in ('a', 'b', 'c'), C2_ARM=>        assert C2_ARM in ('a', 'b', 'c', 'ab'), C2_ARM",
    "                if arm == C2_ARM or not rerun:=>                if arm in C2_ARM or not rerun:",
    "        sel = fires[C2_ARM]=>        sel = [e for a_ in C2_ARM for e in fires[a_]]   # ours (C2AB): the arms' lists are disjoint",
]


def main() -> None:
    build(SRC, 'casmi26-sub-c2ab', own=False, patches=PATCHES, out=REPO / 'scratch/probes')


if __name__ == '__main__':
    main()
