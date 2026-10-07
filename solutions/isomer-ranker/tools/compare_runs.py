"""Compare scored runs on the isomer panels: per-panel and pooled np_b+holdout_b metrics with paired bootstrap vs the first run.

Usage: compare_runs.py --runs BASE OTHER [...] [--names a,b,...] [--panels np_b,holdout_b,xinst_a]
                       [--metric full|matched|gain] [--out MD]
Needs <run>/scores/<panel>.metrics.parquet from score_panels.py. Metrics: full = rr, matched = rr_matched (truth vs
wrong candidates of the same training-positive status), gain = rr - rr_swap; without --metric all three are reported.
Only queries scored by every run are compared; per metric, queries where any run has NaN are dropped (n is reported).
"""
import argparse
import os
import sys

import pandas as pd
import paths  # noqa: F401  (puts the solution on sys.path)
from isoranker import evaluate

DEFAULT_PANELS = ('np_b', 'holdout_b', 'xinst_a')
POOLED = ('np_b', 'holdout_b')
METRICS = {'full': 'rr', 'matched': 'rr_matched', 'gain': 'gain'}


def load_metrics(runs, names, panel_names):
    """Long frame (panel, query_id, <column>_<name> for every METRICS column) over queries scored by every run."""
    frames = []
    for panel in panel_names:
        parts = [pd.read_parquet(os.path.join(run, 'scores', f'{panel}.metrics.parquet'),
                                 columns=['query_id', *METRICS.values()]).set_index('query_id').add_suffix(f'_{name}')
                 for run, name in zip(runs, names)]
        df = pd.concat(parts, axis=1, join='inner').sort_index().rename_axis('query_id').reset_index()
        frames.append(df.assign(panel=panel))
    return pd.concat(frames, ignore_index=True)


def compare(runs, names, panel_names, metrics=tuple(METRICS)):
    """(long metrics frame, markdown report with one per-panel and one pooled table per metric)."""
    df = load_metrics(runs, names, panel_names)
    md = []
    for metric in metrics:
        col = METRICS[metric]
        sub = df[['panel', 'query_id', *(f'{col}_{n}' for n in names)]].dropna()
        sub = sub.rename(columns={f'{col}_{n}': f'rr_{n}' for n in names})
        md += [f'# metric: {metric} ({col}; mrr_* columns are means of it)\n',
               '## Per panel (ALL = every panel pooled)\n',
               evaluate.to_markdown(evaluate.summarise(sub, names, by=['panel'], baseline=names[0]))]
        if set(POOLED) <= set(panel_names):
            pooled = sub[sub['panel'].isin(POOLED)]
            md += ['\n## np_b+holdout_b\n', evaluate.to_markdown(evaluate.summarise(pooled, names, baseline=names[0]))]
        md.append('')
    return df, '\n'.join(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--names')
    ap.add_argument('--panels', default=','.join(DEFAULT_PANELS))
    ap.add_argument('--metric', choices=tuple(METRICS))
    ap.add_argument('--out')
    args = ap.parse_args(argv)
    if len(args.runs) < 2:
        ap.error('need at least two runs (the first is the baseline)')
    names = args.names.split(',') if args.names else [os.path.basename(os.path.normpath(r)) for r in args.runs]
    if len(names) != len(args.runs) or len(set(names)) != len(names):
        ap.error('--names must give one unique name per run')
    metrics = (args.metric,) if args.metric else tuple(METRICS)
    _, md = compare(args.runs, names, [p for p in args.panels.split(',') if p], metrics)
    print(md)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(md)
    return 0


if __name__ == '__main__':
    sys.exit(main())
