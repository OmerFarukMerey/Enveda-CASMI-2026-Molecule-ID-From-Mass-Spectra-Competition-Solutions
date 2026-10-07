"""Score isomer panels with a trained checkpoint: per-candidate scores, shortcut-control metrics, summaries per panel.

Usage: score_panels.py --run DIR [--checkpoint PATH] [--data DIR] [--panels np_b,holdout_b,xinst_a] [--device auto]
                       [--limit-queries N]
Writes <run>/scores/<panel>.parquet and <panel>.swap.parquet (query_id, order, score float32; the swap file scores each
query's candidates with its spectrum-swap partner's spectra), <panel>.metrics.parquet (evaluate.panel_metrics per
query), <run>/panels.json and <run>/panels.md. Panels need the in_train/train_pos candidate columns.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import paths
from isoranker import dataset, evaluate, infer

DEFAULT_PANELS = ('np_b', 'holdout_b', 'xinst_a')
NCAND_BINS = ((2, 10), (11, 30), (31, 100))
STAT_COLUMNS = ('n', 'mrr', 'top1', 'mrr_matched', 'n_matched', 'mrr_swap', 'gain', 'random_mrr')
LABEL_FREE = {f'rr_lab_{k}': f'mrr_lab_{k}' for k in ('in_train', 'train_pos', 'not_train_pos')}


def ncand_bin(n):
    return next((f'{a}-{b}' for a, b in NCAND_BINS if a <= n <= b), 'other')


def _mean(col):
    return float(col.mean()) if col.notna().any() else float('nan')


def _stats(part):
    return {'n': len(part), 'mrr': _mean(part['rr']), 'top1': _mean(part['top1']),
            'mrr_matched': _mean(part['rr_matched']), 'n_matched': int(part['rr_matched'].notna().sum()),
            'mrr_swap': _mean(part['rr_swap']), 'gain': _mean(part['gain']), 'random_mrr': _mean(part['rr_random'])}


def summarise_panel(per_query):
    """Overall stats (STAT_COLUMNS plus the label-free references) and by_mode / by_ncand slices of a per-query frame
    (panel_metrics columns plus rr_random and ncand_bin). n_matched counts queries with a defined rr_matched."""
    out = _stats(per_query)
    out.update({v: _mean(per_query[k]) for k, v in LABEL_FREE.items()})
    for key, col in (('by_mode', 'mode'), ('by_ncand', 'ncand_bin')):
        out[key] = {str(k): _stats(p) for k, p in per_query.groupby(col, sort=True)}
    return out


def to_markdown(results):
    """One table per panel (ALL then the mode and n_candidates slices) and a label-free reference line."""
    parts = []
    for name, r in results.items():
        recs = [{'slice': 'ALL', **{k: r[k] for k in STAT_COLUMNS}}]
        recs += [{'slice': f'mode={k}', **v} for k, v in r['by_mode'].items()]
        recs += [{'slice': f'n_candidates={k}', **v} for k, v in r['by_ncand'].items()]
        refs = pd.DataFrame([{k: r[k] for k in LABEL_FREE.values()}])
        parts.append(f'## {name}\n\n' + evaluate.to_markdown(pd.DataFrame(recs))
                     + '\nLabel-free references (no model):\n\n' + evaluate.to_markdown(refs))
    return '\n'.join(parts)


def _write_scores(path, cands, scores):
    pd.DataFrame({'query_id': cands['query_id'], 'order': cands['order'],
                  'score': np.concatenate(scores) if scores else np.empty(0, np.float32)}).to_parquet(path, index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--run', required=True)
    ap.add_argument('--checkpoint')
    ap.add_argument('--data', default=paths.OUT)
    ap.add_argument('--panels', default=','.join(DEFAULT_PANELS))
    ap.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    ap.add_argument('--limit-queries', type=int)
    args = ap.parse_args(argv)
    scorer = infer.Scorer(args.checkpoint or os.path.join(args.run, 'best.pt'), args.device)
    folder = os.path.join(args.run, 'scores')
    os.makedirs(folder, exist_ok=True)
    results = {}
    for name in [p for p in args.panels.split(',') if p]:
        queries, cands, items, truths = dataset.panel_items(args.data, name, args.limit_queries, infer.MAX_SPECTRA)
        scores = scorer.score_many(items)
        swap = scorer.score_many(dataset.swap_items(queries, items, name))
        _write_scores(os.path.join(folder, f'{name}.parquet'), cands, scores)
        _write_scores(os.path.join(folder, f'{name}.swap.parquet'), cands, swap)
        metrics = evaluate.panel_metrics(queries, cands, scores, swap, truths)
        metrics.to_parquet(os.path.join(folder, f'{name}.metrics.parquet'), index=False)
        per_query = metrics.assign(rr_random=[evaluate.random_rr(n) for n in metrics['n_candidates']],
                                   ncand_bin=[ncand_bin(n) for n in metrics['n_candidates']])
        results[name] = summarise_panel(per_query)
    with open(os.path.join(args.run, 'panels.json'), 'w') as f:
        json.dump(results, f, indent=2)
    md = to_markdown(results)
    with open(os.path.join(args.run, 'panels.md'), 'w') as f:
        f.write(md)
    print(md)
    return 0


if __name__ == '__main__':
    sys.exit(main())
