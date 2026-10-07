"""Train the isomer ranker on <data> and keep the checkpoint with the best val-panel gain (or MRR).

Usage: train.py --run DIR [--data DIR] [--mode contrastive|bce] [--pool attention|mean] [--neg-source positives|all]
                [--neg-strategy uniform|similar] [--similar-frac 0.5] [--np-weight 1.0] [--select gain|mrr]
                [--device auto] ...
Writes <run>/config.json, metrics.jsonl (one line per validation), best.pt, last.pt and summary.json.

Every validation scores the val panel twice: with each query's own spectra (val_mrr, val_mrr_matched) and with the
spectrum-swap control (val_mrr_swap); val_gain = val_mrr - val_mrr_swap. --select picks the metric behind best.pt and
patience: 'gain' (default) rewards only what the spectra explain, not candidate-membership cues that survive a swap.

--neg-strategy similar draws round(k_neg * similar-frac) negatives per instance from pool/neighbors.npy (most
Morgan-similar same-formula rows; tools/build_neighbors.py). --np-weight != 1 samples instances with replacement
(WeightedRandomSampler, generator seeded from seed and epoch), weighting those whose positive is a COCONUT structure
by np-weight; the flag is a sampling weight only, never a model input.

Schedule: AdamW, linear warmup (--warmup steps, at most 10% of the plan), then cosine decay to 5% of --lr over the
planned steps. The plan starts as
max_epochs * steps_per_epoch; after 50 steps it is shortened to the steps that fit in 90% of --max-minutes at the
measured training speed (the other 10% is left for validation), so the decay completes when time runs out. Training
stops at max-epochs, after --patience validations without improving the selected metric, or when the remaining time is about to drop
below what the final validation needs; the final validation always runs, so best.pt always exists.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import paths
import torch
from isoranker import dataset, evaluate, infer, model, splits
from isoranker.constants import SEED

MANIFESTS = ('structures.manifest.json', 'peaks/manifest.json', 'pool/manifest.json', 'split.manifest.json',
             'panels/manifest.json')
REPLAN_STEP = 50
MIN_LR_FRACTION = 0.05
MAX_VAL_QUERIES = 3000


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', default=paths.OUT)
    ap.add_argument('--run', required=True)
    ap.add_argument('--mode', choices=('contrastive', 'bce'), default='contrastive')
    ap.add_argument('--pool', choices=('attention', 'mean'), default='attention')
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--k-neg', type=int, default=31)
    ap.add_argument('--max-spectra', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--max-minutes', type=float, default=230.0)
    ap.add_argument('--max-epochs', type=int, default=50)
    ap.add_argument('--eval-every', type=int, default=1000)
    ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--neg-source', choices=dataset.NEG_SOURCES, default='positives')
    ap.add_argument('--neg-strategy', choices=dataset.NEG_STRATEGIES, default='uniform')
    ap.add_argument('--similar-frac', type=float, default=0.5)
    ap.add_argument('--np-weight', type=float, default=1.0)
    ap.add_argument('--select', choices=('gain', 'mrr'), default='gain')
    ap.add_argument('--limit-instances', type=int)
    ap.add_argument('--val-queries', type=int, default=MAX_VAL_QUERIES)
    ap.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=SEED)
    for key, kind in (('d', int), ('layers', int), ('heads', int), ('ff', int), ('emb', int), ('dropout', float),
                      ('lambda_bce', float)):
        ap.add_argument('--' + key.replace('_', '-'), type=kind, default=model.DEFAULTS[key])
    args = ap.parse_args(argv)
    args.val_queries = min(args.val_queries, MAX_VAL_QUERIES)
    return args


def git_commit():
    try:
        res = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=paths.SOLUTION, capture_output=True, text=True,
                             check=False)
    except OSError:
        return None
    return res.stdout.strip() if res.returncode == 0 else None


def validate(net, val, device):
    """{val_mrr, val_top1, val_mrr_matched, val_mrr_swap, val_gain} on the val panel (queries, cands, items, swap,
    truths)."""
    queries, cands, items, swap, truths = val
    m = evaluate.panel_metrics(queries, cands, infer.score_items(net, items, device),
                               infer.score_items(net, swap, device), truths)
    return {'val_mrr': float(m['rr'].mean()), 'val_top1': float(m['top1'].mean()),
            'val_mrr_matched': float(m['rr_matched'].mean()), 'val_mrr_swap': float(m['rr_swap'].mean()),
            'val_gain': float(m['gain'].mean())}


def epoch_loader(data, epoch, args, pin_memory=False):
    """DataLoader of one epoch, generator seeded from (args.seed, epoch): a shuffle, or with args.np_weight != 1 a
    WeightedRandomSampler drawing len(data) instances with replacement by data.instance_weights()."""
    gen = torch.Generator()
    gen.manual_seed(args.seed * 1000 + epoch)
    sampler = None
    if args.np_weight != 1:
        sampler = torch.utils.data.WeightedRandomSampler(data.instance_weights().tolist(),
                                                         num_samples=len(data), replacement=True, generator=gen)
    return torch.utils.data.DataLoader(data, batch_size=args.batch, shuffle=sampler is None, sampler=sampler,
                                       num_workers=args.workers, collate_fn=data.collate,
                                       drop_last=len(data) > args.batch, pin_memory=pin_memory, generator=gen)


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    os.makedirs(args.run, exist_ok=True)
    torch.manual_seed(args.seed)
    device = infer.pick_device(args.device)
    cuda = device.type == 'cuda'
    config = {k: getattr(args, k) for k in ('d', 'layers', 'heads', 'ff', 'emb', 'dropout', 'lambda_bce', 'pool',
                                            'mode')}
    manifests = {m: splits.sha256_file(os.path.join(args.data, m)) for m in MANIFESTS
                 if os.path.exists(os.path.join(args.data, m))}
    with open(os.path.join(args.run, 'config.json'), 'w') as f:
        json.dump({'args': vars(args), 'model': config, 'manifests_sha256': manifests, 'git_commit': git_commit(),
                   'device': str(device), 'neg_strategy': args.neg_strategy, 'similar_frac': args.similar_frac,
                   'np_weight': args.np_weight}, f, indent=2)

    data = dataset.TrainData(args.data, args.max_spectra, args.k_neg, args.seed, args.limit_instances,
                             args.neg_source, args.neg_strategy, args.similar_frac, args.np_weight)
    if not len(data):
        raise SystemExit('no training instances')
    queries, cands, items, truths = dataset.panel_items(args.data, 'val', args.val_queries, infer.MAX_SPECTRA)
    if len(items) < 2:
        raise SystemExit('val panel needs at least two queries for the swap control')
    val = (queries, cands, items, dataset.swap_items(queries, items, 'val'), truths)
    select = f'val_{args.select}'
    steps_per_epoch = len(epoch_loader(data, 0, args, cuda))

    net = model.IsoRanker(config).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    plan = {'steps': args.max_epochs * steps_per_epoch}

    def lr_factor(step):
        warmup = max(1, min(args.warmup, plan['steps'] // 10))  # short plans (time budget) keep a decay phase
        if step < warmup:
            return (step + 1) / warmup
        p = min(1.0, (step - warmup) / max(1, plan['steps'] - warmup))
        return MIN_LR_FRACTION + (1 - MIN_LR_FRACTION) * 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler('cuda', enabled=cuda)
    budget = args.max_minutes * 60
    best = {select: -math.inf, 'step': None}
    state = {'step': 0, 'epoch': 0, 'train_seconds': 0.0, 'eval_seconds': 0.0, 'last_eval_step': -1, 'bad': 0}
    acc = {}
    hard = {'sum': 0.0, 'n': 0, 'similar': 0.0, 'coconut': 0, 'instances': 0}
    metrics_path = os.path.join(args.run, 'metrics.jsonl')

    def run_eval():
        te = time.time()
        vm = validate(net, val, device)
        line = {'step': state['step'], 'epoch': state['epoch'], 'seconds': round(time.time() - t0, 1),
                'lr': opt.param_groups[0]['lr'], **{f'train_{k}': v / max(1, acc.get('_n', 0))
                                                     for k, v in acc.items() if k != '_n'}, **vm}
        acc.clear()
        extra = {'step': state['step'], 'epoch': state['epoch'], **vm}
        if vm[select] > best[select]:
            best.update(vm, step=state['step'])
            model.save(os.path.join(args.run, 'best.pt'), net, net.config, extra)
            state['bad'] = 0
        else:
            state['bad'] += 1
        model.save(os.path.join(args.run, 'last.pt'), net, net.config, extra)
        with open(metrics_path, 'a') as f:
            f.write(json.dumps(line) + '\n')
        state['last_eval_step'] = state['step']
        state['last_eval_seconds'] = time.time() - te
        state['eval_seconds'] += state['last_eval_seconds']
        print(json.dumps({k: line[k] for k in ('step', 'epoch', 'seconds', 'val_mrr', 'val_mrr_swap', 'val_gain')}), flush=True)

    def out_of_time():
        reserve = 1.5 * state.get('last_eval_seconds', 0.0) + 10
        return time.time() - t0 > budget - reserve

    stop = None
    net.train()
    while stop is None and state['epoch'] < args.max_epochs:
        data.set_epoch(state['epoch'])
        tt = time.time()
        for batch in epoch_loader(data, state['epoch'], args, cuda):
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            with infer.autocast(device):
                loss, stats = net.loss(batch)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            state['step'] += 1
            stats['hard_fraction'] = float(batch['hard'].float().mean())
            stats['similar_fraction'] = float(batch['similar'].float().mean())
            hard['sum'] += stats['hard_fraction']
            hard['similar'] += stats['similar_fraction']
            hard['n'] += 1
            hard['coconut'] += int(batch['pos_coconut'].sum())
            hard['instances'] += len(batch['pos_coconut'])
            for k, v in stats.items():
                acc[k] = acc.get(k, 0.0) + v
            acc['_n'] = acc.get('_n', 0) + 1
            if state['step'] == REPLAN_STEP:
                per_step = (state['train_seconds'] + time.time() - tt) / REPLAN_STEP
                fit = REPLAN_STEP + int((0.9 * budget - (time.time() - t0)) / per_step)
                plan['steps'] = max(REPLAN_STEP, min(plan['steps'], fit))
            if state['step'] % args.eval_every == 0:
                state['train_seconds'] += time.time() - tt
                run_eval()
                net.train()
                tt = time.time()
                if state['bad'] >= args.patience:
                    stop = 'patience'
                    break
            if out_of_time():
                stop = 'time'
                break
        state['train_seconds'] += time.time() - tt
        if stop is None:
            state['epoch'] += 1
        if state['last_eval_step'] != state['step']:
            run_eval()
            net.train()
            if stop is None and state['bad'] >= args.patience:
                stop = 'patience'
    summary = {'stop': stop or 'max_epochs', 'select': select, 'best_step': best['step'],
               **{f'best_{k}': best.get(k) for k in ('val_mrr', 'val_top1', 'val_mrr_matched', 'val_mrr_swap',
                                                     'val_gain')},
               'neg_source': args.neg_source, 'negative_pool': data.n_eligible,
               'neg_strategy': args.neg_strategy, 'similar_frac': args.similar_frac, 'np_weight': args.np_weight,
               'mean_hard_fraction': hard['sum'] / max(1, hard['n']),
               'mean_similar_fraction': hard['similar'] / max(1, hard['n']),
               'coconut_fraction_instances': float(data.pos_coconut.mean()) if len(data) else None,
               'coconut_fraction_drawn': hard['coconut'] / max(1, hard['instances']),
               'steps': state['step'], 'epochs': state['epoch'],
               'steps_per_epoch': steps_per_epoch, 'planned_steps': plan['steps'],
               'seconds': round(time.time() - t0, 1), 'train_seconds': round(state['train_seconds'], 1),
               'eval_seconds': round(state['eval_seconds'], 1), 'val_queries': len(items), 'counts': data.counts,
               'device': str(device)}
    with open(os.path.join(args.run, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
