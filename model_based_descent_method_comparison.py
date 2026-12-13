from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import model_based_policy_gradient as base
from model_based_method_comparison import run_one_method, summary_row, save_comparison, write_json

METHODS = ('simple', 'benchmark')
ETA_GRID_DEFAULT = [float(b * 10.**p) for p in range(-5, 3) for b in (1, 2, 5)]


def choose_best(runs, tie_atol=1e-12):
    valid = [r for r in runs if not r['invalid']]
    if not valid: raise RuntimeError('No fixed step completed all requested iterations.')
    best_error = min(r['selection_error'] for r in valid)
    tied = [r for r in valid if r['selection_error'] <= best_error + tie_atol]
    return min(tied, key=lambda r: (r['error_sum'], r['eta']))


def plot_eta_candidates(runs, best, H, method, path):
    valid = sorted([r for r in runs if not r['invalid']], key=lambda r: r['selection_error'])[:5]
    if not any(r is best for r in valid): valid[-1:] = [best]
    fig, ax = base.plt.subplots(figsize=(8, 5))
    for r in sorted(valid, key=lambda r: r['eta']):
        ax.plot(r['curve']['iter'], base.safe_log_clip(r['curve']['error']),
                label=f"alpha={r['eta']:g}" + (' (selected)' if r is best else ''))
    ax.set(xlabel='Iteration', ylabel='Error: C_H(policy) - C_H*', yscale='log',
           title=f'{method}, H={H}: fixed-step candidates')
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=180); base.plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Tune fixed steps, then compare simple and time-varying exact PG.')
    parser.add_argument('--out_dir', default='model_based_fixed_tuning_results')
    parser.add_argument('--system_json', default=None)
    parser.add_argument('--Hs', nargs='+', type=int, default=[10, 50, 200])
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--eta_grid', '--alpha_grid', nargs='+', type=float, default=ETA_GRID_DEFAULT)
    parser.add_argument('--max_iters', type=int, default=200)
    parser.add_argument('--cost_explosion_threshold', type=float, default=base.COST_EXPLOSION_THRESHOLD)
    parser.add_argument('--tie_atol', type=float, default=1e-12)
    parser.add_argument('--hide_progress', action='store_true')
    args = parser.parse_args()
    if min([*args.Hs, args.max_iters]) < 1: parser.error('H and max_iters must be positive.')
    if not all(np.isfinite(a) and a > 0 for a in args.eta_grid): parser.error('Steps must be positive and finite.')
    if not np.isfinite(args.tie_atol) or args.tie_atol < 0: parser.error('tie_atol must be nonnegative and finite.')
    out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    (out / 'figures').mkdir(exist_ok=True)
    (out / 'curves').mkdir(exist_ok=True)
    grid = sorted(set(args.eta_grid))
    system, K0, _, meta = base.load_system_and_k0(args.system_json)
    scores, selected, steps = [], [], {}
    for H in args.Hs:
        steps[H] = {}
        for method in dict.fromkeys(args.methods):
            runs = []
            for eta in grid:
                r = run_one_method(system, H, K0, method, eta, args.max_iters,
                                   args.cost_explosion_threshold, not args.hide_progress)
                runs.append(r); scores.append(summary_row(r))
                base.save_curve_csv(str(out / 'curves' / f'{method}_H{H}_alpha{eta:g}.csv'), r['curve'])
                pd.DataFrame(scores).to_csv(out / 'grid_scores.csv', index=False)
                print(f"H={H} {method} alpha={eta:g}: score={r['selection_error']:.9g}, status={r['stop_reason']}", flush=True)
            best = choose_best(runs, args.tie_atol)
            selected.append(summary_row(best)); steps[H][method] = best['eta']
            plot_eta_candidates(runs, best, H, method, out / 'figures' / f'{method}_H{H}_fixed_step_candidates.png')
    pd.DataFrame(selected).to_csv(out / 'selected_configs.csv', index=False)
    write_json(out / 'selected_configs.json', dict(selected_configs=selected,
               selection_metric='final unnormalized error after max_iters; failures score infinity',
               numerical_tie_rule='within tie_atol of lowest nonnegative final error: smallest sum of errors, then smallest step',
               tie_atol=args.tie_atol, max_iters=args.max_iters, eta_grid=grid, system_meta=meta,
               system=system.to_jsonable()))
    if set(args.methods) == set(METHODS):
        save_comparison(system, K0, args.Hs, steps, args.max_iters, out / 'comparison',
                        args.cost_explosion_threshold, not args.hide_progress)
    print('\nSelected fixed steps:', flush=True)
    print(pd.DataFrame(selected).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
