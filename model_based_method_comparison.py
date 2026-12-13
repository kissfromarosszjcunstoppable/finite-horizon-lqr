from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import model_based_policy_gradient as base

METHODS = ('simple', 'benchmark')


def run_one_method(system, H, K0, method, eta, max_iters,
                   cost_explosion_threshold=base.COST_EXPLOSION_THRESHOLD,
                   show_progress=False):
    finite_star, _, _ = base.finite_optimal_cost(system, H)
    train = base.train_simple_exact_pg if method == 'simple' else base.train_benchmark_exact_pg
    if method not in METHODS:
        raise ValueError(f'Unknown method: {method}')
    curve = train(system, H, K0, finite_star, max_iters, eta,
                  cost_explosion_threshold=cost_explosion_threshold,
                  show_progress=show_progress)
    reason = str(curve['stop_reason'][0])
    completed = int(curve['n_iters_done'][0])
    invalid = (reason != 'max_iters' or completed != max_iters
               or not np.isfinite(curve['error']).all()
               or not np.isfinite(curve['grad_norm']).all())
    return dict(H=H, method=method, eta=float(eta), update_rule='fixed',
                finite_opt_cost=float(finite_star), curve=curve, invalid=bool(invalid),
                stop_reason=reason, n_iters_done=completed,
                final_error=float(curve['error'][-1]),
                selection_error=float('inf') if invalid else max(0., float(curve['error'][-1])),
                error_sum=float(np.maximum(curve['error'], 0.).sum()),
                total_time=float(curve['cum_time'][-1]))


def summary_row(run):
    return {k: v for k, v in run.items() if k != 'curve'}


def write_json(path, obj):
    def finite(x):
        if isinstance(x, dict): return {k: finite(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)): return [finite(v) for v in x]
        if isinstance(x, (float, np.floating)): return float(x) if np.isfinite(x) else None
        if isinstance(x, np.integer): return int(x)
        return x
    Path(path).write_text(json.dumps(finite(obj), indent=2, allow_nan=False), encoding='utf-8')


def save_comparison(system, K0, horizons, steps, max_iters, out_dir,
                    cost_explosion_threshold=base.COST_EXPLOSION_THRESHOLD,
                    show_progress=False):
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for H in horizons:
        folder = out_dir / f'H_{H}'
        folder.mkdir(parents=True, exist_ok=True)
        runs = {}
        for method in METHODS:
            run = run_one_method(system, H, K0, method, steps[H][method], max_iters,
                                 cost_explosion_threshold, show_progress)
            runs[method] = run
            base.save_curve_csv(str(folder / f'{method}_curve.csv'), run['curve'])
            rows.append(summary_row(run))
            print(f"H={H} {method}: eta={run['eta']:g}, error={run['final_error']:.9g}, "
                  f"iterations={run['n_iters_done']}, status={run['stop_reason']}", flush=True)
        pd.DataFrame([summary_row(r) for r in runs.values()]).to_csv(folder / 'run_summary.csv', index=False)
        if not any(r['invalid'] for r in runs.values()):
            a, b = runs['simple']['curve'], runs['benchmark']['curve']
            base.plot_error_vs_iteration(a, b, H, str(folder / 'error_vs_iteration.png'))
            base.plot_error_vs_time(a, b, H, str(folder / 'error_vs_runtime.png'))
            base.plot_iteration_time_vs_iteration(a, b, H, str(folder / 'iter_runtime_vs_iteration.png'))
        write_json(folder / 'config.json', dict(H=H, max_iters=max_iters, update_rule='fixed',
                   steps=steps[H], system=system.to_jsonable(), error_definition='C_H(policy)-C_H*'))
    pd.DataFrame(rows).to_csv(out_dir / 'comparison_summary.csv', index=False)
    return rows


def main():
    parser = argparse.ArgumentParser(description='Compare simple and time-varying exact PG with fixed steps.')
    parser.add_argument('--out_dir', default='model_based_fixed_comparison_results')
    parser.add_argument('--system_json', default=None)
    parser.add_argument('--Hs', nargs='+', type=int, default=[10, 50, 200])
    parser.add_argument('--max_iters', type=int, default=200)
    parser.add_argument('--simple_alpha', '--simple_eta', nargs='+', type=float)
    parser.add_argument('--benchmark_alpha', '--benchmark_eta', nargs='+', type=float)
    parser.add_argument('--selected_json', help='Use selected_configs.json from the tuning script.')
    parser.add_argument('--cost_explosion_threshold', type=float, default=base.COST_EXPLOSION_THRESHOLD)
    parser.add_argument('--hide_progress', action='store_true')
    args = parser.parse_args()
    if min([args.max_iters, *args.Hs]) < 1: parser.error('H and max_iters must be positive.')
    steps = {H: {} for H in args.Hs}
    if args.selected_json:
        settings = json.loads(Path(args.selected_json).read_text(encoding='utf-8'))
        for row in settings['selected_configs']:
            if row['H'] in steps: steps[row['H']][row['method']] = row['eta']
    for method in METHODS:
        values = getattr(args, f'{method}_alpha')
        if values:
            if len(values) == 1: values = values * len(args.Hs)
            if len(values) != len(args.Hs): parser.error(f'{method}_alpha: supply one value or one per H.')
            for H, value in zip(args.Hs, values): steps[H][method] = value
    for H, setting in steps.items():
        if set(setting) != set(METHODS): parser.error(f'Missing fixed steps for H={H}.')
        if any(not np.isfinite(v) or v <= 0 for v in setting.values()): parser.error('Steps must be positive and finite.')
    system, K0, _, _ = base.load_system_and_k0(args.system_json)
    rows = save_comparison(system, K0, args.Hs, steps, args.max_iters, args.out_dir,
                           args.cost_explosion_threshold, not args.hide_progress)
    if any(r['invalid'] for r in rows): raise SystemExit('Comparison contains failed runs; see comparison_summary.csv.')


if __name__ == '__main__':
    main()
