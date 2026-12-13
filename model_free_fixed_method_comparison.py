from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import model_free_policy_gradient as base
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"simple": "#1f77b4", "benchmark": "#d62728"}


def plot_comparison(results, max_iters, horizon, output_dir):
    aggregates = {}
    summaries = {}
    for method, group in results.items():
        curves = [item["curve"] for item in group]
        aggregates[method] = base.aggregate_by_iteration(curves, max_iters)
        first = group[0]
        summaries[method] = {**{key: first[key] for key in ("H", "method", "m", "r", "alpha")},
                             "max_iters": max_iters, **base.summarize_runs(curves)}
    figure, axis = plt.subplots(figsize=(7.6, 5))
    for method in ("simple", "benchmark"):
        label = f"{base.METHOD_LABELS[method]}"
        base.plot_band(axis, aggregates[method], label, COLORS[method])
    axis.set(xlabel="Iteration", ylabel="Error: C_H(policy) - C_H^*", yscale="log", title=f"H={horizon}")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "error_vs_iteration.png", dpi=180)
    plt.close(figure)
    pd.concat([frame.assign(method=method, H=horizon) for method, frame in aggregates.items()],
              ignore_index=True).to_csv(output_dir / "by_iteration.csv", index=False)
    return pd.DataFrame(summaries.values())


def runtime_row(summary, horizon, args):
    rows = summary.set_index("method")
    stationary, varying = rows.loc["simple"], rows.loc["benchmark"]
    all_completed = stationary.n_failed == 0 and varying.n_failed == 0
    return {
        "H": horizon, "n_runs_per_method": args.n_runs, "max_iters": args.max_iters,
        "workers": args.workers,
        "stationary_m": int(stationary.m), "timevarying_m": int(varying.m),
        "stationary_rollouts_per_gradient": int(stationary.m),
        "timevarying_rollouts_per_gradient": int(horizon * varying.m),
        "stationary_mean_training_seconds": stationary.mean_training_seconds,
        "timevarying_mean_training_seconds": varying.mean_training_seconds,
        "stationary_median_training_seconds": stationary.median_training_seconds,
        "timevarying_median_training_seconds": varying.median_training_seconds,
        "ratio_of_mean_training_times": varying.mean_training_seconds / stationary.mean_training_seconds if all_completed else np.nan,
        "ratio_of_median_training_times": varying.median_training_seconds / stationary.median_training_seconds if all_completed else np.nan,
        "stationary_failed_runs": int(stationary.n_failed),
        "timevarying_failed_runs": int(varying.n_failed),
    }


def per_horizon(values, horizons, parser, name):
    if len(values) == 1:
        return values * len(horizons)
    if len(values) != len(horizons):
        parser.error(f"{name}: provide one value or exactly {len(horizons)} values in --Hs order.")
    return values


def main():
    parser = argparse.ArgumentParser(description="Compare simple and time-varying policies")
    parser.add_argument("--out_dir", default="model_free_fixed_method_comparison_results")
    parser.add_argument("--system_json", default=None)
    parser.add_argument("--Hs", nargs="+", type=int, default=[10, 100, 200])
    parser.add_argument("--m", type=int, default=200)
    parser.add_argument("--simple_m", nargs="+", type=int, default=None,
                        help="Optional per-H simple batch sizes; otherwise use --m.")
    parser.add_argument("--benchmark_m", nargs="+", type=int, default=None,
                        help="Optional per-H benchmark batch sizes; otherwise use --m.")
    parser.add_argument("--simple_r", nargs="+", type=float, required=True)
    parser.add_argument("--simple_alpha", nargs="+", type=float, required=True)
    parser.add_argument("--benchmark_r", nargs="+", type=float, required=True)
    parser.add_argument("--benchmark_alpha", nargs="+", type=float, required=True)
    parser.add_argument("--n_runs", type=int, default=50)
    parser.add_argument("--max_iters", type=int, default=400)
    parser.add_argument("--base_seed", type=int, default=300_123)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if "normalized_error" in base.CURVE_COLUMNS:
        parser.error(
            "The imported model_free_policy_gradient.py is the old normalized-error core. "
            "Use the supplied one-point error core and restart the Spyder kernel. "
            f"Imported file: {base.__file__}"
        )
    
    numbers = (args.Hs + [args.m, args.n_runs, args.max_iters, args.workers]
               + args.simple_r + args.simple_alpha + args.benchmark_r + args.benchmark_alpha
               + (args.simple_m or []) + (args.benchmark_m or []))
    if not all(np.isfinite(value) and value > 0 for value in numbers):
        parser.error("H, m, run counts, workers, r and alpha must be finite and positive.")
    settings = {}
    for method in ("simple", "benchmark"):
        radii = per_horizon(getattr(args, f"{method}_r"), args.Hs, parser, f"--{method}_r")
        alphas = per_horizon(getattr(args, f"{method}_alpha"), args.Hs, parser, f"--{method}_alpha")
        batches = per_horizon(getattr(args, f"{method}_m") or [args.m], args.Hs,
                              parser, f"--{method}_m")
        settings[method] = dict(zip(args.Hs, zip(batches, radii, alphas)))
    output_dir = Path(args.out_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    workflow_start = time.perf_counter()
    summaries, runtime_rows = [], []
    for horizon in args.Hs:
        horizon_dir = output_dir / f"H_{horizon}"
        horizon_dir.mkdir(exist_ok=True)
        tasks = []
        for method in ("simple", "benchmark"):
            batch, radius, alpha = settings[method][horizon]
            for run_id in range(args.n_runs):
                tasks.append({
                    "H": horizon, "method": method, "m": int(batch),
                    "r": radius, "alpha": alpha,
                    "seed": args.base_seed + run_id, "run_id": run_id + 1,
                    "max_iters": args.max_iters, "system_json": args.system_json,
                    "stage": "Comparison", "config_id": 1, "config_count": 1,
                })
        results = base.run_tasks(tasks, args.workers, workflow_start)
        base.runs_frame(results).to_csv(horizon_dir / "all_runs_long.csv", index=False)
        grouped = {"simple": [], "benchmark": []}
        for result in results:
            grouped[result["method"]].append(result)
        summary = plot_comparison(grouped, args.max_iters, horizon, horizon_dir)
        summary.to_csv(horizon_dir / "run_summary.csv", index=False)
        summaries.append(summary)
        runtime_rows.append(runtime_row(summary, horizon, args))
        pd.concat(summaries, ignore_index=True).to_csv(output_dir / "run_summary.csv", index=False)
        table = pd.DataFrame(runtime_rows)
        table.to_csv(output_dir / "runtime_comparison.csv", index=False)
        print("\nRuntime comparison (training only; exact evaluation excluded):", flush=True)
        print(table.to_string(index=False), flush=True)
    system, _, _ = base.load_system_and_k0(args.system_json)
    config = {**vars(args), "system": system.to_jsonable(), "estimator": "one_point",
              "error_definition": "C_H(policy) - finite_horizon_timevarying_optimal_cost; no division by optimal cost",
              "rollouts_per_gradient": "m (simple); H*m (benchmark)",
              "elapsed_seconds": time.perf_counter() - workflow_start,
              "timing": "training only; Evaluation reported separately"}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
