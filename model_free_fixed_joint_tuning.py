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

DEFAULT_HORIZONS = [10, 50, 100, 200]
DEFAULT_GRIDS = {
    "simple": {
        "r": [0.1, 0.2, 0.5, 1.0, 2.0],
        "alpha": {
            "10": [0.0005, 0.001, 0.002],
            "50": [0.001, 0.002, 0.005],
            "100": [0.002, 0.005, 0.01],
            "200": [0.002, 0.005, 0.01],
        },
    },
    "benchmark": {
        "r": [1, 2, 5, 10, 20],
        "alpha": {
            "10": [0.0005, 0.001, 0.002],
            "50": [0.01, 0.02, 0.05],
            "100": [0.02, 0.05, 0.1],
            "200": [0.05, 0.1, 0.2],
        },
    },
}


def grid_values(specification, horizon):
    return specification[str(horizon)] if isinstance(specification, dict) else specification


def make_tasks(configs, args, stage):
    tasks = []
    grouped = configs.groupby(["H", "method"], sort=True)
    for (horizon, method), group in grouped:
        n_runs = args.grid_runs if stage == "Round 1" else getattr(args, f"{method}_selection_runs")
        seed_start = args.grid_seed if stage == "Round 1" else args.selection_seed
        for config_id, row in enumerate(group.itertuples(index=False), 1):
            for run_id in range(n_runs):
                tasks.append({
                    "H": int(horizon), "method": method, "m": int(row.m),
                    "r": float(row.r), "alpha": float(row.alpha),
                    "system_json": args.system_json, "max_iters": args.max_iters,
                    "seed": seed_start + run_id, "run_id": run_id + 1,
                    "stage": stage, "config_id": config_id, "config_count": len(group),
                })
    return tasks


def summarize_configs(results):
    groups = {}
    for result in results:
        key = (result["H"], result["method"], result["config_id"])
        groups.setdefault(key, []).append(result)
    rows = []
    for group in groups.values():
        row = {key: group[0][key] for key in ("H", "method", "m", "r", "alpha", "config_id", "stage")}
        rows.append({**row, **base.summarize_runs([item["curve"] for item in group])})
    return pd.DataFrame(rows).sort_values(
        ["H", "method", "mean_error", "q95_error", "r", "alpha"]
    )


def plot_top_configs(results, max_iters, output_dir):
    groups = {}
    for result in results:
        groups.setdefault((result["H"], result["method"]), {}).setdefault(result["config_id"], []).append(result)
    aggregate_frames = []
    for (horizon, method), configurations in groups.items():
        aggregates = []
        for group in configurations.values():
            first = group[0]
            aggregate = base.aggregate_by_iteration([item["curve"] for item in group], max_iters)
            aggregates.append((first, aggregate, base.summarize_runs([item["curve"] for item in group])["n_failed"]))
            aggregate_frames.append(aggregate.assign(H=horizon, method=method,
                config_id=first["config_id"], m=first["m"], r=first["r"], alpha=first["alpha"]))
        figure, axis = plt.subplots(figsize=(8, 5))
        for first, aggregate, n_failed in aggregates:
            label = f"m={first['m']}, r={first['r']:g}, alpha={first['alpha']:g}; failed={n_failed}/{len(configurations[first['config_id']])}"
            base.plot_band(axis, aggregate, label)
        axis.set(xlabel="Iteration", ylabel="Error: C_H(policy) - C_H^*", yscale="log",
                 title=f"Round-1 top {len(configurations)}: Round-2 runs | {base.METHOD_LABELS[method]} | H={horizon}")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(output_dir / f"{method}_H_{horizon}_top{len(configurations)}_error_vs_iteration.png", dpi=180)
        plt.close(figure)
    pd.concat(aggregate_frames, ignore_index=True).to_csv(output_dir.parent / "top_configs_by_iteration.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Two-round fixed-step tuning of m, r and alpha")
    parser.add_argument("--out_dir", default="model_free_fixed_joint_tuning_results")
    parser.add_argument("--system_json", default=None)
    parser.add_argument("--grid_json", default=None)
    parser.add_argument("--Hs", nargs="+", type=int, default=DEFAULT_HORIZONS)
    parser.add_argument("--methods", nargs="+", choices=("simple", "benchmark"), default=["simple", "benchmark"])
    parser.add_argument("--m", type=int, default=200)
    parser.add_argument("--m_grid", nargs="+", type=int, default=None,
                        help="Optional joint m/r/alpha search; --m remains the default.")
    parser.add_argument("--max_iters", type=int, default=200)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--grid_runs", type=int, default=5)
    parser.add_argument("--simple_selection_runs", type=int, default=10)
    parser.add_argument("--benchmark_selection_runs", type=int, default=10)
    parser.add_argument("--grid_seed", type=int, default=123)
    parser.add_argument("--selection_seed", type=int, default=100_123)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    m_values = args.m_grid or [args.m]
    if min(m_values) < 1:
        parser.error("m_grid values must be positive.")
    if min(args.Hs + [
        args.m,
        args.max_iters,
        args.top_k,
        args.grid_runs,
        args.simple_selection_runs,
        args.benchmark_selection_runs,
        args.workers,
    ]) < 1:
        parser.error(
            "H, m, max_iters, top_k, run counts and workers must be positive."
        )

    output_dir = Path(args.out_dir).resolve()
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    grids = DEFAULT_GRIDS
    if args.grid_json:
        grids = json.loads(Path(args.grid_json).read_text(encoding="utf-8"))
    rows = []
    for horizon in args.Hs:
        for method in args.methods:
            radii = grid_values(grids[method]["r"], horizon)
            alphas = grid_values(grids[method]["alpha"], horizon)
            if not radii or not alphas or not all(np.isfinite(value) and value > 0 for value in [*radii, *alphas]):
                parser.error(f"Empty, nonfinite or nonpositive grid: {method}, H={horizon}")
            if args.top_k > len(m_values) * len(radii) * len(alphas):
                parser.error(f"top_k exceeds the number of configurations: {method}, H={horizon}")
            rows.extend({"H": horizon, "method": method, "m": m, "r": r, "alpha": alpha}
                        for m in m_values for r in radii for alpha in alphas)
    configs = pd.DataFrame(rows).drop_duplicates()
    workflow_start = time.perf_counter()
    grid_results = base.run_tasks(make_tasks(configs, args, "Round 1"), args.workers, workflow_start)
    scores = summarize_configs(grid_results)
    scores.to_csv(output_dir / "grid_scores.csv", index=False)
    top_configs = scores.groupby(["H", "method"], sort=False).head(args.top_k)
    del grid_results
    
    top_results = base.run_tasks(make_tasks(top_configs, args, "Round 2"), args.workers, workflow_start)
    top_scores = summarize_configs(top_results)
    top_scores.to_csv(output_dir / "top5_scores.csv", index=False)
    selected = top_scores.groupby(["H", "method"], sort=False).head(1)
    valid = np.isfinite(selected["mean_error"])
    if not valid.all():
        print("No valid winner for these groups (failed configurations are not selected):", flush=True)
        print(selected.loc[~valid, ["H", "method", "n_failed", "n_runs"]].to_string(index=False), flush=True)
    selected = selected.loc[valid]
    selected.to_csv(output_dir / "selected_configs.csv", index=False)
    base.runs_frame(top_results).to_csv(output_dir / "top5_runs_long.csv", index=False)
    plot_top_configs(top_results, args.max_iters, figure_dir)
    system, _, _ = base.load_system_and_k0(args.system_json)
    config = {**vars(args), "system": system.to_jsonable(), "estimator": "one_point",
              "error_definition": "C_H(policy) - finite_horizon_timevarying_optimal_cost; no division by optimal cost",
              "rollouts_per_gradient": "m (simple); H*m (benchmark)",
              "selection_metric": "mean final unnormalized error; failed run = infinity",
              "elapsed_seconds": time.perf_counter() - workflow_start,
              "stop_reasons": ["max_iters", "nonfinite_gradient"],
              "fail_reasons": ["nonfinite_gradient", "nonfinite_evaluation"]}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("\nSelected configurations:", flush=True)
    print(selected.to_string(index=False), flush=True)
    print(f"Saved to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
