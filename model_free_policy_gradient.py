from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

Array = np.ndarray
SIMPLE_LABEL = "Stationary policy gradient"
BENCHMARK_LABEL = "Time-varying policy gradient"
METHOD_LABELS = {"simple": "stationary", "benchmark": "time-varying"}
CURVE_COLUMNS = ("iter", "finite_cost", "error",
                 "cum_time", "iter_time", "step", "grad_norm")

def symmetrize(matrix: Array) -> Array:
    matrix = np.asarray(matrix, dtype=float)
    return 0.5 * (matrix + matrix.T)

def psd_sqrt(matrix: Array, jitter: float = 1e-12) -> Array:
    matrix = symmetrize(matrix)
    if jitter:
        matrix = matrix + float(jitter) * np.eye(matrix.shape[0])
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    return (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T

@dataclass
class LQRSystem:
    """Stochastic finite-horizon LQR system.

    Dynamics: x[t+1] = A x[t] + B u[t] + w[t].
    Policy:   u[t] = -K[t] x[t].
    Objective is divided by H.
    """

    A: Array
    B: Array
    Q: Array
    QT: Array
    R: Array
    W: Array
    Sigma0: Array
    mu0: Array
    K0: Array

    @property
    def n(self) -> int:
        return int(self.A.shape[0])

    @property
    def d(self) -> int:
        return int(self.B.shape[1])

    @property
    def S0(self) -> Array:
        return self.Sigma0 + np.outer(self.mu0, self.mu0)

    def to_jsonable(self) -> Dict[str, list]:
        return {
            "A": self.A.tolist(),
            "B": self.B.tolist(),
            "Q": self.Q.tolist(),
            "QT": self.QT.tolist(),
            "R": self.R.tolist(),
            "W": self.W.tolist(),
            "Sigma0": self.Sigma0.tolist(),
            "mu0": self.mu0.tolist(),
            "K0": self.K0.tolist(),
        }

@dataclass
class SamplingCache:
    sqrt_Sigma0: Array
    sqrt_W: Array

def default_example_system() -> LQRSystem:

    A = np.array(
        [
            [0.5, 0.05, 0.1, 0.2],
            [0.0, 0.2, 0.3, 0.1],
            [0.06, 0.1, 0.2, 0.4],
            [0.05, 0.2, 0.15, 0.1],
        ],
        dtype=float,
    )
    B = np.array(
        [
            [-0.05, -0.01],
            [-0.005, -0.01],
            [-1.0, -0.01],
            [-0.01, -0.9],
        ],
        dtype=float,
    )
    Q = np.array(
        [
            [1.0, 0.2, -0.005, 0.015],
            [0.2, 1.1, 0.15, 0.0],
            [-0.005, 0.15, 0.9, -0.08],
            [0.015, 0.0, -0.08, 0.88],
        ],
        dtype=float,
    )
    R = np.array([[0.4, -0.25], [-0.25, 0.7]], dtype=float)
    W = np.diag([0.1, 0.5, 0.2, 0.3]).astype(float)
    Sigma0 = np.diag([0.1, 0.3, 1.0, 0.5]).astype(float)
    mu0 = np.array([5.0, 2.0, 8.0, 5.0], dtype=float)
    K0 = np.full((B.shape[1], A.shape[0]), 0.05, dtype=float)
    QT = np.zeros_like(Q)
    system = LQRSystem(A, B, Q, QT, R, W, Sigma0, mu0, K0)
    validate_system(system)
    return system

def validate_system(system: LQRSystem) -> None:
    n, d = system.n, system.d
    expected = {
        "A": (n, n),
        "B": (n, d),
        "Q": (n, n),
        "QT": (n, n),
        "R": (d, d),
        "W": (n, n),
        "Sigma0": (n, n),
        "mu0": (n,),
        "K0": (d, n),
    }
    for name, shape in expected.items():
        value = np.asarray(getattr(system, name), dtype=float)
        if value.shape != shape:
            raise ValueError(f"{name} has shape {value.shape}, expected {shape}.")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} contains non-finite values.")

def load_system_and_k0(
    system_json: Optional[str] = None,
) -> Tuple[LQRSystem, Array, Dict[str, object]]:
    """Load the default system or a JSON override.

    JSON keys: A, B, Q, R, W, Sigma0, mu0, K0, and optional QT.
    """

    if system_json is None:
        system = default_example_system()
        return system, system.K0.copy(), {
            "system_source": "default",
        }

    with open(system_json, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    required = ["A", "B", "Q", "R", "W", "Sigma0", "mu0", "K0"]
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"JSON file is missing required keys: {missing}")

    Q = symmetrize(np.asarray(raw["Q"], dtype=float))
    QT = (
        symmetrize(np.asarray(raw["QT"], dtype=float))
        if "QT" in raw
        else np.zeros_like(Q)
    )
    system = LQRSystem(
        A=np.asarray(raw["A"], dtype=float),
        B=np.asarray(raw["B"], dtype=float),
        Q=Q,
        QT=QT,
        R=symmetrize(np.asarray(raw["R"], dtype=float)),
        W=symmetrize(np.asarray(raw["W"], dtype=float)),
        Sigma0=symmetrize(np.asarray(raw["Sigma0"], dtype=float)),
        mu0=np.asarray(raw["mu0"], dtype=float),
        K0=np.asarray(raw["K0"], dtype=float),
    )
    validate_system(system)
    return system, system.K0.copy(), {
        "system_source": "json",
        "system_json": str(system_json),
    }

def make_sampling_cache(system: LQRSystem) -> SamplingCache:
    return SamplingCache(psd_sqrt(system.Sigma0), psd_sqrt(system.W))

def sample_sphere_matrices(
    rng: np.random.Generator,
    batch: int,
    shape: Tuple[int, int],
    radius: float,
) -> Array:
    perturbations = rng.standard_normal(size=(int(batch), *shape))
    norms = np.linalg.norm(perturbations.reshape(int(batch), -1), axis=1)
    norms = np.maximum(norms, 1e-15)
    return float(radius) * perturbations / norms[:, None, None]

def sample_initial_state_batch(
    system: LQRSystem,
    cache: SamplingCache,
    batch: int,
    rng: np.random.Generator,
) -> Array:
    return system.mu0[None, :] + rng.standard_normal((int(batch), system.n)) @ cache.sqrt_Sigma0.T

def sample_noise_batch(
    system: LQRSystem,
    cache: SamplingCache,
    batch: int,
    rng: np.random.Generator,
) -> Array:
    return rng.standard_normal((int(batch), system.n)) @ cache.sqrt_W.T

def quad_rows(values: Array, matrix: Array) -> Array:
    return np.einsum("...i,ij,...j->...", values, matrix, values)

def finite_horizon_riccati(system: LQRSystem, horizon: int) -> Tuple[List[Array], List[Array]]:
    horizon = int(horizon)
    P = [np.zeros_like(system.Q) for _ in range(horizon + 1)]
    K = [np.zeros_like(system.K0) for _ in range(horizon)]
    P[horizon] = system.QT.copy()
    for t in range(horizon - 1, -1, -1):
        G = system.R + system.B.T @ P[t + 1] @ system.B
        K[t] = np.linalg.solve(G, system.B.T @ P[t + 1] @ system.A)
        closed_loop = system.A - system.B @ K[t]
        P[t] = symmetrize(
            system.Q
            + K[t].T @ system.R @ K[t]
            + closed_loop.T @ P[t + 1] @ closed_loop
        )
    return P, K

def finite_optimal_cost(system: LQRSystem, horizon: int) -> Tuple[float, List[Array], List[Array]]:
    P, K = finite_horizon_riccati(system, horizon)
    total = np.trace(P[0] @ system.S0)
    total += sum(np.trace(P[t + 1] @ system.W) for t in range(int(horizon)))
    return float(total / int(horizon)), P, K

def forward_second_moments_timevarying(system, policies, horizon):
    moments = [system.S0.copy()]
    with np.errstate(over="ignore", invalid="ignore"):
        for policy in policies:
            closed_loop = system.A - system.B @ policy
            moments.append(symmetrize(closed_loop @ moments[-1] @ closed_loop.T + system.W))
    return moments


def finite_cost_timevarying(system, policies, horizon):
    moments = forward_second_moments_timevarying(system, policies, horizon)
    with np.errstate(over="ignore", invalid="ignore"):
        total = sum(np.trace((system.Q + K.T @ system.R @ K) @ moments[t])
                    for t, K in enumerate(policies))
        if np.any(system.QT):
            total += np.trace(system.QT @ moments[horizon])
    return float(total / horizon) if np.isfinite(total) else np.inf


def finite_cost_stationary(system, policy, horizon):
    return finite_cost_timevarying(system, [policy] * horizon, horizon)






def rollout_stationary_cost_batch(
    system: LQRSystem,
    cache: SamplingCache,
    policies: Array,
    horizon: int,
    rng: np.random.Generator,
) -> Array:
    batch = int(policies.shape[0])
    state = sample_initial_state_batch(system, cache, batch, rng)
    total = np.zeros(batch, dtype=float)
    try:
        with np.errstate(over="raise", invalid="raise"):
            for _ in range(int(horizon)):
                control = -np.einsum("bdn,bn->bd", policies, state)
                total += quad_rows(state, system.Q) + quad_rows(control, system.R)
                state = state @ system.A.T + control @ system.B.T
                state += sample_noise_batch(system, cache, batch, rng)
            total += quad_rows(state, system.QT)
            if not (np.all(np.isfinite(state)) and np.all(np.isfinite(total))):
                raise FloatingPointError
    except FloatingPointError:
        return np.full(batch, np.inf)
    return total / int(horizon)


def stationary_gradient_estimator_finite(
    system: LQRSystem,
    cache: SamplingCache,
    policy: Array,
    horizon: int,
    m: int,
    radius: float,
    rng: np.random.Generator,
) -> Array:
    """One-point gradient: one sampled cost per perturbation direction."""
    dimension = int(policy.size)
    perturbations = sample_sphere_matrices(rng, m, policy.shape, radius)
    # 单点采样：每个方向只评估这一个扰动后的策略。
    sampled_policies = policy[None, :, :] + perturbations
    costs = rollout_stationary_cost_batch(
        system, cache, sampled_policies, horizon, rng
    )
    return np.mean(
        (dimension / float(radius) ** 2) * costs[:, None, None] * perturbations,
        axis=0,
    )


def benchmark_gradient_estimator_finite(
    system: LQRSystem,
    cache: SamplingCache,
    policies: Sequence[Array],
    horizon: int,
    m: int,
    radius: float,
    rng: np.random.Generator,
) -> List[Array]:
    """Estimate all time components using one vectorized counterfactual batch.

    Each (t, i) trajectory remains independent and policy t is perturbed only
    at time t, exactly as in the original nested implementation.
    """

    horizon, m = int(horizon), int(m)
    d, n = policies[0].shape
    dimension = d * n
    perturbations = sample_sphere_matrices(
        rng, horizon * m, (d, n), radius
    ).reshape(horizon, m, d, n)
    state = sample_initial_state_batch(
        system, cache, horizon * m, rng
    ).reshape(horizon, m, n)
    total = np.zeros((horizon, m), dtype=float)

    try:
        with np.errstate(over="raise", invalid="raise"):
            for h in range(horizon):
                control = -np.einsum("tmn,dn->tmd", state, policies[h])
                # 每条轨迹在其对应时刻只使用一个扰动后的策略。
                perturbed_policy = policies[h][None, :, :] + perturbations[h]
                control[h] = -np.einsum("mdn,mn->md", perturbed_policy, state[h])
                total += quad_rows(state, system.Q) + quad_rows(control, system.R)
                state = state @ system.A.T + control @ system.B.T
                state += sample_noise_batch(
                    system, cache, horizon * m, rng
                ).reshape(horizon, m, n)
            total += quad_rows(state, system.QT)
            if not (np.all(np.isfinite(state)) and np.all(np.isfinite(total))):
                raise FloatingPointError
    except FloatingPointError:
        return [np.full((d, n), np.inf) for _ in range(horizon)]

    costs = total / horizon
    scale = dimension / float(radius) ** 2
    gradients = np.mean(
        scale * costs[:, :, None, None] * perturbations,
        axis=1,
    )
    return [gradients[t] for t in range(horizon)]


def train_sample_pg(method, system, cache, horizon, m, radius, alpha, seed, max_iters):
    policy = system.K0.copy()
    estimator = stationary_gradient_estimator_finite
    if method == "benchmark":
        policy = np.repeat(policy[None], horizon, axis=0)
        estimator = benchmark_gradient_estimator_finite
    rng = np.random.default_rng(seed)
    policies = [policy.copy()]
    records = {"iter": [0], "cum_time": [0.0], "iter_time": [0.0],
               "step": [np.nan], "grad_norm": [np.nan]}
    stop_reason = "max_iters"
    start = time.perf_counter()
    for iteration in range(1, max_iters + 1):
        iter_start = time.perf_counter()
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            gradient = np.asarray(estimator(system, cache, policy, horizon, m, radius, rng))
            if not np.isfinite(gradient).all():
                stop_reason = "nonfinite_gradient"
                break
            # 这里的减号只是梯度下降更新，不是另一次 cost 采样。
            policy = policy - alpha * gradient
            gradient_norm = float(np.linalg.norm(gradient))
        policies.append(policy.copy())
        records["iter"].append(iteration)
        records["cum_time"].append(time.perf_counter() - start)
        records["iter_time"].append(time.perf_counter() - iter_start)
        records["step"].append(alpha)
        records["grad_norm"].append(gradient_norm)
    return {
        **{key: np.asarray(value) for key, value in records.items()},
        "policies": policies, "stop_reason": stop_reason,
        "n_iters_done": len(policies) - 1,
        "training_time": time.perf_counter() - start,
    }


def run_method(method, system, cache, horizon, m, radius, alpha, seed, max_iters):
    if method not in METHOD_LABELS:
        raise ValueError(f"Unknown method: {method}")
    curve = train_sample_pg(method, system, cache, horizon, m, radius, alpha, seed, max_iters)

    start = time.perf_counter()
    evaluate = finite_cost_stationary if method == "simple" else finite_cost_timevarying
    costs = np.array([evaluate(system, policy, horizon) for policy in curve.pop("policies")])
    finite_star, _, _ = finite_optimal_cost(system, horizon)
    with np.errstate(divide="ignore", invalid="ignore"):
        errors = costs - finite_star
    curve.update(finite_cost=costs, error=errors,
                 evaluation_time=time.perf_counter() - start)
    if curve["stop_reason"] != "max_iters":
        fail_reason = "nonfinite_gradient"
    elif not np.isfinite(errors).all():
        fail_reason = "nonfinite_evaluation"
    else:
        fail_reason = ""
    curve["fail_reason"] = fail_reason
    return curve


def distribution(values, axis=0):
    """All runs count. Empirical tail quantiles; conventional median."""
    q5, q95 = np.quantile(values, [0.05, 0.95], axis=axis, method="inverted_cdf")
    return {"mean": np.mean(values, axis=axis), "median": np.median(values, axis=axis),
            "q5": q5, "q95": q95}


def summarize_runs(runs):
    failed = np.array([bool(run["fail_reason"]) for run in runs])
    finals = np.array([np.inf if bad else run["error"][-1]
                       for run, bad in zip(runs, failed)])
    reasons = Counter(run["fail_reason"] for run in runs)
    return {
        "n_runs": len(runs), "n_failed": int(failed.sum()),
        "failure_rate": float(failed.mean()),
        "n_max_iters": len(runs) - reasons["nonfinite_gradient"],
        "n_nonfinite_gradient": reasons["nonfinite_gradient"],
        "n_nonfinite_evaluation": reasons["nonfinite_evaluation"],
        **{f"{name}_error": float(value) for name, value in distribution(finals).items()},
        **{f"{name}_training_seconds": float(value) for name, value in distribution(
            np.array([run["training_time"] for run in runs])).items()},
        "mean_evaluation_seconds": float(np.mean([run["evaluation_time"] for run in runs])),
    }


def aggregate_by_iteration(runs, max_iters):
    matrix = np.full((len(runs), max_iters + 1), np.inf)
    for row, run in enumerate(runs):
        values = np.asarray(run["error"])
        matrix[row, :len(values)] = np.where(np.isfinite(values), values, np.inf)
        if run["fail_reason"] and len(values) == max_iters + 1:
            matrix[row, -1] = np.inf
    return pd.DataFrame({"iter": np.arange(max_iters + 1),
        **{f"error_{name}": value for name, value in distribution(matrix).items()}})


def runs_frame(results):
    frames = []
    for result in results:
        curve = result["curve"]
        frame = pd.DataFrame({key: curve[key] for key in CURVE_COLUMNS})
        for key in ("H", "method", "m", "r", "alpha", "seed", "run_id", "stage", "config_id"):
            frame[key] = result[key]
        for key in ("stop_reason", "fail_reason", "n_iters_done", "training_time", "evaluation_time"):
            frame[key] = curve[key]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def run_task(task):
    start = time.perf_counter()
    system, _, _ = load_system_and_k0(task["system_json"])
    curve = run_method(task["method"], system, make_sampling_cache(system),
                       task["H"], task["m"], task["r"], task["alpha"],
                       task["seed"], task["max_iters"])
    return {**task, "curve": curve, "wall_time": time.perf_counter() - start}


def duration(seconds):
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{int(hours):02}:{int(minutes):02}:{seconds:04.1f}"


def run_tasks(tasks, workers, workflow_start):
    batch_start = time.perf_counter()
    totals = Counter((task["H"], task["method"]) for task in tasks)
    config_totals = Counter((task["H"], task["method"], task["config_id"]) for task in tasks)
    completed, config_done, last = Counter(), Counter(), {}
    results = []

    def report(result):
        now = time.perf_counter()
        key = (result["H"], result["method"])
        config_key = (*key, result["config_id"])
        completed[key] += 1
        config_done[config_key] += 1
        gap = now - last.get(key, batch_start)
        last[key] = now
        print(
            f"{result['stage']} | {METHOD_LABELS[result['method']]} | H={result['H']} | "
            f"config={result['config_id']}/{result['config_count']} "
            f"(r={result['r']:g}, alpha={result['alpha']:g}) | "
            f"config runs={config_done[config_key]}/{config_totals[config_key]} | "
            f"{METHOD_LABELS[result['method']]} {completed[key]}/{totals[key]} | "
            f"all={len(results) + 1}/{len(tasks)} | elapsed={duration(now - workflow_start)} | "
            f"since last={duration(gap)} | this run={duration(result['wall_time'])} | "
            f"stop={result['curve']['stop_reason']} | fail={result['curve']['fail_reason'] or 'none'}",
            flush=True,
        )
        results.append(result)

    if workers == 1:
        for task in tasks:
            report(run_task(task))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(run_task, task) for task in tasks]
            for future in as_completed(futures):
                report(future.result())
    return sorted(results, key=lambda item: (item["H"], item["method"], item["config_id"], item["seed"]))


def plot_band(axis, aggregate, label, color=None):
    # Missing/infinite values leave gaps. Never replace failed curves by a low plateau.
    def visible(name):
        values = np.maximum(aggregate[f"error_{name}"].to_numpy(), 1e-14)
        return np.where(np.isfinite(values), values, np.nan)

    x = aggregate["iter"]
    line, = axis.plot(x, visible("mean"), label=label, color=color, linewidth=1.8)
    color = line.get_color()
    axis.plot(x, visible("q5"), color=color, linestyle="--", linewidth=0.8)
    axis.plot(x, visible("q95"), color=color, linestyle="--", linewidth=0.8)
    axis.fill_between(x, visible("q5"), visible("q95"), color=color, alpha=0.15)
    
    
