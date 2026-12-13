from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_are

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(it: Iterable, *args, **kwargs):
        return it


Paper_method = "Simple policy gradient"
Benchmark_method = "Non-stationary policy gradient"
COST_EXPLOSION_THRESHOLD = 10000.0


Array = np.ndarray


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def symmetrize(M: Array) -> Array:
    return 0.5 * (M + M.T)


def fro_norm(M: Array) -> float:
    return float(np.linalg.norm(M, ord="fro"))


def spectral_radius(M: Array) -> float:
    vals = np.linalg.eigvals(M)
    return float(np.max(np.abs(vals)))


def is_schur(A: Array, tol: float = 1e-10) -> bool:
    return spectral_radius(A) < 1.0 - tol


def safe_log_clip(y: Array, floor: float = 1e-14) -> Array:
    return np.maximum(np.asarray(y, dtype=float), floor)


def as_array(x: Sequence) -> Array:
    return np.array(x, dtype=float)


@dataclass
class LQRSystem:
    A: Array
    B: Array
    Q: Array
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
            "R": self.R.tolist(),
            "W": self.W.tolist(),
            "Sigma0": self.Sigma0.tolist(),
            "mu0": self.mu0.tolist(),
            "S0": self.S0.tolist(),
            "K0": self.K0.tolist(),
        }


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

    R = np.array(
        [
            [0.4, -0.25],
            [-0.25, 0.7],
        ],
        dtype=float,
    )

    W = np.diag([0.1, 0.5, 0.2, 0.3]).astype(float)
    Sigma0 = np.diag([0.1, 0.3, 1.0, 0.5]).astype(float)
    mu0 = np.array([5.0, 2.0, 8.0, 5.0], dtype=float)

    K0 = np.full((B.shape[1], A.shape[0]), 0.05, dtype=float)

    return LQRSystem(
        A=A,
        B=B,
        Q=symmetrize(Q),
        R=symmetrize(R),
        W=symmetrize(W),
        Sigma0=symmetrize(Sigma0),
        mu0=mu0,
        K0=K0,
    )


def is_policy_schur(system: LQRSystem, K: Array, tol: float = 1e-10) -> bool:
    K = np.asarray(K, dtype=float)
    return is_schur(system.A - system.B @ K, tol=tol)


def load_system_and_k0(
    system_json: Optional[str],
) -> Tuple[LQRSystem, Array, Optional[Array], Dict[str, object]]:
    if system_json is None:
        system = default_example_system()
        return system, system.K0, None, {
            "system_source": "default",
            "initial_policy_source": "default",
            "model": "linear",
        }

    with open(system_json, "r", encoding="utf-8") as f:
        raw = json.load(f)

    required_keys = ["A", "B", "Q", "R", "W", "Sigma0", "mu0", "K0"]
    missing_keys = [key for key in required_keys if key not in raw]
    if missing_keys:
        raise ValueError(f"JSON file is missing required keys: {missing_keys}")

    unsupported_keys = [key for key in ("c", "k0") if key in raw]
    if unsupported_keys:
        raise ValueError(
            "Only linear systems are supported; remove unsupported JSON keys: "
            f"{unsupported_keys}."
        )

    A = as_array(raw["A"])
    B = as_array(raw["B"])
    Q = symmetrize(as_array(raw["Q"]))
    R = symmetrize(as_array(raw["R"]))
    W = symmetrize(as_array(raw["W"]))
    Sigma0 = symmetrize(as_array(raw["Sigma0"]))
    mu0 = as_array(raw["mu0"])
    K0 = as_array(raw["K0"])

    system = LQRSystem(
        A=A,
        B=B,
        Q=Q,
        R=R,
        W=W,
        Sigma0=Sigma0,
        mu0=mu0,
        K0=K0,
    )

    if A.shape != (system.n, system.n):
        raise ValueError(f"A has shape {A.shape}, expected {(system.n, system.n)}.")

    if B.shape[0] != system.n:
        raise ValueError(f"B has shape {B.shape}, expected first dimension {system.n}.")

    if Q.shape != (system.n, system.n):
        raise ValueError(f"Q has shape {Q.shape}, expected {(system.n, system.n)}.")

    if R.shape != (system.d, system.d):
        raise ValueError(f"R has shape {R.shape}, expected {(system.d, system.d)}.")

    if W.shape != (system.n, system.n):
        raise ValueError(f"W has shape {W.shape}, expected {(system.n, system.n)}.")

    if Sigma0.shape != (system.n, system.n):
        raise ValueError(f"Sigma0 has shape {Sigma0.shape}, expected {(system.n, system.n)}.")

    if mu0.shape != (system.n,):
        raise ValueError(f"mu0 has shape {mu0.shape}, expected {(system.n,)}.")

    if K0.shape != (system.d, system.n):
        raise ValueError(f"K0 has shape {K0.shape}, expected {(system.d, system.n)}.")

    # if not is_policy_schur(system, K0, tol=1e-8):
    #     raise ValueError("Chosen K0 is not Schur stable: A - B K0 is not Schur.")

    return system, system.K0, None, {
        "system_source": "json",
        "system_json": system_json,
        "initial_policy_source": "json",
        "model": "linear",
    }


def dare_solution(system: LQRSystem) -> Tuple[Array, Array]:
    P = solve_discrete_are(system.A, system.B, system.Q, system.R)
    K = np.linalg.solve(
        system.R + system.B.T @ P @ system.B,
        system.B.T @ P @ system.A,
    )
    return symmetrize(P), K


def finite_horizon_riccati(
    system: LQRSystem,
    H: int,
) -> Tuple[List[Array], List[Array]]:
    n, d = system.n, system.d
    P = [np.zeros((n, n), dtype=float) for _ in range(H + 1)]
    K = [np.zeros((d, n), dtype=float) for _ in range(H)]

    for t in range(H - 1, -1, -1):
        G = system.R + system.B.T @ P[t + 1] @ system.B
        K[t] = np.linalg.solve(G, system.B.T @ P[t + 1] @ system.A)

        Acl = system.A - system.B @ K[t]
        P[t] = symmetrize(
            system.Q
            + K[t].T @ system.R @ K[t]
            + Acl.T @ P[t + 1] @ Acl
        )

    return P, K


def finite_optimal_cost(
    system: LQRSystem,
    H: int,
) -> Tuple[float, List[Array], List[Array]]:
    P, K = finite_horizon_riccati(system, H)

    cost = float(
        np.trace(P[0] @ system.S0) / H
        + sum(np.trace(P[t + 1] @ system.W) for t in range(H)) / H
    )

    return cost, P, K


def forward_second_moments_timevarying(
    system: LQRSystem,
    K_seq: List[Array],
    H: int,
) -> List[Array]:
    X = [np.zeros((system.n, system.n), dtype=float) for _ in range(H + 1)]
    X[0] = system.S0.copy()

    for t in range(H):
        Kt = K_seq[t]
        Acl = system.A - system.B @ Kt
        X[t + 1] = symmetrize(Acl @ X[t] @ Acl.T + system.W)

    return X


def backward_costates_timevarying(
    system: LQRSystem,
    K_seq: List[Array],
    H: int,
) -> List[Array]:
    P = [np.zeros((system.n, system.n), dtype=float) for _ in range(H + 1)]

    for t in range(H - 1, -1, -1):
        Kt = K_seq[t]
        Acl = system.A - system.B @ Kt
        Mk = system.Q + Kt.T @ system.R @ Kt
        P[t] = symmetrize(Mk + Acl.T @ P[t + 1] @ Acl)

    return P


def finite_cost_timevarying(
    system: LQRSystem,
    K_seq: List[Array],
    H: int,
) -> float:
    X = forward_second_moments_timevarying(system, K_seq, H)

    total = 0.0
    for t in range(H):
        Kt = K_seq[t]
        Mk = system.Q + Kt.T @ system.R @ Kt
        total += float(np.trace(Mk @ X[t]))

    return total / H


def finite_grad_timevarying(
    system: LQRSystem,
    K_seq: List[Array],
    H: int,
) -> Tuple[float, List[Array], float]:
    X = forward_second_moments_timevarying(system, K_seq, H)
    P = backward_costates_timevarying(system, K_seq, H)

    grads: List[Array] = []
    total = 0.0
    grad_norm_sq = 0.0

    for t in range(H):
        Kt = K_seq[t]
        Mk = system.Q + Kt.T @ system.R @ Kt
        total += float(np.trace(Mk @ X[t]))

        E = (
            (system.R + system.B.T @ P[t + 1] @ system.B) @ Kt
            - system.B.T @ P[t + 1] @ system.A
        )
        Gt = (2.0 / H) * (E @ X[t])

        grads.append(Gt)
        grad_norm_sq += float(np.sum(Gt * Gt))

    return total / H, grads, grad_norm_sq


def forward_second_moments_stationary(
    system: LQRSystem,
    K: Array,
    H: int,
) -> List[Array]:
    X = [np.zeros((system.n, system.n), dtype=float) for _ in range(H + 1)]
    X[0] = system.S0.copy()

    Acl = system.A - system.B @ K
    for t in range(H):
        X[t + 1] = symmetrize(Acl @ X[t] @ Acl.T + system.W)

    return X


def backward_costates_stationary(
    system: LQRSystem,
    K: Array,
    H: int,
) -> List[Array]:
    P = [np.zeros((system.n, system.n), dtype=float) for _ in range(H + 1)]

    Acl = system.A - system.B @ K
    Mk = system.Q + K.T @ system.R @ K

    for t in range(H - 1, -1, -1):
        P[t] = symmetrize(Mk + Acl.T @ P[t + 1] @ Acl)

    return P


def finite_cost_stationary(
    system: LQRSystem,
    K: Array,
    H: int,
) -> float:
    X = forward_second_moments_stationary(system, K, H)
    Mk = system.Q + K.T @ system.R @ K

    total = 0.0
    for t in range(H):
        total += float(np.trace(Mk @ X[t]))

    return total / H


def finite_grad_stationary(
    system: LQRSystem,
    K: Array,
    H: int,
) -> Tuple[float, Array, float]:
    X = forward_second_moments_stationary(system, K, H)
    P = backward_costates_stationary(system, K, H)

    Mk = system.Q + K.T @ system.R @ K
    total = 0.0
    G = np.zeros_like(K)

    for t in range(H):
        total += float(np.trace(Mk @ X[t]))

        E = (
            (system.R + system.B.T @ P[t + 1] @ system.B) @ K
            - system.B.T @ P[t + 1] @ system.A
        )
        G += (2.0 / H) * (E @ X[t])

    grad_norm_sq = float(np.sum(G * G))
    return total / H, G, grad_norm_sq


def _train_exact_pg(system, H, K0, finite_opt_cost, max_iters, eta,
                    method, cost_explosion_threshold, show_progress):
    if H < 1 or max_iters < 1:
        raise ValueError("H and max_iters must be positive.")
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be positive and finite.")
    if not np.isfinite(cost_explosion_threshold) or cost_explosion_threshold <= 0:
        raise ValueError("cost_explosion_threshold must be positive and finite.")
    policy = K0.copy() if method == "simple" else [K0.copy() for _ in range(H)]
    evaluate = finite_grad_stationary if method == "simple" else finite_grad_timevarying
    records = {k: [] for k in ("iter", "finite_cost", "error", "cum_time",
                               "iter_time", "step", "grad_norm")}
    start = time.perf_counter()
    with np.errstate(over="ignore", invalid="ignore"):
        cost, grad, grad_sq = evaluate(system, policy, H)
    def record(i, elapsed, step):
        records["iter"].append(i)
        records["finite_cost"].append(cost)
        records["error"].append(cost - finite_opt_cost)
        records["cum_time"].append(0.0 if i == 0 else time.perf_counter() - start)
        records["iter_time"].append(elapsed)
        records["step"].append(step)
        records["grad_norm"].append(float(np.sqrt(grad_sq)))
    record(0, 0.0, np.nan)
    stop_reason = "max_iters"
    attempts = 0
    if not np.isfinite(cost) or cost > cost_explosion_threshold:
        stop_reason = "invalid_initial_cost"
    elif not np.isfinite(grad_sq) or not np.isfinite(np.asarray(grad)).all():
        stop_reason = "nonfinite_gradient"
    else:
        for iteration in tqdm(range(1, max_iters + 1), disable=not show_progress,
                              desc=f"{method} | fixed | H={H} | eta={eta:g}"):
            attempts += 1
            iter_start = time.perf_counter()
            with np.errstate(over="ignore", invalid="ignore"):
                candidate = (policy - eta * grad if method == "simple" else
                             [k - eta * g for k, g in zip(policy, grad)])
                new_cost, new_grad, new_grad_sq = evaluate(system, candidate, H)
            if not np.isfinite(new_cost) or new_cost > cost_explosion_threshold:
                stop_reason = "cost_too_large"
                break
            if not np.isfinite(new_grad_sq) or not np.isfinite(np.asarray(new_grad)).all():
                stop_reason = "nonfinite_gradient"
                break
            policy, cost, grad, grad_sq = candidate, new_cost, new_grad, new_grad_sq
            record(iteration, time.perf_counter() - iter_start, eta)
    return {k: np.asarray(v, dtype=float) for k, v in records.items()} | {
        "stop_reason": np.array([stop_reason]),
        "n_iters_done": np.array([len(records["iter"]) - 1], dtype=int),
        "n_attempts_done": np.array([attempts], dtype=int),
    }


def train_simple_exact_pg(system, H, K0, finite_opt_cost, max_iters, eta,
                          cost_explosion_threshold=COST_EXPLOSION_THRESHOLD,
                          show_progress=True):
    return _train_exact_pg(system, H, K0, finite_opt_cost, max_iters, eta,
                           "simple", cost_explosion_threshold, show_progress)


def train_benchmark_exact_pg(system, H, K0, finite_opt_cost, max_iters, eta,
                             cost_explosion_threshold=COST_EXPLOSION_THRESHOLD,
                             show_progress=True):
    return _train_exact_pg(system, H, K0, finite_opt_cost, max_iters, eta,
                           "benchmark", cost_explosion_threshold, show_progress)


def save_curve_csv(path: str, data: Dict[str, Array]) -> None:
    frame = {
        key: np.asarray(val).reshape(-1)
        for key, val in data.items()
        if key not in {"stop_reason", "n_iters_done", "n_attempts_done"}
    }
    pd.DataFrame(frame).to_csv(path, index=False)


def plot_error_vs_iteration(
    simple: Dict[str, Array],
    bench: Dict[str, Array],
    H: int,
    out_path: str,
) -> None:
    plt.figure(figsize=(7.4, 4.8))

    plt.plot(
        simple["iter"],
        safe_log_clip(simple["error"]),
        marker="o",
        markersize=3,
        label=Paper_method,
    )
    plt.plot(
        bench["iter"],
        safe_log_clip(bench["error"]),
        marker="s",
        markersize=3,
        label=Benchmark_method,
    )

    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.xlabel("Iteration N")
    plt.ylabel("Error: C_H(policy) - C_H*")
    plt.title(f"Error vs Iteration (H={H})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_error_vs_time(
    simple: Dict[str, Array],
    bench: Dict[str, Array],
    H: int,
    out_path: str,
) -> None:
    plt.figure(figsize=(7.4, 4.8))

    plt.plot(
        simple["cum_time"],
        safe_log_clip(simple["error"]),
        marker="o",
        markersize=3,
        label=Paper_method,
    )
    plt.plot(
        bench["cum_time"],
        safe_log_clip(bench["error"]),
        marker="s",
        markersize=3,
        label=Benchmark_method,
    )

    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.xlabel("Runtime (seconds)")
    plt.ylabel("Error: C_H(policy) - C_H*")
    plt.title(f"Error vs Runtime (H={H})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_iteration_time_vs_iteration(
    simple: Dict[str, Array],
    bench: Dict[str, Array],
    H: int,
    out_path: str,
) -> None:
    plt.figure(figsize=(7.4, 4.8))

    plt.plot(
        simple["iter"],
        simple["iter_time"],
        marker="o",
        markersize=3,
        label=Paper_method,
    )
    plt.plot(
        bench["iter"],
        bench["iter_time"],
        marker="s",
        markersize=3,
        label=Benchmark_method,
    )

    plt.grid(True, alpha=0.3)
    plt.xlabel("Iteration N")
    plt.ylabel("Iteration completion time (seconds)")
    plt.title(f"Per-iteration runtime vs Iteration (H={H})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
