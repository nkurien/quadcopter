"""Numerical integrators, reproducible run archiving, and Milestone M0 one-axis simulator.

Core simulator module: depends only on the Python standard library and NumPy.
References:
- Single-axis rotational plant: ch07_control.tex (eq:plant)
- RK4 integration: ch11_simulation.tex (eq:rk4)
- Reproducible log archive format: ch11_simulation.tex
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from quadpoc.controllers import PID


def get_git_revision() -> str:
    """Return short git commit hash, or 'untracked' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "untracked"
    except Exception:
        return "untracked"


@dataclass
class RunArchive:
    """Self-contained simulation log containing metadata and time series."""

    metadata: dict[str, Any]
    series: dict[str, np.ndarray]


def save_archive(archive: RunArchive, path: Path | str) -> Path:
    """Save metadata (config, seed, git revision) and time series into one .npz archive."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = dict(archive.series)
    payload["__metadata__"] = np.array(json.dumps(archive.metadata), dtype=np.str_)
    np.savez_compressed(out_path, **payload)
    return out_path


def load_archive(path: Path | str) -> RunArchive:
    """Load a RunArchive previously written by save_archive."""
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        metadata = json.loads(str(data["__metadata__"].item()))
        series = {k: data[k].copy() for k in data.files if k != "__metadata__"}
    return RunArchive(metadata=metadata, series=series)


def rk4_step(
    rhs: Callable[[np.ndarray], np.ndarray],
    state: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Advance ODE state by dt using classical fourth-order Runge-Kutta (eq:rk4)."""
    k1 = rhs(state)
    k2 = rhs(state + 0.5 * dt * k1)
    k3 = rhs(state + 0.5 * dt * k2)
    k4 = rhs(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def euler_step(
    rhs: Callable[[np.ndarray], np.ndarray],
    state: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Explicit Euler step (for integrator order comparison only; see ch11_simulation.tex)."""
    return state + dt * rhs(state)


def one_axis_rhs(
    state: np.ndarray,
    u: float,
    disturbance: float,
    inertia: float,
    damping: float,
) -> np.ndarray:
    """Continuous-time single-axis plant: J * theta_ddot = u - b * J * theta_dot + d (eq:plant)."""
    omega = float(state[1])
    omega_dot = (u + disturbance) / inertia - damping * omega
    return np.array([omega, omega_dot], dtype=np.float64)


def run_one_axis(
    pid: PID,
    *,
    ref_fn: Callable[[float], float],
    dist_fn: Callable[[float], float] | None = None,
    inertia: float,
    damping: float,
    dt: float,
    t_end: float,
    theta0: float = 0.0,
    omega0: float = 0.0,
    seed: int = 0,
    config: dict[str, Any] | None = None,
    scenario: str = "one_axis",
    use_rate_measurement: bool = True,
    integrator: str = "rk4",
) -> RunArchive:
    """Simulate a single rotational axis (eq:plant) controlled by a PID instance.

    All quantities are in SI units (rad, rad/s, N*m or rad/s^2 for unit inertia, s).
    Controller output is zero-order held across each physics step.
    """
    if integrator not in ("rk4", "euler"):
        raise ValueError(f"Unsupported integrator: {integrator}")
    step_fn = rk4_step if integrator == "rk4" else euler_step

    pid.reset()
    n_steps = round(t_end / dt)
    t_arr = np.arange(n_steps + 1, dtype=np.float64) * dt

    theta_arr = np.zeros(n_steps + 1, dtype=np.float64)
    omega_arr = np.zeros(n_steps + 1, dtype=np.float64)
    ref_arr = np.zeros(n_steps + 1, dtype=np.float64)
    dist_arr = np.zeros(n_steps + 1, dtype=np.float64)
    u_arr = np.zeros(n_steps + 1, dtype=np.float64)
    u_raw_arr = np.zeros(n_steps + 1, dtype=np.float64)
    p_arr = np.zeros(n_steps + 1, dtype=np.float64)
    i_arr = np.zeros(n_steps + 1, dtype=np.float64)
    d_arr = np.zeros(n_steps + 1, dtype=np.float64)
    ff_arr = np.zeros(n_steps + 1, dtype=np.float64)
    sat_arr = np.zeros(n_steps + 1, dtype=np.bool_)

    state = np.array([theta0, omega0], dtype=np.float64)

    for k in range(n_steps + 1):
        t = float(t_arr[k])
        ref = float(ref_fn(t))
        dist = float(dist_fn(t)) if dist_fn is not None else 0.0

        # Controller receives only measured angle (and optionally rate) + reference
        meas_theta = float(state[0])
        meas_omega = float(state[1]) if use_rate_measurement else None
        out = pid.step(ref, meas_theta, dt, meas_dot=meas_omega)

        theta_arr[k] = state[0]
        omega_arr[k] = state[1]
        ref_arr[k] = ref
        dist_arr[k] = dist
        u_arr[k] = out.u
        u_raw_arr[k] = out.u_raw
        p_arr[k] = out.p
        i_arr[k] = out.i
        d_arr[k] = out.d
        ff_arr[k] = out.ff
        sat_arr[k] = out.saturated

        if k < n_steps:
            u_hold = out.u
            d_hold = dist
            state = step_fn(
                lambda x, u=u_hold, d=d_hold: one_axis_rhs(x, u, d, inertia, damping),
                state,
                dt,
            )

    metadata: dict[str, Any] = {
        "scenario": scenario,
        "seed": int(seed),
        "git_revision": get_git_revision(),
        "integrator": integrator,
        "dt": float(dt),
        "t_end": float(t_end),
        "inertia": float(inertia),
        "damping": float(damping),
        "pid": {
            "kp": pid.config.kp,
            "ki": pid.config.ki,
            "kd": pid.config.kd,
            "kf": pid.config.kf,
            "beta": pid.config.beta,
            "d_cutoff_hz": pid.config.d_cutoff_hz,
            "u_min": pid.config.u_min,
            "u_max": pid.config.u_max,
            "kb": pid.config.kb,
            "anti_windup": pid.config.anti_windup,
        },
        "config": config if config is not None else {},
    }

    series = {
        "t": t_arr,
        "theta": theta_arr,
        "omega": omega_arr,
        "ref": ref_arr,
        "disturbance": dist_arr,
        "u": u_arr,
        "u_raw": u_raw_arr,
        "p": p_arr,
        "i": i_arr,
        "d": d_arr,
        "ff": ff_arr,
        "saturated": sat_arr,
    }
    return RunArchive(metadata=metadata, series=series)
