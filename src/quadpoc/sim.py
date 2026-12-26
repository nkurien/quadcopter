"""Numerical integrators, reproducible run archiving, and one-axis / 6-DOF simulators.

Core simulator module: depends only on the Python standard library and NumPy.
References:
- Single-axis rotational plant: ch07_control.tex (eq:plant)
- Multi-rate scheduler, ring-buffer latency, RK4, archive format: ch11_simulation.tex (lst:loop)
- Acceptance scenarios S1, S2: ch12_validation.tex (tab:scenarios)
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import dataclasses
from dataclasses import dataclass
import functools
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from quadpoc.attitude import euler_to_quat
from quadpoc.controllers import (
    PID,
    AntiWindupMode,
    AttitudeRateController,
    CascadedController,
    PIDConfig,
    SingleLoopPDController,
)
from quadpoc.dynamics import IntegrationMethod, RigidBodyState, f, rk4_step, step_rigid_body
from quadpoc.estimator import (
    ComplementaryEstimator,
    ComplementaryKFEstimator,
    Estimator,
    MahonyEstimator,
    PerfectEstimator,
    StateEstimate,
)
from quadpoc.mixer import MixerOutput, mix
from quadpoc.motor import MotorBank
from quadpoc.params import Params, ceil_ticks
from quadpoc.sensors import SensorSuite

__all__ = [
    "DelayBuffer",
    "RunArchive",
    "euler_step",
    "get_git_revision",
    "load_archive",
    "one_axis_rhs",
    "rk4_step",
    "run_attitude_sim",
    "run_one_axis",
    "run_rate_sim",
    "run_scenario_s1",
    "run_scenario_s2",
    "run_scenario_s3",
    "run_scenario_s4",
    "run_scenario_s5",
    "run_scenario_s6",
    "run_scenario_s8",
    "run_sim",
    "save_archive",
]


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _is_quadpoc_repo(root: Path) -> bool:
    return (
        (root / ".git").exists()
        and (root / "pyproject.toml").is_file()
        and (root / "src" / "quadpoc" / "__init__.py").is_file()
    )


def _package_version_tag() -> str:
    try:
        return f"pkg-{importlib.metadata.version('quadpoc')}"
    except importlib.metadata.PackageNotFoundError:
        from quadpoc import __version__

        return f"pkg-{__version__}"


@functools.lru_cache(maxsize=1)
def get_git_revision() -> str:
    """Return short git commit hash for the quadpoc repo, or installed package version."""
    if not _is_quadpoc_repo(_REPO_ROOT):
        return _package_version_tag()
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if not rev:
            return _package_version_tag()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{rev}-dirty" if status else rev
    except Exception:
        return _package_version_tag()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _validate_sim_args(t_end: float, dt: float, latency_s: float = 0.0) -> None:
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    if not math.isfinite(t_end) or t_end < 0.0:
        raise ValueError(f"t_end must be finite and >= 0, got {t_end}")
    if not math.isfinite(latency_s) or latency_s < 0.0:
        raise ValueError(f"latency_s must be finite and >= 0, got {latency_s}")


def _sensor_metadata(sensors: SensorSuite | None) -> dict[str, Any] | None:
    if sensors is None:
        return None
    sp = sensors.params.sensors
    return {
        "seed": int(sensors.seed),
        "gyro_bias_init": [float(x) for x in sensors.gyro_bias_init],
        "accel_bias_init": [float(x) for x in sensors.accel_bias_init],
        "gyro_noise_density": float(sp.gyro_noise_density),
        "gyro_bias_walk": float(sp.gyro_bias_walk),
        "accel_noise_density": float(sp.accel_noise_density),
        "pos_noise_std": float(sp.pos_noise_std),
        "vel_noise_std": float(sp.vel_noise_std),
        "yaw_noise_std": float(sp.yaw_noise_std),
        "sensor_latency_s": float(sensors.sensor_latency_s),
        "include_yaw_ref": bool(sensors.include_yaw_ref),
    }


def _controller_metadata(ctrl: AttitudeRateController | CascadedController) -> dict[str, Any]:
    inner = ctrl.inner if isinstance(ctrl, CascadedController) else ctrl
    meta: dict[str, Any] = {
        "type": type(ctrl).__name__,
        "anti_windup": inner.anti_windup,
        "enable_rate_integrator": bool(inner.enable_rate_integrator),
        "enable_rate_d": bool(inner.enable_rate_d),
        "enable_d_filter": bool(inner.enable_d_filter),
    }
    if isinstance(ctrl, CascadedController):
        meta["max_tilt_rad"] = float(ctrl.max_tilt_rad)
    return meta


@dataclass
class RunArchive:
    """Self-contained simulation log containing metadata and time series."""

    metadata: dict[str, Any]
    series: dict[str, np.ndarray]


def save_archive(archive: RunArchive, path: Path | str) -> Path:
    """Save metadata (config, seed, git revision) and time series into one .npz archive."""
    if "__metadata__" in archive.series:
        raise ValueError("series cannot contain reserved key '__metadata__'")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = dict(archive.series)
    payload["__metadata__"] = np.array(
        json.dumps(archive.metadata, default=_json_default), dtype=np.str_
    )
    np.savez_compressed(out_path, **payload)
    return out_path


def load_archive(path: Path | str) -> RunArchive:
    """Load a RunArchive previously written by save_archive."""
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        metadata = json.loads(str(data["__metadata__"].item()))
        series = {k: data[k].copy() for k in data.files if k != "__metadata__"}
    return RunArchive(metadata=metadata, series=series)


class DelayBuffer:
    """Fixed-depth ring buffer modelling pure loop latency (ch11_simulation.tex)."""

    def __init__(self, depth: int, initial_value: np.ndarray) -> None:
        if depth < 0:
            raise ValueError(f"depth must be non-negative, got {depth}")
        self.depth = depth
        init = np.asarray(initial_value, dtype=np.float64).copy()
        self._buf: deque[np.ndarray] = deque(init.copy() for _ in range(depth))

    def push_pop(self, value: np.ndarray) -> np.ndarray:
        """Insert newest value and return the value delayed by ``depth`` ticks."""
        arr = np.asarray(value, dtype=np.float64).copy()
        if self.depth == 0:
            return arr
        oldest = self._buf.popleft()
        self._buf.append(arr)
        return oldest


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
    _validate_sim_args(t_end, dt)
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


def run_attitude_sim(
    params: Params,
    *,
    q_ref_fn: Callable[[float], np.ndarray],
    t_end: float,
    thrust_fn: Callable[[float, StateEstimate], float] | None = None,
    initial_state: RigidBodyState | None = None,
    sensors: SensorSuite | None = None,
    estimator: Estimator | None = None,
    controller: AttitudeRateController | None = None,
    latency_s: float | None = None,
    desaturate: bool = True,
    integrator: IntegrationMethod = "rk4",
    f_ext_fn: Callable[[float], np.ndarray] | None = None,
    seed: int | None = None,
    scenario: str = "attitude",
) -> RunArchive:
    """Multi-rate 6-DOF closed-loop simulation for rate and attitude control (lst:loop).

    Schedule (integer multiples of base tick dt = 0.5 ms):
    - Physics RK4 + MotorBank: every tick (2 kHz)
    - Sensors + estimator + rate loop + mixer: every ``imu_ticks`` (1 kHz)
    - Attitude loop: every ``attitude_ticks`` (500 Hz)
    - External position measurement: every ``position_ticks`` (100 Hz)

    The controller sees only ``StateEstimate`` and references, never ``RigidBodyState``.
    """
    rates = params.rates
    dt = rates.dt
    delay_s = rates.latency_s if latency_s is None else float(latency_s)
    _validate_sim_args(t_end, dt, delay_s)
    n_steps = round(t_end / dt)
    delay_ticks = ceil_ticks(delay_s, dt)

    state = RigidBodyState.hover() if initial_state is None else initial_state
    est_mod: Estimator = PerfectEstimator() if estimator is None else estimator
    if sensors is None:
        effective_seed = 0 if seed is None else int(seed)
        if not isinstance(est_mod, PerfectEstimator):
            sensors = SensorSuite(params, seed=effective_seed)
            sensors.reset()
    else:
        if seed is not None:
            sensors.reset(seed=seed)
        else:
            sensors.reset()
        effective_seed = int(sensors.seed)
    ctrl = AttitudeRateController(params) if controller is None else controller
    motors = MotorBank(params)

    est_mod.reset(state)
    ctrl.reset()

    hover_omega = np.full(4, params.vehicle.omega_hover, dtype=np.float64)
    cmd_delay = DelayBuffer(delay_ticks, hover_omega)

    t_arr = np.arange(n_steps + 1, dtype=np.float64) * dt
    p_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    v_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    q_arr = np.zeros((n_steps + 1, 4), dtype=np.float64)
    omega_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)

    p_hat_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    v_hat_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    q_hat_arr = np.zeros((n_steps + 1, 4), dtype=np.float64)
    omega_hat_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)

    q_ref_arr = np.zeros((n_steps + 1, 4), dtype=np.float64)
    omega_ref_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    t_cmd_arr = np.zeros(n_steps + 1, dtype=np.float64)
    tau_cmd_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    omega_cmd_arr = np.zeros((n_steps + 1, 4), dtype=np.float64)
    omega_motor_arr = np.zeros((n_steps + 1, 4), dtype=np.float64)
    sat_arr = np.zeros(n_steps + 1, dtype=np.bool_)

    T_actual, tau_actual = motors.wrench()
    est = StateEstimate(
        p=state.p.copy(),
        v=state.v.copy(),
        q=state.q.copy(),
        omega=state.omega.copy(),
    )
    q_ref = np.asarray(q_ref_fn(0.0), dtype=np.float64)
    t_cmd = params.vehicle.hover_thrust
    tau_cmd = np.zeros(3, dtype=np.float64)
    omega_cmd = hover_omega.copy()
    last_valid_mix: MixerOutput | None = None
    saturated = False

    for k in range(n_steps + 1):
        t = float(t_arr[k])
        q_ref = np.asarray(q_ref_fn(t), dtype=np.float64)
        f_ext = None if f_ext_fn is None else np.asarray(f_ext_fn(t), dtype=np.float64)

        if k % rates.imu_ticks == 0:
            if isinstance(est_mod, PerfectEstimator):
                est = est_mod.update(state, rates.dt_imu)
            else:
                assert sensors is not None
                v_dot = f(state, T_actual, tau_actual, params, f_ext=f_ext)[3:6]
                meas = sensors.sample(
                    state,
                    v_dot,
                    rates.dt_imu,
                    t=t,
                    include_pos=(k % rates.position_ticks == 0),
                )
                est = est_mod.update(meas, rates.dt_imu)

            if k % rates.attitude_ticks == 0:
                ctrl.update_attitude(est, q_ref, rates.dt_attitude)
            t_cmd = params.vehicle.hover_thrust if thrust_fn is None else float(thrust_fn(t, est))
            tau_cmd = ctrl.update_rate(est, rates.dt_imu)
            mix_out = mix(
                t_cmd,
                tau_cmd,
                params,
                desaturate=desaturate,
                last_valid=last_valid_mix,
            )
            if mix_out.valid:
                last_valid_mix = mix_out
            omega_cmd = mix_out.omega_cmd
            saturated = mix_out.saturated
            ctrl.notify_saturation(saturated, tau_applied=mix_out.tau_achieved)

        p_arr[k] = state.p
        v_arr[k] = state.v
        q_arr[k] = state.q
        omega_arr[k] = state.omega

        p_hat_arr[k] = est.p
        v_hat_arr[k] = est.v
        q_hat_arr[k] = est.q
        omega_hat_arr[k] = est.omega

        q_ref_arr[k] = q_ref
        omega_ref_arr[k] = ctrl.omega_ref
        t_cmd_arr[k] = t_cmd
        tau_cmd_arr[k] = tau_cmd
        omega_cmd_arr[k] = omega_cmd
        omega_motor_arr[k] = motors.omega
        sat_arr[k] = saturated

        if k < n_steps:
            omega_delayed = cmd_delay.push_pop(omega_cmd)
            T_actual, tau_actual = motors.step(omega_delayed, dt)
            state = step_rigid_body(
                state,
                T_actual,
                tau_actual,
                dt,
                params,
                method=integrator,
                f_ext=f_ext,
            )

    metadata: dict[str, Any] = {
        "scenario": scenario,
        "seed": effective_seed,
        "git_revision": get_git_revision(),
        "integrator": integrator,
        "estimator": type(est_mod).__name__,
        "controller": _controller_metadata(ctrl),
        "sensors": _sensor_metadata(sensors),
        "dt": float(dt),
        "t_end": float(t_end),
        "latency_s": float(delay_s),
        "desaturate": bool(desaturate),
        "config": params.to_dict(),
    }
    series = {
        "t": t_arr,
        "p": p_arr,
        "v": v_arr,
        "q": q_arr,
        "omega": omega_arr,
        "p_hat": p_hat_arr,
        "v_hat": v_hat_arr,
        "q_hat": q_hat_arr,
        "omega_hat": omega_hat_arr,
        "q_ref": q_ref_arr,
        "omega_ref": omega_ref_arr,
        "T_cmd": t_cmd_arr,
        "tau_cmd": tau_cmd_arr,
        "omega_cmd": omega_cmd_arr,
        "omega_motor": omega_motor_arr,
        "saturated": sat_arr,
    }
    return RunArchive(metadata=metadata, series=series)


def run_scenario_s1(params: Params, *, t_end: float = 5.0, seed: int = 0) -> RunArchive:
    """Scenario S1: hover with Perfect estimator (tab:scenarios, pos err < 1 mm after 5 s)."""
    q_level = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return run_attitude_sim(
        params,
        q_ref_fn=lambda _t: q_level,
        t_end=t_end,
        initial_state=RigidBodyState.hover(p=(0.0, 0.0, 1.0)),
        seed=seed,
        scenario="S1_hover_perfect",
    )


def run_scenario_s2(
    params: Params,
    *,
    step_deg: float = 10.0,
    step_time: float = 0.0,
    t_end: float = 1.5,
    latency_s: float | None = None,
    seed: int = 0,
) -> RunArchive:
    """Scenario S2: 10 deg roll step with Perfect estimator (tab:scenarios, ch09_tuning.tex)."""
    q_level = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q_roll = euler_to_quat(math.radians(step_deg), 0.0, 0.0)

    def q_ref_fn(t: float) -> np.ndarray:
        return q_roll if t >= step_time else q_level

    return run_attitude_sim(
        params,
        q_ref_fn=q_ref_fn,
        t_end=t_end,
        initial_state=RigidBodyState.hover(p=(0.0, 0.0, 1.0)),
        latency_s=latency_s,
        seed=seed,
        scenario="S2_roll_step_perfect",
    )


def run_scenario_s5(
    params: Params,
    *,
    estimator_kind: str = "mahony",
    gyro_bias_deg_s: tuple[float, float, float] = (1.5, -1.0, 0.5),
    t_end: float = 10.0,
    seed: int = 0,
) -> RunArchive:
    """Scenario S5: hover with noisy, biased IMU and estimator (tab:scenarios)."""
    q_level = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    bias_rad_s = tuple(math.radians(b) for b in gyro_bias_deg_s)
    sensors = SensorSuite(params, seed=seed, gyro_bias_init=bias_rad_s)

    if estimator_kind == "mahony":
        est: Estimator = MahonyEstimator(params)
    elif estimator_kind == "kf":
        est = ComplementaryKFEstimator(params)
    elif estimator_kind == "complementary":
        est = ComplementaryEstimator(params)
    else:
        raise ValueError(f"Unsupported estimator_kind: {estimator_kind}")

    arch = run_attitude_sim(
        params,
        q_ref_fn=lambda _t: q_level,
        t_end=t_end,
        initial_state=RigidBodyState.hover(p=(0.0, 0.0, 1.0)),
        sensors=sensors,
        estimator=est,
        seed=seed,
        scenario=f"S5_hover_noisy_{estimator_kind}",
    )
    arch.metadata["scenario_params"] = {
        "estimator_kind": estimator_kind,
        "gyro_bias_deg_s": [float(b) for b in gyro_bias_deg_s],
    }
    return arch


def run_rate_sim(
    params: Params,
    *,
    omega_ref_fn: Callable[[float], np.ndarray],
    t_end: float,
    kw: tuple[float, float, float] | None = None,
    ki: tuple[float, float, float] = (0.0, 0.0, 0.0),
    kd: tuple[float, float, float] = (0.0, 0.0, 0.0),
    d_cutoff_hz: float | None = None,
    latency_s: float | None = None,
    sensors: SensorSuite | None = None,
    desaturate: bool = True,
    seed: int | None = None,
    scenario: str = "rate_loop",
) -> RunArchive:
    """Inner-rate-loop-only 6-DOF simulation for S7 latency and D-filter tests."""
    rates = params.rates
    dt = rates.dt
    delay_s = rates.latency_s if latency_s is None else float(latency_s)
    _validate_sim_args(t_end, dt, delay_s)
    n_steps = round(t_end / dt)
    delay_ticks = ceil_ticks(delay_s, dt)

    kp_vals = params.gains.rate.kp if kw is None else kw
    rate_pids = [
        PID(
            PIDConfig(
                kp=float(kp_vals[i]),
                ki=float(ki[i]),
                kd=float(kd[i]),
                d_cutoff_hz=d_cutoff_hz if kd[i] > 0.0 else None,
                kb=params.gains.rate.kb[i],
                anti_windup="backcalc",
            )
        )
        for i in range(3)
    ]

    state = RigidBodyState.hover(p=(0.0, 0.0, 1.0))
    motors = MotorBank(params)
    if sensors is not None:
        if seed is not None:
            sensors.reset(seed=seed)
        else:
            sensors.reset()
        effective_seed = int(sensors.seed)
    else:
        effective_seed = 0 if seed is None else int(seed)

    hover_omega = np.full(4, params.vehicle.omega_hover, dtype=np.float64)
    cmd_delay = DelayBuffer(delay_ticks, hover_omega)

    t_arr = np.arange(n_steps + 1, dtype=np.float64) * dt
    omega_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    omega_ref_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    tau_cmd_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    omega_cmd_arr = np.zeros((n_steps + 1, 4), dtype=np.float64)
    sat_arr = np.zeros(n_steps + 1, dtype=np.bool_)

    T_actual, tau_actual = motors.wrench()
    tau_cmd = np.zeros(3, dtype=np.float64)
    omega_cmd = hover_omega.copy()
    last_valid_mix: MixerOutput | None = None
    saturated = False

    for k in range(n_steps + 1):
        t = float(t_arr[k])
        w_ref = np.asarray(omega_ref_fn(t), dtype=np.float64)

        if k % rates.imu_ticks == 0:
            if sensors is None:
                w_meas = state.omega
            else:
                v_dot = f(state, T_actual, tau_actual, params)[3:6]
                w_meas = sensors.sample(state, v_dot, rates.dt_imu, t=t).gyro
            tau_cmd = np.array(
                [
                    rate_pids[i].step(float(w_ref[i]), float(w_meas[i]), rates.dt_imu).u
                    for i in range(3)
                ],
                dtype=np.float64,
            )
            mix_out = mix(
                params.vehicle.hover_thrust,
                tau_cmd,
                params,
                desaturate=desaturate,
                last_valid=last_valid_mix,
            )
            if mix_out.valid:
                last_valid_mix = mix_out
            omega_cmd = mix_out.omega_cmd
            saturated = mix_out.saturated
            if saturated:
                for i in range(3):
                    rate_pids[i].notify_saturation(True, u_applied=float(mix_out.tau_achieved[i]))

        omega_arr[k] = state.omega
        omega_ref_arr[k] = w_ref
        tau_cmd_arr[k] = tau_cmd
        omega_cmd_arr[k] = omega_cmd
        sat_arr[k] = saturated

        if k < n_steps:
            omega_delayed = cmd_delay.push_pop(omega_cmd)
            T_actual, tau_actual = motors.step(omega_delayed, dt)
            state = step_rigid_body(state, T_actual, tau_actual, dt, params)

    metadata: dict[str, Any] = {
        "scenario": scenario,
        "seed": effective_seed,
        "git_revision": get_git_revision(),
        "sensors": _sensor_metadata(sensors),
        "rate_controller": {
            "kp": [float(x) for x in kp_vals],
            "ki": [float(x) for x in ki],
            "kd": [float(x) for x in kd],
            "d_cutoff_hz": d_cutoff_hz,
        },
        "desaturate": bool(desaturate),
        "dt": float(dt),
        "t_end": float(t_end),
        "latency_s": float(delay_s),
        "config": params.to_dict(),
    }
    return RunArchive(
        metadata=metadata,
        series={
            "t": t_arr,
            "omega": omega_arr,
            "omega_ref": omega_ref_arr,
            "tau_cmd": tau_cmd_arr,
            "omega_cmd": omega_cmd_arr,
            "saturated": sat_arr,
        },
    )


def run_scenario_s6(
    params: Params,
    *,
    anti_windup: AntiWindupMode = "backcalc",
    step_deg: float | None = None,
    thrust_fraction: float | None = None,
    desaturate: bool | None = None,
    t_end: float = 2.5,
    seed: int = 0,
) -> RunArchive:
    """Scenario S6: large 60 deg step causing motor saturation with/without anti-windup."""
    s6_cfg = params.scenarios.s6
    step = s6_cfg.step_deg if step_deg is None else float(step_deg)
    frac = s6_cfg.thrust_fraction if thrust_fraction is None else float(thrust_fraction)
    desat = s6_cfg.desaturate if desaturate is None else bool(desaturate)

    q_target = euler_to_quat(math.radians(step), 0.0, 0.0)
    T_cmd = frac * 4.0 * params.vehicle.t_max_per_motor
    ctrl = AttitudeRateController(params, anti_windup=anti_windup)
    arch = run_attitude_sim(
        params,
        q_ref_fn=lambda _t: q_target,
        t_end=t_end,
        thrust_fn=lambda _t, _e: T_cmd,
        initial_state=RigidBodyState.hover(p=(0.0, 0.0, 1.0)),
        controller=ctrl,
        desaturate=desat,
        seed=seed,
        scenario=f"S6_saturated_step_{anti_windup}",
    )
    arch.metadata["scenario_params"] = {
        "step_deg": float(step),
        "thrust_fraction": float(frac),
        "T_cmd": float(T_cmd),
        "desaturate": bool(desat),
        "anti_windup": anti_windup,
    }
    return arch


def run_scenario_s8(
    params: Params,
    *,
    tau_m: float,
    kp: float,
    kd: float,
    yaw_kp: float = 0.1,
    yaw_kd: float = 0.05,
    step_deg: float = 5.0,
    t_end: float = 2.5,
    seed: int = 0,
) -> RunArchive:
    """Scenario S8: single-loop PD attitude control on 6-DOF plant with motor lag (eq:KpKd)."""
    veh = dataclasses.replace(params.vehicle, tau_m=float(tau_m))
    p_mod = dataclasses.replace(params, vehicle=veh)
    rates = p_mod.rates
    dt = rates.dt
    _validate_sim_args(t_end, dt)
    n_steps = round(t_end / dt)

    ctrl = SingleLoopPDController(
        kp=(float(kp), float(kp), float(yaw_kp)),
        kd=(float(kd), float(kd), float(yaw_kd)),
    )
    est_mod = PerfectEstimator()
    state = RigidBodyState.hover(p=(0.0, 0.0, 1.0))
    motors = MotorBank(p_mod)
    est_mod.reset(state)

    q_ref = euler_to_quat(math.radians(step_deg), 0.0, 0.0)
    t_arr = np.arange(n_steps + 1, dtype=np.float64) * dt
    q_arr = np.zeros((n_steps + 1, 4), dtype=np.float64)
    omega_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    omega_cmd = np.full(4, p_mod.vehicle.omega_hover, dtype=np.float64)

    for k in range(n_steps + 1):
        if k % rates.imu_ticks == 0:
            est = est_mod.update(state, rates.dt_imu)
            tau_cmd = ctrl.update(est, q_ref, rates.dt_imu)
            omega_cmd = mix(p_mod.vehicle.hover_thrust, tau_cmd, p_mod).omega_cmd

        q_arr[k] = state.q
        omega_arr[k] = state.omega

        if k < n_steps:
            T_actual, tau_actual = motors.step(omega_cmd, dt)
            state = step_rigid_body(state, T_actual, tau_actual, dt, p_mod)

    metadata: dict[str, Any] = {
        "scenario": "S8_motor_lag_pd_boundary",
        "seed": int(seed),
        "git_revision": get_git_revision(),
        "tau_m": float(tau_m),
        "kp": float(kp),
        "kd": float(kd),
        "yaw_kp": float(yaw_kp),
        "yaw_kd": float(yaw_kd),
        "step_deg": float(step_deg),
        "latency_s": 0.0,
        "dt": float(dt),
        "t_end": float(t_end),
        "config": p_mod.to_dict(),
    }
    return RunArchive(
        metadata=metadata,
        series={"t": t_arr, "q": q_arr, "omega": omega_arr},
    )


def run_sim(
    params: Params,
    *,
    p_ref_fn: Callable[[float], np.ndarray],
    t_end: float,
    yaw_ref_fn: Callable[[float], float] | None = None,
    initial_state: RigidBodyState | None = None,
    sensors: SensorSuite | None = None,
    estimator: Estimator | None = None,
    controller: CascadedController | None = None,
    latency_s: float | None = None,
    desaturate: bool = True,
    integrator: IntegrationMethod = "rk4",
    f_ext_fn: Callable[[float], np.ndarray] | None = None,
    seed: int | None = None,
    scenario: str = "full_6dof",
) -> RunArchive:
    """Full 4-layer cascaded 6-DOF closed-loop simulator (ch11_simulation.tex, lst:loop).

    Schedule (integer multiples of base tick dt = 0.5 ms):
    - Physics RK4 + MotorBank: 2 kHz (every tick)
    - Sensors + estimator + rate loop + mixer: 1 kHz (every ``imu_ticks``)
    - Attitude loop: 500 Hz (every ``attitude_ticks``)
    - Position sensor + position & velocity loops: 100 Hz (every ``position_ticks``)
    """
    rates = params.rates
    dt = rates.dt
    delay_s = rates.latency_s if latency_s is None else float(latency_s)
    _validate_sim_args(t_end, dt, delay_s)
    n_steps = round(t_end / dt)
    delay_ticks = ceil_ticks(delay_s, dt)

    state = RigidBodyState.hover() if initial_state is None else initial_state
    est_mod: Estimator = PerfectEstimator() if estimator is None else estimator
    if sensors is None:
        effective_seed = 0 if seed is None else int(seed)
        if not isinstance(est_mod, PerfectEstimator):
            sensors = SensorSuite(params, seed=effective_seed)
            sensors.reset()
    else:
        if seed is not None:
            sensors.reset(seed=seed)
        else:
            sensors.reset()
        effective_seed = int(sensors.seed)
    ctrl = CascadedController(params) if controller is None else controller
    motors = MotorBank(params)

    est_mod.reset(state)
    ctrl.reset()

    hover_omega = np.full(4, params.vehicle.omega_hover, dtype=np.float64)
    cmd_delay = DelayBuffer(delay_ticks, hover_omega)

    t_arr = np.arange(n_steps + 1, dtype=np.float64) * dt
    p_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    v_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    q_arr = np.zeros((n_steps + 1, 4), dtype=np.float64)
    omega_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)

    p_hat_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    v_hat_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    q_hat_arr = np.zeros((n_steps + 1, 4), dtype=np.float64)
    omega_hat_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)

    p_ref_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    v_ref_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    q_ref_arr = np.zeros((n_steps + 1, 4), dtype=np.float64)
    omega_ref_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    t_cmd_arr = np.zeros(n_steps + 1, dtype=np.float64)
    tau_cmd_arr = np.zeros((n_steps + 1, 3), dtype=np.float64)
    omega_cmd_arr = np.zeros((n_steps + 1, 4), dtype=np.float64)
    omega_motor_arr = np.zeros((n_steps + 1, 4), dtype=np.float64)
    sat_arr = np.zeros(n_steps + 1, dtype=np.bool_)

    T_actual, tau_actual = motors.wrench()
    est = StateEstimate(
        p=state.p.copy(),
        v=state.v.copy(),
        q=state.q.copy(),
        omega=state.omega.copy(),
    )
    tau_cmd = np.zeros(3, dtype=np.float64)
    omega_cmd = hover_omega.copy()
    last_valid_mix: MixerOutput | None = None
    saturated = False

    for k in range(n_steps + 1):
        t = float(t_arr[k])
        p_ref = np.asarray(p_ref_fn(t), dtype=np.float64)
        yaw_ref = 0.0 if yaw_ref_fn is None else float(yaw_ref_fn(t))
        f_ext = None if f_ext_fn is None else np.asarray(f_ext_fn(t), dtype=np.float64)

        if k % rates.imu_ticks == 0:
            if isinstance(est_mod, PerfectEstimator):
                est = est_mod.update(state, rates.dt_imu)
            else:
                assert sensors is not None
                v_dot = f(state, T_actual, tau_actual, params, f_ext=f_ext)[3:6]
                meas = sensors.sample(
                    state,
                    v_dot,
                    rates.dt_imu,
                    t=t,
                    include_pos=(k % rates.position_ticks == 0),
                )
                est = est_mod.update(meas, rates.dt_imu)

            if k % rates.position_ticks == 0:
                ctrl.update_position(est, p_ref, yaw_ref, rates.dt_position)
            if k % rates.attitude_ticks == 0:
                ctrl.update_attitude(est, rates.dt_attitude)
            tau_cmd = ctrl.update_rate(est, rates.dt_imu)
            mix_out = mix(
                ctrl.t_cmd,
                tau_cmd,
                params,
                desaturate=desaturate,
                last_valid=last_valid_mix,
            )
            if mix_out.valid:
                last_valid_mix = mix_out
            omega_cmd = mix_out.omega_cmd
            saturated = mix_out.saturated
            ctrl.notify_saturation(saturated, tau_applied=mix_out.tau_achieved)

        p_arr[k] = state.p
        v_arr[k] = state.v
        q_arr[k] = state.q
        omega_arr[k] = state.omega

        p_hat_arr[k] = est.p
        v_hat_arr[k] = est.v
        q_hat_arr[k] = est.q
        omega_hat_arr[k] = est.omega

        p_ref_arr[k] = p_ref
        v_ref_arr[k] = ctrl.v_ref
        q_ref_arr[k] = ctrl.q_ref
        omega_ref_arr[k] = ctrl.omega_ref
        t_cmd_arr[k] = ctrl.t_cmd
        tau_cmd_arr[k] = tau_cmd
        omega_cmd_arr[k] = omega_cmd
        omega_motor_arr[k] = motors.omega
        sat_arr[k] = saturated

        if k < n_steps:
            omega_delayed = cmd_delay.push_pop(omega_cmd)
            T_actual, tau_actual = motors.step(omega_delayed, dt)
            state = step_rigid_body(
                state,
                T_actual,
                tau_actual,
                dt,
                params,
                method=integrator,
                f_ext=f_ext,
            )

    metadata: dict[str, Any] = {
        "scenario": scenario,
        "seed": effective_seed,
        "git_revision": get_git_revision(),
        "integrator": integrator,
        "estimator": type(est_mod).__name__,
        "controller": _controller_metadata(ctrl),
        "sensors": _sensor_metadata(sensors),
        "dt": float(dt),
        "t_end": float(t_end),
        "latency_s": float(delay_s),
        "desaturate": bool(desaturate),
        "config": params.to_dict(),
    }
    return RunArchive(
        metadata=metadata,
        series={
            "t": t_arr,
            "p": p_arr,
            "v": v_arr,
            "q": q_arr,
            "omega": omega_arr,
            "p_hat": p_hat_arr,
            "v_hat": v_hat_arr,
            "q_hat": q_hat_arr,
            "omega_hat": omega_hat_arr,
            "p_ref": p_ref_arr,
            "v_ref": v_ref_arr,
            "q_ref": q_ref_arr,
            "omega_ref": omega_ref_arr,
            "T_cmd": t_cmd_arr,
            "tau_cmd": tau_cmd_arr,
            "omega_cmd": omega_cmd_arr,
            "omega_motor": omega_motor_arr,
            "saturated": sat_arr,
        },
    )


def run_scenario_s3(
    params: Params,
    *,
    step_m: tuple[float, float, float] = (1.0, 0.0, 0.0),
    t_end: float = 12.0,
    seed: int = 0,
) -> RunArchive:
    """Scenario S3: 1 m position step with Perfect estimator (tab:scenarios)."""
    p0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    p_target = p0 + np.asarray(step_m, dtype=np.float64)
    return run_sim(
        params,
        p_ref_fn=lambda _t: p_target,
        t_end=t_end,
        initial_state=RigidBodyState.hover(p=p0),
        seed=seed,
        scenario="S3_position_step",
    )


def run_scenario_s4(
    params: Params,
    *,
    gust_fraction: float = 0.10,
    gust_time: float = 5.0,
    t_end: float = 26.0,
    seed: int = 0,
) -> RunArchive:
    """Scenario S4: constant lateral force of 10% weight from t = 5 s (tab:scenarios)."""
    p0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    f_lat = float(gust_fraction) * params.vehicle.hover_thrust
    f_gust = np.array([0.0, f_lat, 0.0], dtype=np.float64)
    f_zero = np.zeros(3, dtype=np.float64)

    def f_ext_fn(t: float) -> np.ndarray:
        return f_gust if t >= gust_time else f_zero

    return run_sim(
        params,
        p_ref_fn=lambda _t: p0,
        t_end=t_end,
        initial_state=RigidBodyState.hover(p=p0),
        f_ext_fn=f_ext_fn,
        seed=seed,
        scenario="S4_lateral_gust",
    )
