"""Golden-trace and embedded parameter exporter for Milestone M7 (Rust & C++ ports).

Generates deterministic CSV golden traces recording exact per-tick controller/estimator
inputs and outputs from the Python f64 reference implementation (ch12_validation.tex),
plus static parameter headers/modules directly from ``configs/vehicle.yaml``.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from quadpoc.attitude import euler_to_quat
from quadpoc.controllers import AttitudeRateController, CascadedController
from quadpoc.dynamics import RigidBodyState, f, step_rigid_body
from quadpoc.estimator import MahonyEstimator, PerfectEstimator, StateEstimate
from quadpoc.mixer import mix
from quadpoc.motor import MotorBank
from quadpoc.params import Params, load_params
from quadpoc.sensors import SensorSuite
from quadpoc.sim import DelayBuffer

DEFAULT_GOLDEN_DIR = Path(__file__).resolve().parents[2] / "golden_traces"


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _fmt(val: float) -> str:
    return f"{float(val):.9g}"


def export_attitude_trace(
    params: Params,
    out_path: Path,
    *,
    step_deg: float,
    t_end: float,
    thrust_override: float | None = None,
    desaturate: bool = True,
    anti_windup: str = "backcalc",
) -> Path:
    """Export per-1kHz-tick inputs/outputs for AttitudeRateController + mixer."""
    rates = params.rates
    dt = rates.dt
    n_steps = round(t_end / dt)
    delay_ticks = math.ceil(rates.latency_s / dt) if rates.latency_s > 0.0 else 0

    state = RigidBodyState.hover(p=(0.0, 0.0, 1.0))
    est_mod = PerfectEstimator()
    ctrl = AttitudeRateController(params, anti_windup=anti_windup)  # type: ignore[arg-type]
    motors = MotorBank(params)
    est_mod.reset(state)
    ctrl.reset()

    hover_omega = np.full(4, params.vehicle.omega_hover, dtype=np.float64)
    cmd_delay = DelayBuffer(delay_ticks, hover_omega)
    q_ref = euler_to_quat(math.radians(step_deg), 0.0, 0.0)
    t_cmd = params.vehicle.hover_thrust if thrust_override is None else float(thrust_override)
    omega_cmd = hover_omega.copy()

    header = [
        "tick",
        "t",
        "run_att",
        "q_w",
        "q_x",
        "q_y",
        "q_z",
        "wx",
        "wy",
        "wz",
        "qref_w",
        "qref_x",
        "qref_y",
        "qref_z",
        "T_cmd",
        "wref_x",
        "wref_y",
        "wref_z",
        "tau_x",
        "tau_y",
        "tau_z",
        "wcmd_0",
        "wcmd_1",
        "wcmd_2",
        "wcmd_3",
        "saturated",
    ]
    rows: list[list[object]] = []

    for k in range(n_steps + 1):
        t = k * dt
        if k % rates.imu_ticks == 0:
            est = est_mod.update(state, rates.dt_imu)
            run_att = 1 if (k % rates.attitude_ticks == 0) else 0
            if run_att:
                ctrl.update_attitude(est, q_ref, rates.dt_attitude)
            tau_cmd = ctrl.update_rate(est, rates.dt_imu)
            mix_out = mix(t_cmd, tau_cmd, params, desaturate=desaturate)
            omega_cmd = mix_out.omega_cmd
            ctrl.notify_saturation(mix_out.saturated, tau_applied=mix_out.tau_achieved)

            rows.append(
                [
                    k // rates.imu_ticks,
                    _fmt(t),
                    run_att,
                    *(_fmt(x) for x in est.q),
                    *(_fmt(x) for x in est.omega),
                    *(_fmt(x) for x in q_ref),
                    _fmt(t_cmd),
                    *(_fmt(x) for x in ctrl.omega_ref),
                    *(_fmt(x) for x in tau_cmd),
                    *(_fmt(x) for x in omega_cmd),
                    1 if mix_out.saturated else 0,
                ]
            )

        if k < n_steps:
            omega_delayed = cmd_delay.push_pop(omega_cmd)
            T_act, tau_act = motors.step(omega_delayed, dt)
            state = step_rigid_body(state, T_act, tau_act, dt, params)

    return _write_csv(out_path, header, rows)


def export_cascade_trace(
    params: Params,
    out_path: Path,
    *,
    p_target: tuple[float, float, float],
    t_end: float,
    gust_fraction: float = 0.0,
    gust_time: float = 0.0,
) -> Path:
    """Export per-1kHz-tick inputs/outputs for full 4-layer CascadedController + mixer."""
    rates = params.rates
    dt = rates.dt
    n_steps = round(t_end / dt)
    delay_ticks = math.ceil(rates.latency_s / dt) if rates.latency_s > 0.0 else 0

    p0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    p_ref = np.asarray(p_target, dtype=np.float64)
    f_gust = np.array([0.0, gust_fraction * params.vehicle.hover_thrust, 0.0], dtype=np.float64)
    f_zero = np.zeros(3, dtype=np.float64)

    state = RigidBodyState.hover(p=p0)
    est_mod = PerfectEstimator()
    ctrl = CascadedController(params)
    motors = MotorBank(params)
    est_mod.reset(state)
    ctrl.reset()

    hover_omega = np.full(4, params.vehicle.omega_hover, dtype=np.float64)
    cmd_delay = DelayBuffer(delay_ticks, hover_omega)
    omega_cmd = hover_omega.copy()

    header = [
        "tick",
        "t",
        "run_pos",
        "run_att",
        "px",
        "py",
        "pz",
        "vx",
        "vy",
        "vz",
        "q_w",
        "q_x",
        "q_y",
        "q_z",
        "wx",
        "wy",
        "wz",
        "pref_x",
        "pref_y",
        "pref_z",
        "yaw_ref",
        "T_cmd",
        "qref_w",
        "qref_x",
        "qref_y",
        "qref_z",
        "wref_x",
        "wref_y",
        "wref_z",
        "tau_x",
        "tau_y",
        "tau_z",
        "wcmd_0",
        "wcmd_1",
        "wcmd_2",
        "wcmd_3",
        "saturated",
    ]
    rows: list[list[object]] = []

    for k in range(n_steps + 1):
        t = k * dt
        f_ext = f_gust if (gust_fraction != 0.0 and t >= gust_time) else f_zero
        if k % rates.imu_ticks == 0:
            est = est_mod.update(state, rates.dt_imu)
            run_pos = 1 if (k % rates.position_ticks == 0) else 0
            run_att = 1 if (k % rates.attitude_ticks == 0) else 0
            if run_pos:
                ctrl.update_position(est, p_ref, 0.0, rates.dt_position)
            if run_att:
                ctrl.update_attitude(est, rates.dt_attitude)
            tau_cmd = ctrl.update_rate(est, rates.dt_imu)
            mix_out = mix(ctrl.t_cmd, tau_cmd, params, desaturate=True)
            omega_cmd = mix_out.omega_cmd
            ctrl.notify_saturation(mix_out.saturated, tau_applied=mix_out.tau_achieved)

            rows.append(
                [
                    k // rates.imu_ticks,
                    _fmt(t),
                    run_pos,
                    run_att,
                    *(_fmt(x) for x in est.p),
                    *(_fmt(x) for x in est.v),
                    *(_fmt(x) for x in est.q),
                    *(_fmt(x) for x in est.omega),
                    *(_fmt(x) for x in p_ref),
                    _fmt(0.0),
                    _fmt(ctrl.t_cmd),
                    *(_fmt(x) for x in ctrl.q_ref),
                    *(_fmt(x) for x in ctrl.omega_ref),
                    *(_fmt(x) for x in tau_cmd),
                    *(_fmt(x) for x in omega_cmd),
                    1 if mix_out.saturated else 0,
                ]
            )

        if k < n_steps:
            omega_delayed = cmd_delay.push_pop(omega_cmd)
            T_act, tau_act = motors.step(omega_delayed, dt)
            state = step_rigid_body(state, T_act, tau_act, dt, params, f_ext=f_ext)

    return _write_csv(out_path, header, rows)


def export_mahony_hover_trace(
    params: Params,
    out_path: Path,
    *,
    t_end: float = 3.0,
    seed: int = 3,
) -> Path:
    """Export end-to-end IMU -> MahonyEstimator -> AttitudeRateController -> mixer trace (S5)."""
    rates = params.rates
    dt = rates.dt
    n_steps = round(t_end / dt)
    delay_ticks = math.ceil(rates.latency_s / dt) if rates.latency_s > 0.0 else 0

    p0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    q_ref = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    bias = (math.radians(1.5), math.radians(-1.0), math.radians(0.5))

    state = RigidBodyState.hover(p=p0)
    sensors = SensorSuite(params, seed=seed, gyro_bias_init=bias)
    est_mod = MahonyEstimator(params)
    ctrl = AttitudeRateController(params)
    motors = MotorBank(params)

    sensors.reset(seed=seed)
    est_mod.reset(state)
    ctrl.reset()

    hover_omega = np.full(4, params.vehicle.omega_hover, dtype=np.float64)
    cmd_delay = DelayBuffer(delay_ticks, hover_omega)
    T_act, tau_act = motors.wrench()
    omega_cmd = hover_omega.copy()
    est = StateEstimate(p=p0.copy(), v=np.zeros(3), q=q_ref.copy(), omega=np.zeros(3))

    header = [
        "tick",
        "t",
        "has_pos",
        "run_att",
        "gx",
        "gy",
        "gz",
        "ax",
        "ay",
        "az",
        "yaw_meas",
        "pos_x",
        "pos_y",
        "pos_z",
        "phat_x",
        "phat_y",
        "phat_z",
        "qhat_w",
        "qhat_x",
        "qhat_y",
        "qhat_z",
        "what_x",
        "what_y",
        "what_z",
        "tau_x",
        "tau_y",
        "tau_z",
        "wcmd_0",
        "wcmd_1",
        "wcmd_2",
        "wcmd_3",
        "saturated",
    ]
    rows: list[list[object]] = []

    for k in range(n_steps + 1):
        t = k * dt
        if k % rates.imu_ticks == 0:
            has_pos = 1 if (k % rates.position_ticks == 0) else 0
            run_att = 1 if (k % rates.attitude_ticks == 0) else 0
            v_dot = f(state, T_act, tau_act, params)[3:6]
            meas = sensors.sample(state, v_dot, rates.dt_imu, t=t, include_pos=bool(has_pos))
            est = est_mod.update(meas, rates.dt_imu)
            if run_att:
                ctrl.update_attitude(est, q_ref, rates.dt_attitude)
            tau_cmd = ctrl.update_rate(est, rates.dt_imu)
            mix_out = mix(params.vehicle.hover_thrust, tau_cmd, params, desaturate=True)
            omega_cmd = mix_out.omega_cmd
            ctrl.notify_saturation(mix_out.saturated, tau_applied=mix_out.tau_achieved)

            pos_vals = meas.pos if meas.pos is not None else np.zeros(3)
            rows.append(
                [
                    k // rates.imu_ticks,
                    _fmt(t),
                    has_pos,
                    run_att,
                    *(_fmt(x) for x in meas.gyro),
                    *(_fmt(x) for x in meas.accel),
                    _fmt(0.0 if meas.yaw is None else meas.yaw),
                    *(_fmt(x) for x in pos_vals),
                    *(_fmt(x) for x in est.p),
                    *(_fmt(x) for x in est.q),
                    *(_fmt(x) for x in est.omega),
                    *(_fmt(x) for x in tau_cmd),
                    *(_fmt(x) for x in omega_cmd),
                    1 if mix_out.saturated else 0,
                ]
            )

        if k < n_steps:
            omega_delayed = cmd_delay.push_pop(omega_cmd)
            T_act, tau_act = motors.step(omega_delayed, dt)
            state = step_rigid_body(state, T_act, tau_act, dt, params)

    return _write_csv(out_path, header, rows)


def export_all_golden_traces(
    params: Params | None = None,
    out_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Generate the shared M7 golden-trace CSV suite for Rust and C++ replay verification."""
    p = load_params() if params is None else params
    root = DEFAULT_GOLDEN_DIR if out_dir is None else Path(out_dir)
    s6 = p.scenarios.s6
    return {
        "s2_roll_step": export_attitude_trace(
            p,
            root / "s2_roll_step.csv",
            step_deg=10.0,
            t_end=1.5,
        ),
        "s3_position_step": export_cascade_trace(
            p,
            root / "s3_position_step.csv",
            p_target=(1.0, 0.0, 1.0),
            t_end=2.5,
        ),
        "s4_lateral_gust": export_cascade_trace(
            p,
            root / "s4_lateral_gust.csv",
            p_target=(0.0, 0.0, 1.0),
            t_end=3.0,
            gust_fraction=0.10,
            gust_time=0.5,
        ),
        "s5_mahony_hover": export_mahony_hover_trace(
            p,
            root / "s5_mahony_hover.csv",
            t_end=2.5,
            seed=3,
        ),
        "s6_saturated_step": export_attitude_trace(
            p,
            root / "s6_saturated_step.csv",
            step_deg=s6.step_deg,
            t_end=1.5,
            thrust_override=s6.thrust_fraction * 4.0 * p.vehicle.t_max_per_motor,
            desaturate=s6.desaturate,
            anti_windup="backcalc",
        ),
    }


def _f32_lit(val: float) -> str:
    """Format a Python float cleanly as a Rust f32 literal without clippy excessive_precision."""
    s = f"{float(val):.7g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return f"{s}_f32"


def _f32_arr3(vals: tuple[float, float, float]) -> str:
    return f"[{_f32_lit(vals[0])}, {_f32_lit(vals[1])}, {_f32_lit(vals[2])}]"


def render_rust_params_source(params: Params) -> str:
    """Render ``ports/rust/src/params.rs`` directly from ``configs/vehicle.yaml``."""
    v = params.vehicle
    g = params.gains
    r = params.rates
    s = params.sensors
    e = params.estimator
    return f"""//! Vehicle, controller, rate, and estimator constants from `configs/vehicle.yaml`.
//!
//! Do not hand-edit constants here; regenerate via `python -m quadpoc.golden` so the
//! Rust firmware core stays locked to the simulator configuration (ch12_validation.tex).

#![allow(clippy::approx_constant)]

/// Rigid-body and rotor constants (tab:vehicle, eq:kTkQ, eq:motorlag).
#[derive(Debug, Clone, Copy)]
pub struct VehicleParams {{
    pub gravity: f32,
    pub mass: f32,
    pub arm_length: f32,
    pub inertia: [f32; 3],
    pub k_t: f32,
    pub k_q: f32,
    pub tau_m: f32,
    pub omega_min: f32,
    pub omega_max: f32,
}}

impl VehicleParams {{
    /// Axis offset `a = ell / sqrt(2)` (eq:layout).
    #[inline]
    pub fn a(&self) -> f32 {{
        self.arm_length * core::f32::consts::FRAC_1_SQRT_2
    }}

    /// Drag-torque to thrust ratio `kappa = k_q / k_t` (eq:kTkQ).
    #[inline]
    pub fn kappa(&self) -> f32 {{
        self.k_q / self.k_t
    }}

    /// Total hover thrust `m * g` (N).
    #[inline]
    pub fn hover_thrust(&self) -> f32 {{
        self.mass * self.gravity
    }}

    /// Maximum thrust per motor `k_t * omega_max^2` (N).
    #[inline]
    pub fn t_max_per_motor(&self) -> f32 {{
        self.k_t * self.omega_max * self.omega_max
    }}

    /// Minimum thrust per motor `k_t * omega_min^2` (N).
    #[inline]
    pub fn t_min_per_motor(&self) -> f32 {{
        self.k_t * self.omega_min * self.omega_min
    }}
}}

#[derive(Debug, Clone, Copy)]
pub struct RateGains {{
    pub kp: [f32; 3],
    pub ki: [f32; 3],
    pub kd: [f32; 3],
    pub d_cutoff_hz: f32,
    pub kb: [f32; 3],
}}

#[derive(Debug, Clone, Copy)]
pub struct AttitudeGains {{
    pub kp: [f32; 3],
}}

#[derive(Debug, Clone, Copy)]
pub struct VelocityGains {{
    pub kp: [f32; 3],
    pub ki: [f32; 3],
    pub kb: [f32; 3],
}}

#[derive(Debug, Clone, Copy)]
pub struct PositionGains {{
    pub kp: [f32; 3],
    pub max_tilt_rad: f32,
    pub min_specific_force_g: f32,
}}

#[derive(Debug, Clone, Copy)]
pub struct GainsParams {{
    pub rate: RateGains,
    pub attitude: AttitudeGains,
    pub velocity: VelocityGains,
    pub position: PositionGains,
}}

#[derive(Debug, Clone, Copy)]
pub struct RatesParams {{
    pub dt: f32,
    pub dt_imu: f32,
    pub dt_attitude: f32,
    pub dt_position: f32,
    pub latency_s: f32,
    pub max_fault_hold_s: f32,
    pub max_position_fault_hold_s: f32,
}}

#[derive(Debug, Clone, Copy)]
pub struct EstimatorParams {{
    pub mahony_kp: f32,
    pub mahony_ki: f32,
    pub mahony_yaw_kp: f32,
    pub mahony_accel_gate: f32,
    pub pos_kf_accel_std: f32,
    pub pos_aiding_jerk_std: f32,
    pub pos_aiding_timeout_s: f32,
    pub pos_aiding_decay_tau_s: f32,
    pub pos_noise_std: f32,
    pub vel_noise_std: f32,
}}

#[derive(Debug, Clone, Copy)]
pub struct Params {{
    pub vehicle: VehicleParams,
    pub gains: GainsParams,
    pub rates: RatesParams,
    pub estimator: EstimatorParams,
}}

/// Default parameters exported directly from `configs/vehicle.yaml`.
pub const DEFAULT_PARAMS: Params = Params {{
    vehicle: VehicleParams {{
        gravity: {_f32_lit(v.gravity)},
        mass: {_f32_lit(v.mass)},
        arm_length: {_f32_lit(v.arm_length)},
        inertia: {_f32_arr3(v.inertia)},
        k_t: {_f32_lit(v.k_t)},
        k_q: {_f32_lit(v.k_q)},
        tau_m: {_f32_lit(v.tau_m)},
        omega_min: {_f32_lit(v.omega_min)},
        omega_max: {_f32_lit(v.omega_max)},
    }},
    gains: GainsParams {{
        rate: RateGains {{
            kp: {_f32_arr3(g.rate.kp)},
            ki: {_f32_arr3(g.rate.ki)},
            kd: {_f32_arr3(g.rate.kd)},
            d_cutoff_hz: {_f32_lit(g.rate.d_cutoff_hz)},
            kb: {_f32_arr3(g.rate.kb)},
        }},
        attitude: AttitudeGains {{
            kp: {_f32_arr3(g.attitude.kp)},
        }},
        velocity: VelocityGains {{
            kp: {_f32_arr3(g.velocity.kp)},
            ki: {_f32_arr3(g.velocity.ki)},
            kb: {_f32_arr3(g.velocity.kb)},
        }},
        position: PositionGains {{
            kp: {_f32_arr3(g.position.kp)},
            max_tilt_rad: {_f32_lit(g.position.max_tilt_rad)},
            min_specific_force_g: {_f32_lit(g.position.min_specific_force_g)},
        }},
    }},
    rates: RatesParams {{
        dt: {_f32_lit(r.dt)},
        dt_imu: {_f32_lit(r.dt_imu)},
        dt_attitude: {_f32_lit(r.dt_attitude)},
        dt_position: {_f32_lit(r.dt_position)},
        latency_s: {_f32_lit(r.latency_s)},
        max_fault_hold_s: {_f32_lit(r.max_fault_hold_s)},
        max_position_fault_hold_s: {_f32_lit(r.max_position_fault_hold_s)},
    }},
    estimator: EstimatorParams {{
        mahony_kp: {_f32_lit(e.mahony_kp)},
        mahony_ki: {_f32_lit(e.mahony_ki)},
        mahony_yaw_kp: {_f32_lit(e.mahony_yaw_kp)},
        mahony_accel_gate: {_f32_lit(e.mahony_accel_gate)},
        pos_kf_accel_std: {_f32_lit(e.pos_kf_accel_std)},
        pos_aiding_jerk_std: {_f32_lit(e.pos_aiding_jerk_std)},
        pos_aiding_timeout_s: {_f32_lit(e.pos_aiding_timeout_s)},
        pos_aiding_decay_tau_s: {_f32_lit(e.pos_aiding_decay_tau_s)},
        pos_noise_std: {_f32_lit(s.pos_noise_std)},
        vel_noise_std: {_f32_lit(s.vel_noise_std)},
    }},
}};
"""


def _cpp_f32_lit(val: float) -> str:
    """Format a Python float cleanly as a C++ float literal."""
    s = f"{float(val):.7g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return f"{s}f"


def _cpp_f32_arr3(vals: tuple[float, float, float]) -> str:
    return f"{{{_cpp_f32_lit(vals[0])}, {_cpp_f32_lit(vals[1])}, {_cpp_f32_lit(vals[2])}}}"


def render_cpp_params_source(params: Params) -> str:
    """Render ``ports/cpp/include/quadpoc/params.hpp`` from ``configs/vehicle.yaml``."""
    v = params.vehicle
    g = params.gains
    r = params.rates
    s = params.sensors
    e = params.estimator
    return f"""// Vehicle, controller, rate, and estimator constants from configs/vehicle.yaml.
// Do not hand-edit constants here; regenerate via `python -m quadpoc.golden`.

#pragma once

#include <array>

namespace quadpoc {{

constexpr float kFrac1Sqrt2 = 0.70710678f;

struct VehicleParams {{
    float gravity;
    float mass;
    float arm_length;
    std::array<float, 3> inertia;
    float k_t;
    float k_q;
    float tau_m;
    float omega_min;
    float omega_max;

    constexpr float a() const noexcept {{ return arm_length * kFrac1Sqrt2; }}
    constexpr float kappa() const noexcept {{ return k_q / k_t; }}
    constexpr float hover_thrust() const noexcept {{ return mass * gravity; }}
    constexpr float t_max_per_motor() const noexcept {{ return k_t * omega_max * omega_max; }}
    constexpr float t_min_per_motor() const noexcept {{ return k_t * omega_min * omega_min; }}
}};

struct RateGains {{
    std::array<float, 3> kp;
    std::array<float, 3> ki;
    std::array<float, 3> kd;
    float d_cutoff_hz;
    std::array<float, 3> kb;
}};

struct AttitudeGains {{
    std::array<float, 3> kp;
}};

struct VelocityGains {{
    std::array<float, 3> kp;
    std::array<float, 3> ki;
    std::array<float, 3> kb;
}};

struct PositionGains {{
    std::array<float, 3> kp;
    float max_tilt_rad;
    float min_specific_force_g;
}};

struct GainsParams {{
    RateGains rate;
    AttitudeGains attitude;
    VelocityGains velocity;
    PositionGains position;
}};

struct RatesParams {{
    float dt;
    float dt_imu;
    float dt_attitude;
    float dt_position;
    float latency_s;
    float max_fault_hold_s;
    float max_position_fault_hold_s;
}};

struct EstimatorParams {{
    float mahony_kp;
    float mahony_ki;
    float mahony_yaw_kp;
    float mahony_accel_gate;
    float pos_kf_accel_std;
    float pos_aiding_jerk_std;
    float pos_aiding_timeout_s;
    float pos_aiding_decay_tau_s;
    float pos_noise_std;
    float vel_noise_std;
}};

struct Params {{
    VehicleParams vehicle;
    GainsParams gains;
    RatesParams rates;
    EstimatorParams estimator;
}};

constexpr Params kDefaultParams{{
    VehicleParams{{
        {_cpp_f32_lit(v.gravity)},
        {_cpp_f32_lit(v.mass)},
        {_cpp_f32_lit(v.arm_length)},
        {_cpp_f32_arr3(v.inertia)},
        {_cpp_f32_lit(v.k_t)},
        {_cpp_f32_lit(v.k_q)},
        {_cpp_f32_lit(v.tau_m)},
        {_cpp_f32_lit(v.omega_min)},
        {_cpp_f32_lit(v.omega_max)},
    }},
    GainsParams{{
        RateGains{{
            {_cpp_f32_arr3(g.rate.kp)},
            {_cpp_f32_arr3(g.rate.ki)},
            {_cpp_f32_arr3(g.rate.kd)},
            {_cpp_f32_lit(g.rate.d_cutoff_hz)},
            {_cpp_f32_arr3(g.rate.kb)},
        }},
        AttitudeGains{{{_cpp_f32_arr3(g.attitude.kp)}}},
        VelocityGains{{
            {_cpp_f32_arr3(g.velocity.kp)},
            {_cpp_f32_arr3(g.velocity.ki)},
            {_cpp_f32_arr3(g.velocity.kb)},
        }},
        PositionGains{{
            {_cpp_f32_arr3(g.position.kp)},
            {_cpp_f32_lit(g.position.max_tilt_rad)},
            {_cpp_f32_lit(g.position.min_specific_force_g)},
        }},
    }},
    RatesParams{{
        {_cpp_f32_lit(r.dt)},
        {_cpp_f32_lit(r.dt_imu)},
        {_cpp_f32_lit(r.dt_attitude)},
        {_cpp_f32_lit(r.dt_position)},
        {_cpp_f32_lit(r.latency_s)},
        {_cpp_f32_lit(r.max_fault_hold_s)},
        {_cpp_f32_lit(r.max_position_fault_hold_s)},
    }},
    EstimatorParams{{
        {_cpp_f32_lit(e.mahony_kp)},
        {_cpp_f32_lit(e.mahony_ki)},
        {_cpp_f32_lit(e.mahony_yaw_kp)},
        {_cpp_f32_lit(e.mahony_accel_gate)},
        {_cpp_f32_lit(e.pos_kf_accel_std)},
        {_cpp_f32_lit(e.pos_aiding_jerk_std)},
        {_cpp_f32_lit(e.pos_aiding_timeout_s)},
        {_cpp_f32_lit(e.pos_aiding_decay_tau_s)},
        {_cpp_f32_lit(s.pos_noise_std)},
        {_cpp_f32_lit(s.vel_noise_std)},
    }},
}};

}}  // namespace quadpoc
"""


if __name__ == "__main__":
    p = load_params()
    traces = export_all_golden_traces(p)
    repo_root = Path(__file__).resolve().parents[2]
    rust_params_path = repo_root / "ports" / "rust" / "src" / "params.rs"
    rust_params_path.parent.mkdir(parents=True, exist_ok=True)
    rust_params_path.write_text(render_rust_params_source(p), encoding="utf-8")

    cpp_params_path = repo_root / "ports" / "cpp" / "include" / "quadpoc" / "params.hpp"
    cpp_params_path.parent.mkdir(parents=True, exist_ok=True)
    cpp_params_path.write_text(render_cpp_params_source(p), encoding="utf-8")
    for name, path in traces.items():
        print(f"{name}: {path}")
    print(f"rust_params: {rust_params_path}")
    print(f"cpp_params: {cpp_params_path}")
