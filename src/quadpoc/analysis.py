"""Linear control analysis, margins, LQR verification, and log-driven plots.

References:
- Second-order response & overshoot: ch07_control.tex (eq:secondorder, eq:overshoot)
- Closed-loop PID polynomial & Routh-Hurwitz: ch07_control.tex (eq:closedloop, eq:routh_pid)
- Frequency response, phase/gain margin, lag+delay: ch07_control.tex (eq:Lreal, eq:pmdelay)
- Rate-loop gain design & PD motor-lag bound: ch09_tuning.tex (eq:Kw, eq:KpKd)
- Double-integrator LQR & ARE: ch10_beyond.tex (eq:are, eq:lqr_pd)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from scipy.linalg import solve_continuous_are
from scipy.optimize import brentq

from quadpoc.attitude import body_omega_to_euler_rates, euler_to_quat, quat_to_euler, quat_to_R
from quadpoc.controllers import PID, PIDConfig
from quadpoc.dynamics import RigidBodyState, f, step_rigid_body
from quadpoc.mixer import mix
from quadpoc.motor import MotorBank, rotor_thrusts, thrusts_to_wrench
from quadpoc.params import Params, ceil_ticks, load_params
from quadpoc.sim import (
    DelayBuffer,
    RunArchive,
    get_git_revision,
    load_archive,
    run_one_axis,
    run_scenario_s1,
    run_scenario_s2,
    run_scenario_s3,
    run_scenario_s4,
    save_archive,
)


@dataclass(frozen=True)
class SecondOrderMetrics:
    """Analytic metrics for a standard second-order PD loop (eq:secondorder, eq:overshoot)."""

    wn: float
    zeta: float
    overshoot: float
    settling_time_2pct: float


@dataclass(frozen=True)
class BodeMargins:
    """Frequency-domain stability margins from an open-loop frequency response (sec:margins)."""

    wc: float | None
    pm_deg: float | None
    wpc: float | None
    gm_db: float | None


@dataclass(frozen=True)
class StepMetrics:
    """Measured or predicted step-response metrics."""

    overshoot: float
    settling_time_2pct: float
    final_value: float


def measure_step_metrics(
    t: np.ndarray,
    y: np.ndarray,
    target: float,
    *,
    t_step: float = 0.0,
    band: float = 0.02,
    baseline: float = 0.0,
) -> StepMetrics:
    """Measure overshoot fraction and settling time (within ``band`` of target) after ``t_step``."""
    t_arr = np.asarray(t, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if t_arr.size == 0 or t_arr.size != y_arr.size:
        raise ValueError("t and y must be non-empty arrays of equal length")
    delta = float(target) - float(baseline)
    if delta == 0.0:
        raise ValueError("target - baseline must be non-zero to compute overshoot and settling")
    mask = t_arr >= t_step
    t_s = t_arr[mask] - t_step
    y_s = y_arr[mask]
    if t_s.size == 0:
        raise ValueError(f"No samples at or after t_step={t_step} (max t={float(t_arr[-1])})")

    y_rel = y_s - float(baseline)
    sign = 1.0 if delta > 0.0 else -1.0
    mag = abs(delta)
    peak = float(np.max(sign * y_rel))
    overshoot = (peak - mag) / mag

    outside = np.where(np.abs(y_rel - delta) > band * mag)[0]
    if outside.size == 0:
        ts = 0.0
    elif int(outside[-1]) + 1 < t_s.size:
        ts = float(t_s[int(outside[-1]) + 1])
    else:
        ts = math.inf

    return StepMetrics(overshoot=overshoot, settling_time_2pct=ts, final_value=float(y_s[-1]))


def _rate_closed_loop_tf(
    j_rot: float,
    tau_m: float,
    td: float,
    kp: float,
    ki: float,
    kd: float,
    d_cutoff_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-loop rate TF Omega(s)/Omega_ref(s) with lag, delay, and D-on-measurement."""
    num_d, den_d = _pade22(td)
    den_p = np.polymul(np.array([j_rot * tau_m, j_rot, 0.0], dtype=np.float64), den_d)

    den_int = (
        np.array([1.0, 0.0], dtype=np.float64) if ki > 0.0 else np.array([1.0], dtype=np.float64)
    )
    if kd > 0.0 and d_cutoff_hz > 0.0:
        tau_f = 1.0 / (2.0 * math.pi * d_cutoff_hz)
        den_flt = np.array([tau_f, 1.0], dtype=np.float64)
    else:
        den_flt = np.array([1.0], dtype=np.float64)

    den_c = np.polymul(den_int, den_flt)
    num_pi = np.array([kp, ki], dtype=np.float64) if ki > 0.0 else np.array([kp], dtype=np.float64)
    num_ff = np.polymul(num_pi, den_flt)
    if kd > 0.0:
        num_d_term = np.polymul(np.array([kd, 0.0], dtype=np.float64), den_int)
        num_fb = np.polyadd(num_ff, num_d_term)
    else:
        num_fb = num_ff

    num_t = np.polymul(num_ff, num_d)
    den_t = np.polyadd(np.polymul(den_c, den_p), np.polymul(num_fb, num_d))
    return num_t, den_t


def predict_roll_step_linear(
    params: Params,
    *,
    t_end: float = 1.5,
    n_points: int = 3001,
    include_rate_integrator: bool = False,
    latency_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray, StepMetrics]:
    """Predict unit roll step response from the linear inner+outer loop with lag and delay.

    Models the cascaded roll loop (ch09_tuning.tex):
        rate plant: 1 / (J_xx s (tau_m s + 1)) * Pade(T_d)
        rate ctrl:  K_omega (+ K_i_omega / s if ``include_rate_integrator``) + filtered D-on-meas
        att ctrl:   K_phi / s
    """
    veh = params.vehicle
    gains = params.gains
    j_xx = veh.j_xx
    tau_m = veh.tau_m
    td = params.rates.latency_s if latency_s is None else float(latency_s)
    kw = gains.rate.kp[0]
    kiw = gains.rate.ki[0] if include_rate_integrator else 0.0
    kdw = gains.rate.kd[0]
    k_phi = gains.attitude.kp[0]

    num_t_rate, den_t_rate = _rate_closed_loop_tf(
        j_xx, tau_m, td, kw, kiw, kdw, gains.rate.d_cutoff_hz
    )
    num_l_out = k_phi * num_t_rate
    den_l_out = np.polymul(np.array([1.0, 0.0], dtype=np.float64), den_t_rate)
    den_cl_out = np.polyadd(den_l_out, num_l_out)

    sys = signal.TransferFunction(num_l_out, den_cl_out)
    tt = np.linspace(0.0, t_end, n_points)
    t_out, y_out = signal.step(sys, T=tt)
    metrics = measure_step_metrics(t_out, y_out, target=1.0)
    return t_out, y_out, metrics


def second_order_metrics(kp: float, kd: float, b: float = 0.0) -> SecondOrderMetrics:
    """Compute natural frequency, damping ratio, overshoot, and 2% settling time.

    References: eq:secondorder, eq:overshoot.
    """
    if kp <= 0.0:
        raise ValueError(f"kp must be positive, got {kp}")
    wn = math.sqrt(kp)
    zeta = (b + kd) / (2.0 * wn)
    overshoot = math.exp(-math.pi * zeta / math.sqrt(1.0 - zeta**2)) if 0.0 <= zeta < 1.0 else 0.0
    settling_time = 4.0 / (zeta * wn) if zeta > 0.0 else math.inf
    return SecondOrderMetrics(
        wn=wn,
        zeta=zeta,
        overshoot=overshoot,
        settling_time_2pct=settling_time,
    )


def routh_pid_limit(b: float, kd: float, kp: float) -> float:
    """Return the Routh-Hurwitz upper stability bound on K_i: K_i < (b + K_d) K_p (eq:routh_pid)."""
    return (b + kd) * kp


def pid_closed_loop_poles(b: float, kp: float, ki: float, kd: float) -> np.ndarray:
    """Return roots of chi(s) = s^3 + (b + K_d) s^2 + K_p s + K_i (eq:closedloop)."""
    return np.roots([1.0, b + kd, kp, ki])


def pd_motor_lag_limit(kd: float, tau_m: float) -> float:
    """Return the Routh-Hurwitz upper stability bound K_p < K_d / tau_m (eq:KpKd)."""
    if tau_m <= 0.0:
        raise ValueError(f"tau_m must be positive, got {tau_m}")
    return kd / tau_m


def pd_motor_lag_poles(inertia: float, tau_m: float, kp: float, kd: float) -> np.ndarray:
    """Return roots of J * tau_m * s^3 + J * s^2 + K_d * s + K_p = 0 (ch09_tuning.tex)."""
    return np.roots([inertia * tau_m, inertia, kd, kp])


def lqr_double_integrator(q: float, r: float) -> np.ndarray:
    """Closed-form LQR gain K = [rho, sqrt(2 * rho)] with rho = sqrt(q / r) (eq:lqr_pd)."""
    if q <= 0.0 or r <= 0.0:
        raise ValueError("q and r must be positive")
    rho = math.sqrt(q / r)
    return np.array([rho, math.sqrt(2.0 * rho)], dtype=np.float64)


def solve_lqr_double_integrator_are(q: float, r: float) -> np.ndarray:
    """Solve the continuous-time ARE numerically for the unit double integrator (eq:are)."""
    if q <= 0.0 or r <= 0.0:
        raise ValueError("q and r must be positive")
    a_mat = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    b_mat = np.array([[0.0], [1.0]], dtype=np.float64)
    q_mat = np.diag([q, 0.0])
    r_mat = np.array([[r]], dtype=np.float64)
    p_mat = solve_continuous_are(a_mat, b_mat, q_mat, r_mat)
    return ((b_mat.T @ p_mat) / r).ravel()


def rate_loop_tf(
    omega: np.ndarray,
    inertia: float,
    kw: float,
    tau_m: float = 0.0,
    td: float = 0.0,
) -> np.ndarray:
    """Evaluate open-loop rate transfer function L(jw) (eq:Lreal)."""
    s = 1j * np.asarray(omega, dtype=np.float64)
    l_jw = kw / (inertia * s)
    if tau_m > 0.0:
        l_jw = l_jw / (tau_m * s + 1.0)
    if td > 0.0:
        l_jw = l_jw * np.exp(-s * td)
    return l_jw


def analytic_phase_margin_deg(wc: float, tau_m: float, td: float) -> float:
    """Analytic phase margin in degrees at crossover wc (eq:pmdelay)."""
    return 90.0 - math.degrees(math.atan(wc * tau_m)) - math.degrees(wc * td)


def design_rate_gain(
    inertia: float,
    tau_m: float,
    td: float,
    pm_deg: float = 60.0,
) -> tuple[float, float]:
    """Solve eq:pmdelay for crossover wc and eq:Kw for proportional rate gain K_omega."""
    if not math.isfinite(inertia) or inertia <= 0.0:
        raise ValueError(f"inertia must be finite and > 0, got {inertia}")
    if not math.isfinite(tau_m) or tau_m < 0.0:
        raise ValueError(f"tau_m must be finite and >= 0, got {tau_m}")
    if not math.isfinite(td) or td < 0.0:
        raise ValueError(f"td must be finite and >= 0, got {td}")
    if tau_m == 0.0 and td == 0.0:
        raise ValueError("At least one of tau_m or td must be positive to solve for crossover")
    if not (0.0 < pm_deg < 90.0):
        raise ValueError(f"pm_deg must be in (0, 90), got {pm_deg}")
    target_lag_rad = math.radians(90.0 - pm_deg)

    def residual(w: float) -> float:
        return math.atan(w * tau_m) + w * td - target_lag_rad

    hi = 1.0
    while residual(hi) < 0.0:
        hi *= 2.0
    wc = float(brentq(residual, 1e-6, hi))
    kw = inertia * wc * math.sqrt(1.0 + (wc * tau_m) ** 2)
    return wc, kw


def critical_rate_gain(inertia: float, tau_m: float, td: float) -> tuple[float, float]:
    """Return phase crossover w_pc and ultimate gain K_u where PM = 0 (sec:margins, S7)."""
    if not math.isfinite(inertia) or inertia <= 0.0:
        raise ValueError(f"inertia must be finite and > 0, got {inertia}")
    if not math.isfinite(tau_m) or tau_m < 0.0:
        raise ValueError(f"tau_m must be finite and >= 0, got {tau_m}")
    if not math.isfinite(td) or td < 0.0:
        raise ValueError(f"td must be finite and >= 0, got {td}")
    if tau_m <= 0.0 and td <= 0.0:
        raise ValueError("At least one of tau_m or td must be positive for finite gain margin")
    if td <= 0.0:
        raise ValueError("Pure first-order lag with td=0 has infinite gain margin")

    def phase_residual(w: float) -> float:
        return math.atan(w * tau_m) + w * td - 0.5 * math.pi

    hi = 1.0
    while phase_residual(hi) < 0.0:
        hi *= 2.0
    wpc = float(brentq(phase_residual, 1e-6, hi))
    ku = inertia * wpc * math.sqrt(1.0 + (wpc * tau_m) ** 2)
    return wpc, ku


@dataclass(frozen=True)
class LatencySweepPoint:
    """One delay point in the Scenario S7 latency sweep."""

    latency_s: float
    effective_delay_s: float
    wc: float
    analytic_pm_deg: float
    measured_pm_deg: float
    gm_db: float
    ku: float


def measure_open_loop_rate_pm_sim(
    params: Params,
    *,
    latency_s: float,
    amp_nm: float = 0.02,
    cycles: int = 8,
) -> tuple[float, float, float]:
    """Measure discrete 6-DOF open-loop rate phase margin by sinusoidal excitation (S7).

    Drives ``DelayBuffer -> MotorBank -> step_rigid_body`` at the gain crossover ``wc``
    using the 1 kHz zero-order-held command cadence, extracts steady-state phase lag via
    Fourier correlation, and compares against ``eq:pmdelay`` with ZOH delay ``dt_imu / 2``.

    Returns:
        (wc, measured_pm_deg, analytic_pm_deg).
    """
    veh = params.vehicle
    rates = params.rates
    kw = params.gains.rate.kp[0]
    dt = rates.dt

    # Solve |K_w / (J * w * sqrt(1 + (w * tau_m)^2))| == 1 for exact gain crossover wc
    def mag_residual(w: float) -> float:
        return kw / (veh.j_xx * w * math.sqrt(1.0 + (w * veh.tau_m) ** 2)) - 1.0

    wc = float(brentq(mag_residual, 1e-3, 1e4))
    t_end = cycles * (2.0 * math.pi / wc)
    n_steps = round(t_end / dt)

    delay_ticks = ceil_ticks(latency_s, dt)
    hover_omega = np.full(4, veh.omega_hover, dtype=np.float64)
    cmd_delay = DelayBuffer(delay_ticks, hover_omega)
    motors = MotorBank(params)
    state = RigidBodyState.hover()

    t_arr = np.arange(n_steps + 1, dtype=np.float64) * dt
    p_arr = np.zeros(n_steps + 1, dtype=np.float64)
    omega_cmd = hover_omega.copy()

    for k in range(n_steps + 1):
        t = float(t_arr[k])
        if k % rates.imu_ticks == 0:
            tau_x = amp_nm * math.sin(wc * t)
            omega_cmd = mix(veh.hover_thrust, np.array([tau_x, 0.0, 0.0]), params).omega_cmd
        p_arr[k] = state.omega[0]
        if k < n_steps:
            omega_delayed = cmd_delay.push_pop(omega_cmd)
            T_actual, tau_actual = motors.step(omega_delayed, dt)
            state = step_rigid_body(state, T_actual, tau_actual, dt, params)

    # Correlate over the last half (integer number of full cycles after transient decays)
    steady_start = (cycles // 2) * (2.0 * math.pi / wc)
    mask = t_arr >= steady_start
    ts = t_arr[mask]
    ps = p_arr[mask] - float(np.mean(p_arr[mask]))
    in_phase = 2.0 * float(np.mean(ps * np.sin(wc * ts)))
    quadrature = 2.0 * float(np.mean(ps * np.cos(wc * ts)))
    # Response to sin(wc * t) is |G| * sin(wc * t + phi) = |G|*(cos(phi)*sin + sin(phi)*cos)
    phase_deg = math.degrees(math.atan2(quadrature, in_phase))
    if phase_deg > 0.0:
        phase_deg -= 360.0
    measured_pm_deg = 180.0 + phase_deg

    eff_delay = latency_s + 0.5 * rates.dt_imu
    analytic_pm_deg = analytic_phase_margin_deg(wc, veh.tau_m, eff_delay)
    return wc, measured_pm_deg, analytic_pm_deg


def run_latency_sweep(
    params: Params,
    delays_s: tuple[float, ...] = (0.001, 0.003, 0.006, 0.010),
) -> list[LatencySweepPoint]:
    """Run Scenario S7 latency sweep comparing simulated phase margin vs eq:pmdelay."""
    veh = params.vehicle
    kw = params.gains.rate.kp[0]
    dt_zoh = 0.5 * params.rates.dt_imu
    points: list[LatencySweepPoint] = []
    for td in delays_s:
        eff_td = float(td) + dt_zoh
        wc, pm_meas, pm_ana = measure_open_loop_rate_pm_sim(params, latency_s=float(td))
        _, ku = critical_rate_gain(veh.j_xx, veh.tau_m, eff_td)
        gm_db = 20.0 * math.log10(ku / kw)
        points.append(
            LatencySweepPoint(
                latency_s=float(td),
                effective_delay_s=eff_td,
                wc=wc,
                analytic_pm_deg=pm_ana,
                measured_pm_deg=pm_meas,
                gm_db=gm_db,
                ku=ku,
            )
        )
    return points


def _interp_crossing(x: np.ndarray, y: np.ndarray, target: float) -> float | None:
    """Linearly interpolate the first crossing where y passes through target."""
    diff = y - target
    idx = np.where(np.diff(np.signbit(diff)))[0]
    if idx.size == 0:
        return None
    i = int(idx[0])
    y0, y1 = float(diff[i]), float(diff[i + 1])
    if y1 == y0:
        return float(x[i])
    frac = -y0 / (y1 - y0)
    return float(x[i] + frac * (x[i + 1] - x[i]))


def bode_margins(omega: np.ndarray, l_jw: np.ndarray) -> BodeMargins:
    """Compute gain/phase crossover frequencies and stability margins (sec:margins)."""
    w = np.asarray(omega, dtype=np.float64)
    l_arr = np.asarray(l_jw, dtype=np.complex128)
    if w.size == 0 or w.size != l_arr.size:
        raise ValueError("omega and l_jw must be non-empty arrays of equal length")
    mag_db = 20.0 * np.log10(np.maximum(np.abs(l_arr), 1e-300))
    phase_deg = np.degrees(np.unwrap(np.angle(l_arr)))
    # Shift unwrapped phase so low-frequency integrator starts near -90 deg
    while phase_deg[0] > 0.0:
        phase_deg -= 360.0

    wc = _interp_crossing(w, mag_db, 0.0)
    pm_deg = float(180.0 + np.interp(wc, w, phase_deg)) if wc is not None else None

    wpc = _interp_crossing(w, phase_deg, -180.0)
    gm_db = float(-np.interp(wpc, w, mag_db)) if wpc is not None else None

    return BodeMargins(wc=wc, pm_deg=pm_deg, wpc=wpc, gm_db=gm_db)


def run_bode_analysis(params: Params, seed: int = 0) -> RunArchive:
    """Evaluate ideal and real rate-loop frequency responses and return a RunArchive."""
    bd = params.one_axis.bode
    veh = params.vehicle
    td = params.rates.latency_s

    omega = np.logspace(math.log10(bd.w_min), math.log10(bd.w_max), bd.n_points)
    l_ideal = rate_loop_tf(omega, veh.j_xx, bd.kw, tau_m=0.0, td=0.0)
    l_real = rate_loop_tf(omega, veh.j_xx, bd.kw, tau_m=veh.tau_m, td=td)

    margins = bode_margins(omega, l_real)
    mag_ideal_db = 20.0 * np.log10(np.abs(l_ideal))
    ph_ideal_deg = np.degrees(np.unwrap(np.angle(l_ideal)))
    mag_real_db = 20.0 * np.log10(np.abs(l_real))
    ph_real_deg = np.degrees(np.unwrap(np.angle(l_real)))
    while ph_ideal_deg[0] > 0.0:
        ph_ideal_deg -= 360.0
    while ph_real_deg[0] > 0.0:
        ph_real_deg -= 360.0

    metadata: dict[str, Any] = {
        "scenario": "m0_bode",
        "seed": int(seed),
        "git_revision": get_git_revision(),
        "kw": float(bd.kw),
        "inertia": float(veh.j_xx),
        "tau_m": float(veh.tau_m),
        "td": float(td),
        "wc": margins.wc,
        "pm_deg": margins.pm_deg,
        "wpc": margins.wpc,
        "gm_db": margins.gm_db,
        "config": params.to_dict(),
    }
    series = {
        "omega": omega,
        "mag_ideal_db": mag_ideal_db,
        "phase_ideal_deg": ph_ideal_deg,
        "mag_real_db": mag_real_db,
        "phase_real_deg": ph_real_deg,
    }
    return RunArchive(metadata=metadata, series=series)


def _configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e1e0d9",
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "figure.dpi": 150,
            "lines.linewidth": 1.6,
        }
    )
    return plt


def plot_pid_terms_from_logs(
    p_only_log: Path | str,
    pd_log: Path | str,
    pid_log: Path | str,
    out_path: Path | str,
    *,
    angle_ylim: tuple[float, float] | None = None,
    term_ylim: tuple[float, float] | None = None,
) -> Path:
    """Reproduce fig:pid_terms strictly from saved RunArchive logs (degrees labelled)."""
    plt = _configure_matplotlib()
    blue, orange, aqua, violet, gray = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#898781"

    a_p = load_archive(p_only_log)
    a_pd = load_archive(pd_log)
    a_pid = load_archive(pid_log)

    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.9))
    for name, arch, color, ls in [
        ("P only", a_p, orange, "-"),
        ("P + D", a_pd, violet, "--"),
        ("PID", a_pid, blue, "-"),
    ]:
        ax[0].plot(
            arch.series["t"], np.degrees(arch.series["theta"]), color=color, ls=ls, label=name
        )

    t = a_pid.series["t"]
    ax[0].plot(t, np.degrees(a_pid.series["ref"]), color=gray, lw=1.0, ls=":", label="setpoint")
    ax[0].set_xlabel("time (s)")
    ax[0].set_ylabel("angle (deg)")
    if angle_ylim is not None:
        ax[0].set_ylim(*angle_ylim)
    else:
        ax[0].margins(y=0.1)
    dist_idx = np.nonzero(a_pid.series["disturbance"] != 0.0)[0]
    t_dist = float(t[dist_idx[0]]) if dist_idx.size > 0 else None
    if t_dist is not None:
        y_lo, y_hi = ax[0].get_ylim()
        ax[0].axvline(t_dist, color=gray, lw=0.6)
        ax[0].text(
            t_dist + 0.05,
            y_lo + 0.08 * (y_hi - y_lo),
            "disturbance",
            color=gray,
            fontsize=7,
        )
    ax[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
        fontsize=7,
        columnspacing=0.8,
        handlelength=1.6,
    )

    ax[1].plot(t, np.degrees(a_pid.series["p"]), color=orange, label="P term")
    ax[1].plot(t, np.degrees(a_pid.series["i"]), color=aqua, ls="--", label="I term")
    ax[1].plot(t, np.degrees(a_pid.series["d"]), color=violet, ls=":", label="D term")
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("command contribution (deg/s$^2$)")
    if term_ylim is not None:
        ax[1].set_ylim(*term_ylim)
    else:
        ax[1].margins(y=0.1)
    ax[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=7)
    if t_dist is not None:
        ax[1].axvline(t_dist, color=gray, lw=0.6)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_windup_from_logs(
    none_log: Path | str,
    clamp_log: Path | str,
    backcalc_log: Path | str,
    out_path: Path | str,
) -> Path:
    """Reproduce fig:windup strictly from saved RunArchive logs (degrees labelled)."""
    plt = _configure_matplotlib()
    blue, orange, red, gray = "#2a78d6", "#eb6834", "#d03b3b", "#898781"

    logs = [
        (load_archive(none_log), red, "-", "no anti-windup"),
        (load_archive(clamp_log), orange, "--", "clamping"),
        (load_archive(backcalc_log), blue, "-", "back-calculation"),
    ]

    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for arch, color, ls, label in logs:
        t = arch.series["t"]
        ax[0].plot(t, np.degrees(arch.series["theta"]), color=color, ls=ls, label=label)
        ax[1].plot(t, np.degrees(arch.series["i"]), color=color, ls=ls, label=label)

    ref_deg = float(np.degrees(logs[0][0].series["ref"][-1]))
    ax[0].axhline(ref_deg, color=gray, lw=1.0, ls=":")
    ax[0].set_xlabel("time (s)")
    ax[0].set_ylabel("angle (deg)")
    ax[0].legend(frameon=False, loc="lower right")
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("integral state (deg/s$^2$)")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_bode_from_log(bode_log: Path | str, out_path: Path | str) -> Path:
    """Reproduce fig:bode strictly from a saved RunArchive log."""
    plt = _configure_matplotlib()
    blue, orange, gray = "#2a78d6", "#eb6834", "#898781"

    arch = load_archive(bode_log)
    w = arch.series["omega"]
    mag_ideal = arch.series["mag_ideal_db"]
    ph_ideal = arch.series["phase_ideal_deg"]
    mag_real = arch.series["mag_real_db"]
    ph_real = arch.series["phase_real_deg"]
    wc = arch.metadata["wc"]
    pm = arch.metadata["pm_deg"]
    wpc = arch.metadata["wpc"]
    gm = arch.metadata["gm_db"]

    fig, ax = plt.subplots(2, 1, figsize=(6.3, 4.0), sharex=True)
    ax[0].semilogx(w, mag_ideal, color=gray, ls="--", label="ideal $K_\\omega/(Is)$")
    ax[0].semilogx(w, mag_real, color=blue, label="with motor lag and delay")
    ax[0].axhline(0.0, color="k", lw=0.6)
    ax[0].set_ylabel("magnitude (dB)")
    ax[0].legend(frameon=False)

    ax[1].semilogx(w, ph_ideal, color=gray, ls="--")
    ax[1].semilogx(w, ph_real, color=blue)
    ax[1].axhline(-180.0, color="k", lw=0.6)
    ax[1].set_ylabel("phase (deg)")
    ax[1].set_xlabel("frequency (rad/s)")
    ax[1].set_ylim(-250, -60)

    if wc is not None and pm is not None:
        ax[0].plot([wc], [0.0], "o", color=blue, ms=4)
        ax[1].plot([wc, wc], [-180.0, -180.0 + pm], color=orange, lw=2.0)
        ax[1].annotate(
            f"PM = {pm:.0f}$^\\circ$ at {wc:.0f} rad/s",
            (wc, -180.0 + pm / 2.0),
            xytext=(wc * 1.5, -150.0),
            fontsize=8,
        )
    if wpc is not None and gm is not None:
        ax[0].plot([wpc, wpc], [0.0, -gm], color=orange, lw=2.0)
        ax[0].annotate(
            f"GM = {gm:.0f} dB at {wpc:.0f} rad/s",
            (wpc, -gm / 2.0),
            xytext=(wpc * 1.15, 10.0),
            fontsize=8,
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def reproduce_m0_figures(
    params: Params | None = None,
    out_dir: Path | str = "runs/m0",
    seed: int = 0,
) -> dict[str, Path]:
    """Run all M0 simulations/analyses, write logs, and plot fig:pid_terms, fig:windup, fig:bode."""
    p = load_params() if params is None else params
    root = Path(out_dir)
    log_dir = root / "logs"
    fig_dir = root / "figs"
    cfg_dict = p.to_dict()
    oa = p.one_axis

    # 1. PID terms comparison (fig:pid_terms)
    pt = oa.pid_terms

    def ref_pt(t: float) -> float:
        return pt.step_rad if t >= pt.step_time else 0.0

    def dist_pt(t: float) -> float:
        return pt.disturbance_rad_s2 if t >= pt.disturbance_time else 0.0

    pid_term_logs: dict[str, Path] = {}
    for label, ki, kd in [
        ("p_only", 0.0, 0.0),
        ("pd", 0.0, pt.kd),
        ("pid", pt.ki, pt.kd),
    ]:
        ctrl = PID(PIDConfig(kp=pt.kp, ki=ki, kd=kd, anti_windup="none"))
        arch = run_one_axis(
            ctrl,
            ref_fn=ref_pt,
            dist_fn=dist_pt,
            inertia=oa.inertia,
            damping=oa.damping,
            dt=oa.dt,
            t_end=pt.t_end,
            seed=seed,
            config=cfg_dict,
            scenario=f"m0_pid_{label}",
        )
        pid_term_logs[label] = save_archive(arch, log_dir / f"m0_pid_{label}.npz")

    fig_pid = plot_pid_terms_from_logs(
        pid_term_logs["p_only"],
        pid_term_logs["pd"],
        pid_term_logs["pid"],
        fig_dir / "fig_pid_terms.pdf",
    )

    # 2. Anti-windup comparison (fig:windup)
    wu = oa.windup

    def ref_wu(_t: float) -> float:
        return wu.step_rad

    windup_logs: dict[str, Path] = {}
    for mode in ("none", "clamp", "backcalc"):
        ctrl = PID(
            PIDConfig(
                kp=wu.kp,
                ki=wu.ki,
                kd=wu.kd,
                u_min=-wu.u_max_rad_s2,
                u_max=wu.u_max_rad_s2,
                kb=wu.kb,
                anti_windup=mode,
            )
        )
        arch = run_one_axis(
            ctrl,
            ref_fn=ref_wu,
            inertia=oa.inertia,
            damping=oa.damping,
            dt=oa.dt,
            t_end=wu.t_end,
            seed=seed,
            config=cfg_dict,
            scenario=f"m0_windup_{mode}",
        )
        windup_logs[mode] = save_archive(arch, log_dir / f"m0_windup_{mode}.npz")

    fig_wu = plot_windup_from_logs(
        windup_logs["none"],
        windup_logs["clamp"],
        windup_logs["backcalc"],
        fig_dir / "fig_windup.pdf",
    )

    # 3. Rate-loop Bode plot (fig:bode)
    bode_arch = run_bode_analysis(p, seed=seed)
    bode_log = save_archive(bode_arch, log_dir / "m0_bode.npz")
    fig_bode = plot_bode_from_log(bode_log, fig_dir / "fig_bode.pdf")

    return {
        "fig_pid_terms": fig_pid,
        "fig_windup": fig_wu,
        "fig_bode": fig_bode,
        "log_dir": log_dir,
    }


def plot_attitude_step_from_log(
    log_path: Path | str,
    out_path: Path | str,
) -> Path:
    """Plot roll/pitch/yaw response and body rates strictly from a 6-DOF RunArchive."""
    plt = _configure_matplotlib()
    blue, orange, aqua, gray = "#2a78d6", "#eb6834", "#1baf7a", "#898781"

    arch = load_archive(log_path)
    t = arch.series["t"]
    euler_deg = np.degrees(np.array([quat_to_euler(q) for q in arch.series["q"]]))
    ref_deg = np.degrees(np.array([quat_to_euler(q) for q in arch.series["q_ref"]]))
    omega_deg = np.degrees(arch.series["omega"])

    fig, ax = plt.subplots(2, 1, figsize=(6.3, 4.0), sharex=True)
    for idx, (name, color) in enumerate([("roll", blue), ("pitch", orange), ("yaw", aqua)]):
        ax[0].plot(t, euler_deg[:, idx], color=color, label=name)
    ax[0].plot(t, ref_deg[:, 0], color=gray, lw=1.0, ls=":", label="roll ref")
    ax[0].set_ylabel("angle (deg)")
    ax[0].legend(frameon=False, ncol=4, loc="lower right")

    for idx, (name, color) in enumerate([("p", blue), ("q", orange), ("r", aqua)]):
        ax[1].plot(t, omega_deg[:, idx], color=color, label=name)
    ax[1].set_ylabel("body rate (deg/s)")
    ax[1].set_xlabel("time (s)")
    ax[1].legend(frameon=False, ncol=3, loc="upper right")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def animate_quadcopter_from_log(
    log_path: Path | str,
    out_path: Path | str | None = None,
    *,
    fps: int = 30,
    arm_scale: float = 1.0,
) -> Path | Any:
    """Render a 3-D quadcopter animation strictly from a saved 6-DOF RunArchive (M2).

    Draws the X-frame arms, front-forward heading marker (+x body), and position trail.
    If ``out_path`` is provided (e.g. ``.gif``), saves the animation via Pillow and returns
    the output path; otherwise returns the ``FuncAnimation`` object.
    """
    plt = _configure_matplotlib()
    from matplotlib.animation import FuncAnimation, PillowWriter

    arch = load_archive(log_path)
    t = arch.series["t"]
    p = arch.series["p"]
    q = arch.series["q"]
    a = float(arch.metadata["config"]["vehicle"]["arm_length"]) / math.sqrt(2.0) * arm_scale

    # Subsample archive frames to target fps
    dt = float(t[1] - t[0]) if t.size > 1 else 1.0 / fps
    stride = max(1, round((1.0 / fps) / dt))
    indices = np.arange(0, t.size, stride)
    if indices[-1] != t.size - 1:
        indices = np.append(indices, t.size - 1)

    # Motor arm tips in body frame: M1(+a,+a), M2(-a,+a), M3(-a,-a), M4(+a,-a) (eq:layout)
    motors_body = np.array(
        [
            [a, a, 0.0],
            [-a, a, 0.0],
            [-a, -a, 0.0],
            [a, -a, 0.0],
        ],
        dtype=np.float64,
    )
    nose_body = np.array([1.4 * a, 0.0, 0.0], dtype=np.float64)

    fig = plt.figure(figsize=(5.5, 5.0))
    ax = fig.add_subplot(111, projection="3d")

    p_sub = p[indices]
    center = 0.5 * (np.max(p_sub, axis=0) + np.min(p_sub, axis=0))
    span = max(float(np.max(np.max(p_sub, axis=0) - np.min(p_sub, axis=0))), 4.0 * a)
    half = 0.6 * span
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")

    (arm_13,) = ax.plot([], [], [], color="#2a78d6", lw=2.5)
    (arm_24,) = ax.plot([], [], [], color="#eb6834", lw=2.5)
    (nose_line,) = ax.plot([], [], [], color="#1baf7a", lw=2.0)
    (trail_line,) = ax.plot([], [], [], color="#898781", lw=1.0, ls="--")
    title = ax.set_title("")

    def _update(frame_idx: int):
        k = int(indices[frame_idx])
        pos = p[k]
        R = quat_to_R(q[k])
        tips = (R @ motors_body.T).T + pos
        nose = R @ nose_body + pos

        arm_13.set_data_3d(
            [tips[0, 0], tips[2, 0]],
            [tips[0, 1], tips[2, 1]],
            [tips[0, 2], tips[2, 2]],
        )
        arm_24.set_data_3d(
            [tips[1, 0], tips[3, 0]],
            [tips[1, 1], tips[3, 1]],
            [tips[1, 2], tips[3, 2]],
        )
        nose_line.set_data_3d(
            [pos[0], nose[0]],
            [pos[1], nose[1]],
            [pos[2], nose[2]],
        )
        past = p[indices[: frame_idx + 1]]
        trail_line.set_data_3d(past[:, 0], past[:, 1], past[:, 2])

        roll_d, pitch_d, yaw_d = np.degrees(quat_to_euler(q[k]))
        title.set_text(
            f"t = {t[k]:.2f} s | roll {roll_d:+.1f} deg, pitch {pitch_d:+.1f} deg, "
            f"yaw {yaw_d:+.1f} deg"
        )
        return arm_13, arm_24, nose_line, trail_line, title

    anim = FuncAnimation(fig, _update, frames=indices.size, interval=1000.0 / fps, blit=False)
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        anim.save(out, writer=PillowWriter(fps=fps))
        plt.close(fig)
        return out
    return anim


def reproduce_m2_outputs(
    params: Params | None = None,
    out_dir: Path | str = "runs/m2",
    seed: int = 0,
) -> dict[str, Path]:
    """Run scenarios S1 and S2, archive logs, and generate step plot + 3-D animation from logs."""
    p = load_params() if params is None else params
    root = Path(out_dir)
    log_dir = root / "logs"
    fig_dir = root / "figs"

    s1_log = save_archive(run_scenario_s1(p, seed=seed), log_dir / "s1_hover.npz")
    s2_log = save_archive(run_scenario_s2(p, seed=seed), log_dir / "s2_roll_step.npz")

    s2_plot = plot_attitude_step_from_log(s2_log, fig_dir / "s2_roll_step.pdf")
    s2_anim = animate_quadcopter_from_log(s2_log, fig_dir / "s2_roll_step.gif", fps=25)
    assert isinstance(s2_anim, Path)

    return {
        "s1_log": s1_log,
        "s2_log": s2_log,
        "s2_plot": s2_plot,
        "s2_anim": s2_anim,
    }


def plot_position_from_log(
    log_path: Path | str,
    out_path: Path | str,
) -> Path:
    """Plot world position vs reference and tilt angles strictly from a saved RunArchive."""
    plt = _configure_matplotlib()
    blue, orange, aqua, gray = "#2a78d6", "#eb6834", "#1baf7a", "#898781"

    arch = load_archive(log_path)
    t = arch.series["t"]
    p = arch.series["p"]
    p_ref = arch.series["p_ref"]
    euler_deg = np.degrees(np.array([quat_to_euler(q) for q in arch.series["q"]]))

    fig, ax = plt.subplots(2, 1, figsize=(6.3, 4.0), sharex=True)
    for idx, (name, color) in enumerate([("x", blue), ("y", orange), ("z", aqua)]):
        ax[0].plot(t, p[:, idx], color=color, label=name)
        ax[0].plot(t, p_ref[:, idx], color=color, lw=0.9, ls=":")
    ax[0].plot([], [], color=gray, lw=0.9, ls=":", label="ref")
    ax[0].set_ylabel("position (m)")
    ax[0].legend(frameon=False, ncol=4, loc="best")

    for idx, (name, color) in enumerate([("roll", blue), ("pitch", orange), ("yaw", aqua)]):
        ax[1].plot(t, euler_deg[:, idx], color=color, label=name)
    ax[1].set_ylabel("angle (deg)")
    ax[1].set_xlabel("time (s)")
    ax[1].legend(frameon=False, ncol=3, loc="best")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def reproduce_m5_outputs(
    params: Params | None = None,
    out_dir: Path | str = "runs/m5",
    seed: int = 0,
) -> dict[str, Path]:
    """Run scenarios S3 and S4, archive logs, and render plots strictly from logs."""
    p = load_params() if params is None else params
    root = Path(out_dir)
    log_dir = root / "logs"
    fig_dir = root / "figs"

    s3_log = save_archive(run_scenario_s3(p, seed=seed), log_dir / "s3_position_step.npz")
    s4_log = save_archive(
        run_scenario_s4(p, t_end=28.0, seed=seed), log_dir / "s4_lateral_gust.npz"
    )

    s3_plot = plot_position_from_log(s3_log, fig_dir / "s3_position_step.pdf")
    s4_plot = plot_position_from_log(s4_log, fig_dir / "s4_lateral_gust.pdf")
    return {
        "s3_log": s3_log,
        "s4_log": s4_log,
        "s3_plot": s3_plot,
        "s4_plot": s4_plot,
    }


# ---------------------------------------------------------------------------
# Milestone M6: Automatic linearisation, cascade Bode, predicted vs simulated
# ---------------------------------------------------------------------------

STATE_NAMES_12 = (
    "px",
    "py",
    "pz",
    "vx",
    "vy",
    "vz",
    "phi",
    "theta",
    "psi",
    "p",
    "q",
    "r",
)
MOTOR_STATE_NAMES_4 = ("omega1", "omega2", "omega3", "omega4")
INPUT_NAMES_4 = ("T", "tau_x", "tau_y", "tau_z")


@dataclass(frozen=True)
class LinearModel:
    """Continuous-time state-space linearisation x_dot = A dx + B du about trim."""

    A: np.ndarray
    B: np.ndarray
    state_names: tuple[str, ...]
    input_names: tuple[str, ...]
    x0: np.ndarray
    u0: np.ndarray

    def eigenvalues(self) -> np.ndarray:
        """Return eigenvalues (poles) of the open-loop state matrix A."""
        return np.linalg.eigvals(self.A)

    def siso_tf(self, state_idx: int, input_idx: int) -> signal.TransferFunction:
        """Extract SISO transfer function from input ``input_idx`` to state ``state_idx``."""
        c_row = np.zeros((1, self.A.shape[0]), dtype=np.float64)
        c_row[0, state_idx] = 1.0
        d_mat = np.zeros((1, self.B.shape[1]), dtype=np.float64)
        num, den = signal.ss2tf(self.A, self.B, c_row, d_mat, input=input_idx)
        # Strip numerical noise and leading zeros so TransferFunction stays well-conditioned
        num_clean = np.trim_zeros(np.where(np.abs(num[0]) < 1e-12, 0.0, num[0]), "f")
        den_clean = np.trim_zeros(np.where(np.abs(den) < 1e-12, 0.0, den), "f")
        if num_clean.size == 0:
            num_clean = np.array([0.0], dtype=np.float64)
        return signal.TransferFunction(num_clean, den_clean)


def _eval_rigid_body_12(x12: np.ndarray, u4: np.ndarray, params: Params) -> np.ndarray:
    """Evaluate 12-state Euler-tangent rigid-body derivative from nonlinear dynamics.f."""
    phi, theta, psi = float(x12[6]), float(x12[7]), float(x12[8])
    q = euler_to_quat(phi, theta, psi)
    state = RigidBodyState(
        p=x12[0:3].copy(),
        v=x12[3:6].copy(),
        q=q,
        omega=x12[9:12].copy(),
    )
    x_dot_13 = f(state, float(u4[0]), u4[1:4], params)
    euler_dot = body_omega_to_euler_rates(phi, theta, state.omega)
    return np.concatenate((x_dot_13[0:3], x_dot_13[3:6], euler_dot, x_dot_13[10:13]))


def _finite_diff_jacobian(
    func,
    x0: np.ndarray,
    u0: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Central finite-difference Jacobians (A, B) of func(x, u) about (x0, u0)."""
    nx = x0.size
    nu = u0.size
    A = np.zeros((nx, nx), dtype=np.float64)
    B = np.zeros((nx, nu), dtype=np.float64)
    for j in range(nx):
        dx = np.zeros(nx, dtype=np.float64)
        dx[j] = eps
        A[:, j] = (func(x0 + dx, u0) - func(x0 - dx, u0)) / (2.0 * eps)
    for j in range(nu):
        du = np.zeros(nu, dtype=np.float64)
        du[j] = eps
        B[:, j] = (func(x0, u0 + du) - func(x0, u0 - du)) / (2.0 * eps)
    return A, B


def linearise_hover(
    params: Params,
    *,
    yaw0: float = 0.0,
    eps: float = 1e-6,
) -> LinearModel:
    """Numerically linearise the 6-DOF nonlinear rigid-body plant about hover (eq:lin_tf).

    State: [px, py, pz, vx, vy, vz, phi, theta, psi, p, q, r].
    Input: [T, tau_x, tau_y, tau_z].
    """
    x0 = np.zeros(12, dtype=np.float64)
    x0[8] = float(yaw0)
    u0 = np.array([params.vehicle.hover_thrust, 0.0, 0.0, 0.0], dtype=np.float64)

    A, B = _finite_diff_jacobian(
        lambda x, u: _eval_rigid_body_12(x, u, params),
        x0,
        u0,
        eps,
    )
    return LinearModel(
        A=A,
        B=B,
        state_names=STATE_NAMES_12,
        input_names=INPUT_NAMES_4,
        x0=x0,
        u0=u0,
    )


def linearise_hover_with_motors(
    params: Params,
    *,
    yaw0: float = 0.0,
    eps: float = 1e-5,
) -> LinearModel:
    """Numerically linearise the coupled 16-state (rigid body + 4 motors) plant about hover.

    State: [x_12, omega_1..omega_4].
    Input: commanded wrench [T_cmd, tau_x_cmd, tau_y_cmd, tau_z_cmd] routed through ``mix``.
    """
    veh = params.vehicle
    if veh.tau_m <= 0.0:
        raise ValueError("linearise_hover_with_motors requires tau_m > 0")

    x0 = np.zeros(16, dtype=np.float64)
    x0[8] = float(yaw0)
    x0[12:16] = veh.omega_hover
    u0 = np.array([veh.hover_thrust, 0.0, 0.0, 0.0], dtype=np.float64)

    def coupled_rhs(x16: np.ndarray, u4_cmd: np.ndarray) -> np.ndarray:
        omega_rot = x16[12:16]
        thrusts = rotor_thrusts(omega_rot, veh)
        T_act, tau_act = thrusts_to_wrench(thrusts, veh)
        x12_dot = _eval_rigid_body_12(
            x16[:12],
            np.array([T_act, tau_act[0], tau_act[1], tau_act[2]], dtype=np.float64),
            params,
        )
        omega_cmd = mix(float(u4_cmd[0]), u4_cmd[1:4], veh).omega_cmd
        omega_dot = (omega_cmd - omega_rot) / veh.tau_m
        return np.concatenate((x12_dot, omega_dot))

    A, B = _finite_diff_jacobian(coupled_rhs, x0, u0, eps)
    return LinearModel(
        A=A,
        B=B,
        state_names=STATE_NAMES_12 + MOTOR_STATE_NAMES_4,
        input_names=INPUT_NAMES_4,
        x0=x0,
        u0=u0,
    )


@dataclass(frozen=True)
class LoopAnalysis:
    """Open-loop frequency response and stability margins for one cascade layer."""

    name: str
    omega: np.ndarray
    l_jw: np.ndarray
    margins: BodeMargins


@dataclass(frozen=True)
class CascadeReport:
    """Complete frequency-domain analysis across all cascade loops (ch08, ch09)."""

    loops: dict[str, LoopAnalysis]
    bandwidth_ratios: dict[str, float]


def _rate_controller_jw(
    s: np.ndarray,
    kp: float,
    ki: float,
    kd: float,
    d_cutoff_hz: float,
) -> np.ndarray:
    """Frequency response C_rate(jw) of the rate PID with first-order D filter."""
    c = np.full_like(s, kp, dtype=np.complex128)
    if ki != 0.0:
        c = c + ki / s
    if kd != 0.0:
        if d_cutoff_hz > 0.0:
            tau_f = 1.0 / (2.0 * math.pi * d_cutoff_hz)
            c = c + (kd * s) / (1.0 + tau_f * s)
        else:
            c = c + kd * s
    return c


def analyze_cascade_loops(
    params: Params,
    *,
    w_min: float = 0.05,
    w_max: float = 1000.0,
    n_points: int = 2000,
    include_rate_integrator: bool = True,
    latency_s: float | None = None,
) -> CascadeReport:
    """Compute open-loop Bode responses, margins, and bandwidth ratios across all cascade layers."""
    veh = params.vehicle
    gains = params.gains
    td = params.rates.latency_s if latency_s is None else float(latency_s)
    omega = np.logspace(math.log10(w_min), math.log10(w_max), n_points)
    s = 1j * omega
    act = np.exp(-s * td) / (veh.tau_m * s + 1.0)

    # 1. Rate loops (roll/pitch and yaw)
    ki_roll = gains.rate.ki[0] if include_rate_integrator else 0.0
    ki_yaw = gains.rate.ki[2] if include_rate_integrator else 0.0
    c_rate_roll = _rate_controller_jw(
        s, gains.rate.kp[0], ki_roll, gains.rate.kd[0], gains.rate.d_cutoff_hz
    )
    c_rate_yaw = _rate_controller_jw(
        s, gains.rate.kp[2], ki_yaw, gains.rate.kd[2], gains.rate.d_cutoff_hz
    )
    l_rate_roll = c_rate_roll * (1.0 / (veh.j_xx * s)) * act
    l_rate_yaw = c_rate_yaw * (1.0 / (veh.j_zz * s)) * act
    t_rate_roll = l_rate_roll / (1.0 + l_rate_roll)
    t_rate_yaw = l_rate_yaw / (1.0 + l_rate_yaw)

    # 2. Attitude loops (roll/pitch and yaw)
    l_att_roll = (gains.attitude.kp[0] / s) * t_rate_roll
    l_att_yaw = (gains.attitude.kp[2] / s) * t_rate_yaw
    t_att_roll = l_att_roll / (1.0 + l_att_roll)

    # 3. Velocity loops (horizontal via attitude; vertical direct through thrust)
    drag_pole = veh.drag_coeff / veh.mass
    v_plant = 1.0 / (s + drag_pole)
    c_vel_xy = gains.velocity.kp[0] + gains.velocity.ki[0] / s
    c_vel_z = gains.velocity.kp[2] + gains.velocity.ki[2] / s
    l_vel_xy = c_vel_xy * v_plant * t_att_roll
    l_vel_z = c_vel_z * v_plant * act
    t_vel_xy = l_vel_xy / (1.0 + l_vel_xy)
    t_vel_z = l_vel_z / (1.0 + l_vel_z)

    # 4. Position loops (horizontal and vertical)
    l_pos_xy = (gains.position.kp[0] / s) * t_vel_xy
    l_pos_z = (gains.position.kp[2] / s) * t_vel_z

    raw_loops = {
        "rate_roll": l_rate_roll,
        "rate_yaw": l_rate_yaw,
        "attitude_roll": l_att_roll,
        "attitude_yaw": l_att_yaw,
        "velocity_xy": l_vel_xy,
        "velocity_z": l_vel_z,
        "position_xy": l_pos_xy,
        "position_z": l_pos_z,
    }
    loops = {
        name: LoopAnalysis(name=name, omega=omega, l_jw=resp, margins=bode_margins(omega, resp))
        for name, resp in raw_loops.items()
    }

    def _ratio(outer: str, inner: str) -> float:
        w_out = loops[outer].margins.wc
        w_in = loops[inner].margins.wc
        if w_out is None or w_in is None or w_in == 0.0:
            return math.nan
        return float(w_out / w_in)

    ratios = {
        "attitude_roll/rate_roll": _ratio("attitude_roll", "rate_roll"),
        "attitude_yaw/rate_yaw": _ratio("attitude_yaw", "rate_yaw"),
        "velocity_xy/attitude_roll": _ratio("velocity_xy", "attitude_roll"),
        "position_xy/velocity_xy": _ratio("position_xy", "velocity_xy"),
        "position_z/velocity_z": _ratio("position_z", "velocity_z"),
    }
    return CascadeReport(loops=loops, bandwidth_ratios=ratios)


def save_cascade_report_archive(
    report: CascadeReport,
    params: Params,
    path: Path | str,
    *,
    seed: int = 0,
) -> Path:
    """Save a CascadeReport into a reproducible .npz archive for log-only plotting."""
    first = next(iter(report.loops.values()))
    series: dict[str, np.ndarray] = {"omega": first.omega}
    margins_meta: dict[str, dict[str, float | None]] = {}
    for name, loop in report.loops.items():
        mag_db = 20.0 * np.log10(np.abs(loop.l_jw))
        phase_deg = np.degrees(np.unwrap(np.angle(loop.l_jw)))
        while phase_deg[0] > 0.0:
            phase_deg -= 360.0
        series[f"{name}_mag_db"] = mag_db
        series[f"{name}_phase_deg"] = phase_deg
        margins_meta[name] = {
            "wc": loop.margins.wc,
            "pm_deg": loop.margins.pm_deg,
            "wpc": loop.margins.wpc,
            "gm_db": loop.margins.gm_db,
        }

    metadata: dict[str, Any] = {
        "scenario": "m6_cascade_bode",
        "seed": int(seed),
        "git_revision": get_git_revision(),
        "margins": margins_meta,
        "bandwidth_ratios": report.bandwidth_ratios,
        "config": params.to_dict(),
    }
    return save_archive(RunArchive(metadata=metadata, series=series), path)


def plot_cascade_bode_from_log(log_path: Path | str, out_path: Path | str) -> Path:
    """Plot multi-loop cascade Bode diagram strictly from a saved CascadeReport archive."""
    plt = _configure_matplotlib()
    palette = [
        ("rate_roll", "Rate (roll/pitch)", "#2a78d6", "-"),
        ("attitude_roll", "Attitude (roll/pitch)", "#1baf7a", "-"),
        ("velocity_xy", "Velocity (xy)", "#eb6834", "--"),
        ("position_xy", "Position (xy)", "#6250d6", "-."),
    ]
    arch = load_archive(log_path)
    w = arch.series["omega"]
    margins = arch.metadata["margins"]

    fig, ax = plt.subplots(2, 1, figsize=(6.5, 4.4), sharex=True)
    for key, label, color, ls in palette:
        m = margins[key]
        wc = m["wc"]
        pm = m["pm_deg"]
        suffix = f" (wc={wc:.2f}, PM={pm:.0f} deg)" if wc is not None and pm is not None else ""
        ax[0].semilogx(w, arch.series[f"{key}_mag_db"], color=color, ls=ls, label=label + suffix)
        ax[1].semilogx(w, arch.series[f"{key}_phase_deg"], color=color, ls=ls)
        if wc is not None:
            ax[0].plot([wc], [0.0], "o", color=color, ms=3.5)

    ax[0].axhline(0.0, color="k", lw=0.6)
    ax[0].set_ylim(-50, 50)
    ax[0].set_ylabel("magnitude (dB)")
    ax[0].legend(frameon=False, fontsize=7, loc="upper right")

    ax[1].axhline(-180.0, color="k", lw=0.6)
    ax[1].set_ylim(-240, -60)
    ax[1].set_ylabel("phase (deg)")
    ax[1].set_xlabel("frequency (rad/s)")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def _pade22(td: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (num, den) of the (2, 2) Pade approximation for exp(-s * td)."""
    if td <= 0.0:
        return np.array([1.0], dtype=np.float64), np.array([1.0], dtype=np.float64)
    return (
        np.array([td**2 / 12.0, -td / 2.0, 1.0], dtype=np.float64),
        np.array([td**2 / 12.0, td / 2.0, 1.0], dtype=np.float64),
    )


def _closed_loop_tf(
    num_l: np.ndarray,
    den_l: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Close unity negative feedback: T = L / (1 + L) = num_l / (den_l + num_l)."""
    return num_l, np.polyadd(den_l, num_l)


def predict_position_step_linear(
    params: Params,
    *,
    axis: str = "x",
    t_end: float = 12.0,
    n_points: int = 2401,
    include_rate_integrator: bool = True,
    latency_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray, StepMetrics]:
    """Predict unit position-step response from the linearised 4-layer cascade (M6)."""
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis}")
    veh = params.vehicle
    gains = params.gains
    td = params.rates.latency_s if latency_s is None else float(latency_s)
    num_d, den_d = _pade22(td)
    drag_pole = veh.drag_coeff / veh.mass

    if axis in ("x", "y"):
        idx = 0 if axis == "x" else 1
        rot_idx = 1 if axis == "x" else 0
        j_rot = veh.j_yy if axis == "x" else veh.j_xx
        kw = gains.rate.kp[rot_idx]
        kiw = gains.rate.ki[rot_idx] if include_rate_integrator else 0.0
        kdw = gains.rate.kd[rot_idx]
        k_att = gains.attitude.kp[rot_idx]

        num_t_rate, den_t_rate = _rate_closed_loop_tf(
            j_rot, veh.tau_m, td, kw, kiw, kdw, gains.rate.d_cutoff_hz
        )
        num_t_att, den_t_att = _closed_loop_tf(
            k_att * num_t_rate,
            np.polymul(np.array([1.0, 0.0]), den_t_rate),
        )
        # Velocity loop: a_des -> v via T_att / (s + c_d/m)
        num_c_vel = np.array([gains.velocity.kp[idx], gains.velocity.ki[idx]])
        den_c_vel = np.array([1.0, 0.0])
        num_l_vel = np.polymul(num_c_vel, num_t_att)
        den_l_vel = np.polymul(np.polymul(den_c_vel, np.array([1.0, drag_pole])), den_t_att)
        num_t_vel, den_t_vel = _closed_loop_tf(num_l_vel, den_l_vel)
        k_pp = gains.position.kp[idx]
    else:
        # Vertical velocity loop: a_z_des -> v_z via motor lag + delay / (s + c_d/m)
        num_c_vel = np.array([gains.velocity.kp[2], gains.velocity.ki[2]])
        den_c_vel = np.array([1.0, 0.0])
        den_act = np.polymul(np.array([veh.tau_m, 1.0]), den_d)
        num_l_vel = np.polymul(num_c_vel, num_d)
        den_l_vel = np.polymul(np.polymul(den_c_vel, np.array([1.0, drag_pole])), den_act)
        num_t_vel, den_t_vel = _closed_loop_tf(num_l_vel, den_l_vel)
        k_pp = gains.position.kp[2]

    num_t_pos, den_t_pos = _closed_loop_tf(
        k_pp * num_t_vel,
        np.polymul(np.array([1.0, 0.0]), den_t_vel),
    )
    sys = signal.TransferFunction(num_t_pos, den_t_pos)
    tt = np.linspace(0.0, t_end, n_points)
    t_out, y_out = signal.step(sys, T=tt)
    return t_out, y_out, measure_step_metrics(t_out, y_out, target=1.0)


def predict_gust_response_linear(
    params: Params,
    *,
    gust_fraction: float = 0.10,
    gust_time: float = 5.0,
    t_end: float = 28.0,
    n_points: int = 2801,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict lateral position error y(t) under a step lateral gust of ``gust_fraction * m g``."""
    g = params.vehicle.gravity
    kpp = params.gains.position.kp[1]
    kvp = params.gains.velocity.kp[1]
    kvi = params.gains.velocity.ki[1]
    drag_pole = params.vehicle.drag_coeff / params.vehicle.mass

    # Y(s) / D(s) = s / (s^3 + (kvp + c_d/m) s^2 + (kvp*kpp + kvi) s + kvi*kpp)
    # Step disturbance D(s) = (gust_fraction * g) / s => impulse of (gust_fraction * g) / den(s)
    den = np.array([1.0, kvp + drag_pole, kvp * kpp + kvi, kvi * kpp], dtype=np.float64)
    sys = signal.TransferFunction([gust_fraction * g], den)

    t_out = np.linspace(0.0, t_end, n_points)
    y_out = np.zeros_like(t_out)
    mask = t_out >= gust_time
    t_rel = t_out[mask] - gust_time
    _, y_rel = signal.impulse(sys, T=t_rel)
    y_out[mask] = y_rel
    return t_out, y_out


@dataclass(frozen=True)
class StepComparison:
    """Comparison of a simulated RunArchive trace against its linear-model prediction."""

    kind: str
    t: np.ndarray
    sim: np.ndarray
    pred: np.ndarray
    unit_label: str
    ylabel: str
    sim_metrics: StepMetrics | None
    pred_metrics: StepMetrics | None
    max_abs_err: float
    rms_err: float


def compare_log_with_linear(
    log_path: Path | str,
    params: Params,
    *,
    kind: str,
    include_rate_integrator: bool | None = None,
    axis: str = "x",
    gust_fraction: float = 0.10,
    gust_time: float = 5.0,
) -> StepComparison:
    """Compare a saved 6-DOF RunArchive against its analytic/linear prediction (M6)."""
    arch = load_archive(log_path)
    t = arch.series["t"]
    t_end = float(t[-1])
    use_rate_i = (
        bool(arch.metadata.get("controller", {}).get("enable_rate_integrator", True))
        if include_rate_integrator is None
        else bool(include_rate_integrator)
    )

    if kind == "roll_step":
        sim_rad = np.array([quat_to_euler(q)[0] for q in arch.series["q"]], dtype=np.float64)
        ref_rad = np.array([quat_to_euler(q)[0] for q in arch.series["q_ref"]], dtype=np.float64)
        step_idx = np.where(np.abs(ref_rad - ref_rad[0]) > 1e-9)[0]
        t_step = float(t[step_idx[0]]) if step_idx.size > 0 else 0.0
        start_rad = float(sim_rad[0])
        target_rad = float(ref_rad[-1])
        delta_rad = target_rad - start_rad
        t_lin, y_unit, _ = predict_roll_step_linear(
            params,
            t_end=max(t_end - t_step, 1e-6),
            n_points=max(2001, t.size),
            include_rate_integrator=use_rate_i,
            latency_s=float(arch.metadata.get("latency_s", params.rates.latency_s)),
        )
        pred_rad = np.where(
            t >= t_step,
            start_rad + delta_rad * np.interp(np.maximum(t - t_step, 0.0), t_lin, y_unit),
            start_rad,
        )
        sim = np.degrees(sim_rad)
        pred = np.degrees(pred_rad)
        start_deg = math.degrees(start_rad)
        target_deg = math.degrees(target_rad)
        sim_m = measure_step_metrics(t, sim, target=target_deg, t_step=t_step, baseline=start_deg)
        pred_m = measure_step_metrics(t, pred, target=target_deg, t_step=t_step, baseline=start_deg)
        unit_label = "deg"
        ylabel = "roll angle (deg)"
    elif kind == "position_step":
        idx = {"x": 0, "y": 1, "z": 2}[axis]
        p0 = float(arch.series["p"][0, idx])
        p_ref_axis = arch.series["p_ref"][:, idx]
        step_idx = np.where(np.abs(p_ref_axis - p_ref_axis[0]) > 1e-9)[0]
        t_step = float(t[step_idx[0]]) if step_idx.size > 0 else 0.0
        target = float(p_ref_axis[-1] - p0)
        sim = arch.series["p"][:, idx] - p0
        t_lin, y_unit, _ = predict_position_step_linear(
            params,
            axis=axis,
            t_end=max(t_end - t_step, 1e-6),
            n_points=max(2001, t.size),
            include_rate_integrator=use_rate_i,
            latency_s=float(arch.metadata.get("latency_s", params.rates.latency_s)),
        )
        pred = np.where(
            t >= t_step,
            target * np.interp(np.maximum(t - t_step, 0.0), t_lin, y_unit),
            0.0,
        )
        sim_m = measure_step_metrics(t, sim, target=target, t_step=t_step)
        pred_m = measure_step_metrics(t, pred, target=target, t_step=t_step)
        unit_label = "m"
        ylabel = f"{axis} displacement (m)"
    elif kind == "lateral_gust":
        p0_y = float(arch.series["p"][0, 1])
        sim = arch.series["p"][:, 1] - p0_y
        t_lin, y_lin = predict_gust_response_linear(
            params,
            gust_fraction=gust_fraction,
            gust_time=gust_time,
            t_end=t_end,
            n_points=max(2001, t.size),
        )
        pred = np.interp(t, t_lin, y_lin)
        sim_m = None
        pred_m = None
        unit_label = "m"
        ylabel = "lateral error y (m)"
    else:
        raise ValueError(f"Unsupported comparison kind: {kind}")

    residual = sim - pred
    return StepComparison(
        kind=kind,
        t=t,
        sim=sim,
        pred=pred,
        unit_label=unit_label,
        ylabel=ylabel,
        sim_metrics=sim_m,
        pred_metrics=pred_m,
        max_abs_err=float(np.max(np.abs(residual))),
        rms_err=float(np.sqrt(np.mean(residual**2))),
    )


def plot_comparison_from_log(
    log_path: Path | str,
    params: Params,
    out_path: Path | str,
    *,
    kind: str,
    include_rate_integrator: bool | None = None,
    axis: str = "x",
    gust_fraction: float = 0.10,
    gust_time: float = 5.0,
) -> Path:
    """Plot nonlinear 6-DOF log against linear-model prediction strictly from a saved archive."""
    plt = _configure_matplotlib()
    blue, orange, gray = "#2a78d6", "#eb6834", "#898781"

    cmp = compare_log_with_linear(
        log_path,
        params,
        kind=kind,
        include_rate_integrator=include_rate_integrator,
        axis=axis,
        gust_fraction=gust_fraction,
        gust_time=gust_time,
    )

    fig, ax = plt.subplots(2, 1, figsize=(6.3, 4.0), sharex=True, height_ratios=[2.2, 1.0])
    ax[0].plot(cmp.t, cmp.sim, color=blue, label="6-DOF nonlinear sim")
    ax[0].plot(cmp.t, cmp.pred, color=orange, ls="--", label="linear prediction")
    ax[0].set_ylabel(cmp.ylabel)
    ax[0].legend(frameon=False, loc="best")
    ax[0].set_title(f"{kind} | RMS diff = {cmp.rms_err:.4f} {cmp.unit_label}")

    ax[1].plot(cmp.t, cmp.sim - cmp.pred, color=gray, lw=1.2)
    ax[1].axhline(0.0, color="k", lw=0.6)
    ax[1].set_ylabel(f"residual ({cmp.unit_label})")
    ax[1].set_xlabel("time (s)")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def reproduce_m6_outputs(
    params: Params | None = None,
    out_dir: Path | str = "runs/m6",
    seed: int = 0,
) -> dict[str, Path]:
    """Generate M6 cascade Bode and predicted-vs-simulated comparison plots from saved logs."""
    p = load_params() if params is None else params
    root = Path(out_dir)
    log_dir = root / "logs"
    fig_dir = root / "figs"

    report = analyze_cascade_loops(p)
    bode_log = save_cascade_report_archive(report, p, log_dir / "cascade_bode.npz", seed=seed)
    bode_fig = plot_cascade_bode_from_log(bode_log, fig_dir / "cascade_bode.pdf")

    s2_log = save_archive(run_scenario_s2(p, seed=seed), log_dir / "s2_roll_step.npz")
    s3_log = save_archive(run_scenario_s3(p, seed=seed), log_dir / "s3_position_step.npz")
    s4_log = save_archive(
        run_scenario_s4(p, t_end=28.0, seed=seed),
        log_dir / "s4_lateral_gust.npz",
    )

    s2_cmp = plot_comparison_from_log(
        s2_log, p, fig_dir / "compare_s2_roll_step.pdf", kind="roll_step"
    )
    s3_cmp = plot_comparison_from_log(
        s3_log,
        p,
        fig_dir / "compare_s3_position_step.pdf",
        kind="position_step",
    )
    s4_cmp = plot_comparison_from_log(
        s4_log,
        p,
        fig_dir / "compare_s4_lateral_gust.pdf",
        kind="lateral_gust",
    )
    return {
        "bode_log": bode_log,
        "bode_fig": bode_fig,
        "s2_cmp": s2_cmp,
        "s3_cmp": s3_cmp,
        "s4_cmp": s4_cmp,
    }


if __name__ == "__main__":
    outputs = reproduce_m0_figures()
    for name, path in outputs.items():
        print(f"{name}: {path}")
