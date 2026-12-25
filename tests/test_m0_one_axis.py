"""Analytic verification tests for Milestone M0 (one-axis sim, Routh, LQR, Bode, figures)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from quadpoc.analysis import (
    analytic_phase_margin_deg,
    bode_margins,
    design_rate_gain,
    lqr_double_integrator,
    pd_motor_lag_limit,
    pd_motor_lag_poles,
    pid_closed_loop_poles,
    rate_loop_tf,
    reproduce_m0_figures,
    routh_pid_limit,
    second_order_metrics,
    solve_lqr_double_integrator_are,
)
from quadpoc.controllers import PID, PIDConfig
from quadpoc.params import load_params
from quadpoc.sim import euler_step, load_archive, rk4_step, run_one_axis


def test_integrator_convergence_orders() -> None:
    """RK4 achieves 4th-order convergence and Euler 1st-order on a harmonic oscillator (fig:integrators)."""
    t_end = 10.0
    exact = np.array([math.cos(t_end), -math.sin(t_end)])

    def rhs(y: np.ndarray) -> np.ndarray:
        return np.array([y[1], -y[0]], dtype=np.float64)

    hs = np.array([0.1, 0.05, 0.02, 0.01, 0.005])
    err_euler = []
    err_rk4 = []
    for h in hs:
        n = int(round(t_end / h))
        y_e = np.array([1.0, 0.0], dtype=np.float64)
        y_r = np.array([1.0, 0.0], dtype=np.float64)
        for _ in range(n):
            y_e = euler_step(rhs, y_e, float(h))
            y_r = rk4_step(rhs, y_r, float(h))
        # Explicit Euler adds energy to oscillatory dynamics (ch11_simulation.tex)
        assert np.linalg.norm(y_e) > 1.0
        err_euler.append(float(np.linalg.norm(y_e - exact)))
        err_rk4.append(float(np.linalg.norm(y_r - exact)))

    slope_euler = float(np.polyfit(np.log(hs), np.log(err_euler), 1)[0])
    slope_rk4 = float(np.polyfit(np.log(hs), np.log(err_rk4), 1)[0])
    assert 0.95 < slope_euler < 1.25
    assert 3.95 < slope_rk4 < 4.05


def test_second_order_pd_step_matches_analytic_overshoot() -> None:
    """Simulated PD step response matches eq:secondorder and eq:overshoot."""
    kp, kd, b = 60.0, 2.0, 0.5
    metrics = second_order_metrics(kp=kp, kd=kd, b=b)
    assert metrics.wn == pytest.approx(math.sqrt(kp))
    assert metrics.zeta == pytest.approx((b + kd) / (2.0 * math.sqrt(kp)))

    step_rad = math.radians(10.0)
    pid = PID(PIDConfig(kp=kp, ki=0.0, kd=kd))
    arch = run_one_axis(
        pid,
        ref_fn=lambda _t: step_rad,
        inertia=1.0,
        damping=b,
        dt=0.0005,
        t_end=4.0,
    )
    peak = float(np.max(arch.series["theta"]))
    measured_mp = (peak - step_rad) / step_rad
    assert measured_mp == pytest.approx(metrics.overshoot, rel=1e-2)


def test_pid_terms_steady_state_disturbance_rejection() -> None:
    """P/PD leaves offset D0/Kp; PID rejects disturbance completely with I -> -D0 (fig:pid_terms)."""
    params = load_params()
    oa = params.one_axis
    pt = oa.pid_terms

    ref_fn = lambda t: pt.step_rad if t >= pt.step_time else 0.0
    dist_fn = lambda t: pt.disturbance_rad_s2 if t >= pt.disturbance_time else 0.0

    # PD leaves permanent steady-state offset D0 / Kp (ch07_control.tex)
    pd_arch = run_one_axis(
        PID(PIDConfig(kp=pt.kp, ki=0.0, kd=pt.kd)),
        ref_fn=ref_fn,
        dist_fn=dist_fn,
        inertia=oa.inertia,
        damping=oa.damping,
        dt=oa.dt,
        t_end=6.0,
    )
    expected_offset = pt.disturbance_rad_s2 / pt.kp
    assert float(pd_arch.series["theta"][-1] - pt.step_rad) == pytest.approx(expected_offset, rel=1e-3)

    # PID removes offset completely and integral cancels disturbance
    # Dominant slow pole is ~ -Ki/Kp = -0.5 s^-1 (tau ~ 2 s), so run to t=15 s for steady state
    pid_arch = run_one_axis(
        PID(PIDConfig(kp=pt.kp, ki=pt.ki, kd=pt.kd, anti_windup="none")),
        ref_fn=ref_fn,
        dist_fn=dist_fn,
        inertia=oa.inertia,
        damping=oa.damping,
        dt=oa.dt,
        t_end=15.0,
    )
    assert abs(float(pid_arch.series["theta"][-1] - pt.step_rad)) < math.radians(0.01)
    assert float(pid_arch.series["i"][-1]) == pytest.approx(-pt.disturbance_rad_s2, rel=1e-3)


def test_anti_windup_prevents_saturated_overshoot() -> None:
    """Saturated 60 deg step overshoots without anti-windup, stays clean with clamp/backcalc (fig:windup)."""
    params = load_params()
    oa = params.one_axis
    wu = oa.windup

    results = {}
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
            ref_fn=lambda _t: wu.step_rad,
            inertia=oa.inertia,
            damping=oa.damping,
            dt=oa.dt,
            t_end=wu.t_end,
        )
        peak = float(np.max(arch.series["theta"]))
        overshoot = (peak - wu.step_rad) / wu.step_rad
        max_integ = float(np.max(np.abs(arch.series["i"])))
        results[mode] = (overshoot, max_integ)

    # No anti-windup suffers severe windup overshoot (>100%); clamping cuts it drastically (~24%);
    # back-calculation eliminates overshoot completely (<1%) (fig:windup).
    assert results["none"][0] > 1.0
    assert results["clamp"][0] < 0.30
    assert results["backcalc"][0] < 0.01
    assert results["backcalc"][0] < results["clamp"][0] < results["none"][0]
    assert results["clamp"][1] < 0.05 * results["none"][1]
    assert results["backcalc"][1] < 0.25 * results["none"][1]


def test_routh_pid_stability_boundary() -> None:
    """Verify eq:routh_pid: (b + Kd) * Kp > Ki both algebraically and in simulation."""
    b, kd, kp = 0.5, 8.0, 60.0
    ki_crit = routh_pid_limit(b=b, kd=kd, kp=kp)
    assert ki_crit == pytest.approx(510.0)

    poles_stable = pid_closed_loop_poles(b=b, kp=kp, ki=0.9 * ki_crit, kd=kd)
    poles_unstable = pid_closed_loop_poles(b=b, kp=kp, ki=1.1 * ki_crit, kd=kd)
    assert float(np.max(poles_stable.real)) < 0.0
    assert float(np.max(poles_unstable.real)) > 0.0

    # Time-domain verification on the one-axis simulator (small dt for continuous-time fidelity)
    step = math.radians(5.0)
    arch_stable = run_one_axis(
        PID(PIDConfig(kp=kp, ki=0.9 * ki_crit, kd=kd, anti_windup="none")),
        ref_fn=lambda _t: step,
        inertia=1.0,
        damping=b,
        dt=0.0005,
        t_end=10.0,
    )
    arch_unstable = run_one_axis(
        PID(PIDConfig(kp=kp, ki=1.1 * ki_crit, kd=kd, anti_windup="none")),
        ref_fn=lambda _t: step,
        inertia=1.0,
        damping=b,
        dt=0.0005,
        t_end=10.0,
    )
    err_s = np.abs(arch_stable.series["theta"] - step)
    err_u = np.abs(arch_unstable.series["theta"] - step)
    # Stable envelope shrinks between [2, 4] s and [8, 10] s; unstable grows
    assert float(np.max(err_s[16000:])) < 0.5 * float(np.max(err_s[4000:8000]))
    assert float(np.max(err_u[16000:])) > 2.0 * float(np.max(err_u[4000:8000]))


def test_pd_motor_lag_stability_bound() -> None:
    """Verify eq:KpKd: Kp < Kd / tau_m for a PD loop with first-order motor lag."""
    params = load_params()
    j_xx = params.vehicle.j_xx
    tau_m = params.vehicle.tau_m

    for kd in (0.02, 0.05):
        bound = pd_motor_lag_limit(kd, tau_m)
        assert float(np.max(pd_motor_lag_poles(j_xx, tau_m, 0.99 * bound, kd).real)) < 0.0
        assert float(np.max(pd_motor_lag_poles(j_xx, tau_m, 1.05 * bound, kd).real)) > 0.0


def test_lqr_double_integrator_matches_are_and_simulation() -> None:
    """Verify eq:lqr_pd against numerical ARE (eq:are) and time-domain damping zeta = 1/sqrt(2)."""
    for q, r in ((4.0, 1.0), (1.0, 0.25), (16.0, 2.0), (0.5, 3.0)):
        k_closed = lqr_double_integrator(q, r)
        k_are = solve_lqr_double_integrator_are(q, r)
        np.testing.assert_allclose(k_closed, k_are, rtol=1e-12, atol=1e-12)

        metrics = second_order_metrics(kp=float(k_closed[0]), kd=float(k_closed[1]), b=0.0)
        assert metrics.zeta == pytest.approx(1.0 / math.sqrt(2.0), rel=1e-12)

    # Worked example in ch10_beyond.tex: q=4, r=1 -> K = [2, 2]
    np.testing.assert_allclose(lqr_double_integrator(4.0, 1.0), [2.0, 2.0], atol=1e-12)

    # Simulate unit double integrator with LQR PD gains and check overshoot = exp(-pi)
    k_lqr = lqr_double_integrator(16.0, 1.0)
    step = math.radians(10.0)
    arch = run_one_axis(
        PID(PIDConfig(kp=float(k_lqr[0]), ki=0.0, kd=float(k_lqr[1]))),
        ref_fn=lambda _t: step,
        inertia=1.0,
        damping=0.0,
        dt=0.0005,
        t_end=6.0,
    )
    peak = float(np.max(arch.series["theta"]))
    measured_mp = (peak - step) / step
    assert measured_mp == pytest.approx(math.exp(-math.pi), rel=1e-2)


def test_bode_margins_and_rate_gain_design() -> None:
    """Verify eq:Lreal, eq:pmdelay, eq:Kw and fig:bode numbers against ch09_tuning.tex."""
    params = load_params()
    v = params.vehicle
    td = params.rates.latency_s

    wc, kw_roll = design_rate_gain(v.j_xx, v.tau_m, td, pm_deg=60.0)
    _, kw_yaw = design_rate_gain(v.j_zz, v.tau_m, td, pm_deg=60.0)
    assert wc == pytest.approx(24.21, rel=1e-2)
    assert kw_roll == pytest.approx(0.0806, rel=1e-2)
    assert kw_yaw == pytest.approx(0.148, rel=1e-2)

    omega = np.logspace(0, 3, 2000)
    l_real = rate_loop_tf(omega, v.j_xx, params.one_axis.bode.kw, tau_m=v.tau_m, td=td)
    margins = bode_margins(omega, l_real)
    assert margins.wc is not None and margins.pm_deg is not None
    assert margins.wpc is not None and margins.gm_db is not None

    # Compare numerical PM against closed-form eq:pmdelay
    assert margins.pm_deg == pytest.approx(analytic_phase_margin_deg(margins.wc, v.tau_m, td), abs=0.1)
    assert margins.wc == pytest.approx(24.0, rel=0.02)
    assert margins.pm_deg == pytest.approx(60.0, abs=0.5)
    assert margins.wpc == pytest.approx(126.0, rel=0.02)
    assert margins.gm_db == pytest.approx(22.0, abs=0.5)


def test_m0_figure_reproduction_from_logs(tmp_path: Path) -> None:
    """Reproduce fig_pid_terms, fig_windup, fig_bode strictly from logged archives."""
    outputs = reproduce_m0_figures(out_dir=tmp_path, seed=42)

    for key in ("fig_pid_terms", "fig_windup", "fig_bode"):
        pdf = outputs[key]
        assert pdf.exists()
        assert pdf.stat().st_size > 1000
        assert pdf.read_bytes().startswith(b"%PDF")

    # Verify archive metadata contract (config, seed, git_revision)
    pid_log = outputs["log_dir"] / "m0_pid_pid.npz"
    arch = load_archive(pid_log)
    assert arch.metadata["seed"] == 42
    assert "git_revision" in arch.metadata
    assert "config" in arch.metadata and "vehicle" in arch.metadata["config"]
    assert "theta" in arch.series and "i" in arch.series
