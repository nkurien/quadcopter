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
from quadpoc.params import Params
from quadpoc.sim import euler_step, load_archive, rk4_step, run_one_axis


class TestIntegratorConvergence:
    """Numerical integration convergence orders and energy behavior (ch11_simulation.tex)."""

    @pytest.mark.parametrize(
        ("step_fn", "min_slope", "max_slope", "adds_energy"),
        [
            (euler_step, 0.95, 1.25, True),
            (rk4_step, 3.95, 4.05, False),
        ],
    )
    def test_harmonic_oscillator_convergence_order(
        self,
        step_fn,
        min_slope: float,
        max_slope: float,
        adds_energy: bool,
    ) -> None:
        # Arrange
        t_end = 10.0
        exact = np.array([math.cos(t_end), -math.sin(t_end)])
        hs = np.array([0.1, 0.05, 0.02, 0.01, 0.005])

        def rhs(y: np.ndarray) -> np.ndarray:
            return np.array([y[1], -y[0]], dtype=np.float64)

        # Act
        errors = []
        final_norms = []
        for h in hs:
            n = round(t_end / h)
            y = np.array([1.0, 0.0], dtype=np.float64)
            for _ in range(n):
                y = step_fn(rhs, y, float(h))
            errors.append(float(np.linalg.norm(y - exact)))
            final_norms.append(float(np.linalg.norm(y)))
        slope = float(np.polyfit(np.log(hs), np.log(errors), 1)[0])

        # Assert
        assert min_slope < slope < max_slope
        if adds_energy:
            assert all(norm > 1.0 for norm in final_norms)


class TestOneAxisResponse:
    """Single-axis PD overshoot, disturbance rejection, and anti-windup (ch07_control.tex)."""

    @pytest.mark.parametrize(("kp", "kd", "b"), [(60.0, 2.0, 0.5), (40.0, 4.0, 0.5)])
    def test_second_order_pd_step_matches_analytic_overshoot(
        self,
        kp: float,
        kd: float,
        b: float,
    ) -> None:
        # Arrange
        metrics = second_order_metrics(kp=kp, kd=kd, b=b)
        step_rad = math.radians(10.0)
        pid = PID(PIDConfig(kp=kp, ki=0.0, kd=kd))

        # Act
        arch = run_one_axis(
            pid,
            ref_fn=lambda _t: step_rad,
            inertia=1.0,
            damping=b,
            dt=0.0005,
            t_end=5.0,
        )
        measured_mp = (float(np.max(arch.series["theta"])) - step_rad) / step_rad

        # Assert
        assert metrics.wn == pytest.approx(math.sqrt(kp))
        assert metrics.zeta == pytest.approx((b + kd) / (2.0 * math.sqrt(kp)))
        assert measured_mp == pytest.approx(metrics.overshoot, rel=1e-2)

    def test_pd_leaves_steady_state_offset_under_constant_disturbance(self, params: Params) -> None:
        # Arrange
        oa = params.one_axis
        pt = oa.pid_terms
        ctrl = PID(PIDConfig(kp=pt.kp, ki=0.0, kd=pt.kd))

        def ref_fn(t: float) -> float:
            return pt.step_rad if t >= pt.step_time else 0.0

        def dist_fn(t: float) -> float:
            return pt.disturbance_rad_s2 if t >= pt.disturbance_time else 0.0

        # Act
        arch = run_one_axis(
            ctrl,
            ref_fn=ref_fn,
            dist_fn=dist_fn,
            inertia=oa.inertia,
            damping=oa.damping,
            dt=oa.dt,
            t_end=6.0,
        )
        steady_error = float(arch.series["theta"][-1] - pt.step_rad)

        # Assert
        assert steady_error == pytest.approx(pt.disturbance_rad_s2 / pt.kp, rel=1e-3)

    def test_pid_rejects_constant_disturbance_with_integral_term(self, params: Params) -> None:
        # Arrange
        oa = params.one_axis
        pt = oa.pid_terms
        ctrl = PID(PIDConfig(kp=pt.kp, ki=pt.ki, kd=pt.kd, anti_windup="none"))

        def ref_fn(t: float) -> float:
            return pt.step_rad if t >= pt.step_time else 0.0

        def dist_fn(t: float) -> float:
            return pt.disturbance_rad_s2 if t >= pt.disturbance_time else 0.0

        # Act (run to t=15 s so dominant slow pole ~ -Ki/Kp = -0.5 s^-1 settles)
        arch = run_one_axis(
            ctrl,
            ref_fn=ref_fn,
            dist_fn=dist_fn,
            inertia=oa.inertia,
            damping=oa.damping,
            dt=oa.dt,
            t_end=15.0,
        )

        # Assert
        assert abs(float(arch.series["theta"][-1] - pt.step_rad)) < math.radians(0.01)
        assert float(arch.series["i"][-1]) == pytest.approx(-pt.disturbance_rad_s2, rel=1e-3)

    @pytest.mark.parametrize(
        ("mode", "min_overshoot", "max_overshoot"),
        [
            ("none", 1.0, 2.0),
            ("clamp", 0.05, 0.30),
            ("backcalc", -0.01, 0.01),
        ],
    )
    def test_anti_windup_modes_on_saturated_step(
        self,
        params: Params,
        mode: str,
        min_overshoot: float,
        max_overshoot: float,
    ) -> None:
        # Arrange
        oa = params.one_axis
        wu = oa.windup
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

        # Act
        arch = run_one_axis(
            ctrl,
            ref_fn=lambda _t: wu.step_rad,
            inertia=oa.inertia,
            damping=oa.damping,
            dt=oa.dt,
            t_end=wu.t_end,
        )
        overshoot = (float(np.max(arch.series["theta"])) - wu.step_rad) / wu.step_rad

        # Assert
        assert min_overshoot < overshoot < max_overshoot


class TestStabilityAndLQR:
    """Routh-Hurwitz bounds (eq:routh_pid, eq:KpKd) and LQR double integrator (eq:lqr_pd)."""

    @pytest.mark.parametrize(("scale", "expect_stable"), [(0.9, True), (1.1, False)])
    def test_routh_pid_stability_boundary(self, scale: float, expect_stable: bool) -> None:
        # Arrange
        b, kd, kp = 0.5, 8.0, 60.0
        ki_crit = routh_pid_limit(b=b, kd=kd, kp=kp)
        ki = scale * ki_crit
        step = math.radians(5.0)
        ctrl = PID(PIDConfig(kp=kp, ki=ki, kd=kd, anti_windup="none"))

        # Act
        poles = pid_closed_loop_poles(b=b, kp=kp, ki=ki, kd=kd)
        arch = run_one_axis(
            ctrl,
            ref_fn=lambda _t: step,
            inertia=1.0,
            damping=b,
            dt=0.0005,
            t_end=10.0,
        )
        err = np.abs(arch.series["theta"] - step)
        early_peak = float(np.max(err[4000:8000]))
        late_peak = float(np.max(err[16000:]))

        # Assert
        assert ki_crit == pytest.approx(510.0)
        if expect_stable:
            assert float(np.max(poles.real)) < 0.0
            assert late_peak < 0.5 * early_peak
        else:
            assert float(np.max(poles.real)) > 0.0
            assert late_peak > 2.0 * early_peak

    @pytest.mark.parametrize("kd", [0.02, 0.05])
    @pytest.mark.parametrize(("scale", "expect_stable"), [(0.99, True), (1.05, False)])
    def test_pd_motor_lag_stability_bound(
        self,
        params: Params,
        kd: float,
        scale: float,
        expect_stable: bool,
    ) -> None:
        # Arrange
        j_xx = params.vehicle.j_xx
        tau_m = params.vehicle.tau_m
        bound = pd_motor_lag_limit(kd, tau_m)

        # Act
        poles = pd_motor_lag_poles(j_xx, tau_m, scale * bound, kd)
        max_real = float(np.max(poles.real))

        # Assert
        assert (max_real < 0.0) is expect_stable

    @pytest.mark.parametrize(("q", "r"), [(4.0, 1.0), (1.0, 0.25), (16.0, 2.0), (0.5, 3.0)])
    def test_lqr_closed_form_matches_are_and_universal_damping(self, q: float, r: float) -> None:
        # Arrange / Act
        k_closed = lqr_double_integrator(q, r)
        k_are = solve_lqr_double_integrator_are(q, r)
        metrics = second_order_metrics(kp=float(k_closed[0]), kd=float(k_closed[1]), b=0.0)

        # Assert
        np.testing.assert_allclose(k_closed, k_are, rtol=1e-12, atol=1e-12)
        assert metrics.zeta == pytest.approx(1.0 / math.sqrt(2.0), rel=1e-12)

    def test_lqr_pd_step_response_matches_analytic_overshoot(self) -> None:
        # Arrange
        k_lqr = lqr_double_integrator(16.0, 1.0)
        step = math.radians(10.0)
        ctrl = PID(PIDConfig(kp=float(k_lqr[0]), ki=0.0, kd=float(k_lqr[1])))

        # Act
        arch = run_one_axis(
            ctrl,
            ref_fn=lambda _t: step,
            inertia=1.0,
            damping=0.0,
            dt=0.0005,
            t_end=6.0,
        )
        measured_mp = (float(np.max(arch.series["theta"])) - step) / step

        # Assert
        assert measured_mp == pytest.approx(math.exp(-math.pi), rel=1e-2)


class TestBodeAndM0Figures:
    """Rate-loop frequency margins (eq:Lreal, eq:pmdelay, eq:Kw) and M0 log-driven plots."""

    @pytest.mark.parametrize(("axis", "expected_kw"), [("j_xx", 0.0806), ("j_zz", 0.148)])
    def test_rate_gain_design_matches_ch09(
        self,
        params: Params,
        axis: str,
        expected_kw: float,
    ) -> None:
        # Arrange
        inertia = getattr(params.vehicle, axis)

        # Act
        wc, kw = design_rate_gain(
            inertia, params.vehicle.tau_m, params.rates.latency_s, pm_deg=60.0
        )

        # Assert
        assert wc == pytest.approx(24.21, rel=1e-2)
        assert kw == pytest.approx(expected_kw, rel=1e-2)

    def test_bode_margins_match_analytic_phase_margin(self, params: Params) -> None:
        # Arrange
        v = params.vehicle
        td = params.rates.latency_s
        omega = np.logspace(0, 3, 2000)

        # Act
        l_real = rate_loop_tf(omega, v.j_xx, params.one_axis.bode.kw, tau_m=v.tau_m, td=td)
        margins = bode_margins(omega, l_real)

        # Assert
        assert margins.wc is not None
        assert margins.pm_deg is not None
        assert margins.wpc is not None
        assert margins.gm_db is not None
        assert margins.pm_deg == pytest.approx(
            analytic_phase_margin_deg(margins.wc, v.tau_m, td),
            abs=0.1,
        )
        assert margins.wc == pytest.approx(24.0, rel=0.02)
        assert margins.pm_deg == pytest.approx(60.0, abs=0.5)
        assert margins.wpc == pytest.approx(126.0, rel=0.02)
        assert margins.gm_db == pytest.approx(22.0, abs=0.5)

    def test_m0_figure_reproduction_from_logs(self, params: Params, tmp_path: Path) -> None:
        # Arrange / Act
        outputs = reproduce_m0_figures(params=params, out_dir=tmp_path, seed=42)
        pid_arch = load_archive(outputs["log_dir"] / "m0_pid_pid.npz")

        # Assert
        for key in ("fig_pid_terms", "fig_windup", "fig_bode"):
            pdf = outputs[key]
            assert pdf.exists()
            assert pdf.stat().st_size > 1000
            assert pdf.read_bytes().startswith(b"%PDF")
        assert pid_arch.metadata["seed"] == 42
        assert "git_revision" in pid_arch.metadata
        assert "vehicle" in pid_arch.metadata["config"]
        assert "theta" in pid_arch.series
        assert "i" in pid_arch.series
