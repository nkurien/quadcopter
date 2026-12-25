"""Parametrised acceptance tests for Milestone M4 (D filter, latency S7, saturation S6, lag S8)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quadpoc.analysis import (
    critical_rate_gain,
    measure_step_metrics,
    run_latency_sweep,
)
from quadpoc.attitude import quat_to_euler
from quadpoc.controllers import AntiWindupMode
from quadpoc.params import Params
from quadpoc.sensors import SensorSuite
from quadpoc.sim import run_rate_sim, run_scenario_s6, run_scenario_s8


class TestRateDTermAndFilter:
    """Rate-loop D-term lead compensation (ch09_tuning.tex) and D low-pass filter (eq:dfilter)."""

    def test_d_filter_suppresses_high_frequency_gyro_noise_amplification(
        self,
        params: Params,
    ) -> None:
        # Arrange (lead D gain Kd = Kw * tau_m under noisy 1 kHz gyro)
        kd_lead = params.gains.rate.kp[0] * params.vehicle.tau_m
        rms_by_cutoff: dict[float | None, float] = {}

        # Act
        for cutoff in (None, 80.0, 30.0):
            sensors = SensorSuite(params, seed=7)
            arch = run_rate_sim(
                params,
                omega_ref_fn=lambda _t: np.zeros(3),
                t_end=1.0,
                kd=(kd_lead, kd_lead, 0.0),
                d_cutoff_hz=cutoff,
                sensors=sensors,
                seed=7,
            )
            rms_by_cutoff[cutoff] = float(np.sqrt(np.mean(arch.series["tau_cmd"][:, 0] ** 2)))

        # Assert (filtering cuts torque chatter dramatically and monotonically with cutoff)
        assert rms_by_cutoff[80.0] < 0.4 * rms_by_cutoff[None]
        assert rms_by_cutoff[30.0] < rms_by_cutoff[80.0]

    def test_d_lead_compensation_cancels_motor_lag_and_reduces_ringing(
        self,
        params: Params,
    ) -> None:
        # Arrange (aggressive rate gain Kw = 0.25 rings with P-only due to tau_m = 20 ms)
        kw_high = 0.25
        kd_lead = kw_high * params.vehicle.tau_m
        target = 1.0

        # Act
        arch_p = run_rate_sim(
            params,
            omega_ref_fn=lambda _t: np.array([target, 0.0, 0.0]),
            t_end=0.5,
            kw=(kw_high, kw_high, 0.148),
            kd=(0.0, 0.0, 0.0),
        )
        arch_pd = run_rate_sim(
            params,
            omega_ref_fn=lambda _t: np.array([target, 0.0, 0.0]),
            t_end=0.5,
            kw=(kw_high, kw_high, 0.148),
            kd=(kd_lead, kd_lead, 0.0),
            d_cutoff_hz=120.0,
        )
        m_p = measure_step_metrics(arch_p.series["t"], arch_p.series["omega"][:, 0], target=target)
        m_pd = measure_step_metrics(
            arch_pd.series["t"],
            arch_pd.series["omega"][:, 0],
            target=target,
        )

        # Assert (lead D cuts overshoot substantially and settles faster)
        assert m_p.overshoot > 0.20
        assert m_pd.overshoot < 0.5 * m_p.overshoot
        assert m_pd.settling_time_2pct < m_p.settling_time_2pct


class TestAcceptanceScenarioS6:
    """Scenario S6: 60 deg step causing motor saturation with/without anti-windup."""

    @pytest.mark.parametrize(
        ("anti_windup", "max_overshoot", "min_overshoot"),
        [
            ("backcalc", 0.10, -0.05),
            ("clamp", 0.10, 0.0),
            ("none", 0.50, 0.10),
        ],
    )
    def test_saturated_60_deg_step_anti_windup_criterion(
        self,
        params: Params,
        anti_windup: AntiWindupMode,
        max_overshoot: float,
        min_overshoot: float,
    ) -> None:
        # Arrange
        step_deg = 60.0
        target_rad = math.radians(step_deg)

        # Act
        arch = run_scenario_s6(params, anti_windup=anti_windup, step_deg=step_deg)
        phi = np.array([quat_to_euler(q)[0] for q in arch.series["q"]])
        metrics = measure_step_metrics(arch.series["t"], phi, target=target_rad)

        # Assert
        assert bool(np.any(arch.series["saturated"]))
        assert min_overshoot < metrics.overshoot < max_overshoot


class TestAcceptanceScenarioS7:
    """Scenario S7: latency sweep (1 to 10 ms) matches eq:pmdelay and gain-margin onset."""

    def test_measured_phase_margin_follows_eq_pmdelay_from_1ms_to_10ms(
        self,
        params: Params,
    ) -> None:
        # Arrange
        delays = (0.001, 0.003, 0.006, 0.010)

        # Act
        points = run_latency_sweep(params, delays_s=delays)

        # Assert (simulated PM tracks eq:pmdelay within 1 deg and decreases monotonically)
        for pt in points:
            assert pt.measured_pm_deg == pytest.approx(pt.analytic_pm_deg, abs=1.0)
        pms = [pt.measured_pm_deg for pt in points]
        assert all(pms[i] > pms[i + 1] for i in range(len(pms) - 1))

    @pytest.mark.parametrize("latency_s", [0.006, 0.010])
    @pytest.mark.parametrize(("gain_scale", "expect_stable"), [(0.85, True), (1.15, False)])
    def test_instability_onset_matches_gain_margin_prediction(
        self,
        params: Params,
        latency_s: float,
        gain_scale: float,
        expect_stable: bool,
    ) -> None:
        # Arrange
        eff_td = latency_s + 0.5 * params.rates.dt_imu
        _, ku = critical_rate_gain(params.vehicle.j_xx, params.vehicle.tau_m, eff_td)
        kw = gain_scale * ku
        target = 0.2

        # Act
        arch = run_rate_sim(
            params,
            omega_ref_fn=lambda _t: np.array([target, 0.0, 0.0]),
            t_end=1.0,
            kw=(kw, kw, params.gains.rate.kp[2]),
            latency_s=latency_s,
            scenario="S7_instability_onset",
        )
        err = np.abs(arch.series["omega"][:, 0] - target)
        early_peak = float(np.max(err[400:1000]))
        late_peak = float(np.max(err[1400:]))

        # Assert
        if expect_stable:
            assert late_peak < 0.5 * early_peak
        else:
            assert late_peak > early_peak


class TestAcceptanceScenarioS8:
    """Scenario S8: single-loop PD motor-lag stability boundary Kp < Kd / tau_m (eq:KpKd)."""

    @pytest.mark.parametrize("tau_m", [0.010, 0.020, 0.040])
    @pytest.mark.parametrize(("kp_scale", "expect_stable"), [(0.80, True), (1.20, False)])
    def test_motor_lag_stability_boundary_matches_kd_over_tau_m(
        self,
        params: Params,
        tau_m: float,
        kp_scale: float,
        expect_stable: bool,
    ) -> None:
        # Arrange
        kd = 0.03
        kp_bound = kd / tau_m
        kp = kp_scale * kp_bound
        step_deg = 3.0
        target = math.radians(step_deg)

        # Act
        arch = run_scenario_s8(params, tau_m=tau_m, kp=kp, kd=kd, step_deg=step_deg, t_end=2.0)
        phi = np.array([quat_to_euler(q)[0] for q in arch.series["q"]])
        err = np.abs(phi - target)
        early_peak = float(np.max(err[1000:2000]))
        late_peak = float(np.max(err[3000:]))

        # Assert
        if expect_stable:
            assert late_peak < 0.7 * early_peak
        else:
            assert late_peak > 1.5 * early_peak
