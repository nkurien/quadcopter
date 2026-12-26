"""Parametrised analytic tests for Milestone M6 (linearisation, cascade Bode, step comparisons)."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from quadpoc.analysis import (
    analyze_cascade_loops,
    compare_log_with_linear,
    linearise_hover,
    linearise_hover_with_motors,
    plot_cascade_bode_from_log,
    plot_comparison_from_log,
    predict_gust_response_linear,
    predict_position_step_linear,
    reproduce_m6_outputs,
    save_cascade_report_archive,
)
from quadpoc.params import Params
from quadpoc.sim import (
    load_archive,
    run_scenario_s2,
    run_scenario_s3,
    run_scenario_s4,
    save_archive,
)


class TestAutomaticLinearisation:
    """Numerical Jacobian linearisation about hover matches analytic eq:lin_tf."""

    @pytest.mark.parametrize("yaw_deg", [0.0, 30.0, -90.0])
    def test_12_state_hover_linearisation_matches_analytic_matrices(
        self,
        params: Params,
        yaw_deg: float,
    ) -> None:
        # Arrange
        yaw0 = math.radians(yaw_deg)
        g = params.vehicle.gravity
        v = params.vehicle

        # Act
        model = linearise_hover(params, yaw0=yaw0)

        # Assert (p_dot = v, euler_dot = omega, eq:lin_trans, eq:lin_rot)
        assert model.A.shape == (12, 12)
        assert model.B.shape == (12, 4)
        np.testing.assert_allclose(model.A[0:3, 3:6], np.eye(3), atol=1e-9)
        np.testing.assert_allclose(model.A[6:9, 9:12], np.eye(3), atol=1e-9)
        assert model.A[3, 6] == pytest.approx(g * math.sin(yaw0), abs=1e-6)
        assert model.A[3, 7] == pytest.approx(g * math.cos(yaw0), abs=1e-6)
        assert model.A[4, 6] == pytest.approx(-g * math.cos(yaw0), abs=1e-6)
        assert model.A[4, 7] == pytest.approx(g * math.sin(yaw0), abs=1e-6)
        assert model.B[5, 0] == pytest.approx(1.0 / v.mass, rel=1e-7)
        assert model.B[9, 1] == pytest.approx(1.0 / v.j_xx, rel=1e-7)
        assert model.B[10, 2] == pytest.approx(1.0 / v.j_yy, rel=1e-7)
        assert model.B[11, 3] == pytest.approx(1.0 / v.j_zz, rel=1e-7)

    def test_12_state_linearisation_captures_linear_drag_and_siso_tf(
        self,
        params: Params,
    ) -> None:
        # Arrange
        drag_c = 0.25
        p_drag = dataclasses.replace(
            params,
            vehicle=dataclasses.replace(params.vehicle, drag_coeff=drag_c),
        )

        # Act
        model = linearise_hover(p_drag)
        tf_roll = model.siso_tf(state_idx=6, input_idx=1)  # phi / tau_x = 1 / (J_xx s^2)

        # Assert
        np.testing.assert_allclose(
            model.A[3:6, 3:6],
            -(drag_c / p_drag.vehicle.mass) * np.eye(3),
            atol=1e-8,
        )
        # Evaluate phi/tau_x at s = 1j * 10 rad/s -> -1 / (J_xx * 100)
        w = 10.0
        resp = np.polyval(tf_roll.num, 1j * w) / np.polyval(tf_roll.den, 1j * w)
        assert resp == pytest.approx(-1.0 / (p_drag.vehicle.j_xx * (w**2)), rel=1e-5)

    def test_16_state_linearisation_with_motors_extracts_four_motor_lag_poles(
        self,
        params: Params,
    ) -> None:
        # Arrange
        expected_pole = -1.0 / params.vehicle.tau_m

        # Act
        model = linearise_hover_with_motors(params)
        real_eigs = np.sort(model.eigenvalues().real)

        # Assert (4 motor lag poles at -1/tau_m = -50 s^-1, remaining 12 rigid-body poles at 0)
        assert model.A.shape == (16, 16)
        assert model.B.shape == (16, 4)
        np.testing.assert_allclose(real_eigs[:4], np.full(4, expected_pole), rtol=1e-5)
        np.testing.assert_allclose(real_eigs[4:], np.zeros(12), atol=1e-6)


class TestCascadeBodeAndMargins:
    """Multi-loop Bode analysis and cascade bandwidth separation (eq:cascade_rule)."""

    def test_default_gains_achieve_healthy_margins_and_bandwidth_separation(
        self,
        params: Params,
    ) -> None:
        # Arrange / Act
        report = analyze_cascade_loops(params)

        # Assert (all loops have PM > 45 deg and GM > 10 dB; outer/inner <= 0.5)
        for name, loop in report.loops.items():
            assert loop.margins.wc is not None, f"{name} missing crossover"
            assert loop.margins.pm_deg is not None
            assert loop.margins.pm_deg > 45.0, f"{name} PM too low: {loop.margins.pm_deg}"
            if loop.margins.gm_db is not None:
                assert loop.margins.gm_db > 10.0, f"{name} GM too low: {loop.margins.gm_db}"

        for pair, ratio in report.bandwidth_ratios.items():
            assert 0.05 < ratio < 0.5, f"{pair} ratio {ratio} violates eq:cascade_rule"

    def test_cascade_bode_archive_and_plot_round_trip(
        self,
        params: Params,
        tmp_path: Path,
    ) -> None:
        # Arrange
        report = analyze_cascade_loops(params)

        # Act
        log_path = save_cascade_report_archive(report, params, tmp_path / "bode.npz", seed=5)
        loaded = load_archive(log_path)
        pdf_path = plot_cascade_bode_from_log(log_path, tmp_path / "bode.pdf")

        # Assert
        assert loaded.metadata["seed"] == 5
        assert "rate_roll" in loaded.metadata["margins"]
        assert "position_xy/velocity_xy" in loaded.metadata["bandwidth_ratios"]
        assert pdf_path.exists()
        assert pdf_path.read_bytes().startswith(b"%PDF")


class TestPredictedVsSimulatedComparisons:
    """Linear step/gust predictions agree closely with nonlinear 6-DOF logs (M6)."""

    @pytest.mark.parametrize("axis", ["x", "z"])
    def test_linear_position_step_prediction_matches_s3_simulation(
        self,
        params: Params,
        tmp_path: Path,
        axis: str,
    ) -> None:
        # Arrange
        step_m = (1.0, 0.0, 0.0) if axis == "x" else (0.0, 0.0, 1.0)
        arch = run_scenario_s3(params, step_m=step_m, t_end=12.0)
        log_path = save_archive(arch, tmp_path / f"s3_{axis}.npz")

        # Act
        cmp = compare_log_with_linear(log_path, params, kind="position_step", axis=axis)
        pdf_path = plot_comparison_from_log(
            log_path,
            params,
            tmp_path / f"cmp_{axis}.pdf",
            kind="position_step",
            axis=axis,
        )

        # Assert (simulated 6-DOF trace tracks linear prediction within ~1 cm RMS and 5% settling)
        assert cmp.rms_err < 0.015
        assert cmp.sim_metrics is not None
        assert cmp.pred_metrics is not None
        assert cmp.sim_metrics.settling_time_2pct == pytest.approx(
            cmp.pred_metrics.settling_time_2pct,
            rel=0.05,
        )
        assert pdf_path.exists()
        assert pdf_path.read_bytes().startswith(b"%PDF")

    def test_linear_roll_step_and_gust_predictions_match_s2_and_s4_logs(
        self,
        params: Params,
        tmp_path: Path,
    ) -> None:
        # Arrange
        s2_log = save_archive(run_scenario_s2(params, t_end=1.5), tmp_path / "s2.npz")
        s4_log = save_archive(run_scenario_s4(params, t_end=28.0), tmp_path / "s4.npz")

        # Act
        cmp_s2 = compare_log_with_linear(s2_log, params, kind="roll_step")
        cmp_s4 = compare_log_with_linear(s4_log, params, kind="lateral_gust")
        t_pos, y_pos, m_pos = predict_position_step_linear(params, axis="y", t_end=12.0)
        _, y_gust = predict_gust_response_linear(params, t_end=28.0)

        # Assert
        assert cmp_s2.rms_err < 0.05  # < 0.05 deg RMS on 10 deg roll step
        assert cmp_s4.rms_err < 0.015  # < 1.5 cm RMS on 10% lateral gust
        assert t_pos.size == y_pos.size
        assert m_pos.settling_time_2pct < 10.0
        assert float(np.max(y_gust)) > 0.2
        assert float(y_gust[-1]) < 0.01

    def test_reproduce_m6_outputs_generates_all_logs_and_pdfs(
        self,
        params: Params,
        tmp_path: Path,
    ) -> None:
        # Arrange / Act
        outs = reproduce_m6_outputs(params=params, out_dir=tmp_path, seed=1)

        # Assert
        for key in ("bode_fig", "s2_cmp", "s3_cmp", "s4_cmp"):
            pdf = outs[key]
            assert pdf.exists()
            assert pdf.stat().st_size > 1000
            assert pdf.read_bytes().startswith(b"%PDF")
        assert outs["bode_log"].exists()
