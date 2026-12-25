"""Parametrised analytic and acceptance tests for Milestone M2 (rate & attitude control)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from quadpoc.analysis import (
    animate_quadcopter_from_log,
    measure_step_metrics,
    plot_attitude_step_from_log,
    predict_roll_step_linear,
)
from quadpoc.attitude import euler_to_quat, quat_from_axis_angle, quat_to_euler
from quadpoc.controllers import AttitudeRateController, quaternion_attitude_error
from quadpoc.dynamics import RigidBodyState
from quadpoc.estimator import PerfectEstimator
from quadpoc.params import Params
from quadpoc.sim import (
    DelayBuffer,
    load_archive,
    run_attitude_sim,
    run_scenario_s1,
    run_scenario_s2,
    save_archive,
)


class TestQuaternionAttitudeError:
    """Shortest-path quaternion error law 2 * sgn(w_e) * u_e (eq:attq)."""

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_identical_attitudes_have_zero_error_across_double_cover(self, sign: float) -> None:
        # Arrange
        q_ref = euler_to_quat(0.3, -0.2, 0.5)
        q_est = sign * q_ref

        # Act
        err = quaternion_attitude_error(q_est, q_ref)

        # Assert
        np.testing.assert_allclose(err, np.zeros(3), atol=1e-14)

    @pytest.mark.parametrize(
        ("axis_idx", "angle_rad"),
        [
            (0, 0.05),
            (1, -0.04),
            (2, 0.08),
        ],
    )
    def test_small_single_axis_rotation_matches_signed_angle(
        self,
        axis_idx: int,
        angle_rad: float,
    ) -> None:
        # Arrange
        axis = np.zeros(3)
        axis[axis_idx] = 1.0
        q_est = np.array([1.0, 0.0, 0.0, 0.0])
        q_ref = quat_from_axis_angle(axis, angle_rad)

        # Act
        err = quaternion_attitude_error(q_est, q_ref)

        # Assert (2 * sin(angle / 2) matches angle to O(angle^3))
        expected = np.zeros(3)
        expected[axis_idx] = 2.0 * math.sin(0.5 * angle_rad)
        np.testing.assert_allclose(err, expected, atol=1e-14)

    def test_negative_scalar_part_takes_shortest_path(self) -> None:
        # Arrange
        q_est = np.array([1.0, 0.0, 0.0, 0.0])
        q_ref_pos = euler_to_quat(math.radians(20.0), 0.0, 0.0)
        q_ref_neg = -q_ref_pos  # same physical orientation, negative w_e

        # Act
        err_pos = quaternion_attitude_error(q_est, q_ref_pos)
        err_neg = quaternion_attitude_error(q_est, q_ref_neg)

        # Assert
        np.testing.assert_allclose(err_neg, err_pos, atol=1e-14)
        assert err_neg[0] > 0.0


class TestPerfectEstimatorAndDelayBuffer:
    """Truth pass-through estimator isolation and fixed-depth latency buffer."""

    def test_perfect_estimator_returns_isolated_copy(self) -> None:
        # Arrange
        state = RigidBodyState.hover(p=(1.0, 2.0, 3.0))
        est_mod = PerfectEstimator()

        # Act
        est = est_mod.update(state, dt=0.001)
        state.p[0] = 99.0

        # Assert
        assert est.p[0] == pytest.approx(1.0)
        np.testing.assert_allclose(est.v, np.zeros(3))
        np.testing.assert_allclose(est.q, [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(est.omega, np.zeros(3))

    @pytest.mark.parametrize("depth", [0, 1, 6])
    def test_delay_buffer_shifts_sequence_by_exact_depth(self, depth: int) -> None:
        # Arrange
        init = np.array([0.0, 0.0])
        buf = DelayBuffer(depth=depth, initial_value=init)
        inputs = [np.array([float(k), -float(k)]) for k in range(1, 10)]

        # Act
        outputs = [buf.push_pop(val) for val in inputs]

        # Assert
        for k, out in enumerate(outputs):
            expected = init if k < depth else inputs[k - depth]
            np.testing.assert_allclose(out, expected)


class TestAttitudeRateController:
    """Cascaded attitude-P + rate-PID controller gain wiring (tab:gains)."""

    @pytest.mark.parametrize(
        ("axis_idx", "angle_rad"),
        [
            (0, 0.02),
            (1, -0.03),
            (2, 0.05),
        ],
    )
    def test_attitude_loop_scales_quaternion_error_by_axis_gain(
        self,
        params: Params,
        axis_idx: int,
        angle_rad: float,
    ) -> None:
        # Arrange
        ctrl = AttitudeRateController(params)
        est = PerfectEstimator().update(RigidBodyState.hover(), dt=params.rates.dt_imu)
        axis = np.zeros(3)
        axis[axis_idx] = 1.0
        q_ref = quat_from_axis_angle(axis, angle_rad)

        # Act
        omega_ref = ctrl.update_attitude(est, q_ref, dt=params.rates.dt_attitude)

        # Assert
        expected_mag = params.gains.attitude.kp[axis_idx] * 2.0 * math.sin(0.5 * angle_rad)
        assert omega_ref[axis_idx] == pytest.approx(expected_mag, rel=1e-12)
        for j in range(3):
            if j != axis_idx:
                assert abs(omega_ref[j]) < 1e-14


class TestAcceptanceScenariosM2:
    """Acceptance scenarios S1 and S2 from ch12_validation.tex (tab:scenarios)."""

    def test_scenario_s1_hover_position_error_below_1mm_after_5s(self, params: Params) -> None:
        # Arrange / Act
        arch = run_scenario_s1(params, t_end=5.0)
        pos_err = float(np.linalg.norm(arch.series["p"][-1] - np.array([0.0, 0.0, 1.0])))
        final_euler = quat_to_euler(arch.series["q"][-1])

        # Assert
        assert pos_err < 1e-3
        np.testing.assert_allclose(final_euler, np.zeros(3), atol=1e-9)
        assert not bool(np.any(arch.series["saturated"]))

    @pytest.mark.parametrize(
        ("enable_rate_integrator", "expected_ts_s"),
        [
            (False, 0.37),  # P rate loop matches ch09_tuning.tex 0.37 s prediction
            (True, 0.425),  # PI rate loop (tab:gains) matches 6th-order linear model
        ],
    )
    def test_scenario_s2_roll_step_matches_linear_model_prediction(
        self,
        params: Params,
        enable_rate_integrator: bool,
        expected_ts_s: float,
    ) -> None:
        # Arrange
        step_deg = 10.0
        target_rad = math.radians(step_deg)
        ctrl = AttitudeRateController(params, enable_rate_integrator=enable_rate_integrator)
        q_roll = euler_to_quat(target_rad, 0.0, 0.0)
        _, _, lin_metrics = predict_roll_step_linear(
            params,
            t_end=1.5,
            include_rate_integrator=enable_rate_integrator,
        )

        # Act
        arch = run_attitude_sim(
            params,
            q_ref_fn=lambda _t: q_roll,
            t_end=1.5,
            initial_state=RigidBodyState.hover(p=(0.0, 0.0, 1.0)),
            controller=ctrl,
            scenario="S2_roll_step_test",
        )
        euler = np.array([quat_to_euler(q) for q in arch.series["q"]])
        sim_metrics = measure_step_metrics(arch.series["t"], euler[:, 0], target=target_rad)

        # Assert (overshoot < 5%, settling within 10% of expected and within 2% of linear model)
        assert sim_metrics.overshoot < 0.05
        assert sim_metrics.settling_time_2pct == pytest.approx(expected_ts_s, rel=0.10)
        assert sim_metrics.settling_time_2pct == pytest.approx(
            lin_metrics.settling_time_2pct,
            rel=0.02,
        )
        # Off-axis coupling stays negligible
        assert float(np.max(np.abs(euler[:, 1]))) < math.radians(0.1)
        assert float(np.max(np.abs(euler[:, 2]))) < math.radians(0.1)

    @pytest.mark.parametrize(
        ("euler_deg", "axis_idx", "max_settle_s"),
        [
            ((0.0, 10.0, 0.0), 1, 0.50),
            ((0.0, 0.0, 15.0), 2, 1.50),
        ],
    )
    def test_pitch_and_yaw_attitude_steps_settle_cleanly(
        self,
        params: Params,
        euler_deg: tuple[float, float, float],
        axis_idx: int,
        max_settle_s: float,
    ) -> None:
        # Arrange
        euler_rad = tuple(math.radians(a) for a in euler_deg)
        q_ref = euler_to_quat(*euler_rad)
        target = euler_rad[axis_idx]

        # Act
        arch = run_attitude_sim(
            params,
            q_ref_fn=lambda _t: q_ref,
            t_end=2.0,
            initial_state=RigidBodyState.hover(p=(0.0, 0.0, 1.0)),
        )
        angles = np.array([quat_to_euler(q) for q in arch.series["q"]])
        metrics = measure_step_metrics(arch.series["t"], angles[:, axis_idx], target=target)

        # Assert
        assert metrics.overshoot < 0.05
        assert metrics.settling_time_2pct < max_settle_s


class TestM2LogPlottingAndAnimation:
    """Log-driven step plot and 3-D quadcopter animation (CLAUDE.md, M2)."""

    def test_step_plot_and_3d_animation_render_strictly_from_saved_log(
        self,
        params: Params,
        tmp_path: Path,
    ) -> None:
        # Arrange
        arch = run_scenario_s2(params, t_end=0.4, seed=7)
        log_path = save_archive(arch, tmp_path / "s2.npz")

        # Act
        loaded = load_archive(log_path)
        pdf_path = plot_attitude_step_from_log(log_path, tmp_path / "s2.pdf")
        gif_path = animate_quadcopter_from_log(log_path, tmp_path / "s2.gif", fps=10)

        # Assert
        assert loaded.metadata["seed"] == 7
        assert loaded.metadata["scenario"] == "S2_roll_step_perfect"
        assert "git_revision" in loaded.metadata
        assert pdf_path.exists()
        assert pdf_path.read_bytes().startswith(b"%PDF")
        assert isinstance(gif_path, Path)
        assert gif_path.exists()
        assert gif_path.read_bytes().startswith(b"GIF8")
