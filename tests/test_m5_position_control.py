"""Parametrised analytic and acceptance tests for Milestone M5 (position & altitude control)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from quadpoc.analysis import measure_step_metrics, plot_position_from_log
from quadpoc.attitude import quat_to_euler, quat_to_R
from quadpoc.controllers import CascadedController, thrust_vector_to_attitude
from quadpoc.dynamics import RigidBodyState
from quadpoc.estimator import ComplementaryKFEstimator, MahonyEstimator
from quadpoc.params import Params
from quadpoc.sensors import SensorSuite
from quadpoc.sim import (
    run_scenario_s3,
    run_scenario_s4,
    run_sim,
    save_archive,
)


class TestThrustVectorToAttitude:
    """Thrust-vector attitude reference construction (eq:Fdes, eq:Tzdes, eq:Rdes)."""

    @pytest.mark.parametrize(
        ("a_des", "yaw_deg"),
        [
            (np.array([0.0, 0.0, 0.0]), 0.0),
            (np.array([2.0, 0.0, 0.0]), 0.0),
            (np.array([0.0, -1.5, 1.0]), 45.0),
            (np.array([-1.0, 2.0, -0.5]), -120.0),
        ],
    )
    def test_produces_valid_so3_aligned_with_desired_force(
        self,
        params: Params,
        a_des: np.ndarray,
        yaw_deg: float,
    ) -> None:
        # Arrange
        yaw = math.radians(yaw_deg)
        f_des = params.vehicle.mass * (a_des + np.array([0.0, 0.0, params.vehicle.gravity]))

        # Act
        thrust, q_ref, R_des = thrust_vector_to_attitude(a_des, yaw, params)

        # Assert (R_des in SO(3), T * R_des @ e3 == F_des, and heading aligned)
        np.testing.assert_allclose(R_des.T @ R_des, np.eye(3), atol=1e-14)
        assert np.linalg.det(R_des) == pytest.approx(1.0, abs=1e-14)
        np.testing.assert_allclose(quat_to_R(q_ref), R_des, atol=1e-12)
        np.testing.assert_allclose(thrust * R_des[:, 2], f_des, atol=1e-12)
        assert thrust == pytest.approx(float(np.linalg.norm(f_des)), rel=1e-12)

    @pytest.mark.parametrize("max_tilt_deg", [15.0, 25.0])
    def test_tilt_clamp_caps_thrust_vector_inclination(
        self,
        params: Params,
        max_tilt_deg: float,
    ) -> None:
        # Arrange (huge horizontal acceleration requesting > 60 deg tilt)
        a_huge = np.array([20.0, 15.0, 0.0])
        max_tilt = math.radians(max_tilt_deg)

        # Act
        _, _, R_des = thrust_vector_to_attitude(a_huge, 0.0, params, max_tilt_rad=max_tilt)
        tilt = math.acos(min(1.0, max(-1.0, float(R_des[2, 2]))))

        # Assert
        assert tilt == pytest.approx(max_tilt, abs=1e-12)


class TestAcceptanceScenarioS3:
    """Scenario S3: 1 m position step (overshoot < 5%, settle < 10 s, tilt < 15 deg)."""

    @pytest.mark.parametrize(
        ("step_m", "axis_idx"),
        [
            ((1.0, 0.0, 0.0), 0),
            ((0.0, 1.0, 0.0), 1),
            ((0.0, 0.0, 1.0), 2),
        ],
    )
    def test_1m_position_step_meets_overshoot_settling_and_tilt_limits(
        self,
        params: Params,
        step_m: tuple[float, float, float],
        axis_idx: int,
    ) -> None:
        # Arrange
        p0 = np.array([0.0, 0.0, 1.0])

        # Act
        arch = run_scenario_s3(params, step_m=step_m, t_end=12.0)
        delta_p = arch.series["p"][:, axis_idx] - p0[axis_idx]
        metrics = measure_step_metrics(arch.series["t"], delta_p, target=1.0)
        tilts_deg = np.degrees(
            np.arccos(np.clip([quat_to_R(q)[2, 2] for q in arch.series["q"]], -1.0, 1.0))
        )

        # Assert
        assert metrics.overshoot < 0.05
        assert metrics.settling_time_2pct < 10.0
        assert float(np.max(tilts_deg)) < 15.0
        # Altitude holds tightly during horizontal steps
        if axis_idx in (0, 1):
            assert float(np.max(np.abs(arch.series["p"][:, 2] - 1.0))) < 0.02


class TestAcceptanceScenarioS4:
    """Scenario S4: constant lateral force of 10% weight from t = 5 s (tab:scenarios)."""

    def test_lateral_gust_rejected_with_exact_steady_tilt_and_linear_recovery(
        self,
        params: Params,
    ) -> None:
        # Arrange
        gust_frac = 0.10
        gust_time = 5.0
        p0 = np.array([0.0, 0.0, 1.0])
        g = params.vehicle.gravity
        kpp = params.gains.position.kp[1]
        kvp = params.gains.velocity.kp[1]
        kvi = params.gains.velocity.ki[1]
        # Exact linear outer-loop gust impulse response (Y(s) = (0.1 g) / (s^3 + kvp s^2 + ...))
        lin_den = [1.0, kvp, kvp * kpp + kvi, kvi * kpp]
        _, y_lin = signal.impulse(
            signal.TransferFunction([gust_frac * g], lin_den),
            T=np.linspace(0.0, 22.0, 2201),
        )
        lin_err_20s = float(y_lin[2000])

        # Act
        arch = run_scenario_s4(params, gust_fraction=gust_frac, gust_time=gust_time, t_end=28.0)
        t = arch.series["t"]
        p = arch.series["p"]
        pos_err_20s = float(np.linalg.norm(p[t >= gust_time + 20.0][0] - p0))
        pos_err_22s = float(np.linalg.norm(p[t >= gust_time + 22.0][0] - p0))
        steady_roll_deg = math.degrees(float(quat_to_euler(arch.series["q"][-1])[0]))

        # Assert
        expected_tilt_deg = math.degrees(math.atan(gust_frac))
        assert steady_roll_deg == pytest.approx(expected_tilt_deg, abs=0.1)
        assert pos_err_20s == pytest.approx(lin_err_20s, rel=0.05)
        assert pos_err_22s < 0.01  # below 1 cm (exact linear crossing at 21.4 s)
        assert float(np.max(np.abs(p[:, 2] - 1.0))) < 0.02


class TestFullCascadeIntegrationAndPlotting:
    """Full 4-layer noisy hover (S5 closed-loop position hold) and log-driven plotting."""

    def test_noisy_biased_4layer_hover_holds_attitude_and_position_within_s5(
        self,
        params: Params,
    ) -> None:
        # Arrange
        p0 = np.array([0.0, 0.0, 1.0])
        bias = (math.radians(1.5), math.radians(-1.0), math.radians(0.5))
        sensors = SensorSuite(params, seed=3, gyro_bias_init=bias)
        est = MahonyEstimator(params)
        ctrl = CascadedController(params)

        # Act
        arch = run_sim(
            params,
            p_ref_fn=lambda _t: p0,
            t_end=12.0,
            initial_state=RigidBodyState.hover(p=p0),
            sensors=sensors,
            estimator=est,
            controller=ctrl,
            seed=3,
            scenario="S5_full_cascade_hover",
        )
        mask = arch.series["t"] >= 4.0
        e_true = np.array([quat_to_euler(q)[:2] for q in arch.series["q"][mask]])
        e_hat = np.array([quat_to_euler(q)[:2] for q in arch.series["q_hat"][mask]])
        att_rms_deg = float(np.degrees(np.sqrt(np.mean((e_hat - e_true) ** 2))))
        pos_track_rms_m = float(
            np.sqrt(np.mean(np.sum((arch.series["p"][mask] - p0) ** 2, axis=1)))
        )

        # Assert (both attitude estimation < 1 deg and true position tracking < 5 cm)
        assert att_rms_deg < 1.0
        assert pos_track_rms_m < 0.05

    @pytest.mark.parametrize("seed", [1, 3, 7])
    def test_complementary_kf_4layer_hover_and_5m_step_are_stable(
        self,
        params: Params,
        seed: int,
    ) -> None:
        # Arrange
        p0 = np.array([0.0, 0.0, 1.0])
        p_target = np.array([5.0, 0.0, 1.0])
        bias = (math.radians(1.5), math.radians(-1.0), math.radians(0.5))

        # Act: 4-layer hover with gyro bias
        arch_hover = run_sim(
            params,
            p_ref_fn=lambda _t: p0,
            t_end=10.0,
            initial_state=RigidBodyState.hover(p=p0),
            sensors=SensorSuite(params, seed=seed, gyro_bias_init=bias),
            estimator=ComplementaryKFEstimator(params),
            seed=seed,
            scenario="P0_1_kf_hover",
        )
        mask = arch_hover.series["t"] >= 4.0
        e_true = np.degrees([quat_to_euler(q)[:2] for q in arch_hover.series["q"][mask]])
        e_hat = np.degrees([quat_to_euler(q)[:2] for q in arch_hover.series["q_hat"][mask]])
        att_rms_deg = float(np.sqrt(np.mean((e_hat - e_true) ** 2)))
        settled_max_tilt_deg = float(np.max(np.abs(e_true)))

        # Act: 4-layer 5 m step with gyro bias
        arch_step = run_sim(
            params,
            p_ref_fn=lambda _t: p_target,
            t_end=10.0,
            initial_state=RigidBodyState.hover(p=p0),
            sensors=SensorSuite(params, seed=seed, gyro_bias_init=bias),
            estimator=ComplementaryKFEstimator(params),
            seed=seed,
            scenario="P0_1_kf_5m_step",
        )
        step_eulers = np.degrees([quat_to_euler(q)[:2] for q in arch_step.series["q"]])
        step_max_tilt_deg = float(np.max(np.abs(step_eulers)))
        step_final_err_m = float(np.linalg.norm(arch_step.series["p"][-1] - p_target))

        # Assert
        assert att_rms_deg < 1.0
        assert settled_max_tilt_deg < 2.0
        assert step_max_tilt_deg < 40.0
        assert step_final_err_m < 0.10

    @pytest.mark.parametrize("seed", [1, 3, 7])
    def test_complementary_kf_4layer_10m_step_reaches_target_without_flipping(
        self,
        params: Params,
        seed: int,
    ) -> None:
        # Arrange
        p0 = np.array([0.0, 0.0, 1.0])
        p_target = np.array([10.0, 0.0, 1.0])
        bias = (math.radians(1.5), math.radians(-1.0), math.radians(0.5))

        # Act: 4-layer 10 m step with gyro bias
        arch = run_sim(
            params,
            p_ref_fn=lambda _t: p_target,
            t_end=15.0,
            initial_state=RigidBodyState.hover(p=p0),
            sensors=SensorSuite(params, seed=seed, gyro_bias_init=bias),
            estimator=ComplementaryKFEstimator(params),
            seed=seed,
            scenario="P0_1_kf_10m_step",
        )
        eulers_deg = np.degrees([quat_to_euler(q)[:2] for q in arch.series["q"]])
        max_tilt_deg = float(np.max(np.abs(eulers_deg)))
        final_err_m = float(np.linalg.norm(arch.series["p"][-1] - p_target))

        # Assert: reaches target cleanly without flipping on all seeds
        assert max_tilt_deg < 50.0
        assert final_err_m < 0.15

    def test_position_plot_renders_strictly_from_saved_log(
        self,
        params: Params,
        tmp_path: Path,
    ) -> None:
        # Arrange
        arch = run_scenario_s3(params, t_end=1.0, seed=0)
        log_path = save_archive(arch, tmp_path / "s3.npz")

        # Act
        pdf = plot_position_from_log(log_path, tmp_path / "s3.pdf")

        # Assert
        assert pdf.exists()
        assert pdf.stat().st_size > 1000
        assert pdf.read_bytes().startswith(b"%PDF")


class TestVelocityLoopAntiWindupAndThrustCap:
    """3-D velocity anti-windup and thrust capping under large manoeuvres (P0.4)."""

    def test_large_climb_and_descent_respect_thrust_cap_without_windup_overshoot(
        self,
        params: Params,
    ) -> None:
        # Arrange
        t_max_total = 4.0 * params.vehicle.t_max_per_motor

        # Act: 20 m climb (z: 1 -> 21 m) and 15 m descent (z: 20 -> 5 m)
        arch_up = run_sim(
            params,
            p_ref_fn=lambda _t: np.array([0.0, 0.0, 21.0]),
            t_end=15.0,
            initial_state=RigidBodyState.hover(p=(0.0, 0.0, 1.0)),
            scenario="P0_4_climb_20m",
        )
        arch_dn = run_sim(
            params,
            p_ref_fn=lambda _t: np.array([0.0, 0.0, 5.0]),
            t_end=15.0,
            initial_state=RigidBodyState.hover(p=(0.0, 0.0, 20.0)),
            scenario="P0_4_descent_15m",
        )
        climb_overshoot_m = float(np.max(arch_up.series["p"][:, 2]) - 21.0)
        descent_undershoot_m = float(5.0 - np.min(arch_dn.series["p"][:, 2]))
        max_thrust_cmd = float(np.max(arch_up.series["T_cmd"]))

        # Assert (previously: 5.53 m climb overshoot, 45.2 N thrust, 1.45 m descent undershoot)
        assert max_thrust_cmd <= t_max_total + 1e-6
        assert climb_overshoot_m < 1.0
        assert descent_undershoot_m < 0.5

    def test_large_horizontal_step_and_strong_gust_prevent_tilt_clamp_windup(
        self,
        params: Params,
    ) -> None:
        # Arrange
        p0 = np.array([0.0, 0.0, 1.0])

        def strong_gust(t: float) -> np.ndarray:
            if 1.0 <= t < 5.0:
                return np.array([0.0, 0.7 * params.vehicle.hover_thrust, 0.0])
            return np.zeros(3)

        # Act: 50 m horizontal step & 0.7g sustained lateral gust (> tan(30 deg)*g)
        arch_50 = run_sim(
            params,
            p_ref_fn=lambda _t: np.array([50.0, 0.0, 1.0]),
            t_end=25.0,
            initial_state=RigidBodyState.hover(p=p0),
            scenario="P0_4_step_50m",
        )
        arch_gust = run_sim(
            params,
            p_ref_fn=lambda _t: p0,
            t_end=20.0,
            initial_state=RigidBodyState.hover(p=p0),
            f_ext_fn=strong_gust,
            scenario="P0_4_gust_0p7g",
        )
        overshoot_50m_frac = float(np.max(arch_50.series["p"][:, 0]) - 50.0) / 50.0
        min_y_after_gust = float(np.min(arch_gust.series["p"][:, 1]))

        # Assert (previously: 36.3% overshoot on 50 m step, -17.5 m slingshot after 0.7g gust)
        assert overshoot_50m_frac < 0.05
        assert min_y_after_gust > -2.0
