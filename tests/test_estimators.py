"""Parametrised analytic and acceptance tests for Milestone M3 estimators (ch06_estimation.tex)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quadpoc.attitude import euler_to_quat, quat_to_euler, quat_to_R
from quadpoc.dynamics import RigidBodyState
from quadpoc.estimator import (
    ComplementaryEstimator,
    ComplementaryFilter1D,
    ComplementaryKFEstimator,
    KalmanAttitudeFilter1D,
    MahonyEstimator,
    PositionVelocityKF,
)
from quadpoc.params import Params
from quadpoc.sensors import SensorMeasurement, SensorSuite
from quadpoc.sim import run_scenario_s5, run_sim


class TestComplementaryFilterAnalytic:
    """Complementary filter bias offset b * tau (eq:cfbias, tab:tests)."""

    @pytest.mark.parametrize(
        ("bias_deg_s", "tau"),
        [
            (2.0, 1.5),
            (-1.5, 2.0),
            (3.0, 0.8),
        ],
    )
    def test_constant_gyro_bias_produces_steady_state_offset_b_tau(
        self,
        bias_deg_s: float,
        tau: float,
    ) -> None:
        # Arrange
        dt = 0.002
        bias = math.radians(bias_deg_s)
        cf = ComplementaryFilter1D(tau=tau, angle0=0.0)
        n_steps = round((10.0 * tau) / dt)

        # Act (true angle = 0, true rate = 0 -> gyro = bias, accel_angle = 0)
        est = 0.0
        for _ in range(n_steps):
            est = cf.update(gyro_rate=bias, accel_angle=0.0, dt=dt)

        # Assert (within 5% tolerance in tab:tests; exact discrete offset is b * tau)
        assert est == pytest.approx(bias * tau, rel=0.05)

    def test_3d_complementary_estimator_tracks_tilt_bias_offset_and_resets(
        self,
        params: Params,
    ) -> None:
        # Arrange
        dt = 0.002
        tau = 1.0
        g = params.vehicle.gravity
        bias = np.radians([1.5, -1.0, 0.0])
        est = ComplementaryEstimator(params, tau=tau)
        init = RigidBodyState.hover(p=(1.0, -0.5, 2.0), q=euler_to_quat(0.1, -0.1, 0.3))
        est.reset(init)

        # Act (static level truth with constant gyro bias; accel = [0, 0, g])
        out = None
        for k in range(round(8.0 / dt)):
            meas = SensorMeasurement(
                t=k * dt,
                gyro=bias.copy(),
                accel=np.array([0.0, 0.0, g]),
                yaw=0.25 if k % 2 == 0 else None,
                pos=np.array([1.0, -0.5, 2.0]) if k % 5 == 0 else None,
                vel=np.zeros(3) if k % 5 == 0 else None,
            )
            out = est.update(meas, dt)

        # Assert (steady-state tilt offset matches b * tau within 5%)
        assert out is not None
        euler = quat_to_euler(out.q)
        assert euler[0] == pytest.approx(bias[0] * tau, rel=0.05)
        assert euler[1] == pytest.approx(bias[1] * tau, rel=0.05)
        assert euler[2] == pytest.approx(0.25, abs=1e-2)
        np.testing.assert_allclose(out.p, [1.0, -0.5, 2.0], atol=1e-2)

    @pytest.mark.parametrize(("tau", "dt"), [(0.0, 0.001), (-1.0, 0.001), (1.0, 0.0)])
    def test_invalid_time_constants_raise(self, tau: float, dt: float) -> None:
        # Arrange / Act / Assert
        if tau <= 0.0:
            with pytest.raises(ValueError, match="tau must be positive"):
                ComplementaryFilter1D(tau=tau)
        else:
            cf = ComplementaryFilter1D(tau=tau)
            with pytest.raises(ValueError, match="dt must be positive"):
                cf.update(0.0, 0.0, dt=dt)


class TestOneAxisEstimatorComparison:
    """Reproduces the error ordering of fig:estimators (ch06_estimation.tex)."""

    def test_kf_removes_gyro_bias_and_outperforms_complementary_and_gyro(self) -> None:
        # Arrange (same signal & noise setup as fig:estimators in make_figures.py)
        rng = np.random.default_rng(3)
        dt = 0.002
        t_end = 30.0
        n = round(t_end / dt)
        t = np.arange(n, dtype=np.float64) * dt
        theta_true = math.radians(25.0) * np.sin(2.0 * math.pi * 0.25 * t) + math.radians(10.0) * (
            t > 15.0
        )
        omega_true = np.gradient(theta_true, dt)
        bias_true = math.radians(2.0)
        gyro = omega_true + bias_true + rng.normal(0.0, math.radians(0.5), n)
        acc = theta_true + rng.normal(0.0, math.radians(4.0), n)

        cf = ComplementaryFilter1D(tau=1.5)
        kf = KalmanAttitudeFilter1D(
            sigma_gyro=math.radians(0.5),
            sigma_bias_walk=math.radians(0.05),
            sigma_accel_angle=math.radians(4.0),
        )

        # Act
        g_only = np.cumsum(gyro) * dt
        cf_est = np.zeros(n)
        kf_est = np.zeros(n)
        for k in range(1, n):
            cf_est[k] = cf.update(float(gyro[k]), float(acc[k]), dt)
            kf_est[k], _ = kf.update(float(gyro[k]), float(acc[k]), dt)

        mask = t > 5.0
        rms_gyro = float(np.degrees(np.sqrt(np.mean((g_only[mask] - theta_true[mask]) ** 2))))
        rms_cf = float(np.degrees(np.sqrt(np.mean((cf_est[mask] - theta_true[mask]) ** 2))))
        rms_kf = float(np.degrees(np.sqrt(np.mean((kf_est[mask] - theta_true[mask]) ** 2))))

        # Assert (KF removes bias -> RMS ~ 0.25 deg vs CF ~ 3.0 deg vs gyro >> 20 deg)
        assert rms_kf < 0.6
        assert rms_cf == pytest.approx(3.0, abs=0.35)
        assert rms_kf < rms_cf < rms_gyro
        assert kf.bias == pytest.approx(bias_true, abs=math.radians(0.2))


class TestMahonyObserver:
    """Mahony SO(3) attitude and gyro-bias convergence (eq:mahony)."""

    @pytest.mark.parametrize(
        ("true_euler_deg", "bias_deg_s"),
        [
            ((12.0, -8.0, 20.0), (2.0, -1.5, 0.0)),
            ((-18.0, 14.0, -35.0), (-1.0, 2.5, 0.0)),
        ],
    )
    def test_converges_to_true_attitude_and_gyro_bias(
        self,
        params: Params,
        true_euler_deg: tuple[float, float, float],
        bias_deg_s: tuple[float, float, float],
    ) -> None:
        # Arrange
        dt = 0.002
        g = params.vehicle.gravity
        euler_rad = tuple(math.radians(a) for a in true_euler_deg)
        q_true = euler_to_quat(*euler_rad)
        bias_true = np.radians(bias_deg_s)
        f_body = quat_to_R(q_true).T @ np.array([0.0, 0.0, g])

        est = MahonyEstimator(params, use_pos_aiding=False)
        est.reset()  # starts level with zero bias

        # Act (15 s static with constant gyro bias and exact gravity)
        out = None
        for k in range(round(15.0 / dt)):
            meas = SensorMeasurement(
                t=k * dt,
                gyro=bias_true.copy(),
                accel=f_body.copy(),
                yaw=euler_rad[2],
            )
            out = est.update(meas, dt)

        # Assert
        assert out is not None
        est_euler = quat_to_euler(out.q)
        np.testing.assert_allclose(est_euler, euler_rad, atol=math.radians(0.1))
        np.testing.assert_allclose(est.bias[:2], bias_true[:2], atol=math.radians(0.05))

    def test_accel_gating_attenuates_high_g_disturbance(self, params: Params) -> None:
        # Arrange
        est_gated = MahonyEstimator(params, accel_gate=0.2, use_pos_aiding=False)
        est_ungated = MahonyEstimator(params, accel_gate=0.0, use_pos_aiding=False)
        # Sideways 5g impact spike (not gravity)
        meas = SensorMeasurement(
            t=0.0,
            gyro=np.zeros(3),
            accel=np.array([0.0, 5.0 * params.vehicle.gravity, params.vehicle.gravity]),
            yaw=0.0,
        )

        # Act
        out_gated = est_gated.update(meas, dt=0.01)
        out_ungated = est_ungated.update(meas, dt=0.01)
        roll_gated = abs(float(quat_to_euler(out_gated.q)[0]))
        roll_ungated = abs(float(quat_to_euler(out_ungated.q)[0]))

        # Assert
        assert roll_gated < 0.25 * roll_ungated


class TestPositionVelocityKF:
    """Translational Kalman filter tracking with noisy 100 Hz position updates."""

    def test_tracks_constant_acceleration_and_reduces_position_noise(self, params: Params) -> None:
        # Arrange
        rng = np.random.default_rng(17)
        dt = params.rates.dt_imu
        kf = PositionVelocityKF(
            accel_std=params.estimator.pos_kf_accel_std,
            pos_std=params.sensors.pos_noise_std,
            vel_std=params.sensors.vel_noise_std,
        )
        kf.reset(np.zeros(3), np.zeros(3))
        a_true = np.array([0.4, -0.2, 0.1])
        pos_errors = []

        # Act
        for k in range(1, round(5.0 / dt) + 1):
            t = k * dt
            p_true = 0.5 * a_true * (t**2)
            kf.predict(a_true + rng.normal(0.0, 0.05, size=3), dt)
            if k % (params.rates.position_ticks // params.rates.imu_ticks) == 0:
                kf.update_position(p_true + rng.normal(0.0, params.sensors.pos_noise_std, size=3))
            if t >= 1.0:
                pos_errors.append(kf.p - p_true)

        # Assert
        rms_err = float(np.sqrt(np.mean(np.sum(np.asarray(pos_errors) ** 2, axis=1))))
        assert rms_err < params.sensors.pos_noise_std

    def test_velocity_updates_converge_to_true_velocity(self, params: Params) -> None:
        # Arrange
        rng = np.random.default_rng(23)
        dt = params.rates.dt_imu
        kf = PositionVelocityKF(
            accel_std=params.estimator.pos_kf_accel_std,
            pos_std=params.sensors.pos_noise_std,
            vel_std=params.sensors.vel_noise_std,
        )
        kf.reset(np.zeros(3), np.array([2.0, -1.0, 0.5]))  # wrong initial velocity
        v_true = np.array([0.5, 0.3, -0.2])

        # Act
        for k in range(1, round(2.0 / dt) + 1):
            kf.predict(np.zeros(3), dt)
            if k % 10 == 0:
                kf.update_velocity(v_true + rng.normal(0.0, params.sensors.vel_noise_std, size=3))

        # Assert
        np.testing.assert_allclose(kf.v, v_true, atol=0.02)

    def test_complementary_kf_estimator_without_pos_aiding_estimates_bias(
        self,
        params: Params,
    ) -> None:
        # Arrange
        dt = 0.002
        g = params.vehicle.gravity
        euler_true = (math.radians(8.0), math.radians(-6.0), math.radians(15.0))
        q_true = euler_to_quat(*euler_true)
        bias_true = np.radians([1.5, -1.2, 0.0])
        f_body = quat_to_R(q_true).T @ np.array([0.0, 0.0, g])
        est = ComplementaryKFEstimator(params, use_pos_aiding=False)
        est.reset()

        # Act
        out = None
        for k in range(round(12.0 / dt)):
            meas = SensorMeasurement(
                t=k * dt,
                gyro=bias_true.copy(),
                accel=f_body.copy(),
                yaw=euler_true[2],
                pos=np.zeros(3) if k % 5 == 0 else None,
                vel=np.zeros(3) if k % 5 == 0 else None,
            )
            out = est.update(meas, dt)

        # Assert
        assert out is not None
        np.testing.assert_allclose(quat_to_euler(out.q), euler_true, atol=math.radians(0.15))
        np.testing.assert_allclose(est.bias[:2], bias_true[:2], atol=math.radians(0.1))


class TestAcceptanceScenarioS5:
    """Scenario S5: hover with noisy, biased IMU and estimator (tab:scenarios)."""

    @pytest.mark.parametrize("estimator_kind", ["mahony", "kf"])
    def test_scenario_s5_attitude_under_1deg_and_position_under_5cm(
        self,
        params: Params,
        estimator_kind: str,
    ) -> None:
        # Arrange / Act
        arch = run_scenario_s5(params, estimator_kind=estimator_kind, t_end=10.0, seed=3)
        t = arch.series["t"]
        mask = t >= 3.0
        e_true = np.array([quat_to_euler(q) for q in arch.series["q"][mask]])
        e_hat = np.array([quat_to_euler(q) for q in arch.series["q_hat"][mask]])

        att_est_rms_deg = float(np.degrees(np.sqrt(np.mean((e_hat[:, :2] - e_true[:, :2]) ** 2))))
        att_track_rms_deg = float(np.degrees(np.sqrt(np.mean(e_true[:, :2] ** 2))))
        pos_est_rms_m = float(
            np.sqrt(
                np.mean(np.sum((arch.series["p_hat"][mask] - arch.series["p"][mask]) ** 2, axis=1))
            )
        )

        # Assert (tab:scenarios S5: attitude RMS < 1 deg, position RMS < 5 cm)
        assert att_est_rms_deg < 1.0
        assert att_track_rms_deg < 1.0
        assert pos_est_rms_m < 0.05

    def test_scenario_s5_complementary_runs_and_rejects_invalid_kind(self, params: Params) -> None:
        # Arrange / Act
        arch = run_scenario_s5(params, estimator_kind="complementary", t_end=0.5, seed=1)

        # Assert
        assert arch.metadata["estimator"] == "ComplementaryEstimator"
        assert arch.series["q_hat"].shape[1] == 4
        with pytest.raises(ValueError, match="Unsupported estimator_kind"):
            run_scenario_s5(params, estimator_kind="unknown", t_end=0.1)


class _DropoutSensorSuite(SensorSuite):
    """SensorSuite wrapper that drops external position measurements in [dropout_t, resume_t)."""

    def __init__(
        self,
        params: Params,
        *,
        dropout_t: float,
        resume_t: float = math.inf,
        **kwargs,
    ) -> None:
        super().__init__(params, **kwargs)
        self.dropout_t = float(dropout_t)
        self.resume_t = float(resume_t)

    def sample(self, state, v_dot, dt, *, t=0.0, include_pos=False, include_vel=False):
        pos_available = (t < self.dropout_t) or (t >= self.resume_t)
        return super().sample(
            state,
            v_dot,
            dt,
            t=t,
            include_pos=include_pos and pos_available,
            include_vel=include_vel,
        )


class TestPositionAidingDropout:
    """Position-aiding dropout must decay stale manoeuvre acceleration rather than freezing."""

    @pytest.mark.parametrize("estimator_kind", ["mahony", "kf"])
    def test_stale_accel_decays_and_attitude_recovers_in_hover(
        self,
        params: Params,
        estimator_kind: str,
    ) -> None:
        # Arrange: learn 3 m/s^2 acceleration, then hover stationary with pos=None
        est = (
            MahonyEstimator(params)
            if estimator_kind == "mahony"
            else ComplementaryKFEstimator(params)
        )
        est.reset(RigidBodyState.hover())
        for k in range(100):
            t = k * 0.01
            est.accel_tracker.update(np.array([0.5 * 3.0 * t * t, 0.0, 0.0]), t, 0.01)
        assert float(est.accel_tracker.accel[0]) > 2.0

        # Act: 6 s of stationary hover without position updates (~5 filter time constants)
        out = None
        for k in range(6000):
            out = est.update(
                SensorMeasurement(
                    t=1.0 + k * 0.001,
                    gyro=np.zeros(3),
                    accel=np.array([0.0, 0.0, params.vehicle.gravity]),
                    yaw=0.0,
                    pos=None,
                ),
                0.001,
            )

        # Assert: stale acceleration decayed and attitude stayed level (< 1 deg vs 17.5 deg bug)
        assert out is not None
        assert abs(float(est.accel_tracker.accel[0])) < 0.05
        assert abs(math.degrees(float(quat_to_euler(out.q)[1]))) < 1.0
        assert est.position_lost

        # Valid position returns -> clears position_lost flag
        est.update(
            SensorMeasurement(
                t=7.0,
                gyro=np.zeros(3),
                accel=np.array([0.0, 0.0, params.vehicle.gravity]),
                yaw=0.0,
                pos=np.zeros(3),
            ),
            0.001,
        )
        assert not est.position_lost

    @pytest.mark.parametrize("estimator_kind", ["mahony", "kf"])
    @pytest.mark.parametrize("use_pos_aiding", [True, False])
    def test_position_lost_raises_when_position_never_arrives_or_aiding_is_off(
        self,
        params: Params,
        estimator_kind: str,
        use_pos_aiding: bool,
    ) -> None:
        est = (
            MahonyEstimator(params, use_pos_aiding=use_pos_aiding)
            if estimator_kind == "mahony"
            else ComplementaryKFEstimator(params, use_pos_aiding=use_pos_aiding)
        )
        est.reset(RigidBodyState.hover())

        # 60 ms without any position fix (> 50 ms timeout) must raise position_lost
        for k in range(60):
            est.update(
                SensorMeasurement(
                    t=k * 0.001,
                    gyro=np.zeros(3),
                    accel=np.array([0.0, 0.0, params.vehicle.gravity]),
                    yaw=0.0,
                    pos=None,
                ),
                0.001,
            )
        assert est.position_lost

        # Receiving a valid position sample clears position_lost even with pos aiding off
        est.update(
            SensorMeasurement(
                t=0.06,
                gyro=np.zeros(3),
                accel=np.array([0.0, 0.0, params.vehicle.gravity]),
                yaw=0.0,
                pos=np.zeros(3),
            ),
            0.001,
        )
        assert not est.position_lost

    def test_complementary_estimator_tracks_position_lost_flag(self, params: Params) -> None:
        est = ComplementaryEstimator(params)
        est.reset(RigidBodyState.hover())
        for k in range(60):
            est.update(
                SensorMeasurement(
                    t=k * 0.001,
                    gyro=np.zeros(3),
                    accel=np.array([0.0, 0.0, params.vehicle.gravity]),
                    yaw=0.0,
                    pos=None,
                ),
                0.001,
            )
        assert est.position_lost
        est.update(
            SensorMeasurement(
                t=0.06,
                gyro=np.zeros(3),
                accel=np.array([0.0, 0.0, params.vehicle.gravity]),
                yaw=0.0,
                pos=np.zeros(3),
            ),
            0.001,
        )
        assert not est.position_lost

    @pytest.mark.parametrize("seed", [1, 3])
    def test_mahony_permanent_dropout_during_5m_step_does_not_flip(
        self,
        params: Params,
        seed: int,
    ) -> None:
        # Arrange: cut position measurements 0.3 s into a 5 m step (previously flipped > 100 deg)
        p0 = np.array([0.0, 0.0, 1.0])
        p_target = np.array([5.0, 0.0, 1.0])
        sensors = _DropoutSensorSuite(params, dropout_t=0.3, seed=seed)

        # Act
        arch = run_sim(
            params,
            p_ref_fn=lambda _t: p_target,
            t_end=4.0,
            initial_state=RigidBodyState.hover(p=p0),
            sensors=sensors,
            estimator=MahonyEstimator(params),
            seed=seed,
            scenario="P0_2_dropout_mahony",
        )
        e_true = np.degrees([quat_to_euler(q)[:2] for q in arch.series["q"]])
        e_hat = np.degrees([quat_to_euler(q)[:2] for q in arch.series["q_hat"]])

        # Assert: stays upright (no flip/crash) with bounded estimation error
        assert float(np.max(np.abs(e_true))) < 35.0
        assert float(np.max(np.abs(e_hat - e_true))) < 30.0

    @pytest.mark.parametrize("estimator_kind", ["mahony", "kf"])
    @pytest.mark.parametrize("seed", [1, 3])
    def test_temporary_dropout_and_reconnect_during_5m_step_recovers(
        self,
        params: Params,
        estimator_kind: str,
        seed: int,
    ) -> None:
        # Arrange: 1 s position dropout [0.3, 1.3) s during a 5 m step, then reconnect
        p0 = np.array([0.0, 0.0, 1.0])
        p_target = np.array([5.0, 0.0, 1.0])
        sensors = _DropoutSensorSuite(params, dropout_t=0.3, resume_t=1.3, seed=seed)
        est = (
            MahonyEstimator(params)
            if estimator_kind == "mahony"
            else ComplementaryKFEstimator(params)
        )

        # Act
        arch = run_sim(
            params,
            p_ref_fn=lambda _t: p_target,
            t_end=6.0,
            initial_state=RigidBodyState.hover(p=p0),
            sensors=sensors,
            estimator=est,
            seed=seed,
            scenario=f"P0_2_window_dropout_{estimator_kind}",
        )
        t = arch.series["t"]
        e_true = np.degrees([quat_to_euler(q)[:2] for q in arch.series["q"]])
        e_hat = np.degrees([quat_to_euler(q)[:2] for q in arch.series["q_hat"]])
        late_err_deg = float(np.max(np.abs((e_hat - e_true)[t >= 4.0])))

        # Assert: survives dropout + reconnect without flip or reconnect spike
        assert float(np.max(np.abs(e_true))) < 55.0
        assert late_err_deg < 6.0


class TestEstimatorFaultHandling:
    """Non-finite sensor rejection, bounded hold latch, and zero-variance KF guard (P0.3)."""

    @pytest.mark.parametrize("estimator_kind", ["mahony", "kf", "complementary"])
    def test_nan_imu_sample_holds_state_latches_after_5ms_and_recovers(
        self,
        params: Params,
        estimator_kind: str,
    ) -> None:
        # Arrange
        if estimator_kind == "mahony":
            est = MahonyEstimator(params)
        elif estimator_kind == "kf":
            est = ComplementaryKFEstimator(params)
        else:
            est = ComplementaryEstimator(params)
        est.reset(RigidBodyState.hover(p=(0.0, 0.0, 1.0)))
        good_meas = SensorMeasurement(
            t=0.0,
            gyro=np.array([0.05, -0.02, 0.01]),
            accel=np.array([0.0, 0.0, params.vehicle.gravity]),
            yaw=0.0,
            pos=np.array([0.0, 0.0, 1.0]),
        )
        valid_out = est.update(good_meas, 0.001)

        # Act: 1 ms NaN sample stays unlatched; 6 ms (> 5 ms) latches fault
        nan_meas = SensorMeasurement(
            t=0.001,
            gyro=np.array([float("nan"), 0.0, 0.0]),
            accel=np.array([0.0, 0.0, params.vehicle.gravity]),
            yaw=0.0,
        )
        held1 = est.update(nan_meas, 0.001)
        assert est.fault_active
        assert not est.fault_latched
        np.testing.assert_array_equal(held1.q, valid_out.q)
        np.testing.assert_array_equal(held1.omega, valid_out.omega)

        for k in range(2, 7):
            held = est.update(
                SensorMeasurement(
                    t=k * 0.001,
                    gyro=np.array([float("nan"), 0.0, 0.0]),
                    accel=np.array([0.0, 0.0, params.vehicle.gravity]),
                    yaw=0.0,
                ),
                0.001,
            )
            assert np.all(np.isfinite(held.q))
            assert np.all(np.isfinite(held.omega))

        assert est.fault_latched

        # Valid data returns -> estimator resumes immediately while latch stays set
        resumed = est.update(good_meas, 0.001)
        assert np.all(np.isfinite(resumed.q))
        assert np.all(np.isfinite(resumed.omega))
        assert not est.fault_active
        assert est.fault_latched

        est.reset()
        assert not est.fault_latched

    def test_zero_variance_position_velocity_kf_does_not_divide_by_zero(self) -> None:
        # Arrange
        kf = PositionVelocityKF(accel_std=0.0, pos_std=0.0, vel_std=0.0)

        # Act
        kf.update_position(np.array([1.0, 2.0, 3.0]))
        kf.update_position(np.array([1.0, 2.0, 3.0]))
        kf.update_velocity(np.array([0.1, 0.2, 0.3]))
        kf.update_velocity(np.array([0.1, 0.2, 0.3]))

        # Assert
        assert np.all(np.isfinite(kf.p))
        assert np.all(np.isfinite(kf.v))
        assert np.all(np.isfinite(kf.P))

    @pytest.mark.parametrize("estimator_kind", ["mahony", "kf"])
    def test_nan_yaw_during_5m_step_does_not_freeze_imu_or_flip(
        self,
        params: Params,
        estimator_kind: str,
    ) -> None:
        # Arrange: inject 1 s of NaN yaw mid-step; gyro & accel remain valid
        class _NanYawSensors(SensorSuite):
            def sample(self, state, v_dot, dt, *, t=0.0, include_pos=False, include_vel=False):
                m = super().sample(
                    state,
                    v_dot,
                    dt,
                    t=t,
                    include_pos=include_pos,
                    include_vel=include_vel,
                )
                if 0.3 <= t < 1.3:
                    return SensorMeasurement(
                        t=m.t,
                        gyro=m.gyro,
                        accel=m.accel,
                        yaw=float("nan"),
                        pos=m.pos,
                        vel=m.vel,
                    )
                return m

        p0 = np.array([0.0, 0.0, 1.0])
        p_target = np.array([5.0, 0.0, 1.0])
        est = (
            MahonyEstimator(params)
            if estimator_kind == "mahony"
            else ComplementaryKFEstimator(params)
        )

        # Act
        arch = run_sim(
            params,
            p_ref_fn=lambda _t: p_target,
            t_end=4.0,
            initial_state=RigidBodyState.hover(p=p0),
            sensors=_NanYawSensors(params, seed=1),
            estimator=est,
            seed=1,
            scenario=f"P0_3_nan_yaw_{estimator_kind}",
        )
        e_true = np.degrees([quat_to_euler(q)[:2] for q in arch.series["q"]])

        # Assert: never freezes estimator or flips (previously 147 deg flip!)
        assert float(np.max(np.abs(e_true))) < 40.0
        assert est.aux_fault_count >= 900
        assert not est.fault_latched

    def test_kinematic_accel_tracker_does_not_predict_forward_on_first_sample(self) -> None:
        # Arrange: non-zero initial velocity; first sample at t=0 must NOT project forward by dt
        from quadpoc.estimator import KinematicAccelTracker

        tracker = KinematicAccelTracker(pos_std=0.01, jerk_std=1.5)
        tracker.reset(p0=np.array([1.0, 0.0, 0.0]), v0=np.array([5.0, 0.0, 0.0]))

        # Act: first sample at t=0 matches p0=[1, 0, 0] exactly
        accel = tracker.update(np.array([1.0, 0.0, 0.0]), t=0.0, default_dt=0.01)

        # Assert: zero innovation -> zero spurious acceleration kick on tick 0
        assert abs(float(accel[0])) < 1e-12
        assert tracker.x[0, 0] == pytest.approx(1.0, abs=1e-12)
