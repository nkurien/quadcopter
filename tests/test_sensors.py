"""Parametrised analytic tests for IMU and external sensors (ch06_estimation.tex)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from quadpoc.attitude import euler_to_quat, quat_to_R
from quadpoc.dynamics import RigidBodyState, f
from quadpoc.estimator import accel_tilt_angles
from quadpoc.params import Params
from quadpoc.sensors import SensorSuite


def _noiseless_params(params: Params) -> Params:
    sens = dataclasses.replace(
        params.sensors,
        gyro_noise_density=0.0,
        gyro_bias_walk=0.0,
        accel_noise_density=0.0,
        pos_noise_std=0.0,
        vel_noise_std=0.0,
    )
    return dataclasses.replace(params, sensors=sens)


class TestImuPhysicsModel:
    """Accelerometer specific force (eq:accel) and tilt extraction (eq:accangle)."""

    def test_hover_reads_plus_g_and_free_fall_reads_zero(self, params: Params) -> None:
        # Arrange
        p_clean = _noiseless_params(params)
        sensors = SensorSuite(p_clean, seed=0)
        state = RigidBodyState.hover()
        g = p_clean.vehicle.gravity

        # Act
        meas_hover = sensors.sample(state, np.zeros(3), dt=0.001)
        meas_fall = sensors.sample(state, np.array([0.0, 0.0, -g]), dt=0.001)

        # Assert
        np.testing.assert_allclose(meas_hover.accel, [0.0, 0.0, g], atol=1e-13)
        np.testing.assert_allclose(meas_fall.accel, np.zeros(3), atol=1e-13)

    @pytest.mark.parametrize(
        ("phi_deg", "theta_deg", "psi_deg"),
        [
            (15.0, -10.0, 0.0),
            (-25.0, 20.0, 45.0),
            (0.0, 30.0, -120.0),
        ],
    )
    def test_static_tilted_specific_force_inverts_to_exact_roll_pitch(
        self,
        params: Params,
        phi_deg: float,
        theta_deg: float,
        psi_deg: float,
    ) -> None:
        # Arrange
        p_clean = _noiseless_params(params)
        sensors = SensorSuite(p_clean, seed=0)
        phi, theta, psi = math.radians(phi_deg), math.radians(theta_deg), math.radians(psi_deg)
        state = RigidBodyState.hover(q=euler_to_quat(phi, theta, psi))

        # Act
        meas = sensors.sample(state, np.zeros(3), dt=0.001)
        phi_rec, theta_rec = accel_tilt_angles(meas.accel)

        # Assert
        assert phi_rec == pytest.approx(phi, abs=1e-12)
        assert theta_rec == pytest.approx(theta, abs=1e-12)
        assert meas.yaw == pytest.approx(psi, abs=1e-12)

    def test_drag_free_tilted_quadcopter_reads_thrust_axis_only(self, params: Params) -> None:
        # Arrange
        p_clean = _noiseless_params(params)
        sensors = SensorSuite(p_clean, seed=0)
        state = RigidBodyState.hover(q=euler_to_quat(0.3, -0.2, 0.4))
        T = 1.2 * p_clean.vehicle.hover_thrust
        v_dot = f(state, T, np.zeros(3), p_clean)[3:6]

        # Act
        meas = sensors.sample(state, v_dot, dt=0.001)

        # Assert (eq:accel caveat: drag-free quad senses [0, 0, T/m])
        expected = np.array([0.0, 0.0, T / p_clean.vehicle.mass])
        np.testing.assert_allclose(meas.accel, expected, atol=1e-12)
        assert quat_to_R(state.q).shape == (3, 3)


class TestSensorNoiseBiasAndReproducibility:
    """Discrete white-noise scaling (eq:noisedisc), RNG seeding, and sensor latency."""

    @pytest.mark.parametrize("dt", [0.001, 0.004])
    def test_gyro_and_accel_discrete_noise_matches_sigma_c_over_sqrt_dt(
        self,
        params: Params,
        dt: float,
    ) -> None:
        # Arrange
        sens_no_walk = dataclasses.replace(params.sensors, gyro_bias_walk=0.0)
        p_fixed = dataclasses.replace(params, sensors=sens_no_walk)
        sensors = SensorSuite(p_fixed, seed=42)
        state = RigidBodyState.hover()
        n_samples = 4000

        # Act
        gyro_samples = np.empty((n_samples, 3))
        accel_samples = np.empty((n_samples, 3))
        for k in range(n_samples):
            meas = sensors.sample(state, np.zeros(3), dt=dt, t=k * dt)
            gyro_samples[k] = meas.gyro
            accel_samples[k] = meas.accel

        # Assert (empirical std within 5% of sigma_c / sqrt(dt))
        expected_gyro_std = p_fixed.sensors.gyro_noise_density / math.sqrt(dt)
        expected_accel_std = p_fixed.sensors.accel_noise_density / math.sqrt(dt)
        assert float(np.std(gyro_samples)) == pytest.approx(expected_gyro_std, rel=0.05)
        assert float(np.std(accel_samples - np.array([0.0, 0.0, p_fixed.vehicle.gravity]))) == (
            pytest.approx(expected_accel_std, rel=0.05)
        )

    def test_seeded_sensor_suite_is_reproducible(self, params: Params) -> None:
        # Arrange
        s1 = SensorSuite(params, seed=99)
        s2 = SensorSuite(params, seed=99)
        state = RigidBodyState.hover()

        # Act
        m1 = [s1.sample(state, np.zeros(3), dt=0.001, include_pos=True) for _ in range(10)]
        m2 = [s2.sample(state, np.zeros(3), dt=0.001, include_pos=True) for _ in range(10)]

        # Assert
        for a, b in zip(m1, m2, strict=True):
            np.testing.assert_array_equal(a.gyro, b.gyro)
            np.testing.assert_array_equal(a.accel, b.accel)
            assert a.pos is not None
            assert b.pos is not None
            np.testing.assert_array_equal(a.pos, b.pos)

    @pytest.mark.parametrize("delay_ticks", [0, 3])
    def test_sensor_latency_delays_measurements_by_exact_ticks(
        self,
        params: Params,
        delay_ticks: int,
    ) -> None:
        # Arrange
        p_clean = _noiseless_params(params)
        dt = p_clean.rates.dt_imu
        sensors = SensorSuite(p_clean, seed=0, sensor_latency_s=delay_ticks * dt)

        # Act
        outputs = []
        for k in range(8):
            state = RigidBodyState(
                p=np.zeros(3),
                v=np.zeros(3),
                q=np.array([1.0, 0.0, 0.0, 0.0]),
                omega=np.array([float(k), 0.0, 0.0]),
            )
            outputs.append(sensors.sample(state, np.zeros(3), dt=dt, t=k * dt))

        # Assert
        for k, meas in enumerate(outputs):
            expected_rate = 0.0 if k < delay_ticks else float(k - delay_ticks)
            assert meas.gyro[0] == pytest.approx(expected_rate, abs=1e-12)

    def test_velocity_sensor_noise_reset_and_invalid_dt(self, params: Params) -> None:
        # Arrange
        sensors = SensorSuite(params, seed=5)
        state = RigidBodyState(
            p=np.zeros(3),
            v=np.array([1.0, -2.0, 0.5]),
            q=np.array([1.0, 0.0, 0.0, 0.0]),
            omega=np.zeros(3),
        )

        # Act
        m_first = sensors.sample(state, np.zeros(3), dt=0.001, include_vel=True)
        vel_samples = np.array(
            [
                sensors.sample(state, np.zeros(3), dt=0.001, include_vel=True).vel
                for _ in range(2000)
            ]
        )
        sensors.reset(seed=5)
        m_reset = sensors.sample(state, np.zeros(3), dt=0.001, include_vel=True)

        # Assert
        assert m_first.vel is not None
        assert m_reset.vel is not None
        np.testing.assert_array_equal(m_first.vel, m_reset.vel)
        assert float(np.std(vel_samples - state.v)) == pytest.approx(
            params.sensors.vel_noise_std,
            rel=0.08,
        )
        with pytest.raises(ValueError, match="dt must be positive"):
            sensors.sample(state, np.zeros(3), dt=0.0)

    def test_sensor_delay_buffer_does_not_duplicate_initial_position_or_velocity(
        self,
        params: Params,
    ) -> None:
        # Arrange
        p_clean = _noiseless_params(params)
        dt = p_clean.rates.dt_imu
        delay_ticks = 3
        sensors = SensorSuite(p_clean, seed=0, sensor_latency_s=delay_ticks * dt)
        state = RigidBodyState.hover(p=(1.0, 2.0, 3.0))

        # Act: emit pos and vel ONLY on tick 0
        outputs = [
            sensors.sample(
                state,
                np.zeros(3),
                dt=dt,
                t=k * dt,
                include_pos=(k == 0),
                include_vel=(k == 0),
            )
            for k in range(6)
        ]

        # Assert: pos/vel appear exactly once at k == delay_ticks, never duplicated at startup
        pos_ticks = [k for k, m in enumerate(outputs) if m.pos is not None]
        vel_ticks = [k for k, m in enumerate(outputs) if m.vel is not None]
        assert pos_ticks == [delay_ticks]
        assert vel_ticks == [delay_ticks]

    def test_sensor_rejects_negative_latency_and_mismatched_delay_dt(self, params: Params) -> None:
        with pytest.raises(ValueError, match="sensor_latency_s"):
            SensorSuite(params, seed=0, sensor_latency_s=-0.001)

        sensors = SensorSuite(params, seed=0, sensor_latency_s=0.003)
        with pytest.raises(ValueError, match="dt_imu"):
            sensors.sample(RigidBodyState.hover(), np.zeros(3), dt=0.004)

    def test_optional_yaw_noise_std_adds_gaussian_noise_when_nonzero(self, params: Params) -> None:
        assert params.sensors.yaw_noise_std == pytest.approx(0.0)
        p_yaw = dataclasses.replace(
            params,
            sensors=dataclasses.replace(params.sensors, yaw_noise_std=0.05),
        )
        sensors = SensorSuite(p_yaw, seed=11)
        state = RigidBodyState.hover()
        yaws = np.array([sensors.sample(state, np.zeros(3), dt=0.001).yaw for _ in range(2000)])
        assert float(np.std(yaws)) == pytest.approx(0.05, rel=0.08)
