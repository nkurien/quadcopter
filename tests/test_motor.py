"""Analytic unit tests for motor lag, thrust mapping, and forward mixer (ch04_actuators.tex)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quadpoc.motor import MotorBank, mixing_matrix, motor_step, rotor_thrusts, thrusts_to_wrench
from quadpoc.params import Params, VehicleParams


class TestMotorDynamics:
    """First-order motor lag (eq:motorlag), command limits, and rotor inertia torque."""

    def test_step_response_reaches_63_2_percent_at_tau_m(self, params: Params) -> None:
        # Arrange
        dt = params.rates.dt
        tau_m = params.vehicle.tau_m
        n_steps = round(tau_m / dt)
        cmd = np.full(4, 2000.0)
        omega = np.zeros(4)

        # Act
        for _ in range(n_steps):
            omega, _ = motor_step(cmd, omega, dt, params)

        # Assert
        expected = (1.0 - math.exp(-1.0)) * cmd
        assert n_steps * dt == pytest.approx(tau_m, abs=1e-12)
        np.testing.assert_allclose(omega, expected, rtol=1e-12)
        np.testing.assert_allclose(omega / cmd, 0.6321205588, atol=1e-3)

    def test_command_clamping_to_motor_speed_limits(self, params: Params) -> None:
        # Arrange
        v = params.vehicle
        omega = np.full(4, v.omega_hover)
        cmd = np.array([-500.0, 0.0, 5000.0, v.omega_max])

        # Act
        for _ in range(2000):
            omega, _ = motor_step(cmd, omega, v.tau_m / 20.0, params)

        # Assert
        expected = [v.omega_min, v.omega_min, v.omega_max, v.omega_max]
        np.testing.assert_allclose(omega, expected, atol=1e-6)

    def test_motor_bank_initializes_at_hover_and_applies_optional_rotor_inertia(
        self,
        params: Params,
    ) -> None:
        # Arrange
        v_jr = VehicleParams(**{**params.vehicle.__dict__, "rotor_inertia": 2.0e-5})
        bank_hover = MotorBank(params)
        bank_jr = MotorBank(v_jr, omega0=v_jr.omega_hover, include_rotor_inertia=True)
        bank_no_jr = MotorBank(v_jr, omega0=v_jr.omega_hover, include_rotor_inertia=False)
        cmd = np.array(
            [
                v_jr.omega_hover + 100.0,
                v_jr.omega_hover - 100.0,
                v_jr.omega_hover + 100.0,
                v_jr.omega_hover - 100.0,
            ]
        )

        # Act
        T_hover, tau_hover = bank_hover.wrench()
        _, tau_with_jr = bank_jr.step(cmd, params.rates.dt)
        _, tau_no_jr = bank_no_jr.step(cmd, params.rates.dt)

        # Assert
        assert T_hover == pytest.approx(params.vehicle.hover_thrust, rel=1e-12)
        np.testing.assert_allclose(tau_hover, np.zeros(3), atol=1e-14)
        assert tau_with_jr[2] < tau_no_jr[2]
        assert rotor_thrusts(bank_jr.omega, v_jr).shape == (4,)

        # Default MotorBank enables rotor_inertia when configured (P1.3)
        bank_default = MotorBank(v_jr, omega0=v_jr.omega_hover)
        _, tau_default = bank_default.step(cmd, params.rates.dt)
        np.testing.assert_allclose(tau_default, tau_with_jr, atol=1e-14)

    def test_zero_lag_instant_step_reset_and_validation(self, params: Params) -> None:
        # Arrange
        v_inst = VehicleParams(**{**params.vehicle.__dict__, "tau_m": 0.0})
        init_omega = np.array([1000.0, 1200.0, 1400.0, 1600.0])
        bank = MotorBank(v_inst, omega0=init_omega)
        cmd = np.array([1800.0, 1900.0, 2000.0, 2100.0])

        # Act
        bank.step(cmd, dt=0.001)
        after_step = bank.omega.copy()
        bank.reset(0.0)

        # Assert
        np.testing.assert_allclose(after_step, cmd)
        np.testing.assert_allclose(bank.omega, np.zeros(4))
        with pytest.raises(ValueError, match="dt must be positive"):
            motor_step(cmd, init_omega, dt=0.0, params=v_inst)
        with pytest.raises(ValueError, match="Expected 4 rotor speeds"):
            MotorBank(v_inst, omega0=np.zeros(3))


class TestForwardMixingMatrix:
    """X-frame mixing matrix orthogonality and axis sign conventions (eq:mixer_forward)."""

    def test_mixing_matrix_rows_are_orthogonal(self, params: Params) -> None:
        # Arrange
        v = params.vehicle
        D_expected = np.diag([4.0, 4.0 * v.a**2, 4.0 * v.a**2, 4.0 * v.kappa**2])

        # Act
        M = mixing_matrix(params)

        # Assert
        np.testing.assert_allclose(M @ M.T, D_expected, atol=1e-14)

    @pytest.mark.parametrize(
        ("delta_thrusts", "active_axis"),
        [
            (np.array([0.1, 0.1, -0.1, -0.1]), 0),  # left motors up -> +tau_x (roll)
            (np.array([-0.1, 0.1, 0.1, -0.1]), 1),  # rear motors up -> +tau_y (pitch nose down)
            (np.array([-0.1, 0.1, -0.1, 0.1]), 2),  # CW pair up -> +tau_z (CCW yaw reaction)
        ],
    )
    def test_motor_differential_produces_pure_axis_torque(
        self,
        params: Params,
        delta_thrusts: np.ndarray,
        active_axis: int,
    ) -> None:
        # Arrange
        base = np.full(4, params.vehicle.hover_thrust_per_motor)

        # Act
        total_thrust, tau = thrusts_to_wrench(base + delta_thrusts, params)

        # Assert
        assert total_thrust == pytest.approx(params.vehicle.hover_thrust, rel=1e-12)
        assert tau[active_axis] > 0.0
        for idx in range(3):
            if idx != active_axis:
                assert abs(tau[idx]) < 1e-14
