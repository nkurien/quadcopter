"""Analytic unit tests for motor lag, thrust mapping, and forward mixer (ch04_actuators.tex, tab:tests)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quadpoc.motor import MotorBank, mixing_matrix, motor_step, rotor_thrusts, thrusts_to_wrench
from quadpoc.params import VehicleParams, load_params


def test_motor_step_response_reaches_63_2_percent_at_tau_m() -> None:
    """First-order motor step response: omega(tau_m) = (1 - 1/e) * omega_cmd within 1e-3 (tab:tests)."""
    params = load_params()
    dt = params.rates.dt
    tau_m = params.vehicle.tau_m
    n_steps = int(round(tau_m / dt))
    assert n_steps * dt == pytest.approx(tau_m, abs=1e-12)

    cmd = np.full(4, 2000.0)
    omega = np.zeros(4)
    for _ in range(n_steps):
        omega, _ = motor_step(cmd, omega, dt, params)

    expected = (1.0 - math.exp(-1.0)) * cmd
    np.testing.assert_allclose(omega, expected, rtol=1e-12)
    np.testing.assert_allclose(omega / cmd, 0.6321205588, atol=1e-3)


def test_motor_command_clamping_to_limits() -> None:
    params = load_params()
    v = params.vehicle
    omega = np.full(4, v.omega_hover)
    cmd = np.array([-500.0, 0.0, 5000.0, v.omega_max])

    for _ in range(2000):  # 1 s >> tau_m = 0.02 s
        omega, _ = motor_step(cmd, omega, v.tau_m / 20.0, params)

    np.testing.assert_allclose(omega, [v.omega_min, v.omega_min, v.omega_max, v.omega_max], atol=1e-6)


def test_forward_mixer_signs_and_orthogonality() -> None:
    """Verify eq:mixer_forward sign checks and row orthogonality (ch04_actuators.tex, ch05_allocation.tex)."""
    params = load_params()
    v = params.vehicle
    M = mixing_matrix(params)
    D = np.diag([4.0, 4.0 * v.a**2, 4.0 * v.a**2, 4.0 * v.kappa**2])
    np.testing.assert_allclose(M @ M.T, D, atol=1e-14)

    base = np.full(4, v.hover_thrust_per_motor)
    T0, tau0 = thrusts_to_wrench(base, params)
    assert T0 == pytest.approx(v.hover_thrust, rel=1e-12)
    np.testing.assert_allclose(tau0, np.zeros(3), atol=1e-14)

    # Raising left motors (M1, M2) -> positive roll tau_x
    _, tau_roll = thrusts_to_wrench(base + np.array([0.1, 0.1, -0.1, -0.1]), params)
    assert tau_roll[0] > 0.0 and abs(tau_roll[1]) < 1e-14 and abs(tau_roll[2]) < 1e-14

    # Raising rear motors (M2, M3) -> positive pitch tau_y (nose down)
    _, tau_pitch = thrusts_to_wrench(base + np.array([-0.1, 0.1, 0.1, -0.1]), params)
    assert tau_pitch[1] > 0.0 and abs(tau_pitch[0]) < 1e-14 and abs(tau_pitch[2]) < 1e-14

    # Raising clockwise pair (M2, M4) -> positive yaw tau_z (reaction torque is CCW)
    _, tau_yaw = thrusts_to_wrench(base + np.array([-0.1, 0.1, -0.1, 0.1]), params)
    assert tau_yaw[2] > 0.0 and abs(tau_yaw[0]) < 1e-14 and abs(tau_yaw[1]) < 1e-14


def test_motor_bank_hover_and_optional_rotor_inertia_torque() -> None:
    params = load_params()
    bank = MotorBank(params)
    T, tau = bank.wrench()
    assert T == pytest.approx(params.vehicle.hover_thrust, rel=1e-12)
    np.testing.assert_allclose(tau, np.zeros(3), atol=1e-14)

    # With rotor inertia enabled, accelerating CCW pair (M1, M3) adds negative reaction torque on yaw
    v_jr = VehicleParams(
        **{**params.vehicle.__dict__, "rotor_inertia": 2.0e-5}
    )
    bank_jr = MotorBank(v_jr, omega0=v_jr.omega_hover, include_rotor_inertia=True)
    cmd = np.array([v_jr.omega_hover + 100.0, v_jr.omega_hover - 100.0,
                    v_jr.omega_hover + 100.0, v_jr.omega_hover - 100.0])
    _, tau_with_jr = bank_jr.step(cmd, params.rates.dt)

    bank_no_jr = MotorBank(v_jr, omega0=v_jr.omega_hover, include_rotor_inertia=False)
    _, tau_no_jr = bank_no_jr.step(cmd, params.rates.dt)

    assert tau_with_jr[2] < tau_no_jr[2]
    assert rotor_thrusts(bank_jr.omega, v_jr).shape == (4,)
