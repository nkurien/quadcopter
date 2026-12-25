"""Analytic verification tests for 6-DOF rigid-body dynamics (ch03_dynamics.tex, tab:tests)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quadpoc.attitude import quat_to_euler
from quadpoc.dynamics import (
    RigidBodyState,
    angular_momentum_body,
    rotational_energy,
    step_rigid_body,
)
from quadpoc.params import load_params


def test_free_fall_matches_analytic_parabola() -> None:
    """Zero thrust free fall: z(t) = z0 - 0.5 * g * t^2 within 1e-9 m (tab:tests)."""
    params = load_params()
    dt = params.rates.dt
    t_end = 2.0
    n_steps = int(round(t_end / dt))
    z0 = 10.0

    state = RigidBodyState.hover(p=(1.0, -2.0, z0))
    tau_zero = np.zeros(3)
    for _ in range(n_steps):
        state = step_rigid_body(state, 0.0, tau_zero, dt, params)

    expected_z = z0 - 0.5 * params.vehicle.gravity * (t_end**2)
    expected_vz = -params.vehicle.gravity * t_end
    assert state.p[0] == pytest.approx(1.0, abs=1e-12)
    assert state.p[1] == pytest.approx(-2.0, abs=1e-12)
    assert state.p[2] == pytest.approx(expected_z, abs=1e-9)
    assert state.v[2] == pytest.approx(expected_vz, abs=1e-9)


def test_hover_equilibrium_constant_over_10s() -> None:
    """Hover (T = mg, tau = 0): state remains constant over 10 s within 1e-9 (tab:tests)."""
    params = load_params()
    dt = params.rates.dt
    n_steps = int(round(10.0 / dt))
    T_hover = params.vehicle.hover_thrust
    tau_zero = np.zeros(3)

    state0 = RigidBodyState.hover(p=(0.5, -0.3, 2.0))
    state = state0
    for _ in range(n_steps):
        state = step_rigid_body(state, T_hover, tau_zero, dt, params)

    np.testing.assert_allclose(state.p, state0.p, atol=1e-9)
    np.testing.assert_allclose(state.v, state0.v, atol=1e-9)
    np.testing.assert_allclose(state.q, state0.q, atol=1e-9)
    np.testing.assert_allclose(state.omega, state0.omega, atol=1e-9)


@pytest.mark.parametrize("method", ["rk4", "rk4_qexp"])
def test_torque_free_tumbling_conserves_energy_and_angular_momentum(method: str) -> None:
    """Torque-free tumbling conserves E_r and ||J omega|| to 1e-9 rel and ||q|| = 1 (tab:tests)."""
    params = load_params()
    dt = params.rates.dt
    n_steps = int(round(5.0 / dt))
    tau_zero = np.zeros(3)

    # Non-axisymmetric body rates excite gyroscopic coupling (J_zz - J_yy) * q * r != 0
    omega0 = np.array([1.5, -0.8, 2.2], dtype=np.float64)
    state = RigidBodyState(
        p=np.zeros(3),
        v=np.zeros(3),
        q=np.array([1.0, 0.0, 0.0, 0.0]),
        omega=omega0,
    )
    e0 = rotational_energy(state.omega, params)
    l0 = float(np.linalg.norm(angular_momentum_body(state.omega, params)))

    for _ in range(n_steps):
        state = step_rigid_body(state, 0.0, tau_zero, dt, params, method=method)

    e_final = rotational_energy(state.omega, params)
    l_final = float(np.linalg.norm(angular_momentum_body(state.omega, params)))

    assert e_final == pytest.approx(e0, rel=1e-9)
    assert l_final == pytest.approx(l0, rel=1e-9)
    assert float(np.linalg.norm(state.q)) == pytest.approx(1.0, abs=1e-12)
    # Confirm gyroscopic precession actually occurred (omega changed direction)
    assert not np.allclose(state.omega, omega0, atol=1e-2)


def test_rk4_and_rk4_qexp_agree_on_tumbling_attitude() -> None:
    """Compare RK4 quaternion integration against exact exponential propagation (ch11_simulation.tex)."""
    params = load_params()
    dt = params.rates.dt
    n_steps = int(round(2.0 / dt))
    tau_zero = np.zeros(3)

    s_rk4 = RigidBodyState(
        p=np.zeros(3),
        v=np.zeros(3),
        q=np.array([1.0, 0.0, 0.0, 0.0]),
        omega=np.array([1.2, -0.7, 1.8]),
    )
    s_exp = s_rk4
    for _ in range(n_steps):
        s_rk4 = step_rigid_body(s_rk4, 0.0, tau_zero, dt, params, method="rk4")
        s_exp = step_rigid_body(s_exp, 0.0, tau_zero, dt, params, method="rk4_qexp")

    # Dot product of unit quaternions gives cos(angle_error / 2)
    dot = abs(float(np.dot(s_rk4.q, s_exp.q)))
    angle_err = 2.0 * math.acos(min(1.0, dot))
    assert angle_err < 1e-6


def test_constant_torque_small_angle_rotation() -> None:
    """Constant principal-axis torque: omega = tau * t / J, angle = tau * t^2 / (2 J) (tab:tests)."""
    params = load_params()
    dt = params.rates.dt
    t_end = 0.5
    n_steps = int(round(t_end / dt))
    T_hover = params.vehicle.hover_thrust

    for axis_idx, j_axis in enumerate(params.vehicle.inertia):
        tau = np.zeros(3)
        tau[axis_idx] = 1e-3  # keeps final angle small (~0.04 rad ~ 2.4 deg)
        state = RigidBodyState.hover()
        for _ in range(n_steps):
            state = step_rigid_body(state, T_hover, tau, dt, params)

        expected_omega = tau[axis_idx] * t_end / j_axis
        expected_angle = 0.5 * tau[axis_idx] * (t_end**2) / j_axis
        euler = quat_to_euler(state.q)
        assert state.omega[axis_idx] == pytest.approx(expected_omega, rel=1e-4)
        assert euler[axis_idx] == pytest.approx(expected_angle, rel=1e-4)


def test_nonlinear_model_agrees_with_linearisation_for_small_angles() -> None:
    """Full 6-DOF simulation agrees with eq:lin_tf within 2% for < 5 deg attitude (tab:tests)."""
    params = load_params()
    dt = params.rates.dt
    t_end = 0.4
    n_steps = int(round(t_end / dt))
    g = params.vehicle.gravity
    T_hover = params.vehicle.hover_thrust

    # Constant pitch torque -> theta(t) = (tau_y / (2 J_yy)) t^2, x(t) = g * (tau_y / (24 J_yy)) t^4
    tau_y = 2.0e-3  # theta(0.4) = 0.053 rad (~3.06 deg < 5 deg)
    state = RigidBodyState.hover()
    for _ in range(n_steps):
        state = step_rigid_body(state, T_hover, np.array([0.0, tau_y, 0.0]), dt, params)

    theta_lin = 0.5 * (tau_y / params.vehicle.j_yy) * (t_end**2)
    x_lin = g * (tau_y / (24.0 * params.vehicle.j_yy)) * (t_end**4)
    euler = quat_to_euler(state.q)
    assert euler[1] < math.radians(5.0)
    assert euler[1] == pytest.approx(theta_lin, rel=0.02)
    assert state.p[0] == pytest.approx(x_lin, rel=0.02)

    # Constant roll torque -> phi(t) = (tau_x / (2 J_xx)) t^2, y(t) = -g * (tau_x / (24 J_xx)) t^4
    tau_x = 2.0e-3
    state = RigidBodyState.hover()
    for _ in range(n_steps):
        state = step_rigid_body(state, T_hover, np.array([tau_x, 0.0, 0.0]), dt, params)

    phi_lin = 0.5 * (tau_x / params.vehicle.j_xx) * (t_end**2)
    y_lin = -g * (tau_x / (24.0 * params.vehicle.j_xx)) * (t_end**4)
    euler = quat_to_euler(state.q)
    assert euler[0] == pytest.approx(phi_lin, rel=0.02)
    assert state.p[1] == pytest.approx(y_lin, rel=0.02)
