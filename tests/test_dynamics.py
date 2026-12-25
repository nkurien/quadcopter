"""Analytic verification tests for 6-DOF rigid-body dynamics (ch03_dynamics.tex, tab:tests)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from quadpoc.attitude import quat_to_euler
from quadpoc.dynamics import (
    IntegrationMethod,
    RigidBodyState,
    angular_momentum_body,
    rotational_energy,
    step_rigid_body,
)
from quadpoc.params import Params


class TestTranslationalDynamics:
    """Free fall and hover equilibrium analytic checks (tab:tests)."""

    def test_free_fall_matches_analytic_parabola(self, params: Params) -> None:
        # Arrange
        dt = params.rates.dt
        t_end = 2.0
        n_steps = round(t_end / dt)
        z0 = 10.0
        state = RigidBodyState.hover(p=(1.0, -2.0, z0))
        tau_zero = np.zeros(3)

        # Act
        for _ in range(n_steps):
            state = step_rigid_body(state, 0.0, tau_zero, dt, params)

        # Assert
        expected_z = z0 - 0.5 * params.vehicle.gravity * (t_end**2)
        expected_vz = -params.vehicle.gravity * t_end
        assert state.p[0] == pytest.approx(1.0, abs=1e-12)
        assert state.p[1] == pytest.approx(-2.0, abs=1e-12)
        assert state.p[2] == pytest.approx(expected_z, abs=1e-9)
        assert state.v[2] == pytest.approx(expected_vz, abs=1e-9)

    def test_hover_equilibrium_remains_constant_over_10s(self, params: Params) -> None:
        # Arrange
        dt = params.rates.dt
        n_steps = round(10.0 / dt)
        T_hover = params.vehicle.hover_thrust
        tau_zero = np.zeros(3)
        state0 = RigidBodyState.hover(p=(0.5, -0.3, 2.0))
        state = state0

        # Act
        for _ in range(n_steps):
            state = step_rigid_body(state, T_hover, tau_zero, dt, params)

        # Assert
        np.testing.assert_allclose(state.p, state0.p, atol=1e-9)
        np.testing.assert_allclose(state.v, state0.v, atol=1e-9)
        np.testing.assert_allclose(state.q, state0.q, atol=1e-9)
        np.testing.assert_allclose(state.omega, state0.omega, atol=1e-9)

    def test_external_lateral_force_accelerates_at_f_over_m(self, params: Params) -> None:
        # Arrange
        dt = params.rates.dt
        t_end = 1.0
        n_steps = round(t_end / dt)
        f_ext = np.array([0.0, 0.1 * params.vehicle.hover_thrust, 0.0])
        state = RigidBodyState.hover()

        # Act
        for _ in range(n_steps):
            state = step_rigid_body(
                state,
                params.vehicle.hover_thrust,
                np.zeros(3),
                dt,
                params,
                f_ext=f_ext,
            )

        # Assert
        expected_ay = f_ext[1] / params.vehicle.mass
        assert state.v[1] == pytest.approx(expected_ay * t_end, abs=1e-9)
        assert state.p[1] == pytest.approx(0.5 * expected_ay * (t_end**2), abs=1e-9)

    def test_linear_body_drag_decays_velocity_exponentially(self, params: Params) -> None:
        # Arrange
        drag_c = 0.25
        p_drag = dataclasses.replace(
            params,
            vehicle=dataclasses.replace(params.vehicle, drag_coeff=drag_c),
        )
        dt = p_drag.rates.dt
        t_end = 2.0
        v0 = np.array([3.0, -2.0, 0.0])
        state = RigidBodyState(
            p=np.zeros(3),
            v=v0.copy(),
            q=np.array([1.0, 0.0, 0.0, 0.0]),
            omega=np.zeros(3),
        )

        # Act
        for _ in range(round(t_end / dt)):
            state = step_rigid_body(state, p_drag.vehicle.hover_thrust, np.zeros(3), dt, p_drag)

        # Assert (dv/dt = -(c_d / m) v -> v(t) = v0 * exp(-(c_d / m) * t))
        expected_v = v0 * math.exp(-(drag_c / p_drag.vehicle.mass) * t_end)
        np.testing.assert_allclose(state.v, expected_v, atol=1e-9)

    def test_invalid_state_shape_and_integrator_raise(self, params: Params) -> None:
        # Arrange / Act / Assert
        with pytest.raises(ValueError, match="Expected 13-element"):
            RigidBodyState.from_array(np.zeros(12))
        with pytest.raises(ValueError, match="Unsupported integration method"):
            step_rigid_body(
                RigidBodyState.hover(),
                0.0,
                np.zeros(3),
                params.rates.dt,
                params,
                method="invalid",  # type: ignore[arg-type]
            )


class TestRotationalConservation:
    """Torque-free tumbling conservation laws and quaternion integrators (sec:conserved)."""

    @pytest.mark.parametrize("method", ["rk4", "rk4_qexp"])
    def test_torque_free_tumbling_conserves_energy_and_angular_momentum(
        self,
        params: Params,
        method: IntegrationMethod,
    ) -> None:
        # Arrange
        dt = params.rates.dt
        n_steps = round(5.0 / dt)
        tau_zero = np.zeros(3)
        omega0 = np.array([1.5, -0.8, 2.2], dtype=np.float64)
        state = RigidBodyState(
            p=np.zeros(3),
            v=np.zeros(3),
            q=np.array([1.0, 0.0, 0.0, 0.0]),
            omega=omega0,
        )
        e0 = rotational_energy(state.omega, params)
        l0 = float(np.linalg.norm(angular_momentum_body(state.omega, params)))

        # Act
        for _ in range(n_steps):
            state = step_rigid_body(state, 0.0, tau_zero, dt, params, method=method)
        e_final = rotational_energy(state.omega, params)
        l_final = float(np.linalg.norm(angular_momentum_body(state.omega, params)))

        # Assert
        assert e_final == pytest.approx(e0, rel=1e-9)
        assert l_final == pytest.approx(l0, rel=1e-9)
        assert float(np.linalg.norm(state.q)) == pytest.approx(1.0, abs=1e-12)
        assert not np.allclose(state.omega, omega0, atol=1e-2)

    def test_rk4_and_rk4_qexp_agree_on_tumbling_attitude(self, params: Params) -> None:
        # Arrange
        dt = params.rates.dt
        n_steps = round(2.0 / dt)
        tau_zero = np.zeros(3)
        s_rk4 = RigidBodyState(
            p=np.zeros(3),
            v=np.zeros(3),
            q=np.array([1.0, 0.0, 0.0, 0.0]),
            omega=np.array([1.2, -0.7, 1.8]),
        )
        s_exp = s_rk4

        # Act
        for _ in range(n_steps):
            s_rk4 = step_rigid_body(s_rk4, 0.0, tau_zero, dt, params, method="rk4")
            s_exp = step_rigid_body(s_exp, 0.0, tau_zero, dt, params, method="rk4_qexp")
        dot = abs(float(np.dot(s_rk4.q, s_exp.q)))
        angle_err = 2.0 * math.acos(min(1.0, dot))

        # Assert
        assert angle_err < 1e-6


class TestTorqueAndLinearisationAgreement:
    """Constant-torque kinematics and small-angle linearisation checks (eq:lin_tf, tab:tests)."""

    @pytest.mark.parametrize("axis_idx", [0, 1, 2])
    def test_constant_principal_torque_matches_analytic_parabola(
        self,
        params: Params,
        axis_idx: int,
    ) -> None:
        # Arrange
        dt = params.rates.dt
        t_end = 0.5
        n_steps = round(t_end / dt)
        T_hover = params.vehicle.hover_thrust
        j_axis = params.vehicle.inertia[axis_idx]
        tau = np.zeros(3)
        tau[axis_idx] = 1e-3
        state = RigidBodyState.hover()

        # Act
        for _ in range(n_steps):
            state = step_rigid_body(state, T_hover, tau, dt, params)
        euler = quat_to_euler(state.q)

        # Assert
        expected_omega = tau[axis_idx] * t_end / j_axis
        expected_angle = 0.5 * tau[axis_idx] * (t_end**2) / j_axis
        assert state.omega[axis_idx] == pytest.approx(expected_omega, rel=1e-4)
        assert euler[axis_idx] == pytest.approx(expected_angle, rel=1e-4)

    @pytest.mark.parametrize(
        ("torque_axis", "pos_axis", "sign"),
        [
            (1, 0, 1.0),  # positive pitch (+theta) accelerates forward (+x)
            (0, 1, -1.0),  # positive roll (+phi) accelerates right (-y)
        ],
    )
    def test_nonlinear_model_agrees_with_linearisation_for_small_angles(
        self,
        params: Params,
        torque_axis: int,
        pos_axis: int,
        sign: float,
    ) -> None:
        # Arrange
        dt = params.rates.dt
        t_end = 0.4
        n_steps = round(t_end / dt)
        g = params.vehicle.gravity
        T_hover = params.vehicle.hover_thrust
        j_axis = params.vehicle.inertia[torque_axis]
        tau = np.zeros(3)
        tau[torque_axis] = 2.0e-3
        state = RigidBodyState.hover()

        # Act
        for _ in range(n_steps):
            state = step_rigid_body(state, T_hover, tau, dt, params)
        euler = quat_to_euler(state.q)

        # Assert
        angle_lin = 0.5 * (tau[torque_axis] / j_axis) * (t_end**2)
        pos_lin = sign * g * (tau[torque_axis] / (24.0 * j_axis)) * (t_end**4)
        assert abs(euler[torque_axis]) < math.radians(5.0)
        assert euler[torque_axis] == pytest.approx(angle_lin, rel=0.02)
        assert state.p[pos_axis] == pytest.approx(pos_lin, rel=0.02)
