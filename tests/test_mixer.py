"""Analytic unit tests for inverse mixer and desaturation (ch05_allocation.tex, tab:tests)."""

from __future__ import annotations

import numpy as np
import pytest

from quadpoc.attitude import quat_to_euler
from quadpoc.dynamics import RigidBodyState, step_rigid_body
from quadpoc.mixer import inverse_mixing_matrix, mix
from quadpoc.motor import MotorBank, mixing_matrix, rotor_thrusts, thrusts_to_wrench
from quadpoc.params import Params


class TestMixerInversion:
    """Orthogonal inverse mixer M^-1 = M^T D^-1 and feasible round trips (eq:Minv, tab:tests)."""

    def test_inverse_mixing_matrix_is_exact_identity(self, params: Params) -> None:
        # Arrange / Act
        M = mixing_matrix(params)
        M_inv = inverse_mixing_matrix(params)

        # Assert
        np.testing.assert_allclose(M @ M_inv, np.eye(4), atol=1e-14)
        np.testing.assert_allclose(M_inv @ M, np.eye(4), atol=1e-14)

    @pytest.mark.parametrize("seed", [11, 2026])
    def test_feasible_commands_round_trip_to_machine_precision(
        self,
        params: Params,
        seed: int,
    ) -> None:
        # Arrange
        v = params.vehicle
        rng = np.random.default_rng(seed)
        samples = rng.uniform(0.05 * v.t_max_per_motor, 0.95 * v.t_max_per_motor, size=(50, 4))

        # Act / Assert
        for thrusts_true in samples:
            T_des, tau_des = thrusts_to_wrench(thrusts_true, params)
            out = mix(T_des, tau_des, params)

            assert not out.saturated
            np.testing.assert_allclose(out.thrusts, thrusts_true, atol=1e-13)
            np.testing.assert_allclose(
                rotor_thrusts(out.omega_cmd, params), thrusts_true, atol=1e-13
            )
            assert out.thrust_achieved == pytest.approx(T_des, abs=1e-13)
            np.testing.assert_allclose(out.tau_achieved, tau_des, atol=1e-13)

    @pytest.mark.parametrize(("factor", "expect_saturated"), [(0.999, False), (1.001, True)])
    def test_pure_roll_authority_limit(
        self,
        params: Params,
        factor: float,
        expect_saturated: bool,
    ) -> None:
        # Arrange
        v = params.vehicle
        T_hover = v.hover_thrust
        tau_x_max = v.a * min(T_hover, 4.0 * v.t_max_per_motor - T_hover)

        # Act
        out = mix(T_hover, np.array([factor * tau_x_max, 0.0, 0.0]), params)

        # Assert
        assert out.saturated is expect_saturated


class TestMixerDesaturation:
    """Shift-then-scale-yaw-first desaturation priority (sec:saturation)."""

    @pytest.mark.parametrize(
        ("collective_fraction", "expect_shift_up"),
        [
            (0.02, True),
            (0.98, False),
        ],
    )
    def test_collective_shift_preserves_all_torques(
        self,
        params: Params,
        collective_fraction: float,
        expect_shift_up: bool,
    ) -> None:
        # Arrange
        v = params.vehicle
        T_des = collective_fraction * 4.0 * v.t_max_per_motor
        tau_des = np.array([0.15, -0.10, 0.01])

        # Act
        out = mix(T_des, tau_des, params, desaturate=True)
        out_clipped = mix(T_des, tau_des, params, desaturate=False)

        # Assert
        assert out.saturated
        assert (out.thrust_achieved > T_des) is expect_shift_up
        np.testing.assert_allclose(out.tau_achieved, tau_des, atol=1e-13)
        assert float(np.min(out.thrusts)) >= -1e-12
        assert float(np.max(out.thrusts)) <= v.t_max_per_motor + 1e-12
        assert not np.allclose(out_clipped.tau_achieved, tau_des, atol=1e-3)

    def test_sacrifices_yaw_before_roll_and_pitch(self, params: Params) -> None:
        # Arrange
        v = params.vehicle
        tau_des = np.array([0.12, -0.08, 0.50])

        # Act
        out = mix(v.hover_thrust, tau_des, params, desaturate=True)

        # Assert
        assert out.saturated
        assert float(np.min(out.thrusts)) >= -1e-12
        assert float(np.max(out.thrusts)) <= v.t_max_per_motor + 1e-12
        assert out.tau_achieved[0] == pytest.approx(tau_des[0], abs=1e-12)
        assert out.tau_achieved[1] == pytest.approx(tau_des[1], abs=1e-12)
        assert 0.0 < out.tau_achieved[2] < tau_des[2]

    def test_scales_roll_and_pitch_uniformly_when_infeasible_without_yaw(
        self,
        params: Params,
    ) -> None:
        # Arrange
        v = params.vehicle
        tau_des = np.array([2.0, -1.0, 0.2])

        # Act
        out = mix(v.hover_thrust, tau_des, params, desaturate=True)

        # Assert
        assert out.saturated
        assert float(np.min(out.thrusts)) >= -1e-12
        assert float(np.max(out.thrusts)) <= v.t_max_per_motor + 1e-12
        assert out.tau_achieved[2] == pytest.approx(0.0, abs=1e-12)
        assert out.tau_achieved[0] / out.tau_achieved[1] == pytest.approx(
            tau_des[0] / tau_des[1],
            rel=1e-12,
        )


class TestOpenLoopActuatorChain:
    """End-to-end Milestone M1 integration: mixer -> motor bank -> 6-DOF rigid body."""

    def test_hover_command_holds_equilibrium_through_full_chain(self, params: Params) -> None:
        # Arrange
        dt = params.rates.dt
        bank = MotorBank(params)
        state = RigidBodyState.hover(p=(0.0, 0.0, 1.5))
        cmd = mix(params.vehicle.hover_thrust, np.zeros(3), params)

        # Act
        for _ in range(round(2.0 / dt)):
            T, tau = bank.step(cmd.omega_cmd, dt)
            state = step_rigid_body(state, T, tau, dt, params)

        # Assert
        assert not cmd.saturated
        np.testing.assert_allclose(state.p, [0.0, 0.0, 1.5], atol=1e-9)
        np.testing.assert_allclose(state.v, np.zeros(3), atol=1e-9)
        np.testing.assert_allclose(state.q, [1.0, 0.0, 0.0, 0.0], atol=1e-9)

    def test_positive_roll_command_rolls_left_up_and_accelerates_negative_y(
        self,
        params: Params,
    ) -> None:
        # Arrange
        dt = params.rates.dt
        bank = MotorBank(params)
        state = RigidBodyState.hover()
        cmd = mix(params.vehicle.hover_thrust, np.array([2.0e-3, 0.0, 0.0]), params)

        # Act
        for _ in range(round(0.25 / dt)):
            T, tau = bank.step(cmd.omega_cmd, dt)
            state = step_rigid_body(state, T, tau, dt, params)
        euler = quat_to_euler(state.q)

        # Assert
        assert euler[0] > 0.0
        assert state.p[1] < 0.0

    def test_non_finite_wrench_marks_invalid_without_cutting_motors_to_zero(
        self,
        params: Params,
    ) -> None:
        # Arrange / Act
        out = mix(float("nan"), np.array([0.0, float("inf"), 0.0]), params)

        # Assert: never outputs NaN and never silently cuts motors to zero
        assert not out.valid
        assert np.all(np.isfinite(out.omega_cmd))
        assert np.all(out.omega_cmd > 0.0)

        # When previous valid command is supplied, holds exact last valid command
        prev = mix(1.3 * params.vehicle.hover_thrust, np.array([0.05, -0.03, 0.01]), params)
        held = mix(float("nan"), np.array([0.0, float("inf"), 0.0]), params, last_valid=prev)
        assert not held.valid
        np.testing.assert_array_equal(held.omega_cmd, prev.omega_cmd)
