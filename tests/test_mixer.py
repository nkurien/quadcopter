"""Analytic unit tests for inverse mixer and desaturation (ch05_allocation.tex, tab:tests)."""

from __future__ import annotations

import numpy as np
import pytest

from quadpoc.attitude import quat_to_euler
from quadpoc.dynamics import RigidBodyState, step_rigid_body
from quadpoc.mixer import inverse_mixing_matrix, mix
from quadpoc.motor import MotorBank, mixing_matrix, rotor_thrusts, thrusts_to_wrench
from quadpoc.params import load_params


def test_mixer_inverse_is_exact_identity() -> None:
    """M @ M^-1 == I to machine precision (eq:Minv)."""
    params = load_params()
    M = mixing_matrix(params)
    M_inv = inverse_mixing_matrix(params)
    np.testing.assert_allclose(M @ M_inv, np.eye(4), atol=1e-14)
    np.testing.assert_allclose(M_inv @ M, np.eye(4), atol=1e-14)


def test_mixer_round_trip_feasible_commands() -> None:
    """M @ mix(T, tau) == (T, tau) to machine precision for feasible commands (tab:tests)."""
    params = load_params()
    v = params.vehicle
    rng = np.random.default_rng(2026)

    for _ in range(100):
        thrusts_true = rng.uniform(0.05 * v.t_max_per_motor, 0.95 * v.t_max_per_motor, size=4)
        T_des, tau_des = thrusts_to_wrench(thrusts_true, params)

        out = mix(T_des, tau_des, params)
        assert not out.saturated
        np.testing.assert_allclose(out.thrusts, thrusts_true, atol=1e-13)
        np.testing.assert_allclose(rotor_thrusts(out.omega_cmd, params), thrusts_true, atol=1e-13)
        assert out.thrust_achieved == pytest.approx(T_des, abs=1e-13)
        np.testing.assert_allclose(out.tau_achieved, tau_des, atol=1e-13)


def test_authority_limit_matches_analytic_formula() -> None:
    """Pure roll authority |tau_x| <= a * min(T, 4*T_max - T) (eq:authority)."""
    params = load_params()
    v = params.vehicle
    T_hover = v.hover_thrust
    tau_x_max = v.a * min(T_hover, 4.0 * v.t_max_per_motor - T_hover)

    out_ok = mix(T_hover, np.array([0.999 * tau_x_max, 0.0, 0.0]), params)
    out_sat = mix(T_hover, np.array([1.001 * tau_x_max, 0.0, 0.0]), params)
    assert not out_ok.saturated
    assert out_sat.saturated


def test_desaturation_shifts_collective_to_preserve_torque() -> None:
    """Low or high collective thrust shifts T to preserve (tau_x, tau_y, tau_z) exactly (sec:saturation)."""
    params = load_params()
    v = params.vehicle
    tau_des = np.array([0.15, -0.10, 0.01])

    # Near zero collective thrust -> raw thrusts go negative; collective shift raises thrust
    out_low = mix(0.2, tau_des, params, desaturate=True)
    assert out_low.saturated
    assert out_low.thrust_achieved > 0.2
    np.testing.assert_allclose(out_low.tau_achieved, tau_des, atol=1e-13)
    assert float(np.min(out_low.thrusts)) >= -1e-12
    assert float(np.max(out_low.thrusts)) <= v.t_max_per_motor + 1e-12

    # Near max collective thrust -> raw thrusts exceed T_max; collective shift lowers thrust
    out_high = mix(3.95 * v.t_max_per_motor, tau_des, params, desaturate=True)
    assert out_high.saturated
    assert out_high.thrust_achieved < 3.95 * v.t_max_per_motor
    np.testing.assert_allclose(out_high.tau_achieved, tau_des, atol=1e-13)

    # Naive clipping (desaturate=False) distorts torque
    out_clip = mix(0.2, tau_des, params, desaturate=False)
    assert out_clip.saturated
    assert not np.allclose(out_clip.tau_achieved, tau_des, atol=1e-3)


def test_desaturation_sacrifices_yaw_before_roll_and_pitch() -> None:
    """When torque spread exceeds T_max, yaw is reduced first while roll/pitch stay exact (sec:saturation)."""
    params = load_params()
    v = params.vehicle
    # Moderate feasible roll+pitch combined with huge infeasible yaw
    tau_des = np.array([0.12, -0.08, 0.50])
    out = mix(v.hover_thrust, tau_des, params, desaturate=True)

    assert out.saturated
    assert float(np.min(out.thrusts)) >= -1e-12
    assert float(np.max(out.thrusts)) <= v.t_max_per_motor + 1e-12
    # Roll and pitch are preserved 100%; yaw is reduced in the requested direction
    assert out.tau_achieved[0] == pytest.approx(tau_des[0], abs=1e-12)
    assert out.tau_achieved[1] == pytest.approx(tau_des[1], abs=1e-12)
    assert 0.0 < out.tau_achieved[2] < tau_des[2]


def test_desaturation_scales_roll_pitch_when_even_without_yaw_infeasible() -> None:
    """When roll+pitch alone exceed actuator range, yaw drops to zero and roll/pitch scale uniformly."""
    params = load_params()
    v = params.vehicle
    tau_des = np.array([2.0, -1.0, 0.2])
    out = mix(v.hover_thrust, tau_des, params, desaturate=True)

    assert out.saturated
    assert float(np.min(out.thrusts)) >= -1e-12
    assert float(np.max(out.thrusts)) <= v.t_max_per_motor + 1e-12
    assert out.tau_achieved[2] == pytest.approx(0.0, abs=1e-12)
    # Direction of roll/pitch torque vector is preserved (uniform scaling)
    ratio = out.tau_achieved[0] / out.tau_achieved[1]
    assert ratio == pytest.approx(tau_des[0] / tau_des[1], rel=1e-12)


def test_open_loop_chain_mixer_motors_dynamics() -> None:
    """End-to-end M1 open-loop check: mixer -> motors -> rigid body holds hover and obeys sign conventions."""
    params = load_params()
    dt = params.rates.dt
    T_hover = params.vehicle.hover_thrust

    # 1. Hover command holds equilibrium through the full actuator chain
    bank = MotorBank(params)
    state = RigidBodyState.hover(p=(0.0, 0.0, 1.5))
    cmd = mix(T_hover, np.zeros(3), params)
    assert not cmd.saturated
    for _ in range(int(round(2.0 / dt))):
        T, tau = bank.step(cmd.omega_cmd, dt)
        state = step_rigid_body(state, T, tau, dt, params)

    np.testing.assert_allclose(state.p, [0.0, 0.0, 1.5], atol=1e-9)
    np.testing.assert_allclose(state.v, np.zeros(3), atol=1e-9)
    np.testing.assert_allclose(state.q, [1.0, 0.0, 0.0, 0.0], atol=1e-9)

    # 2. Small positive roll torque rolls left side up (+phi) and accelerates toward -y (eq:lin_trans)
    bank = MotorBank(params)
    state = RigidBodyState.hover()
    cmd_roll = mix(T_hover, np.array([2.0e-3, 0.0, 0.0]), params)
    for _ in range(int(round(0.25 / dt))):
        T, tau = bank.step(cmd_roll.omega_cmd, dt)
        state = step_rigid_body(state, T, tau, dt, params)
    euler = quat_to_euler(state.q)
    assert euler[0] > 0.0
    assert state.p[1] < 0.0

