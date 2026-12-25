"""Analytic unit tests for attitude representations and conversions (ch02_frames.tex, tab:tests)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quadpoc.attitude import (
    R_to_euler,
    R_to_quat,
    body_omega_to_euler_rates,
    euler_rates_to_body_omega,
    euler_to_R,
    euler_to_quat,
    quat_conj,
    quat_dot,
    quat_exp,
    quat_from_axis_angle,
    quat_mul,
    quat_normalize,
    quat_rotate,
    quat_to_R,
    quat_to_euler,
    skew,
)


def _elementary_Rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _elementary_Ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _elementary_Rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_elementary_composition_and_sign_conventions() -> None:
    """Verify eq:Reuler and FLU positive-pitch-is-nose-down convention."""
    phi, theta, psi = 0.3, -0.4, 0.7
    R = euler_to_R(phi, theta, psi)
    R_prod = _elementary_Rz(psi) @ _elementary_Ry(theta) @ _elementary_Rx(phi)
    np.testing.assert_allclose(R, R_prod, atol=1e-14)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-14)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-14)

    # Positive pitch tilts thrust axis (body +z) forward (+x) and body +x down (-z)
    R_pitch = euler_to_R(0.0, 0.25, 0.0)
    z_world = R_pitch @ np.array([0.0, 0.0, 1.0])
    x_world = R_pitch @ np.array([1.0, 0.0, 0.0])
    assert z_world[0] > 0.0 and z_world[2] > 0.0
    assert x_world[2] < 0.0


def test_attitude_conversion_round_trips_random() -> None:
    """Round-trip Euler <-> q <-> R within 1e-12 across random attitudes (tab:tests)."""
    rng = np.random.default_rng(123)
    for _ in range(100):
        phi = float(rng.uniform(-math.pi + 1e-3, math.pi - 1e-3))
        theta = float(rng.uniform(-0.45 * math.pi, 0.45 * math.pi))
        psi = float(rng.uniform(-math.pi + 1e-3, math.pi - 1e-3))

        R = euler_to_R(phi, theta, psi)
        q = euler_to_quat(phi, theta, psi)
        assert float(np.linalg.norm(q)) == pytest.approx(1.0, abs=1e-14)

        R_from_q = quat_to_R(q)
        np.testing.assert_allclose(R_from_q, R, atol=1e-12)

        q_from_R = R_to_quat(R)
        np.testing.assert_allclose(quat_to_R(q_from_R), R, atol=1e-12)
        # Double cover: q and -q represent the same rotation
        assert abs(float(np.dot(q_from_R, q))) == pytest.approx(1.0, abs=1e-12)

        euler_from_R = R_to_euler(R)
        euler_from_q = quat_to_euler(q)
        np.testing.assert_allclose(euler_from_R, [phi, theta, psi], atol=1e-12)
        np.testing.assert_allclose(euler_from_q, [phi, theta, psi], atol=1e-12)


def test_R_to_quat_180_degree_branches() -> None:
    """Shepperd's method handles all 180-degree rotations cleanly without singularities."""
    for axis in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])):
        q_true = quat_from_axis_angle(axis, math.pi)
        R = quat_to_R(q_true)
        q_rec = R_to_quat(R)
        np.testing.assert_allclose(quat_to_R(q_rec), R, atol=1e-12)
        assert float(np.linalg.norm(q_rec)) == pytest.approx(1.0, abs=1e-14)


def test_quaternion_rotation_matches_matrix_and_composition() -> None:
    """Verify eq:qmul, eq:qrot, eq:Rq, and inverse q*."""
    rng = np.random.default_rng(7)
    for _ in range(30):
        q1 = quat_normalize(rng.normal(size=4))
        q2 = quat_normalize(rng.normal(size=4))
        v = rng.normal(size=3)

        np.testing.assert_allclose(quat_rotate(q1, v), quat_to_R(q1) @ v, atol=1e-13)
        np.testing.assert_allclose(
            quat_to_R(quat_mul(q1, q2)),
            quat_to_R(q1) @ quat_to_R(q2),
            atol=1e-13,
        )
        np.testing.assert_allclose(
            quat_mul(q1, quat_conj(q1)),
            np.array([1.0, 0.0, 0.0, 0.0]),
            atol=1e-14,
        )


def test_quat_exp_and_kinematics_match_R_dot() -> None:
    """Verify eq:qexp, eq:qdot, and eq:Rdot for constant body angular velocity."""
    omega = np.array([0.7, -1.2, 0.4])
    dt = 0.2
    q0 = euler_to_quat(0.2, -0.3, 0.5)

    # Exact exponential propagation matches axis-angle increment
    dq = quat_exp(omega * dt)
    dq_aa = quat_from_axis_angle(omega, float(np.linalg.norm(omega)) * dt)
    np.testing.assert_allclose(dq, dq_aa, atol=1e-14)

    # Small-angle limit near zero
    dq_tiny = quat_exp(np.array([1e-12, -2e-12, 3e-12]))
    assert float(np.linalg.norm(dq_tiny)) == pytest.approx(1.0, abs=1e-15)

    # Finite-difference check of q_dot against R_dot = R @ [omega]_x (eq:Rdot, eq:qdot)
    eps = 1e-7
    q_plus = quat_normalize(q0 + eps * quat_dot(q0, omega))
    q_minus = quat_normalize(q0 - eps * quat_dot(q0, omega))
    R_dot_num = (quat_to_R(q_plus) - quat_to_R(q_minus)) / (2.0 * eps)
    R_dot_exact = quat_to_R(q0) @ skew(omega)
    np.testing.assert_allclose(R_dot_num, R_dot_exact, atol=1e-8)


def test_euler_rates_and_body_omega_inverse() -> None:
    """Verify eq:omega_from_euler and eq:euler_rates are exact inverses away from gimbal lock."""
    rng = np.random.default_rng(99)
    for _ in range(30):
        phi = float(rng.uniform(-math.pi, math.pi))
        theta = float(rng.uniform(-0.4 * math.pi, 0.4 * math.pi))
        omega = rng.normal(size=3)
        euler_dot = body_omega_to_euler_rates(phi, theta, omega)
        omega_rec = euler_rates_to_body_omega(phi, theta, euler_dot)
        np.testing.assert_allclose(omega_rec, omega, atol=1e-13)
