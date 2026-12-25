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
    euler_to_quat,
    euler_to_R,
    quat_conj,
    quat_dot,
    quat_exp,
    quat_from_axis_angle,
    quat_mul,
    quat_normalize,
    quat_rotate,
    quat_to_euler,
    quat_to_R,
    skew,
)


def _elementary_Rx(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _elementary_Ry(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _elementary_Rz(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class TestEulerAndRotationMatrices:
    """ZYX Euler composition (eq:Reuler) and FLU sign conventions."""

    @pytest.mark.parametrize(
        ("phi", "theta", "psi"),
        [
            (0.0, 0.0, 0.0),
            (0.3, -0.4, 0.7),
            (-1.2, 0.5, -2.1),
        ],
    )
    def test_zyx_elementary_composition_and_so3_properties(
        self,
        phi: float,
        theta: float,
        psi: float,
    ) -> None:
        # Arrange
        R_expected = _elementary_Rz(psi) @ _elementary_Ry(theta) @ _elementary_Rx(phi)

        # Act
        R = euler_to_R(phi, theta, psi)

        # Assert
        np.testing.assert_allclose(R, R_expected, atol=1e-14)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-14)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-14)

    def test_positive_pitch_tilts_nose_down_and_thrust_forward(self) -> None:
        # Arrange
        pitch = 0.25

        # Act
        R_pitch = euler_to_R(0.0, pitch, 0.0)
        z_world = R_pitch @ np.array([0.0, 0.0, 1.0])
        x_world = R_pitch @ np.array([1.0, 0.0, 0.0])

        # Assert
        assert z_world[0] > 0.0
        assert z_world[2] > 0.0
        assert x_world[2] < 0.0


class TestAttitudeConversions:
    """Round-trip consistency across Euler, quaternion, and rotation matrix (tab:tests)."""

    @pytest.mark.parametrize("seed", [1, 42, 123])
    def test_random_conversion_round_trips(self, seed: int) -> None:
        # Arrange
        rng = np.random.default_rng(seed)
        angles = [
            (
                float(rng.uniform(-math.pi + 1e-3, math.pi - 1e-3)),
                float(rng.uniform(-0.45 * math.pi, 0.45 * math.pi)),
                float(rng.uniform(-math.pi + 1e-3, math.pi - 1e-3)),
            )
            for _ in range(30)
        ]

        # Act / Assert
        for phi, theta, psi in angles:
            R = euler_to_R(phi, theta, psi)
            q = euler_to_quat(phi, theta, psi)
            q_from_R = R_to_quat(R)

            assert float(np.linalg.norm(q)) == pytest.approx(1.0, abs=1e-14)
            np.testing.assert_allclose(quat_to_R(q), R, atol=1e-12)
            np.testing.assert_allclose(quat_to_R(q_from_R), R, atol=1e-12)
            assert abs(float(np.dot(q_from_R, q))) == pytest.approx(1.0, abs=1e-12)
            np.testing.assert_allclose(R_to_euler(R), [phi, theta, psi], atol=1e-12)
            np.testing.assert_allclose(quat_to_euler(q), [phi, theta, psi], atol=1e-12)

    @pytest.mark.parametrize(
        "axis",
        [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ],
    )
    def test_R_to_quat_180_degree_branches(self, axis: np.ndarray) -> None:
        # Arrange
        q_true = quat_from_axis_angle(axis, math.pi)
        R = quat_to_R(q_true)

        # Act
        q_rec = R_to_quat(R)

        # Assert
        np.testing.assert_allclose(quat_to_R(q_rec), R, atol=1e-12)
        assert float(np.linalg.norm(q_rec)) == pytest.approx(1.0, abs=1e-14)


class TestQuaternionAlgebraAndKinematics:
    """Hamilton product (eq:qmul), rotation (eq:qrot), exponential map (eq:qexp), and kinematics."""

    @pytest.mark.parametrize("seed", [7, 19])
    def test_quaternion_rotation_composition_and_conjugate(self, seed: int) -> None:
        # Arrange
        rng = np.random.default_rng(seed)
        q1 = quat_normalize(rng.normal(size=4))
        q2 = quat_normalize(rng.normal(size=4))
        v = rng.normal(size=3)

        # Act
        v_rot = quat_rotate(q1, v)
        q_comp = quat_mul(q1, q2)
        q_ident = quat_mul(q1, quat_conj(q1))

        # Assert
        np.testing.assert_allclose(v_rot, quat_to_R(q1) @ v, atol=1e-13)
        np.testing.assert_allclose(quat_to_R(q_comp), quat_to_R(q1) @ quat_to_R(q2), atol=1e-13)
        np.testing.assert_allclose(q_ident, np.array([1.0, 0.0, 0.0, 0.0]), atol=1e-14)

    @pytest.mark.parametrize(
        "omega_dt",
        [
            np.array([0.14, -0.24, 0.08]),
            np.array([1e-12, -2e-12, 3e-12]),
            np.zeros(3),
        ],
    )
    def test_quat_exp_matches_axis_angle_and_preserves_norm(self, omega_dt: np.ndarray) -> None:
        # Arrange
        angle = float(np.linalg.norm(omega_dt))
        expected = quat_from_axis_angle(omega_dt, angle)

        # Act
        dq = quat_exp(omega_dt)

        # Assert
        assert float(np.linalg.norm(dq)) == pytest.approx(1.0, abs=1e-14)
        np.testing.assert_allclose(dq, expected, atol=1e-14)

    def test_quat_dot_matches_rotation_matrix_kinematics(self) -> None:
        # Arrange
        q0 = euler_to_quat(0.2, -0.3, 0.5)
        omega = np.array([0.7, -1.2, 0.4])
        eps = 1e-7

        # Act
        q_plus = quat_normalize(q0 + eps * quat_dot(q0, omega))
        q_minus = quat_normalize(q0 - eps * quat_dot(q0, omega))
        R_dot_num = (quat_to_R(q_plus) - quat_to_R(q_minus)) / (2.0 * eps)
        R_dot_exact = quat_to_R(q0) @ skew(omega)

        # Assert
        np.testing.assert_allclose(R_dot_num, R_dot_exact, atol=1e-8)

    @pytest.mark.parametrize(
        ("phi", "theta", "omega"),
        [
            (0.0, 0.0, np.array([0.5, -0.3, 0.8])),
            (0.4, -0.5, np.array([-1.1, 0.6, 0.2])),
            (-1.8, 0.9, np.array([0.3, 1.4, -0.9])),
        ],
    )
    def test_euler_rates_and_body_omega_are_inverses(
        self,
        phi: float,
        theta: float,
        omega: np.ndarray,
    ) -> None:
        # Arrange / Act
        euler_dot = body_omega_to_euler_rates(phi, theta, omega)
        omega_rec = euler_rates_to_body_omega(phi, theta, euler_dot)

        # Assert
        np.testing.assert_allclose(omega_rec, omega, atol=1e-13)

    def test_singularity_and_zero_vector_guards_raise(self) -> None:
        # Arrange / Act / Assert
        with pytest.raises(ValueError, match="zero quaternion"):
            quat_normalize(np.zeros(4))
        with pytest.raises(ValueError, match="non-zero"):
            quat_from_axis_angle(np.zeros(3), 0.5)
        with pytest.raises(ValueError, match="Gimbal lock"):
            body_omega_to_euler_rates(0.0, 0.5 * math.pi, np.array([0.1, 0.2, 0.3]))
