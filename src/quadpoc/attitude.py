"""Attitude representations, quaternion algebra, and kinematic conversions.

Conventions (ch01_intro.tex, ch02_frames.tex):
- World frame: x/y horizontal, z up. Body frame: x forward, y left, z up (FLU).
- Quaternion: Hamilton convention, scalar first q = [w, x, y, z], body-to-world.
- Euler angles: ZYX aerospace order R = Rz(psi) @ Ry(theta) @ Rx(phi) (eq:Reuler).
  Positive pitch theta is nose down.
- Angular velocity omega = (p, q, r) is in the body frame.
"""

from __future__ import annotations

import math

import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    """Return 3x3 skew-symmetric matrix [v]_x such that [v]_x @ u == v x u (eq:Rdot)."""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Return unit-norm quaternion q / ||q||."""
    q_arr = np.asarray(q, dtype=np.float64)
    norm = float(np.linalg.norm(q_arr))
    if norm == 0.0:
        raise ValueError("Cannot normalize zero quaternion")
    return q_arr / norm


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Return quaternion conjugate q* = (w, -x, -y, -z) (ch02_frames.tex)."""
    q_arr = np.asarray(q, dtype=np.float64)
    return np.array([q_arr[0], -q_arr[1], -q_arr[2], -q_arr[3]], dtype=np.float64)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 (*) q2 with scalar-first convention (eq:qmul)."""
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Construct unit quaternion from rotation axis and angle in radians (eq:q_axisangle)."""
    ax = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(ax))
    if norm == 0.0:
        if angle == 0.0:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        raise ValueError("Rotation axis must be non-zero for non-zero angle")
    n = ax / norm
    half = 0.5 * float(angle)
    s = math.sin(half)
    return np.array([math.cos(half), s * n[0], s * n[1], s * n[2]], dtype=np.float64)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector v by unit quaternion q using eq:qrot."""
    w = float(q[0])
    u = np.asarray(q[1:4], dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    u_dot_u = float(np.dot(u, u))
    u_dot_v = float(np.dot(u, v_arr))
    return (w * w - u_dot_u) * v_arr + 2.0 * u_dot_v * u + 2.0 * w * np.cross(u, v_arr)


def quat_exp(omega_dt: np.ndarray) -> np.ndarray:
    """Exact rotation increment exp(0.5 * omega * dt) for constant body rate (eq:qexp)."""
    vec = np.asarray(omega_dt, dtype=np.float64)
    theta = float(np.linalg.norm(vec))
    half = 0.5 * theta
    if theta < 1e-8:
        # sin(theta/2) / theta = 0.5 - theta^2 / 48 + O(theta^4)
        scale = 0.5 - (theta * theta) / 48.0
        w = 1.0 - 0.5 * half * half
    else:
        scale = math.sin(half) / theta
        w = math.cos(half)
    return np.array([w, scale * vec[0], scale * vec[1], scale * vec[2]], dtype=np.float64)


def quat_dot(q: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Quaternion kinematic derivative q_dot = 0.5 * q (*) (0, omega) (eq:qdot)."""
    pure_omega = np.array(
        [0.0, float(omega[0]), float(omega[1]), float(omega[2])], dtype=np.float64
    )
    return 0.5 * quat_mul(q, pure_omega)


def quat_to_R(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion q = (w, x, y, z) to body-to-world rotation matrix (eq:Rq)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def R_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix R in SO(3) to unit quaternion (w, x, y, z) via Shepperd's method.

    Canonicalized to w >= 0. Satisfies quat_to_R(R_to_quat(R)) == R (eq:Rq).
    """
    m = np.asarray(R, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] >= m[1, 1] and m[0, 0] >= m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] >= m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s

    q = quat_normalize(np.array([w, x, y, z], dtype=np.float64))
    if q[0] < 0.0:
        q = -q
    return q


def euler_to_R(phi: float, theta: float, psi: float) -> np.ndarray:
    """Convert ZYX Euler angles (roll, pitch, yaw) in radians to R (eq:Reuler, eq:Rfull)."""
    cph, sph = math.cos(phi), math.sin(phi)
    cth, sth = math.cos(theta), math.sin(theta)
    cps, sps = math.cos(psi), math.sin(psi)
    return np.array(
        [
            [cps * cth, cps * sth * sph - sps * cph, cps * sth * cph + sps * sph],
            [sps * cth, sps * sth * sph + cps * cph, sps * sth * cph - cps * sph],
            [-sth, cth * sph, cth * cph],
        ],
        dtype=np.float64,
    )


def R_to_euler(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix R to ZYX Euler angles [phi, theta, psi] in radians (eq:Rtoeuler)."""
    m = np.asarray(R, dtype=np.float64)
    sin_theta = max(-1.0, min(1.0, float(-m[2, 0])))
    theta = math.asin(sin_theta)
    phi = math.atan2(float(m[2, 1]), float(m[2, 2]))
    psi = math.atan2(float(m[1, 0]), float(m[0, 0]))
    return np.array([phi, theta, psi], dtype=np.float64)


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion q = (w, x, y, z) to ZYX Euler [phi, theta, psi] (eq:q2euler)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    phi = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sin_theta = max(-1.0, min(1.0, 2.0 * (w * y - x * z)))
    theta = math.asin(sin_theta)
    psi = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([phi, theta, psi], dtype=np.float64)


def euler_to_quat(phi: float, theta: float, psi: float) -> np.ndarray:
    """Convert ZYX Euler angles (roll, pitch, yaw) in radians to unit quaternion (eq:Reuler)."""
    cph, sph = math.cos(0.5 * phi), math.sin(0.5 * phi)
    cth, sth = math.cos(0.5 * theta), math.sin(0.5 * theta)
    cps, sps = math.cos(0.5 * psi), math.sin(0.5 * psi)
    return np.array(
        [
            cps * cth * cph + sps * sth * sph,
            cps * cth * sph - sps * sth * cph,
            cps * sth * cph + sps * cth * sph,
            sps * cth * cph - cps * sth * sph,
        ],
        dtype=np.float64,
    )


def euler_rates_to_body_omega(
    phi: float,
    theta: float,
    euler_dot: np.ndarray,
) -> np.ndarray:
    """Map ZYX Euler rates (phi_dot, theta_dot, psi_dot) to body rates (eq:omega_from_euler)."""
    dphi, dtheta, dpsi = float(euler_dot[0]), float(euler_dot[1]), float(euler_dot[2])
    cph, sph = math.cos(phi), math.sin(phi)
    cth, sth = math.cos(theta), math.sin(theta)
    p = dphi - sth * dpsi
    q = cph * dtheta + sph * cth * dpsi
    r = -sph * dtheta + cph * cth * dpsi
    return np.array([p, q, r], dtype=np.float64)


def body_omega_to_euler_rates(
    phi: float,
    theta: float,
    omega: np.ndarray,
) -> np.ndarray:
    """Map body angular velocity (p, q, r) to ZYX Euler rates (eq:euler_rates)."""
    p, q, r = float(omega[0]), float(omega[1]), float(omega[2])
    cph, sph = math.cos(phi), math.sin(phi)
    cth = math.cos(theta)
    if abs(cth) < 1e-12:
        raise ValueError("Gimbal lock: cos(theta) is zero at theta = +/- 90 deg")
    tth = math.tan(theta)
    dphi = p + sph * tth * q + cph * tth * r
    dtheta = cph * q - sph * r
    dpsi = (sph * q + cph * r) / cth
    return np.array([dphi, dtheta, dpsi], dtype=np.float64)
