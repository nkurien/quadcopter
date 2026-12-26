//! Attitude representations and quaternion algebra (ch02_frames.tex).
//!
//! Conventions:
//! - Quaternion: Hamilton, scalar first `[w, x, y, z]`, body-to-world.
//! - Euler angles: ZYX aerospace order `R = Rz(psi) @ Ry(theta) @ Rx(phi)` (eq:Reuler).

use crate::math::{asinf, atan2f, fabsf, sincosf, sqrtf};

pub type Vec3 = [f32; 3];
pub type Mat3 = [[f32; 3]; 3];
pub type Quat = [f32; 4];

#[inline]
pub fn dot3(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn norm3(v: Vec3) -> f32 {
    sqrtf(dot3(v, v))
}

#[inline]
pub fn mat3_mul_vec3(m: &Mat3, v: Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
pub fn mat3_t_mul_vec3(m: &Mat3, v: Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

/// Normalize quaternion to unit length; returns identity `[1, 0, 0, 0]` if norm is zero.
#[inline]
pub fn quat_normalize(q: Quat) -> Quat {
    let n = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if n <= 0.0 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let inv = 1.0 / n;
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

/// Quaternion conjugate `q* = [w, -x, -y, -z]`.
#[inline]
pub fn quat_conj(q: Quat) -> Quat {
    [q[0], -q[1], -q[2], -q[3]]
}

/// Hamilton product `q1 (*) q2` (eq:qmul).
#[inline]
pub fn quat_mul(q1: Quat, q2: Quat) -> Quat {
    let [w1, x1, y1, z1] = q1;
    let [w2, x2, y2, z2] = q2;
    [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]
}

/// Exact rotation increment `exp(0.5 * omega * dt)` (eq:qexp).
#[inline]
pub fn quat_exp(omega_dt: Vec3) -> Quat {
    let theta = norm3(omega_dt);
    let half = 0.5 * theta;
    let (w, scale) = if theta < 1e-4 {
        (1.0 - 0.5 * half * half, 0.5 - (theta * theta) / 48.0)
    } else {
        let (s, c) = sincosf(half);
        (c, s / theta)
    };
    [
        w,
        scale * omega_dt[0],
        scale * omega_dt[1],
        scale * omega_dt[2],
    ]
}

/// Convert unit quaternion to body-to-world rotation matrix `R(q)` (eq:Rq).
#[inline]
pub fn quat_to_r(q: Quat) -> Mat3 {
    let [w, x, y, z] = q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Convert `R in SO(3)` to canonical (`w >= 0`) unit quaternion via Shepperd's method.
pub fn r_to_quat(m: &Mat3) -> Quat {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let (w, x, y, z) = if tr > 0.0 {
        let s = 2.0 * sqrtf(tr + 1.0);
        (
            0.25 * s,
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
        )
    } else if m[0][0] >= m[1][1] && m[0][0] >= m[2][2] {
        let s = 2.0 * sqrtf(1.0 + m[0][0] - m[1][1] - m[2][2]);
        (
            (m[2][1] - m[1][2]) / s,
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
        )
    } else if m[1][1] >= m[2][2] {
        let s = 2.0 * sqrtf(1.0 + m[1][1] - m[0][0] - m[2][2]);
        (
            (m[0][2] - m[2][0]) / s,
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
        )
    } else {
        let s = 2.0 * sqrtf(1.0 + m[2][2] - m[0][0] - m[1][1]);
        (
            (m[1][0] - m[0][1]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
        )
    };
    let mut q = quat_normalize([w, x, y, z]);
    if q[0] < 0.0 {
        q = [-q[0], -q[1], -q[2], -q[3]];
    }
    q
}

/// Convert unit quaternion to ZYX Euler angles `[phi, theta, psi]` in radians (eq:q2euler).
#[inline]
pub fn quat_to_euler(q: Quat) -> Vec3 {
    let [w, x, y, z] = q;
    let phi = atan2f(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y));
    let theta = asinf(2.0 * (w * y - x * z));
    let psi = atan2f(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
    [phi, theta, psi]
}

/// Convert ZYX Euler angles `(phi, theta, psi)` in radians to unit quaternion (eq:Reuler).
#[inline]
pub fn euler_to_quat(phi: f32, theta: f32, psi: f32) -> Quat {
    let (sph, cph) = sincosf(0.5 * phi);
    let (sth, cth) = sincosf(0.5 * theta);
    let (sps, cps) = sincosf(0.5 * psi);
    let q = [
        cps * cth * cph + sps * sth * sph,
        cps * cth * sph - sps * sth * cph,
        cps * sth * cph + sps * cth * sph,
        sps * cth * cph - cps * sth * sph,
    ];
    if fabsf(q[0]) == 0.0 && fabsf(q[1]) == 0.0 && fabsf(q[2]) == 0.0 && fabsf(q[3]) == 0.0 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        q
    }
}
