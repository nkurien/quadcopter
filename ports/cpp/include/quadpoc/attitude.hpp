// Attitude representations and quaternion algebra (ch02_frames.tex).
// Embedded C++17, single-precision float, zero heap allocation, no exceptions/RTTI.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace quadpoc {

using Vec3 = std::array<float, 3>;
using Quat = std::array<float, 4>;
using Mat3 = std::array<std::array<float, 3>, 3>;

constexpr float kPi = 3.14159265f;
constexpr float kTau = 6.28318531f;

inline float dot3(const Vec3& a, const Vec3& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline Vec3 cross3(const Vec3& a, const Vec3& b) noexcept {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

inline float norm3(const Vec3& v) noexcept { return std::sqrt(dot3(v, v)); }

inline Vec3 mat3_mul_vec3(const Mat3& m, const Vec3& v) noexcept {
    return {
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    };
}

inline Vec3 mat3_t_mul_vec3(const Mat3& m, const Vec3& v) noexcept {
    return {
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    };
}

inline float wrap_angle(float angle) noexcept {
    return std::atan2(std::sin(angle), std::cos(angle));
}

inline Quat quat_normalize(const Quat& q) noexcept {
    const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n <= 0.0f) {
        return {1.0f, 0.0f, 0.0f, 0.0f};
    }
    const float inv = 1.0f / n;
    return {q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv};
}

inline Quat quat_conj(const Quat& q) noexcept { return {q[0], -q[1], -q[2], -q[3]}; }

// Hamilton product q1 (*) q2 with scalar-first convention (eq:qmul).
inline Quat quat_mul(const Quat& q1, const Quat& q2) noexcept {
    return {
        q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2] - q1[3] * q2[3],
        q1[0] * q2[1] + q1[1] * q2[0] + q1[2] * q2[3] - q1[3] * q2[2],
        q1[0] * q2[2] - q1[1] * q2[3] + q1[2] * q2[0] + q1[3] * q2[1],
        q1[0] * q2[3] + q1[1] * q2[2] - q1[2] * q2[1] + q1[3] * q2[0],
    };
}

// Exact rotation increment exp(0.5 * omega * dt) (eq:qexp).
inline Quat quat_exp(const Vec3& omega_dt) noexcept {
    const float theta = norm3(omega_dt);
    const float half = 0.5f * theta;
    float w = 1.0f;
    float scale = 0.5f;
    if (theta < 1e-4f) {
        w = 1.0f - 0.5f * half * half;
        scale = 0.5f - (theta * theta) / 48.0f;
    } else {
        w = std::cos(half);
        scale = std::sin(half) / theta;
    }
    return {w, scale * omega_dt[0], scale * omega_dt[1], scale * omega_dt[2]};
}

// Unit quaternion to body-to-world rotation matrix R(q) (eq:Rq).
inline Mat3 quat_to_r(const Quat& q) noexcept {
    const float w = q[0];
    const float x = q[1];
    const float y = q[2];
    const float z = q[3];
    return {{
        {1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y - w * z), 2.0f * (x * z + w * y)},
        {2.0f * (x * y + w * z), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z - w * x)},
        {2.0f * (x * z - w * y), 2.0f * (y * z + w * x), 1.0f - 2.0f * (x * x + y * y)},
    }};
}

// R in SO(3) to canonical (w >= 0) unit quaternion via Shepperd's method.
inline Quat r_to_quat(const Mat3& m) noexcept {
    const float tr = m[0][0] + m[1][1] + m[2][2];
    float w = 1.0f;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    if (tr > 0.0f) {
        const float s = 2.0f * std::sqrt(tr + 1.0f);
        w = 0.25f * s;
        x = (m[2][1] - m[1][2]) / s;
        y = (m[0][2] - m[2][0]) / s;
        z = (m[1][0] - m[0][1]) / s;
    } else if (m[0][0] >= m[1][1] && m[0][0] >= m[2][2]) {
        const float s = 2.0f * std::sqrt(1.0f + m[0][0] - m[1][1] - m[2][2]);
        w = (m[2][1] - m[1][2]) / s;
        x = 0.25f * s;
        y = (m[0][1] + m[1][0]) / s;
        z = (m[0][2] + m[2][0]) / s;
    } else if (m[1][1] >= m[2][2]) {
        const float s = 2.0f * std::sqrt(1.0f + m[1][1] - m[0][0] - m[2][2]);
        w = (m[0][2] - m[2][0]) / s;
        x = (m[0][1] + m[1][0]) / s;
        y = 0.25f * s;
        z = (m[1][2] + m[2][1]) / s;
    } else {
        const float s = 2.0f * std::sqrt(1.0f + m[2][2] - m[0][0] - m[1][1]);
        w = (m[1][0] - m[0][1]) / s;
        x = (m[0][2] + m[2][0]) / s;
        y = (m[1][2] + m[2][1]) / s;
        z = 0.25f * s;
    }
    Quat q = quat_normalize({w, x, y, z});
    if (q[0] < 0.0f) {
        q = {-q[0], -q[1], -q[2], -q[3]};
    }
    return q;
}

// Unit quaternion to ZYX Euler [phi, theta, psi] in radians (eq:q2euler).
inline Vec3 quat_to_euler(const Quat& q) noexcept {
    const float w = q[0];
    const float x = q[1];
    const float y = q[2];
    const float z = q[3];
    const float phi = std::atan2(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
    const float sin_theta = std::clamp(2.0f * (w * y - x * z), -1.0f, 1.0f);
    const float theta = std::asin(sin_theta);
    const float psi = std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
    return {phi, theta, psi};
}

// ZYX Euler (phi, theta, psi) in radians to unit quaternion (eq:Reuler).
inline Quat euler_to_quat(float phi, float theta, float psi) noexcept {
    const float sph = std::sin(0.5f * phi);
    const float cph = std::cos(0.5f * phi);
    const float sth = std::sin(0.5f * theta);
    const float cth = std::cos(0.5f * theta);
    const float sps = std::sin(0.5f * psi);
    const float cps = std::cos(0.5f * psi);
    return {
        cps * cth * cph + sps * sth * sph,
        cps * cth * sph - sps * sth * cph,
        cps * sth * cph + sps * cth * sph,
        sps * cth * cph - cps * sth * sph,
    };
}

}  // namespace quadpoc
