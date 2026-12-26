// Control allocation (orthogonal inverse mixer) with yaw-first desaturation (ch05_allocation.tex).
// Direct port of src/quadpoc/mixer.py and ports/rust/src/mixer.rs.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <utility>

#include "quadpoc/attitude.hpp"
#include "quadpoc/params.hpp"

namespace quadpoc {

struct MixerOutput {
    std::array<float, 4> omega_cmd;
    std::array<float, 4> thrusts;
    float thrust_achieved;
    Vec3 tau_achieved;
    bool saturated;
    bool valid{true};
};

namespace detail {

constexpr float kMixerTol = 1e-6f;

inline float min4(const std::array<float, 4>& v) noexcept {
    return std::min(std::min(v[0], v[1]), std::min(v[2], v[3]));
}

inline float max4(const std::array<float, 4>& v) noexcept {
    return std::max(std::max(v[0], v[1]), std::max(v[2], v[3]));
}

inline std::array<float, 4> clip4(const std::array<float, 4>& v, float lo, float hi) noexcept {
    return {
        std::clamp(v[0], lo, hi),
        std::clamp(v[1], lo, hi),
        std::clamp(v[2], lo, hi),
        std::clamp(v[3], lo, hi),
    };
}

inline std::array<float, 4> shift_into_bounds(
    std::array<float, 4> t,
    float t_min,
    float t_max
) noexcept {
    const float hi = max4(t);
    if (hi > t_max) {
        const float shift = hi - t_max;
        for (float& x : t) {
            x -= shift;
        }
    }
    const float lo = min4(t);
    if (lo < t_min) {
        const float shift = t_min - lo;
        for (float& x : t) {
            x += shift;
        }
    }
    return clip4(t, t_min, t_max);
}

inline float max_yaw_scale(
    const std::array<float, 4>& t_rp,
    const std::array<float, 4>& t_yaw,
    float max_spread
) noexcept {
    float lam = 1.0f;
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            if (i == j) {
                continue;
            }
            const float dy = t_yaw[i] - t_yaw[j];
            if (dy > kMixerTol) {
                const float bound = (max_spread - (t_rp[i] - t_rp[j])) / dy;
                if (bound < lam) {
                    lam = bound;
                }
            }
        }
    }
    return std::clamp(lam, 0.0f, 1.0f);
}

}  // namespace detail

// Forward mixer [T, tau_x, tau_y, tau_z] = M @ [T1..T4] (eq:mixer_forward).
inline std::pair<float, Vec3> thrusts_to_wrench(
    const std::array<float, 4>& thrusts,
    const VehicleParams& veh
) noexcept {
    const float a = veh.a();
    const float k = veh.kappa();
    const float total_t = thrusts[0] + thrusts[1] + thrusts[2] + thrusts[3];
    const float tau_x = a * (thrusts[0] + thrusts[1] - thrusts[2] - thrusts[3]);
    const float tau_y = a * (-thrusts[0] + thrusts[1] + thrusts[2] - thrusts[3]);
    const float tau_z = k * (-thrusts[0] + thrusts[1] - thrusts[2] + thrusts[3]);
    return {total_t, Vec3{tau_x, tau_y, tau_z}};
}

// Allocate desired wrench (T, tau) to four rotor speed commands (eq:mixer_inv, eq:cmd).
// Firmware loops should retain the previous valid command (`std::optional<std::array<float, 4>>`)
// and pass it as `fallback_omega`, updating it only when `out.valid` is true, so transient
// non-finite wrenches hold the last valid command (marked `valid == false`) for the supervisor.
inline MixerOutput mix(
    float thrust,
    const Vec3& tau,
    const VehicleParams& veh,
    bool desaturate = true,
    std::optional<std::array<float, 4>> fallback_omega = std::nullopt
) noexcept {
    if (!std::isfinite(thrust) || !std::isfinite(tau[0]) || !std::isfinite(tau[1]) ||
        !std::isfinite(tau[2])) {
        if (fallback_omega.has_value()) {
            const auto& fb = *fallback_omega;
            if (std::isfinite(fb[0]) && std::isfinite(fb[1]) && std::isfinite(fb[2]) &&
                std::isfinite(fb[3])) {
                const std::array<float, 4> omega_cmd{
                    std::clamp(fb[0], veh.omega_min, veh.omega_max),
                    std::clamp(fb[1], veh.omega_min, veh.omega_max),
                    std::clamp(fb[2], veh.omega_min, veh.omega_max),
                    std::clamp(fb[3], veh.omega_min, veh.omega_max),
                };
                const std::array<float, 4> thrusts{
                    veh.k_t * omega_cmd[0] * omega_cmd[0],
                    veh.k_t * omega_cmd[1] * omega_cmd[1],
                    veh.k_t * omega_cmd[2] * omega_cmd[2],
                    veh.k_t * omega_cmd[3] * omega_cmd[3],
                };
                const auto achieved = thrusts_to_wrench(thrusts, veh);
                return MixerOutput{
                    omega_cmd,
                    thrusts,
                    achieved.first,
                    achieved.second,
                    true,
                    false,
                };
            }
        }
        const float t_min = veh.t_min_per_motor();
        const float t_max = veh.t_max_per_motor();
        const float t_hover = std::clamp(0.25f * veh.hover_thrust(), t_min, t_max);
        const std::array<float, 4> thrusts{t_hover, t_hover, t_hover, t_hover};
        const float w_hover = std::sqrt(std::max(t_hover, 0.0f) / veh.k_t);
        const auto achieved = thrusts_to_wrench(thrusts, veh);
        return MixerOutput{
            {w_hover, w_hover, w_hover, w_hover},
            thrusts,
            achieved.first,
            achieved.second,
            true,
            false,
        };
    }
    const float a = veh.a();
    const float k = veh.kappa();
    const float c_coll = 0.25f * thrust;
    const float c_rx = 0.25f * tau[0] / a;
    const float c_ry = 0.25f * tau[1] / a;
    const float c_rz = 0.25f * tau[2] / k;

    const std::array<float, 4> t_coll{c_coll, c_coll, c_coll, c_coll};
    const std::array<float, 4> t_rp{c_rx - c_ry, c_rx + c_ry, -c_rx + c_ry, -c_rx - c_ry};
    const std::array<float, 4> t_yaw{-c_rz, c_rz, -c_rz, c_rz};
    const std::array<float, 4> t_raw{
        t_coll[0] + t_rp[0] + t_yaw[0],
        t_coll[1] + t_rp[1] + t_yaw[1],
        t_coll[2] + t_rp[2] + t_yaw[2],
        t_coll[3] + t_rp[3] + t_yaw[3],
    };

    const float t_min = veh.t_min_per_motor();
    const float t_max = veh.t_max_per_motor();
    const float max_spread = t_max - t_min;
    const float lo_raw = detail::min4(t_raw);
    const float hi_raw = detail::max4(t_raw);
    const bool feasible = (lo_raw >= t_min - detail::kMixerTol) && (hi_raw <= t_max + detail::kMixerTol);

    std::array<float, 4> thrusts{};
    bool saturated = false;
    if (feasible) {
        thrusts = detail::clip4(t_raw, t_min, t_max);
    } else if (!desaturate) {
        thrusts = detail::clip4(t_raw, t_min, t_max);
        saturated = true;
    } else {
        saturated = true;
        const float spread_raw = hi_raw - lo_raw;
        if (spread_raw <= max_spread + detail::kMixerTol) {
            thrusts = detail::shift_into_bounds(t_raw, t_min, t_max);
        } else {
            const float spread_rp = detail::max4(t_rp) - detail::min4(t_rp);
            if (spread_rp <= max_spread + detail::kMixerTol) {
                const float lam_z = detail::max_yaw_scale(t_rp, t_yaw, max_spread);
                const std::array<float, 4> combined{
                    t_coll[0] + t_rp[0] + lam_z * t_yaw[0],
                    t_coll[1] + t_rp[1] + lam_z * t_yaw[1],
                    t_coll[2] + t_rp[2] + lam_z * t_yaw[2],
                    t_coll[3] + t_rp[3] + lam_z * t_yaw[3],
                };
                thrusts = detail::shift_into_bounds(combined, t_min, t_max);
            } else {
                const float lam_rp = max_spread / spread_rp;
                const std::array<float, 4> scaled{
                    t_rp[0] * lam_rp,
                    t_rp[1] * lam_rp,
                    t_rp[2] * lam_rp,
                    t_rp[3] * lam_rp,
                };
                const float mid = 0.5f * (t_min + t_max);
                const float t_mid = 0.5f * (detail::max4(scaled) + detail::min4(scaled));
                const float delta = mid - t_mid;
                thrusts = detail::clip4(
                    {scaled[0] + delta, scaled[1] + delta, scaled[2] + delta, scaled[3] + delta},
                    t_min,
                    t_max
                );
            }
        }
    }

    const float inv_kt = 1.0f / veh.k_t;
    const std::array<float, 4> omega_cmd{
        std::sqrt(std::max(thrusts[0], 0.0f) * inv_kt),
        std::sqrt(std::max(thrusts[1], 0.0f) * inv_kt),
        std::sqrt(std::max(thrusts[2], 0.0f) * inv_kt),
        std::sqrt(std::max(thrusts[3], 0.0f) * inv_kt),
    };
    const auto achieved = thrusts_to_wrench(thrusts, veh);
    return MixerOutput{omega_cmd, thrusts, achieved.first, achieved.second, saturated, true};
}

}  // namespace quadpoc
