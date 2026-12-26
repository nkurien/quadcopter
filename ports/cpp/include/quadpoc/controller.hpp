// Cascaded attitude-rate and full 4-layer position flight controllers (ch08_cascade.tex).
// Direct port of src/quadpoc/controllers.py and ports/rust/src/controller.rs.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

#include "quadpoc/attitude.hpp"
#include "quadpoc/params.hpp"
#include "quadpoc/pid.hpp"

namespace quadpoc {

struct StateEstimate {
    Vec3 p{0.0f, 0.0f, 0.0f};
    Vec3 v{0.0f, 0.0f, 0.0f};
    Quat q{1.0f, 0.0f, 0.0f, 0.0f};
    Vec3 omega{0.0f, 0.0f, 0.0f};
};

// Shortest-path body-frame attitude error 2 * sgn(w_e) * u_e (eq:attq).
inline Vec3 quaternion_attitude_error(const Quat& q_est, const Quat& q_ref) noexcept {
    const Quat q_e = quat_mul(quat_conj(quat_normalize(q_est)), quat_normalize(q_ref));
    const float sign = (q_e[0] < 0.0f) ? -1.0f : 1.0f;
    return {2.0f * sign * q_e[1], 2.0f * sign * q_e[2], 2.0f * sign * q_e[3]};
}

// Convert desired world acceleration and yaw to (T, q_ref, R_des) (eq:Fdes, eq:Tzdes, eq:Rdes).
inline std::tuple<float, Quat, Mat3> thrust_vector_to_attitude(
    const Vec3& a_des,
    float yaw_des,
    const VehicleParams& veh,
    std::optional<float> max_tilt_rad,
    float min_specific_force_g
) noexcept {
    const float g = veh.gravity;
    const float az_plus_g = std::max(a_des[2] + g, min_specific_force_g * g);
    float ax = a_des[0];
    float ay = a_des[1];

    if (max_tilt_rad.has_value() && *max_tilt_rad > 0.0f) {
        const float max_horiz = az_plus_g * std::tan(*max_tilt_rad);
        const float horiz = std::hypot(ax, ay);
        if (horiz > max_horiz && horiz > 0.0f) {
            const float scale = max_horiz / horiz;
            ax *= scale;
            ay *= scale;
        }
    }

    const Vec3 f_des{veh.mass * ax, veh.mass * ay, veh.mass * az_plus_g};
    const float thrust_raw = norm3(f_des);
    const float inv_t = 1.0f / thrust_raw;
    const Vec3 z_b{f_des[0] * inv_t, f_des[1] * inv_t, f_des[2] * inv_t};
    const float thrust =
        std::clamp(thrust_raw, 4.0f * veh.t_min_per_motor(), 4.0f * veh.t_max_per_motor());

    const Vec3 x_c{std::cos(yaw_des), std::sin(yaw_des), 0.0f};
    Vec3 y_raw = cross3(z_b, x_c);
    float y_norm = norm3(y_raw);
    if (y_norm < 1e-6f) {
        y_raw = cross3(z_b, Vec3{0.0f, 1.0f, 0.0f});
        y_norm = norm3(y_raw);
    }
    const float inv_y = 1.0f / y_norm;
    const Vec3 y_b{y_raw[0] * inv_y, y_raw[1] * inv_y, y_raw[2] * inv_y};
    const Vec3 x_b = cross3(y_b, z_b);

    const Mat3 r_des{{
        {x_b[0], y_b[0], z_b[0]},
        {x_b[1], y_b[1], z_b[1]},
        {x_b[2], y_b[2], z_b[2]},
    }};
    return {thrust, r_to_quat(r_des), r_des};
}

namespace detail {

inline bool vec3_finite(const Vec3& v) noexcept {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

inline bool quat_finite(const Quat& q) noexcept {
    return std::isfinite(q[0]) && std::isfinite(q[1]) && std::isfinite(q[2]) && std::isfinite(q[3]);
}

}  // namespace detail

struct FaultTracker {
    float max_hold_s{0.005f};
    float hold_s{0.0f};
    bool active{false};
    bool latched{false};
    std::uint32_t count{0};

    explicit FaultTracker(float limit_s = 0.005f) noexcept : max_hold_s(limit_s) {}

    void reset() noexcept {
        hold_s = 0.0f;
        active = false;
        latched = false;
        count = 0;
    }

    void record_fault(float dt, float fallback_dt = 0.001f) noexcept {
        const float dt_step = (std::isfinite(dt) && dt > 0.0f) ? dt : fallback_dt;
        if (count < 0xFFFFFFFFu) {
            ++count;
        }
        active = true;
        hold_s += dt_step;
        if (hold_s > max_hold_s) {
            latched = true;
        }
    }

    void record_valid() noexcept {
        active = false;
        hold_s = 0.0f;
    }
};

class AttitudeRateController {
public:
    std::array<Pid, 3> attitude_pids{};
    std::array<Pid, 3> rate_pids{};
    Vec3 omega_ref{0.0f, 0.0f, 0.0f};
    Vec3 last_tau{0.0f, 0.0f, 0.0f};
    FaultTracker attitude_fault{0.005f};
    FaultTracker rate_fault{0.005f};

    explicit AttitudeRateController(
        const GainsParams& gains,
        AntiWindupMode anti_windup = AntiWindupMode::Backcalc,
        float fault_hold_limit_s = 0.005f
    ) noexcept
        : attitude_fault(fault_hold_limit_s), rate_fault(fault_hold_limit_s) {
        for (std::size_t i = 0; i < 3; ++i) {
            PidConfig a_cfg{};
            a_cfg.kp = gains.attitude.kp[i];
            a_cfg.anti_windup = AntiWindupMode::None;
            a_cfg.max_fault_hold_s = fault_hold_limit_s;
            attitude_pids[i] = Pid{a_cfg};

            PidConfig r_cfg{};
            r_cfg.kp = gains.rate.kp[i];
            r_cfg.ki = gains.rate.ki[i];
            r_cfg.kd = gains.rate.kd[i];
            if (gains.rate.kd[i] > 0.0f) {
                r_cfg.d_cutoff_hz = gains.rate.d_cutoff_hz;
            }
            r_cfg.kb = gains.rate.kb[i];
            r_cfg.anti_windup = anti_windup;
            r_cfg.max_fault_hold_s = fault_hold_limit_s;
            rate_pids[i] = Pid{r_cfg};
        }
    }

    bool fault_active() const noexcept { return attitude_fault.active || rate_fault.active; }

    bool fault_latched() const noexcept { return attitude_fault.latched || rate_fault.latched; }

    std::uint32_t fault_count() const noexcept {
        const std::uint64_t total =
            static_cast<std::uint64_t>(attitude_fault.count) + rate_fault.count;
        return (total > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<std::uint32_t>(total);
    }

    void reset() noexcept {
        for (Pid& p : attitude_pids) {
            p.reset();
        }
        for (Pid& p : rate_pids) {
            p.reset();
        }
        omega_ref = {0.0f, 0.0f, 0.0f};
        last_tau = {0.0f, 0.0f, 0.0f};
        attitude_fault.reset();
        rate_fault.reset();
    }

    Vec3 update_attitude(const StateEstimate& est, const Quat& q_ref, float dt) noexcept {
        if (!std::isfinite(dt) || dt <= 0.0f || !detail::quat_finite(est.q) ||
            !detail::quat_finite(q_ref)) {
            attitude_fault.record_fault(dt, 0.002f);
            return omega_ref;
        }
        attitude_fault.record_valid();
        const Vec3 err = quaternion_attitude_error(est.q, q_ref);
        for (std::size_t i = 0; i < 3; ++i) {
            omega_ref[i] = attitude_pids[i].step(err[i], 0.0f, dt).u;
        }
        return omega_ref;
    }

    Vec3 update_rate(
        const StateEstimate& est,
        float dt,
        std::optional<Vec3> omega_ref_override = std::nullopt
    ) noexcept {
        const Vec3 target = omega_ref_override.value_or(omega_ref);
        if (!std::isfinite(dt) || dt <= 0.0f || !detail::vec3_finite(est.omega) ||
            !detail::vec3_finite(target)) {
            rate_fault.record_fault(dt, 0.001f);
            return last_tau;
        }
        rate_fault.record_valid();
        Vec3 tau{};
        for (std::size_t i = 0; i < 3; ++i) {
            tau[i] = rate_pids[i].step(target[i], est.omega[i], dt).u;
        }
        last_tau = tau;
        return tau;
    }

    void notify_saturation(
        bool saturated,
        std::optional<Vec3> tau_applied = std::nullopt
    ) noexcept {
        if (!saturated) {
            return;
        }
        for (std::size_t i = 0; i < 3; ++i) {
            const std::optional<float> applied =
                tau_applied.has_value() ? std::optional<float>{(*tau_applied)[i]} : std::nullopt;
            rate_pids[i].notify_saturation(true, applied);
        }
    }
};

class CascadedController {
public:
    Params params;
    std::array<Pid, 3> position_pids{};
    std::array<Pid, 3> velocity_pids{};
    AttitudeRateController inner;
    FaultTracker position_fault{0.05f};
    Vec3 v_ref{0.0f, 0.0f, 0.0f};
    Vec3 a_des{0.0f, 0.0f, 0.0f};
    float t_cmd{0.0f};
    Quat q_ref{1.0f, 0.0f, 0.0f, 0.0f};

    explicit CascadedController(
        const Params& p,
        AntiWindupMode anti_windup = AntiWindupMode::Backcalc
    ) noexcept
        : params(p),
          inner(p.gains, anti_windup, p.rates.max_fault_hold_s),
          position_fault(p.rates.max_position_fault_hold_s),
          t_cmd(p.vehicle.hover_thrust()) {
        for (std::size_t i = 0; i < 3; ++i) {
            PidConfig p_cfg{};
            p_cfg.kp = p.gains.position.kp[i];
            p_cfg.anti_windup = AntiWindupMode::None;
            p_cfg.max_fault_hold_s = p.rates.max_position_fault_hold_s;
            position_pids[i] = Pid{p_cfg};

            PidConfig v_cfg{};
            v_cfg.kp = p.gains.velocity.kp[i];
            v_cfg.ki = p.gains.velocity.ki[i];
            v_cfg.kb = p.gains.velocity.kb[i];
            v_cfg.anti_windup = anti_windup;
            v_cfg.max_fault_hold_s = p.rates.max_position_fault_hold_s;
            velocity_pids[i] = Pid{v_cfg};
        }
    }

    bool fault_active() const noexcept { return position_fault.active || inner.fault_active(); }

    bool fault_latched() const noexcept { return position_fault.latched || inner.fault_latched(); }

    std::uint32_t fault_count() const noexcept {
        const std::uint64_t total =
            static_cast<std::uint64_t>(position_fault.count) + inner.fault_count();
        return (total > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<std::uint32_t>(total);
    }

    void reset() noexcept {
        for (Pid& p : position_pids) {
            p.reset();
        }
        for (Pid& p : velocity_pids) {
            p.reset();
        }
        inner.reset();
        position_fault.reset();
        v_ref = {0.0f, 0.0f, 0.0f};
        a_des = {0.0f, 0.0f, 0.0f};
        t_cmd = params.vehicle.hover_thrust();
        q_ref = {1.0f, 0.0f, 0.0f, 0.0f};
    }

    std::pair<float, Quat> update_position(
        const StateEstimate& est,
        const Vec3& p_ref,
        float yaw_ref,
        float dt
    ) noexcept {
        if (!std::isfinite(dt) || dt <= 0.0f || !detail::vec3_finite(est.p) ||
            !detail::vec3_finite(est.v) || !detail::vec3_finite(p_ref) || !std::isfinite(yaw_ref)) {
            position_fault.record_fault(dt, params.rates.dt_position);
            return {t_cmd, q_ref};
        }
        position_fault.record_valid();
        for (std::size_t i = 0; i < 3; ++i) {
            v_ref[i] = position_pids[i].step(p_ref[i], est.p[i], dt).u;
            a_des[i] = velocity_pids[i].step(v_ref[i], est.v[i], dt).u;
        }
        const auto res = thrust_vector_to_attitude(
            a_des,
            yaw_ref,
            params.vehicle,
            params.gains.position.max_tilt_rad,
            params.gains.position.min_specific_force_g
        );
        t_cmd = std::get<0>(res);
        q_ref = std::get<1>(res);
        const Mat3& r_des = std::get<2>(res);
        const float inv_m = 1.0f / params.vehicle.mass;
        const Vec3 a_ach{
            t_cmd * inv_m * r_des[0][2],
            t_cmd * inv_m * r_des[1][2],
            t_cmd * inv_m * r_des[2][2] - params.vehicle.gravity,
        };
        for (std::size_t i = 0; i < 3; ++i) {
            if (std::fabs(a_ach[i] - a_des[i]) > 1e-6f) {
                velocity_pids[i].notify_saturation(true, a_ach[i]);
            }
        }
        return {t_cmd, q_ref};
    }

    Vec3 update_attitude(const StateEstimate& est, float dt) noexcept {
        return inner.update_attitude(est, q_ref, dt);
    }

    Vec3 update_rate(const StateEstimate& est, float dt) noexcept {
        return inner.update_rate(est, dt);
    }

    void notify_saturation(
        bool saturated,
        std::optional<Vec3> tau_applied = std::nullopt
    ) noexcept {
        inner.notify_saturation(saturated, tau_applied);
    }
};

}  // namespace quadpoc
