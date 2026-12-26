// Mahony SO(3) attitude/bias observer and translational Kalman filters (ch06_estimation.tex).
// Direct port of src/quadpoc/estimator.py and ports/rust/src/estimator.rs.

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

#include "quadpoc/attitude.hpp"
#include "quadpoc/controller.hpp"
#include "quadpoc/params.hpp"

namespace quadpoc {

constexpr float kKfMinS = 1e-7f;

inline bool vec3_is_finite(const Vec3& v) noexcept {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

struct SensorMeasurement {
    float t{0.0f};
    Vec3 gyro{0.0f, 0.0f, 0.0f};
    Vec3 accel{0.0f, 0.0f, 0.0f};
    std::optional<float> yaw{};
    std::optional<Vec3> pos{};
    std::optional<Vec3> vel{};
};

inline bool imu_is_finite(const SensorMeasurement& meas) noexcept {
    return std::isfinite(meas.t) && vec3_is_finite(meas.gyro) && vec3_is_finite(meas.accel);
}

inline std::pair<float, float> accel_tilt_angles(const Vec3& accel) noexcept {
    const float phi = std::atan2(accel[1], accel[2]);
    const float theta = std::atan2(-accel[0], std::hypot(accel[1], accel[2]));
    return {phi, theta};
}

class PositionVelocityKf {
public:
    float accel_var{0.0f};
    float r_pos{0.0f};
    float r_vel{0.0f};
    Vec3 p{0.0f, 0.0f, 0.0f};
    Vec3 v{0.0f, 0.0f, 0.0f};
    std::array<std::array<std::array<float, 2>, 2>, 3> cov{};

    PositionVelocityKf(float accel_std, float pos_std, float vel_std) noexcept
        : accel_var(accel_std * accel_std), r_pos(pos_std * pos_std), r_vel(vel_std * vel_std) {
        reset({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f});
    }

    void reset(const Vec3& p0, const Vec3& v0) noexcept {
        p = p0;
        v = v0;
        for (std::size_t i = 0; i < 3; ++i) {
            cov[i] = {{{0.1f, 0.0f}, {0.0f, 0.1f}}};
        }
    }

    void predict(const Vec3& a_world, float dt) noexcept {
        if (!std::isfinite(dt) || dt <= 0.0f || !vec3_is_finite(a_world)) {
            return;
        }
        const float dt2 = dt * dt;
        const float g0 = 0.5f * dt2;
        const float g1 = dt;
        const float q00 = accel_var * g0 * g0;
        const float q01 = accel_var * g0 * g1;
        const float q11 = accel_var * g1 * g1;

        for (std::size_t i = 0; i < 3; ++i) {
            p[i] += v[i] * dt + 0.5f * a_world[i] * dt2;
            v[i] += a_world[i] * dt;

            const float p00 = cov[i][0][0];
            const float p01 = cov[i][0][1];
            const float p10 = cov[i][1][0];
            const float p11 = cov[i][1][1];

            const float fp00 = p00 + dt * p10;
            const float fp01 = p01 + dt * p11;
            cov[i][0][0] = fp00 + dt * fp01 + q00;
            cov[i][0][1] = fp01 + q01;
            cov[i][1][0] = p10 + dt * p11 + q01;
            cov[i][1][1] = p11 + q11;
        }
    }

    void update_position(const Vec3& pos_meas) noexcept {
        if (!vec3_is_finite(pos_meas)) {
            return;
        }
        for (std::size_t i = 0; i < 3; ++i) {
            const float p00 = cov[i][0][0];
            const float p01 = cov[i][0][1];
            const float p10 = cov[i][1][0];
            const float p11 = cov[i][1][1];
            const float s_val = p00 + r_pos;
            if (!std::isfinite(s_val) || s_val <= kKfMinS) {
                continue;
            }
            const float k0 = p00 / s_val;
            const float k1 = p10 / s_val;
            const float innov = pos_meas[i] - p[i];
            p[i] += k0 * innov;
            v[i] += k1 * innov;
            cov[i][0][0] = (1.0f - k0) * p00;
            cov[i][0][1] = (1.0f - k0) * p01;
            cov[i][1][0] = -k1 * p00 + p10;
            cov[i][1][1] = -k1 * p01 + p11;
        }
    }

    void update_velocity(const Vec3& vel_meas) noexcept {
        if (!vec3_is_finite(vel_meas)) {
            return;
        }
        for (std::size_t i = 0; i < 3; ++i) {
            const float p00 = cov[i][0][0];
            const float p01 = cov[i][0][1];
            const float p10 = cov[i][1][0];
            const float p11 = cov[i][1][1];
            const float s_val = p11 + r_vel;
            if (!std::isfinite(s_val) || s_val <= kKfMinS) {
                continue;
            }
            const float k0 = p01 / s_val;
            const float k1 = p11 / s_val;
            const float innov = vel_meas[i] - v[i];
            p[i] += k0 * innov;
            v[i] += k1 * innov;
            cov[i][0][0] = p00 - k0 * p10;
            cov[i][0][1] = p01 - k0 * p11;
            cov[i][1][0] = (1.0f - k1) * p10;
            cov[i][1][1] = (1.0f - k1) * p11;
        }
    }
};

class KinematicAccelTracker {
public:
    float r_pos{0.0f};
    float jerk_var{0.0f};
    float timeout_s{0.05f};
    float decay_tau_s{0.20f};
    std::array<Vec3, 3> x{};
    std::array<Mat3, 3> cov{};
    std::optional<float> last_t{};
    float time_since_update{0.0f};
    bool has_sample{false};
    bool position_lost{false};

    KinematicAccelTracker(
        float pos_std,
        float jerk_std,
        float timeout = 0.05f,
        float decay_tau = 0.20f
    ) noexcept
        : r_pos(pos_std * pos_std),
          jerk_var(jerk_std * jerk_std),
          timeout_s(timeout),
          decay_tau_s(decay_tau) {
        reset({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f});
    }

    void reset(const Vec3& p0, const Vec3& v0) noexcept {
        for (std::size_t i = 0; i < 3; ++i) {
            x[i] = {p0[i], v0[i], 0.0f};
            cov[i] = {{{0.01f, 0.0f, 0.0f}, {0.0f, 0.1f, 0.0f}, {0.0f, 0.0f, 1.0f}}};
        }
        last_t = std::nullopt;
        time_since_update = 0.0f;
        has_sample = false;
        position_lost = false;
    }

    Vec3 accel() const noexcept { return {x[0][2], x[1][2], x[2][2]}; }

    void decay(float dt) noexcept {
        if (dt <= 0.0f) {
            return;
        }
        time_since_update += dt;
        if (time_since_update > timeout_s) {
            position_lost = true;
            if (has_sample) {
                if (decay_tau_s > 0.0f) {
                    const float scale = 1.0f / (1.0f + dt / decay_tau_s);
                    for (std::size_t i = 0; i < 3; ++i) {
                        x[i][2] *= scale;
                    }
                } else {
                    for (std::size_t i = 0; i < 3; ++i) {
                        x[i][2] = 0.0f;
                    }
                }
            }
        }
    }

    Vec3 update(const Vec3& pos_meas, float t, float default_dt) noexcept {
        if (has_sample && time_since_update > timeout_s) {
            for (std::size_t i = 0; i < 3; ++i) {
                x[i][0] = pos_meas[i];
                x[i][2] = 0.0f;
                cov[i] = {{{0.01f, 0.0f, 0.0f}, {0.0f, 0.1f, 0.0f}, {0.0f, 0.0f, 1.0f}}};
            }
            last_t = t;
            time_since_update = 0.0f;
            position_lost = false;
            return accel();
        }
        const float dt =
            !has_sample ? 0.0f : ((last_t.has_value() && t > *last_t) ? (t - *last_t) : default_dt);
        last_t = t;
        time_since_update = 0.0f;
        has_sample = true;
        position_lost = false;
        const float half_dt2 = 0.5f * dt * dt;
        const Mat3 f_mat{{{1.0f, dt, half_dt2}, {0.0f, 1.0f, dt}, {0.0f, 0.0f, 1.0f}}};
        const Vec3 q_diag =
            (dt == 0.0f) ? Vec3{0.0f, 0.0f, 0.0f} : Vec3{1e-6f, 1e-4f, jerk_var * dt};

        for (std::size_t axis = 0; axis < 3; ++axis) {
            const Vec3 xa = x[axis];
            const Vec3 xp{
                xa[0] + dt * xa[1] + half_dt2 * xa[2],
                xa[1] + dt * xa[2],
                xa[2],
            };

            const Mat3& p_old = cov[axis];
            Mat3 fp{};
            for (std::size_t r = 0; r < 3; ++r) {
                for (std::size_t c = 0; c < 3; ++c) {
                    fp[r][c] = f_mat[r][0] * p_old[0][c] + f_mat[r][1] * p_old[1][c] +
                               f_mat[r][2] * p_old[2][c];
                }
            }
            Mat3 pp{};
            for (std::size_t r = 0; r < 3; ++r) {
                for (std::size_t c = 0; c < 3; ++c) {
                    pp[r][c] = fp[r][0] * f_mat[c][0] + fp[r][1] * f_mat[c][1] +
                               fp[r][2] * f_mat[c][2];
                }
                pp[r][r] += q_diag[r];
            }

            const float s_val = pp[0][0] + r_pos;
            if (!std::isfinite(s_val) || s_val <= kKfMinS) {
                x[axis] = xp;
                cov[axis] = pp;
                continue;
            }
            const Vec3 k{pp[0][0] / s_val, pp[1][0] / s_val, pp[2][0] / s_val};
            const float innov = pos_meas[axis] - xp[0];
            for (std::size_t r = 0; r < 3; ++r) {
                x[axis][r] = xp[r] + k[r] * innov;
            }
            Mat3 p_new{};
            for (std::size_t r = 0; r < 3; ++r) {
                for (std::size_t c = 0; c < 3; ++c) {
                    p_new[r][c] = pp[r][c] - k[r] * pp[0][c];
                }
            }
            cov[axis] = p_new;
        }
        return accel();
    }
};

class MahonyEstimator {
public:
    Params params;
    bool use_pos_aiding{true};
    Quat q{1.0f, 0.0f, 0.0f, 0.0f};
    Vec3 bias{0.0f, 0.0f, 0.0f};
    KinematicAccelTracker accel_tracker;
    PositionVelocityKf pos_kf;
    StateEstimate last_estimate{};
    float fault_hold_s{0.0f};
    bool fault_active{false};
    bool fault_latched{false};
    std::uint32_t fault_count{0};
    std::uint32_t aux_fault_count{0};
    float pos_age_s{0.0f};
    bool position_lost{false};

    explicit MahonyEstimator(const Params& p, bool pos_aiding = true) noexcept
        : params(p),
          use_pos_aiding(pos_aiding),
          accel_tracker(
              p.estimator.pos_noise_std,
              p.estimator.pos_aiding_jerk_std,
              p.estimator.pos_aiding_timeout_s,
              p.estimator.pos_aiding_decay_tau_s
          ),
          pos_kf(
              p.estimator.pos_kf_accel_std,
              p.estimator.pos_noise_std,
              p.estimator.vel_noise_std
          ) {}

    void reset(const Vec3& p0, const Vec3& v0, const Quat& q0) noexcept {
        q = quat_normalize(q0);
        bias = {0.0f, 0.0f, 0.0f};
        accel_tracker.reset(p0, v0);
        pos_kf.reset(p0, v0);
        last_estimate = StateEstimate{p0, v0, q, {0.0f, 0.0f, 0.0f}};
        fault_hold_s = 0.0f;
        fault_active = false;
        fault_latched = false;
        fault_count = 0;
        aux_fault_count = 0;
        pos_age_s = 0.0f;
        position_lost = false;
    }

    StateEstimate update(const SensorMeasurement& meas, float dt) noexcept {
        if (!std::isfinite(dt) || dt <= 0.0f || !imu_is_finite(meas)) {
            const float dt_step = (std::isfinite(dt) && dt > 0.0f) ? dt : params.rates.dt_imu;
            if (fault_count < 0xFFFFFFFFu) {
                ++fault_count;
            }
            fault_active = true;
            fault_hold_s += dt_step;
            if (fault_hold_s > params.rates.max_fault_hold_s) {
                fault_latched = true;
            }
            return last_estimate;
        }
        fault_active = false;
        fault_hold_s = 0.0f;

        std::optional<float> yaw_meas = meas.yaw;
        if (yaw_meas.has_value() && !std::isfinite(*yaw_meas)) {
            yaw_meas = std::nullopt;
            if (aux_fault_count < 0xFFFFFFFFu) {
                ++aux_fault_count;
            }
        }
        std::optional<Vec3> pos_meas = meas.pos;
        if (pos_meas.has_value() && !vec3_is_finite(*pos_meas)) {
            pos_meas = std::nullopt;
            if (aux_fault_count < 0xFFFFFFFFu) {
                ++aux_fault_count;
            }
        }
        std::optional<Vec3> vel_meas = meas.vel;
        if (vel_meas.has_value() && !vec3_is_finite(*vel_meas)) {
            vel_meas = std::nullopt;
            if (aux_fault_count < 0xFFFFFFFFu) {
                ++aux_fault_count;
            }
        }

        const float g = params.vehicle.gravity;
        const EstimatorParams& ep = params.estimator;
        const Mat3 r_hat = quat_to_r(q);

        if (pos_meas.has_value()) {
            pos_age_s = 0.0f;
            position_lost = false;
            if (use_pos_aiding) {
                accel_tracker.update(*pos_meas, meas.t, params.rates.dt_position);
            }
        } else {
            pos_age_s += dt;
            if (pos_age_s > ep.pos_aiding_timeout_s) {
                position_lost = true;
            }
            if (use_pos_aiding) {
                accel_tracker.decay(dt);
            }
        }
        const Vec3 a_ext = use_pos_aiding ? accel_tracker.accel() : Vec3{0.0f, 0.0f, 0.0f};

        const Vec3 f_ref_world{a_ext[0], a_ext[1], a_ext[2] + g};
        const float f_ref_norm = norm3(f_ref_world);
        const float f_norm = norm3(meas.accel);
        Vec3 err{0.0f, 0.0f, 0.0f};
        float gain_scale = 0.0f;

        if (f_norm > 1e-6f && f_ref_norm > 1e-6f) {
            const float rel_dev = std::fabs(f_norm - f_ref_norm) / f_ref_norm;
            gain_scale = (ep.mahony_accel_gate <= 0.0f || rel_dev <= ep.mahony_accel_gate)
                             ? 1.0f
                             : (ep.mahony_accel_gate / rel_dev);
            const float inv_f = 1.0f / f_norm;
            const Vec3 v_m{
                meas.accel[0] * inv_f,
                meas.accel[1] * inv_f,
                meas.accel[2] * inv_f,
            };
            const Vec3 f_ref_body = mat3_t_mul_vec3(r_hat, f_ref_world);
            const float inv_ref = 1.0f / f_ref_norm;
            const Vec3 v_hat{
                f_ref_body[0] * inv_ref,
                f_ref_body[1] * inv_ref,
                f_ref_body[2] * inv_ref,
            };
            err = cross3(v_m, v_hat);
        }

        Vec3 yaw_err_body{0.0f, 0.0f, 0.0f};
        if (yaw_meas.has_value() && ep.mahony_yaw_kp > 0.0f) {
            const float psi_hat = quat_to_euler(q)[2];
            const float yaw_err = wrap_angle(*yaw_meas - psi_hat);
            yaw_err_body = mat3_t_mul_vec3(r_hat, Vec3{0.0f, 0.0f, yaw_err});
        }

        const bool has_yaw = yaw_meas.has_value();
        Vec3 omega_hat{};
        Vec3 omega_corr{};
        for (std::size_t i = 0; i < 3; ++i) {
            const float err_for_bias = gain_scale * err[i] + (has_yaw ? yaw_err_body[i] : 0.0f);
            bias[i] -= ep.mahony_ki * err_for_bias * dt;
            omega_hat[i] = meas.gyro[i] - bias[i];
            omega_corr[i] = omega_hat[i] + (ep.mahony_kp * gain_scale) * err[i] +
                            ep.mahony_yaw_kp * yaw_err_body[i];
        }

        const Vec3 step_vec{omega_corr[0] * dt, omega_corr[1] * dt, omega_corr[2] * dt};
        q = quat_normalize(quat_mul(q, quat_exp(step_vec)));

        const Mat3 r_new = quat_to_r(q);
        const Vec3 a_rot = mat3_mul_vec3(r_new, meas.accel);
        const Vec3 a_world{a_rot[0], a_rot[1], a_rot[2] - g};
        pos_kf.predict(a_world, dt);
        if (pos_meas.has_value()) {
            pos_kf.update_position(*pos_meas);
        }
        if (vel_meas.has_value()) {
            pos_kf.update_velocity(*vel_meas);
        }

        last_estimate = StateEstimate{pos_kf.p, pos_kf.v, q, omega_hat};
        return last_estimate;
    }
};

}  // namespace quadpoc
