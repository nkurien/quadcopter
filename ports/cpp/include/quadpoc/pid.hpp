// Reusable single-channel PID controller (ch07_control.tex).
// Direct port of src/quadpoc/controllers.py and ports/rust/src/pid.rs.

#pragma once

#include <optional>

#include "quadpoc/attitude.hpp"

namespace quadpoc {

enum class AntiWindupMode {
    Backcalc,
    Clamp,
    None,
};

struct PidConfig {
    float kp{0.0f};
    float ki{0.0f};
    float kd{0.0f};
    float kf{0.0f};
    float beta{1.0f};
    std::optional<float> d_cutoff_hz{};
    std::optional<float> u_min{};
    std::optional<float> u_max{};
    float kb{0.0f};
    AntiWindupMode anti_windup{AntiWindupMode::Backcalc};
};

struct PidState {
    float integral{0.0f};
    float d_filtered{0.0f};
    std::optional<float> prev_meas{};
    float last_error{0.0f};
    float last_u_raw{0.0f};
    float last_dt{0.0f};
    float last_integral_delta{0.0f};
};

struct PidOutput {
    float u;
    float u_raw;
    float p;
    float i;
    float d;
    float ff;
    bool saturated;
};

class Pid {
public:
    PidConfig config{};
    PidState state{};

    constexpr Pid() noexcept = default;
    constexpr explicit Pid(PidConfig cfg) noexcept : config(cfg) {}

    void reset() noexcept { state = PidState{}; }

    PidOutput step(
        float r,
        float meas,
        float dt,
        std::optional<float> meas_dot = std::nullopt,
        float ref_dot = 0.0f
    ) noexcept {
        const float error = r - meas;
        const float p_term = config.kp * (config.beta * r - meas);

        // Derivative on measurement (eq:pid_dom)
        float rate = 0.0f;
        if (meas_dot.has_value()) {
            rate = *meas_dot;
        } else if (state.prev_meas.has_value()) {
            rate = (meas - *state.prev_meas) / dt;
        }
        const float d_raw = -config.kd * rate;

        // First-order low-pass filter on D term (eq:dfilter)
        float d_term = d_raw;
        if (config.d_cutoff_hz.has_value() && *config.d_cutoff_hz > 0.0f) {
            const float tau_f = 1.0f / (kTau * (*config.d_cutoff_hz));
            const float alpha = dt / (dt + tau_f);
            d_term = state.d_filtered + alpha * (d_raw - state.d_filtered);
        }

        const float ff_term = config.kf * ref_dot;
        const float i_term = state.integral;
        const float u_raw = p_term + i_term + d_term + ff_term;

        float u = u_raw;
        if (config.u_min.has_value() && u < *config.u_min) {
            u = *config.u_min;
        }
        if (config.u_max.has_value() && u > *config.u_max) {
            u = *config.u_max;
        }
        const bool saturated = (u != u_raw);

        // Guard ki == 0 so P-only channels never accumulate back-calc debt
        float delta_i = 0.0f;
        if (config.ki != 0.0f) {
            if (config.anti_windup == AntiWindupMode::None) {
                delta_i = config.ki * error * dt;
            } else if (config.anti_windup == AntiWindupMode::Clamp) {
                const bool pushing_further =
                    saturated && ((error > 0.0f && u_raw > 0.0f) || (error < 0.0f && u_raw < 0.0f));
                delta_i = pushing_further ? 0.0f : (config.ki * error * dt);
            } else {
                delta_i = (config.ki * error + config.kb * (u - u_raw)) * dt;
            }
        }

        state.integral += delta_i;
        state.d_filtered = d_term;
        state.prev_meas = meas;
        state.last_error = error;
        state.last_u_raw = u_raw;
        state.last_dt = dt;
        state.last_integral_delta = delta_i;

        return PidOutput{u, u_raw, p_term, i_term, d_term, ff_term, saturated};
    }

    void notify_saturation(
        bool saturated,
        std::optional<float> u_applied = std::nullopt
    ) noexcept {
        if (!saturated || config.ki == 0.0f || config.anti_windup == AntiWindupMode::None ||
            state.last_dt <= 0.0f) {
            return;
        }
        if (u_applied.has_value() && config.anti_windup == AntiWindupMode::Backcalc) {
            state.integral += config.kb * (*u_applied - state.last_u_raw) * state.last_dt;
            return;
        }
        const bool pushing_further =
            (state.last_error > 0.0f && state.last_u_raw > 0.0f) ||
            (state.last_error < 0.0f && state.last_u_raw < 0.0f);
        if (pushing_further) {
            state.integral -= state.last_integral_delta;
            state.last_integral_delta = 0.0f;
        }
    }
};

}  // namespace quadpoc
