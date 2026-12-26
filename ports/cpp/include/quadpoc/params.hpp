// Vehicle, controller, rate, and estimator constants from configs/vehicle.yaml.
// Do not hand-edit constants here; regenerate via `python -m quadpoc.golden`.

#pragma once

#include <array>

namespace quadpoc {

constexpr float kFrac1Sqrt2 = 0.70710678f;

struct VehicleParams {
    float gravity;
    float mass;
    float arm_length;
    std::array<float, 3> inertia;
    float k_t;
    float k_q;
    float tau_m;
    float omega_min;
    float omega_max;

    constexpr float a() const noexcept { return arm_length * kFrac1Sqrt2; }
    constexpr float kappa() const noexcept { return k_q / k_t; }
    constexpr float hover_thrust() const noexcept { return mass * gravity; }
    constexpr float t_max_per_motor() const noexcept { return k_t * omega_max * omega_max; }
    constexpr float t_min_per_motor() const noexcept { return k_t * omega_min * omega_min; }
};

struct RateGains {
    std::array<float, 3> kp;
    std::array<float, 3> ki;
    std::array<float, 3> kd;
    float d_cutoff_hz;
    std::array<float, 3> kb;
};

struct AttitudeGains {
    std::array<float, 3> kp;
};

struct VelocityGains {
    std::array<float, 3> kp;
    std::array<float, 3> ki;
    std::array<float, 3> kb;
};

struct PositionGains {
    std::array<float, 3> kp;
    float max_tilt_rad;
    float min_specific_force_g;
};

struct GainsParams {
    RateGains rate;
    AttitudeGains attitude;
    VelocityGains velocity;
    PositionGains position;
};

struct RatesParams {
    float dt;
    float dt_imu;
    float dt_attitude;
    float dt_position;
    float latency_s;
    float max_fault_hold_s;
    float max_position_fault_hold_s;
};

struct EstimatorParams {
    float mahony_kp;
    float mahony_ki;
    float mahony_yaw_kp;
    float mahony_accel_gate;
    float pos_kf_accel_std;
    float pos_aiding_jerk_std;
    float pos_aiding_timeout_s;
    float pos_aiding_decay_tau_s;
    float pos_noise_std;
    float vel_noise_std;
};

struct Params {
    VehicleParams vehicle;
    GainsParams gains;
    RatesParams rates;
    EstimatorParams estimator;
};

constexpr Params kDefaultParams{
    VehicleParams{
        9.81f,
        0.5f,
        0.125f,
        {0.003f, 0.003f, 0.0055f},
        3e-07f,
        4.8e-09f,
        0.02f,
        0.0f,
        3000.0f,
    },
    GainsParams{
        RateGains{
            {0.08f, 0.08f, 0.148f},
            {0.2f, 0.2f, 0.0f},
            {0.0f, 0.0f, 0.0f},
            80.0f,
            {20.0f, 20.0f, 20.0f},
        },
        AttitudeGains{{8.0f, 8.0f, 3.0f}},
        VelocityGains{
            {2.0f, 2.0f, 4.0f},
            {0.5f, 0.5f, 2.0f},
            {2.0f, 2.0f, 4.0f},
        },
        PositionGains{
            {0.5f, 0.5f, 1.0f},
            0.5235988f,
            0.1f,
        },
    },
    RatesParams{
        0.0005f,
        0.001f,
        0.002f,
        0.01f,
        0.003f,
        0.005f,
        0.05f,
    },
    EstimatorParams{
        2.0f,
        1.0f,
        2.0f,
        0.25f,
        0.5f,
        1.5f,
        0.05f,
        0.2f,
        0.01f,
        0.02f,
    },
};

}  // namespace quadpoc
