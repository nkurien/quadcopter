// Unit tests for embedded C++17 attitude, PID, and mixer modules (-fno-exceptions -fno-rtti).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "quadpoc/attitude.hpp"
#include "quadpoc/controller.hpp"
#include "quadpoc/estimator.hpp"
#include "quadpoc/mixer.hpp"
#include "quadpoc/params.hpp"
#include "quadpoc/pid.hpp"

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_attitude_round_trips() {
    const float cases[5][3] = {
        {0.0f, 0.0f, 0.0f},
        {0.3f, -0.4f, 0.7f},
        {-1.1f, 0.5f, -2.0f},
        {quadpoc::kPi, 0.0f, 0.0f},
        {0.0f, 0.0f, quadpoc::kPi},
    };
    for (const auto& c : cases) {
        const auto q = quadpoc::euler_to_quat(c[0], c[1], c[2]);
        const auto r = quadpoc::quat_to_r(q);
        const auto q_rec = quadpoc::r_to_quat(r);
        const auto r_rec = quadpoc::quat_to_r(q_rec);
        for (std::size_t row = 0; row < 3; ++row) {
            for (std::size_t col = 0; col < 3; ++col) {
                check(std::fabs(r[row][col] - r_rec[row][col]) < 1e-5f, "R round-trip");
            }
        }
        const auto id = quadpoc::quat_mul(q, quadpoc::quat_conj(q));
        check(std::fabs(id[0] - 1.0f) < 1e-6f, "q * q* w == 1");
        check(
            std::fabs(id[1]) < 1e-6f && std::fabs(id[2]) < 1e-6f && std::fabs(id[3]) < 1e-6f,
            "q * q* vec == 0"
        );
        if (std::fabs(c[1]) < 1.0f && std::fabs(c[0]) < 3.0f && std::fabs(c[2]) < 3.0f) {
            const auto e = quadpoc::quat_to_euler(q);
            check(std::fabs(e[0] - c[0]) < 1e-5f, "roll round-trip");
            check(std::fabs(e[1] - c[1]) < 1e-5f, "pitch round-trip");
            check(std::fabs(e[2] - c[2]) < 1e-5f, "yaw round-trip");
        }
    }
    const auto dq = quadpoc::quat_exp({1e-6f, -2e-6f, 3e-6f});
    const float norm =
        std::sqrt(dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2] + dq[3] * dq[3]);
    check(std::fabs(norm - 1.0f) < 1e-6f, "quat_exp unit norm");
}

void test_pid_dom_and_zero_ki_guard() {
    quadpoc::PidConfig cfg{};
    cfg.kp = 10.0f;
    cfg.kd = 5.0f;
    quadpoc::Pid pid{cfg};
    pid.step(0.0f, 0.0f, 0.001f);
    const auto out = pid.step(1.0f, 0.0f, 0.001f);
    check(out.d == 0.0f, "zero derivative kick on setpoint step");
    check(std::fabs(out.u - 10.0f) < 1e-6f, "proportional step response");

    quadpoc::PidConfig p_only{};
    p_only.kp = 2.0f;
    p_only.ki = 0.0f;
    p_only.kb = 20.0f;
    p_only.u_min = -1.0f;
    p_only.u_max = 1.0f;
    p_only.anti_windup = quadpoc::AntiWindupMode::Backcalc;
    quadpoc::Pid pid_p{p_only};
    const auto out_sat = pid_p.step(5.0f, 0.0f, 0.01f);
    pid_p.notify_saturation(true, 0.5f);
    check(out_sat.saturated, "output saturated");
    check(pid_p.state.integral == 0.0f, "zero-ki never accumulates backcalc debt");
}

void test_mixer_round_trip_and_yaw_first() {
    const auto& veh = quadpoc::kDefaultParams.vehicle;
    const std::array<float, 4> thrusts{1.0f, 1.4f, 1.1f, 1.3f};
    const auto wrench = quadpoc::thrusts_to_wrench(thrusts, veh);
    const auto out = quadpoc::mix(wrench.first, wrench.second, veh, true);
    check(!out.saturated, "feasible thrusts not saturated");
    for (std::size_t i = 0; i < 4; ++i) {
        check(std::fabs(out.thrusts[i] - thrusts[i]) < 1e-5f, "mixer round-trip");
    }

    const quadpoc::Vec3 tau_big_yaw{0.12f, -0.08f, 0.50f};
    const auto out_sat = quadpoc::mix(veh.hover_thrust(), tau_big_yaw, veh, true);
    check(out_sat.saturated, "big yaw saturates");
    check(std::fabs(out_sat.tau_achieved[0] - tau_big_yaw[0]) < 1e-5f, "roll preserved");
    check(std::fabs(out_sat.tau_achieved[1] - tau_big_yaw[1]) < 1e-5f, "pitch preserved");
    check(
        out_sat.tau_achieved[2] > 0.0f && out_sat.tau_achieved[2] < tau_big_yaw[2],
        "yaw scaled down"
    );

    const quadpoc::Vec3 tau_overload{2.0f, -1.0f, 0.2f};
    const auto out_ov = quadpoc::mix(veh.hover_thrust(), tau_overload, veh, true);
    check(out_ov.saturated, "overload saturates");
    for (std::size_t i = 0; i < 4; ++i) {
        check(out_ov.thrusts[i] >= veh.t_min_per_motor() - 1e-6f, "overload >= t_min");
        check(out_ov.thrusts[i] <= veh.t_max_per_motor() + 1e-6f, "overload <= t_max");
    }
    check(std::fabs(out_ov.tau_achieved[2]) < 1e-5f, "overload drops yaw to zero");
    check(
        out_ov.tau_achieved[0] > 0.0f && out_ov.tau_achieved[1] < 0.0f,
        "overload preserves roll/pitch signs"
    );
    check(
        std::fabs(
            (out_ov.tau_achieved[0] / out_ov.tau_achieved[1]) -
            (tau_overload[0] / tau_overload[1])
        ) < 1e-4f,
        "overload scales roll/pitch uniformly"
    );
}

void test_pid_d_term_d_filter_and_anti_windup_modes() {
    const float dt = 0.001f;
    const float fc = 80.0f;
    const float kd = 2.0f;
    quadpoc::PidConfig cfg{};
    cfg.kd = kd;
    cfg.d_cutoff_hz = fc;
    quadpoc::Pid pid{cfg};

    const float alpha = dt / (dt + 1.0f / (quadpoc::kTau * fc));
    float expected = 0.0f;
    for (int k = 0; k < 25; ++k) {
        const auto out = pid.step(0.0f, 0.0f, dt, 1.0f, 0.0f);
        expected += alpha * (-kd * 1.0f - expected);
        check(out.d < 0.0f, "D-term opposes positive rate");
        check(std::fabs(out.d - expected) < 1e-5f, "D-filter exponential response");
    }

    quadpoc::PidConfig c_cfg{};
    c_cfg.kp = 10.0f;
    c_cfg.ki = 20.0f;
    c_cfg.u_min = -5.0f;
    c_cfg.u_max = 5.0f;
    c_cfg.anti_windup = quadpoc::AntiWindupMode::Clamp;
    quadpoc::Pid pid_clamp{c_cfg};
    const auto out_sat = pid_clamp.step(2.0f, 0.0f, 0.01f);
    check(out_sat.saturated, "clamp mode saturates");
    check(pid_clamp.state.integral == 0.0f, "clamp mode freezes integral while pushing deeper");

    quadpoc::PidConfig n_cfg = c_cfg;
    n_cfg.anti_windup = quadpoc::AntiWindupMode::None;
    quadpoc::Pid pid_none{n_cfg};
    pid_none.step(2.0f, 0.0f, 0.01f);
    check(std::fabs(pid_none.state.integral - 0.4f) < 1e-6f, "none mode integrates while saturated");
}

void test_shortest_path_and_thrust_vector_controls() {
    const quadpoc::Quat q_est{1.0f, 0.0f, 0.0f, 0.0f};
    const quadpoc::Quat q_pos = quadpoc::euler_to_quat(0.35f, -0.15f, 0.2f);
    const quadpoc::Quat q_neg{-q_pos[0], -q_pos[1], -q_pos[2], -q_pos[3]};
    const auto err_pos = quadpoc::quaternion_attitude_error(q_est, q_pos);
    const auto err_neg = quadpoc::quaternion_attitude_error(q_est, q_neg);
    check(err_pos[0] > 0.3f && err_pos[1] < -0.1f, "attitude error signs");
    for (std::size_t i = 0; i < 3; ++i) {
        check(std::fabs(err_pos[i] - err_neg[i]) < 1e-6f, "shortest-path double-cover parity");
    }

    const auto& veh = quadpoc::kDefaultParams.vehicle;
    const float max_tilt = 0.4f;
    const auto clamped =
        quadpoc::thrust_vector_to_attitude({20.0f, 15.0f, 0.0f}, 0.0f, veh, max_tilt, 0.1f);
    const auto& r_clamped = std::get<2>(clamped);
    const float tilt = std::acos(std::clamp(r_clamped[2][2], -1.0f, 1.0f));
    check(std::fabs(tilt - max_tilt) < 1e-4f, "tilt clamp caps inclination");

    const auto floored =
        quadpoc::thrust_vector_to_attitude({0.0f, 0.0f, -20.0f}, 0.0f, veh, 0.5f, 0.1f);
    const float expected_t = veh.mass * 0.1f * veh.gravity;
    check(std::fabs(std::get<0>(floored) - expected_t) < 1e-5f, "specific-force floor thrust");
    check(std::fabs(std::get<2>(floored)[2][2] - 1.0f) < 1e-5f, "specific-force floor upright");

    const float yaw = 1.1f;
    const quadpoc::Vec3 a_des{1.5f, -1.0f, 0.5f};
    const auto res = quadpoc::thrust_vector_to_attitude(a_des, yaw, veh, 0.6f, 0.1f);
    const float t_des = std::get<0>(res);
    const auto& q_ref = std::get<1>(res);
    const auto& r_des = std::get<2>(res);
    const quadpoc::Vec3 f_exp{
        veh.mass * a_des[0],
        veh.mass * a_des[1],
        veh.mass * (a_des[2] + veh.gravity),
    };
    for (std::size_t i = 0; i < 3; ++i) {
        check(std::fabs(t_des * r_des[i][2] - f_exp[i]) < 1e-4f, "thrust aligned with F_des");
    }
    const float heading_dot = r_des[0][0] * std::cos(yaw) + r_des[1][0] * std::sin(yaw);
    check(heading_dot > 0.9f, "non-zero yaw heading not flipped");
    const float yaw_x_b = std::atan2(r_des[1][0], r_des[0][0]);
    check(std::fabs(yaw_x_b - yaw) < 0.05f, "non-zero yaw matches target");
    const auto r_from_q = quadpoc::quat_to_r(q_ref);
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            check(std::fabs(r_from_q[row][col] - r_des[row][col]) < 1e-5f, "q_ref matches R_des");
        }
    }
}

void test_velocity_kf_and_accel_tilt() {
    quadpoc::PositionVelocityKf kf(0.5f, 0.01f, 0.02f);
    kf.reset({0.0f, 0.0f, 0.0f}, {2.0f, -1.0f, 0.5f});
    const quadpoc::Vec3 v_true{0.5f, 0.3f, -0.2f};
    for (int k = 1; k <= 2000; ++k) {
        kf.predict({0.0f, 0.0f, 0.0f}, 0.001f);
        if (k % 10 == 0) {
            kf.update_velocity(v_true);
        }
    }
    for (std::size_t i = 0; i < 3; ++i) {
        check(std::fabs(kf.v[i] - v_true[i]) < 1e-3f, "velocity KF converges");
    }

    const float phi_true = 0.25f;
    const float theta_true = -0.18f;
    const auto q = quadpoc::euler_to_quat(phi_true, theta_true, 0.7f);
    const auto r = quadpoc::quat_to_r(q);
    const auto f_body = quadpoc::mat3_t_mul_vec3(r, {0.0f, 0.0f, 9.81f});
    const auto tilt = quadpoc::accel_tilt_angles(f_body);
    check(std::fabs(tilt.first - phi_true) < 1e-5f, "accel_tilt roll");
    check(std::fabs(tilt.second - theta_true) < 1e-5f, "accel_tilt pitch");
}

void test_mahony_position_dropout_recovery() {
    const auto& p = quadpoc::kDefaultParams;
    quadpoc::MahonyEstimator est(p, true);
    est.reset({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f});
    for (int k = 0; k < 100; ++k) {
        const float t = static_cast<float>(k) * 0.01f;
        est.accel_tracker.update({0.5f * 3.0f * t * t, 0.0f, 0.0f}, t, 0.01f);
    }
    check(est.accel_tracker.accel()[0] > 2.0f, "tracker learns accel before dropout");

    quadpoc::StateEstimate last{};
    for (int k = 0; k < 4000; ++k) {
        quadpoc::SensorMeasurement meas{};
        meas.t = 1.0f + static_cast<float>(k) * 0.001f;
        meas.accel = {0.0f, 0.0f, p.vehicle.gravity};
        meas.yaw = 0.0f;
        last = est.update(meas, 0.001f);
    }
    const float pitch_deg = std::fabs(quadpoc::quat_to_euler(last.q)[1]) * (180.0f / quadpoc::kPi);
    check(std::fabs(est.accel_tracker.accel()[0]) < 0.05f, "stale accel decays on dropout");
    check(pitch_deg < 1.0f, "mahony attitude recovers after pos dropout");
    check(est.position_lost, "position_lost flag raised during dropout");
    quadpoc::SensorMeasurement rec_meas{};
    rec_meas.t = 5.0f;
    rec_meas.accel = {0.0f, 0.0f, p.vehicle.gravity};
    rec_meas.yaw = 0.0f;
    rec_meas.pos = quadpoc::Vec3{0.0f, 0.0f, 0.0f};
    est.update(rec_meas, 0.001f);
    check(!est.position_lost, "position_lost flag cleared on valid pos");

    // position_lost must also raise when position never arrives, with aiding on or off
    for (bool aiding : {true, false}) {
        quadpoc::MahonyEstimator e_never(p, aiding);
        e_never.reset({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f});
        for (int k = 0; k < 60; ++k) {
            quadpoc::SensorMeasurement m{};
            m.t = static_cast<float>(k) * 0.001f;
            m.accel = {0.0f, 0.0f, p.vehicle.gravity};
            m.yaw = 0.0f;
            e_never.update(m, 0.001f);
        }
        check(e_never.position_lost, "position_lost raises when pos never arrives");
        quadpoc::SensorMeasurement m_ok{};
        m_ok.t = 0.06f;
        m_ok.accel = {0.0f, 0.0f, p.vehicle.gravity};
        m_ok.yaw = 0.0f;
        m_ok.pos = quadpoc::Vec3{0.0f, 0.0f, 0.0f};
        e_never.update(m_ok, 0.001f);
        check(!e_never.position_lost, "position_lost clears on valid pos");
    }
}

void test_fault_guards_nan_zero_dt_and_zero_kf_variance() {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();

    // 1. PID: dt=0 and NaN hold last valid output, latch after 5 ms, recover on good data
    quadpoc::PidConfig cfg{};
    cfg.kp = 2.0f;
    cfg.ki = 5.0f;
    cfg.kd = 0.5f;
    quadpoc::Pid pid{cfg};
    const auto good1 = pid.step(1.0f, 0.2f, 0.001f);
    check(good1.valid, "first PID step valid");

    const auto bad_dt = pid.step(1.0f, 0.2f, 0.0f);
    check(!bad_dt.valid && bad_dt.u == good1.u, "dt=0 holds last valid output");
    check(!pid.state.fault_latched, "1 bad tick does not latch");

    for (int k = 0; k < 6; ++k) {
        const auto bad_nan = pid.step(1.0f, nan_v, 0.001f);
        check(!bad_nan.valid && bad_nan.u == good1.u, "NaN holds last valid output");
    }
    check(pid.state.fault_active && pid.state.fault_latched, "sustained NaN latches fault");

    const auto resumed = pid.step(1.0f, 0.2f, 0.001f);
    check(resumed.valid && std::isfinite(resumed.u), "PID resumes cleanly after NaN");
    check(!pid.state.fault_active && pid.state.fault_latched, "latch remains set for supervisor");
    pid.reset();
    check(!pid.state.fault_latched, "reset clears fault latch");

    // 2. MahonyEstimator: NaN gyro holds state, latches after 5 ms, recovers on good data
    const auto& p = quadpoc::kDefaultParams;
    quadpoc::MahonyEstimator est(p, true);
    est.reset({0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f});
    quadpoc::SensorMeasurement good_meas{};
    good_meas.gyro = {0.05f, -0.02f, 0.01f};
    good_meas.accel = {0.0f, 0.0f, p.vehicle.gravity};
    good_meas.yaw = 0.0f;
    good_meas.pos = quadpoc::Vec3{0.0f, 0.0f, 1.0f};
    const auto s0 = est.update(good_meas, 0.001f);
    for (int k = 1; k <= 6; ++k) {
        quadpoc::SensorMeasurement bad_meas = good_meas;
        bad_meas.t = static_cast<float>(k) * 0.001f;
        bad_meas.gyro = {nan_v, 0.0f, 0.0f};
        bad_meas.pos = std::nullopt;
        const auto held = est.update(bad_meas, 0.001f);
        check(held.q == s0.q, "Mahony holds quaternion on NaN");
    }
    check(est.fault_latched, "Mahony latches fault after > 5 ms");
    const auto s_ok = est.update(good_meas, 0.001f);
    check(std::isfinite(s_ok.q[0]) && !est.fault_active && est.fault_latched, "Mahony recovers");

    // 2b. NaN yaw/pos/vel must NOT freeze gyro integration; counts aux fault instead
    est.reset({0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f});
    quadpoc::StateEstimate s_yaw_nan{};
    for (int k = 0; k < 50; ++k) {
        quadpoc::SensorMeasurement aux_bad{};
        aux_bad.t = static_cast<float>(k) * 0.001f;
        aux_bad.gyro = {0.5f, 0.0f, 0.0f};
        aux_bad.accel = {0.0f, 0.0f, p.vehicle.gravity};
        aux_bad.yaw = nan_v;
        aux_bad.pos = quadpoc::Vec3{nan_v, 0.0f, 0.0f};
        aux_bad.vel = quadpoc::Vec3{0.0f, nan_v, 0.0f};
        s_yaw_nan = est.update(aux_bad, 0.001f);
    }
    check(quadpoc::quat_to_euler(s_yaw_nan.q)[0] > 0.02f, "NaN yaw does not freeze gyro");
    check(!est.fault_latched, "NaN yaw does not trigger IMU fault latch");
    check(est.aux_fault_count >= 50u, "aux_fault_count incremented on NaN yaw/pos/vel");

    // 3. Mixer: NaN input marks invalid without outputting NaN, and holds last valid command
    const auto m_bad = quadpoc::mix(nan_v, {0.0f, inf_v, 0.0f}, p.vehicle, true);
    check(!m_bad.valid, "mixer marks non-finite wrench invalid");
    for (std::size_t i = 0; i < 4; ++i) {
        check(std::isfinite(m_bad.omega_cmd[i]) && m_bad.omega_cmd[i] > 0.0f, "mixer safe omega");
    }
    const auto m_prev =
        quadpoc::mix(1.3f * p.vehicle.hover_thrust(), {0.05f, -0.03f, 0.01f}, p.vehicle, true);
    const auto m_held =
        quadpoc::mix(nan_v, {0.0f, inf_v, 0.0f}, p.vehicle, true, m_prev.omega_cmd);
    check(!m_held.valid && m_held.omega_cmd == m_prev.omega_cmd, "mixer holds last valid omega");

    // 3b. Per-loop fault timers in AttitudeRateController and CascadedController
    quadpoc::AttitudeRateController att_ctrl(
        p.gains,
        quadpoc::AntiWindupMode::Backcalc,
        p.rates.max_fault_hold_s
    );
    const quadpoc::StateEstimate good_est{};
    quadpoc::StateEstimate bad_att_est{};
    bad_att_est.q = {nan_v, 0.0f, 0.0f, 0.0f};
    att_ctrl.update_attitude(good_est, {1.0f, 0.0f, 0.0f, 0.0f}, p.rates.dt_attitude);
    for (int k = 0; k < 20; ++k) {
        if (k % 2 == 0) {
            att_ctrl.update_attitude(bad_att_est, {1.0f, 0.0f, 0.0f, 0.0f}, p.rates.dt_attitude);
        }
        att_ctrl.update_rate(good_est, p.rates.dt_imu);
    }
    check(att_ctrl.attitude_fault.latched && att_ctrl.fault_latched(), "attitude fault latches");
    check(!att_ctrl.rate_fault.latched, "rate fault unaffected by attitude fault");

    quadpoc::CascadedController cas(p, quadpoc::AntiWindupMode::Backcalc);
    quadpoc::StateEstimate bad_pos_est{};
    bad_pos_est.p = {nan_v, 0.0f, 1.0f};
    cas.update_position(good_est, {1.0f, 0.0f, 1.0f}, 0.0f, p.rates.dt_position);
    cas.update_position(bad_pos_est, {1.0f, 0.0f, 1.0f}, 0.0f, p.rates.dt_position);
    check(cas.position_fault.active && !cas.position_fault.latched, "1 pos tick does not latch");
    for (int outer = 0; outer < 5; ++outer) {
        for (int k = 0; k < 10; ++k) {
            if (k % 2 == 0) {
                cas.update_attitude(good_est, p.rates.dt_attitude);
            }
            cas.update_rate(good_est, p.rates.dt_imu);
        }
        cas.update_position(bad_pos_est, {1.0f, 0.0f, 1.0f}, 0.0f, p.rates.dt_position);
    }
    check(cas.position_fault.latched && cas.fault_latched(), "6 pos ticks latch fault");
    check(!cas.inner.attitude_fault.latched && !cas.inner.rate_fault.latched, "inner unaffected");

    // 4. PositionVelocityKf: zero variance does not divide by zero
    quadpoc::PositionVelocityKf kf0(0.0f, 0.0f, 0.0f);
    kf0.update_position({1.0f, 2.0f, 3.0f});
    kf0.update_position({1.0f, 2.0f, 3.0f});
    kf0.update_velocity({0.1f, 0.2f, 0.3f});
    kf0.update_velocity({0.1f, 0.2f, 0.3f});
    for (std::size_t i = 0; i < 3; ++i) {
        check(std::isfinite(kf0.p[i]) && std::isfinite(kf0.v[i]), "zero-var KF stays finite");
    }
}

void test_velocity_anti_windup_thrust_cap_and_pid_notify() {
    // 1. PID notify_saturation does not double-count internal limits
    quadpoc::PidConfig cfg{};
    cfg.kp = 1.0f;
    cfg.ki = 10.0f;
    cfg.kb = 5.0f;
    cfg.u_min = -1.0f;
    cfg.u_max = 1.0f;
    cfg.anti_windup = quadpoc::AntiWindupMode::Backcalc;
    quadpoc::Pid pid{cfg};
    const auto out = pid.step(3.0f, 0.0f, 0.1f);
    const float i_after = pid.state.integral;
    pid.notify_saturation(true, out.u);
    pid.notify_saturation(true, out.u);
    check(std::fabs(pid.state.integral - i_after) < 1e-6f, "no backcalc double-count");

    // 2. Clamp mode does not freeze axis when u_applied == u
    quadpoc::PidConfig c_cfg{};
    c_cfg.kp = 0.08f;
    c_cfg.ki = 0.20f;
    c_cfg.kb = 20.0f;
    c_cfg.anti_windup = quadpoc::AntiWindupMode::Clamp;
    quadpoc::Pid pid_c{c_cfg};
    const auto out_c = pid_c.step(1.0f, 0.0f, 0.001f);
    const float ic_before = pid_c.state.integral;
    pid_c.notify_saturation(true, out_c.u);
    check(std::fabs(pid_c.state.integral - ic_before) < 1e-6f, "clamp skips unsaturated axis");

    // 3. CascadedController caps thrust <= 4 * T_max and prevents 3-D velocity windup
    const auto& p = quadpoc::kDefaultParams;
    const float t_max_total = 4.0f * p.vehicle.t_max_per_motor();
    quadpoc::CascadedController ctrl(p, quadpoc::AntiWindupMode::Backcalc);
    const quadpoc::StateEstimate est{};
    for (int k = 0; k < 200; ++k) {
        const auto res = ctrl.update_position(est, {50.0f, 0.0f, 25.0f}, 0.0f, p.rates.dt_position);
        check(res.first <= t_max_total + 1e-4f, "thrust capped at 4*T_max");
    }
    check(ctrl.velocity_pids[2].state.integral < 20.0f, "z velocity integral bounded");
    check(ctrl.velocity_pids[0].state.integral < 20.0f, "x velocity integral bounded");
}

}  // namespace

int main() {
    test_attitude_round_trips();
    test_pid_dom_and_zero_ki_guard();
    test_mixer_round_trip_and_yaw_first();
    test_pid_d_term_d_filter_and_anti_windup_modes();
    test_shortest_path_and_thrust_vector_controls();
    test_velocity_kf_and_accel_tilt();
    test_mahony_position_dropout_recovery();
    test_fault_guards_nan_zero_dt_and_zero_kf_variance();
    test_velocity_anti_windup_thrust_cap_and_pid_notify();
    std::printf("C++ unit tests: 9/9 passed\n");
    return 0;
}
