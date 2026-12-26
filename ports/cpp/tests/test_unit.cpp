// Unit tests for embedded C++17 attitude, PID, and mixer modules (-fno-exceptions -fno-rtti).

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "quadpoc/attitude.hpp"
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
}

}  // namespace

int main() {
    test_attitude_round_trips();
    test_pid_dom_and_zero_ki_guard();
    test_mixer_round_trip_and_yaw_first();
    std::printf("C++ unit tests: 3/3 passed\n");
    return 0;
}
