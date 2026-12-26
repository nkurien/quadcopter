// Golden-trace replay tests verifying C++17 float core against Python f64 logs.
// Replays ../../golden_traces/*.csv (identical fixtures to ports/rust/tests/golden_replay.rs).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "quadpoc/controller.hpp"
#include "quadpoc/estimator.hpp"
#include "quadpoc/mixer.hpp"
#include "quadpoc/params.hpp"

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

std::string golden_dir() {
    if (const char* env_dir = std::getenv("QUADPOC_GOLDEN_DIR"); env_dir != nullptr && *env_dir != '\0') {
        return std::string(env_dir);
    }
#ifdef QUADPOC_GOLDEN_DIR
    return std::string(QUADPOC_GOLDEN_DIR);
#else
    return "../../golden_traces";
#endif
}

std::vector<std::vector<double>> load_csv(const std::string& filename) {
    const std::string path = golden_dir() + "/" + filename;
    std::ifstream fh(path);
    if (!fh.is_open()) {
        std::fprintf(stderr, "FAIL: could not open %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<std::vector<double>> rows;
    std::string line;
    std::getline(fh, line);  // skip header
    while (std::getline(fh, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        std::vector<double> row;
        const char* p = line.c_str();
        while (*p != '\0') {
            char* end = nullptr;
            const double val = std::strtod(p, &end);
            if (end == p) {
                break;
            }
            row.push_back(val);
            p = end;
            if (*p == ',') {
                ++p;
            }
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

void replay_attitude_trace(const std::string& filename, bool desaturate, float max_omega_err) {
    const auto rows = load_csv(filename);
    check(!rows.empty(), "non-empty attitude trace");

    const auto& p = quadpoc::kDefaultParams;
    quadpoc::AttitudeRateController ctrl(p.gains, quadpoc::AntiWindupMode::Backcalc);
    float worst_tau = 0.0f;
    float worst_omega = 0.0f;
    std::size_t sat_mismatches = 0;

    for (const auto& row : rows) {
        const bool run_att = row[2] > 0.5;
        quadpoc::StateEstimate est{};
        est.q = {
            static_cast<float>(row[3]),
            static_cast<float>(row[4]),
            static_cast<float>(row[5]),
            static_cast<float>(row[6]),
        };
        est.omega = {
            static_cast<float>(row[7]),
            static_cast<float>(row[8]),
            static_cast<float>(row[9]),
        };
        const quadpoc::Quat q_ref{
            static_cast<float>(row[10]),
            static_cast<float>(row[11]),
            static_cast<float>(row[12]),
            static_cast<float>(row[13]),
        };
        const float t_cmd = static_cast<float>(row[14]);

        if (run_att) {
            ctrl.update_attitude(est, q_ref, p.rates.dt_attitude);
        }
        const auto tau_cmd = ctrl.update_rate(est, p.rates.dt_imu);
        const auto mix_out = quadpoc::mix(t_cmd, tau_cmd, p.vehicle, desaturate);
        ctrl.notify_saturation(mix_out.saturated, mix_out.tau_achieved);

        for (std::size_t i = 0; i < 3; ++i) {
            check(
                std::fabs(ctrl.omega_ref[i] - static_cast<float>(row[15 + i])) < 1e-4f,
                "omega_ref match"
            );
            worst_tau =
                std::max(worst_tau, std::fabs(tau_cmd[i] - static_cast<float>(row[18 + i])));
        }
        for (std::size_t i = 0; i < 4; ++i) {
            worst_omega = std::max(
                worst_omega,
                std::fabs(mix_out.omega_cmd[i] - static_cast<float>(row[21 + i]))
            );
        }
        if (mix_out.saturated != (row[25] > 0.5)) {
            ++sat_mismatches;
        }
    }

    check(worst_tau < 1e-4f, "attitude trace worst_tau < 1e-4");
    check(worst_omega < max_omega_err, "attitude trace worst_omega within tolerance");
    check(sat_mismatches == 0, "attitude trace zero saturation mismatches");
    std::printf(
        "  %-22s ok (worst_tau=%.2e, worst_omega=%.4f rad/s)\n",
        filename.c_str(),
        static_cast<double>(worst_tau),
        static_cast<double>(worst_omega)
    );
}

void replay_cascade_trace(const std::string& filename) {
    const auto rows = load_csv(filename);
    check(!rows.empty(), "non-empty cascade trace");

    const auto& p = quadpoc::kDefaultParams;
    quadpoc::CascadedController ctrl(p, quadpoc::AntiWindupMode::Backcalc);
    float worst_t = 0.0f;
    float worst_tau = 0.0f;
    float worst_omega = 0.0f;

    for (const auto& row : rows) {
        const bool run_pos = row[2] > 0.5;
        const bool run_att = row[3] > 0.5;
        quadpoc::StateEstimate est{};
        est.p = {
            static_cast<float>(row[4]),
            static_cast<float>(row[5]),
            static_cast<float>(row[6]),
        };
        est.v = {
            static_cast<float>(row[7]),
            static_cast<float>(row[8]),
            static_cast<float>(row[9]),
        };
        est.q = {
            static_cast<float>(row[10]),
            static_cast<float>(row[11]),
            static_cast<float>(row[12]),
            static_cast<float>(row[13]),
        };
        est.omega = {
            static_cast<float>(row[14]),
            static_cast<float>(row[15]),
            static_cast<float>(row[16]),
        };
        const quadpoc::Vec3 p_ref{
            static_cast<float>(row[17]),
            static_cast<float>(row[18]),
            static_cast<float>(row[19]),
        };
        const float yaw_ref = static_cast<float>(row[20]);

        if (run_pos) {
            ctrl.update_position(est, p_ref, yaw_ref, p.rates.dt_position);
        }
        if (run_att) {
            ctrl.update_attitude(est, p.rates.dt_attitude);
        }
        const auto tau_cmd = ctrl.update_rate(est, p.rates.dt_imu);
        const auto mix_out = quadpoc::mix(ctrl.t_cmd, tau_cmd, p.vehicle, true);
        ctrl.notify_saturation(mix_out.saturated, mix_out.tau_achieved);

        worst_t = std::max(worst_t, std::fabs(ctrl.t_cmd - static_cast<float>(row[21])));
        for (std::size_t i = 0; i < 3; ++i) {
            worst_tau =
                std::max(worst_tau, std::fabs(tau_cmd[i] - static_cast<float>(row[29 + i])));
        }
        for (std::size_t i = 0; i < 4; ++i) {
            worst_omega = std::max(
                worst_omega,
                std::fabs(mix_out.omega_cmd[i] - static_cast<float>(row[32 + i]))
            );
        }
        check(mix_out.saturated == (row[36] > 0.5), "cascade saturation match");
    }

    check(worst_t < 1e-4f, "cascade worst_t < 1e-4");
    check(worst_tau < 1e-4f, "cascade worst_tau < 1e-4");
    check(worst_omega < 0.05f, "cascade worst_omega < 0.05");
    std::printf(
        "  %-22s ok (worst_T=%.2e, worst_tau=%.2e, worst_omega=%.4f rad/s)\n",
        filename.c_str(),
        static_cast<double>(worst_t),
        static_cast<double>(worst_tau),
        static_cast<double>(worst_omega)
    );
}

void replay_mahony_trace() {
    const auto rows = load_csv("s5_mahony_hover.csv");
    check(!rows.empty(), "non-empty S5 trace");

    const auto& p = quadpoc::kDefaultParams;
    quadpoc::MahonyEstimator est_mod(p, true);
    est_mod.reset({0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f});
    quadpoc::AttitudeRateController ctrl(p.gains, quadpoc::AntiWindupMode::Backcalc);
    const quadpoc::Quat q_ref{1.0f, 0.0f, 0.0f, 0.0f};

    float worst_p = 0.0f;
    float worst_q = 0.0f;
    float worst_tau = 0.0f;
    float worst_omega = 0.0f;
    std::optional<std::array<float, 4>> last_valid_omega = std::nullopt;

    for (const auto& row : rows) {
        const bool has_pos = row[2] > 0.5;
        const bool run_att = row[3] > 0.5;
        quadpoc::SensorMeasurement meas{};
        meas.t = static_cast<float>(row[1]);
        meas.gyro = {
            static_cast<float>(row[4]),
            static_cast<float>(row[5]),
            static_cast<float>(row[6]),
        };
        meas.accel = {
            static_cast<float>(row[7]),
            static_cast<float>(row[8]),
            static_cast<float>(row[9]),
        };
        meas.yaw = static_cast<float>(row[10]);
        if (has_pos) {
            meas.pos = quadpoc::Vec3{
                static_cast<float>(row[11]),
                static_cast<float>(row[12]),
                static_cast<float>(row[13]),
            };
        }

        const auto est = est_mod.update(meas, p.rates.dt_imu);
        if (run_att) {
            ctrl.update_attitude(est, q_ref, p.rates.dt_attitude);
        }
        const auto tau_cmd = ctrl.update_rate(est, p.rates.dt_imu);
        const auto mix_out =
            quadpoc::mix(p.vehicle.hover_thrust(), tau_cmd, p.vehicle, true, last_valid_omega);
        if (mix_out.valid) {
            last_valid_omega = mix_out.omega_cmd;
        }
        ctrl.notify_saturation(mix_out.saturated, mix_out.tau_achieved);

        for (std::size_t i = 0; i < 3; ++i) {
            worst_p = std::max(worst_p, std::fabs(est.p[i] - static_cast<float>(row[14 + i])));
            worst_tau =
                std::max(worst_tau, std::fabs(tau_cmd[i] - static_cast<float>(row[24 + i])));
        }
        const quadpoc::Quat q_py{
            static_cast<float>(row[17]),
            static_cast<float>(row[18]),
            static_cast<float>(row[19]),
            static_cast<float>(row[20]),
        };
        const float dot =
            est.q[0] * q_py[0] + est.q[1] * q_py[1] + est.q[2] * q_py[2] + est.q[3] * q_py[3];
        const float sign = (dot < 0.0f) ? -1.0f : 1.0f;
        for (std::size_t i = 0; i < 4; ++i) {
            worst_q = std::max(worst_q, std::fabs(est.q[i] - sign * q_py[i]));
            worst_omega = std::max(
                worst_omega,
                std::fabs(mix_out.omega_cmd[i] - static_cast<float>(row[27 + i]))
            );
        }
    }

    check(worst_p < 5e-4f, "S5 worst p_hat < 5e-4 m");
    check(worst_q < 5e-4f, "S5 worst q_hat < 5e-4");
    check(worst_tau < 5e-4f, "S5 worst tau_cmd < 5e-4");
    check(worst_omega < 0.5f, "S5 worst omega_cmd < 0.5 rad/s");
    std::printf(
        "  %-22s ok (worst_p=%.2e, worst_q=%.2e, worst_omega=%.4f rad/s)\n",
        "s5_mahony_hover.csv",
        static_cast<double>(worst_p),
        static_cast<double>(worst_q),
        static_cast<double>(worst_omega)
    );
}

}  // namespace

int main() {
    std::printf("C++ golden-trace replay:\n");
    replay_attitude_trace("s2_roll_step.csv", true, 0.05f);
    replay_attitude_trace("s6_saturated_step.csv", false, 0.15f);
    replay_cascade_trace("s3_position_step.csv");
    replay_cascade_trace("s4_lateral_gust.csv");
    replay_mahony_trace();
    std::printf("C++ golden-trace replay: 5/5 passed\n");
    return 0;
}
