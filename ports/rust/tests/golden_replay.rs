//! Golden-trace replay tests verifying Rust `f32` `#![no_std]` core against Python `f64` logs.
//!
//! Replays the exact per-tick inputs from `../../golden_traces/*.csv` through the Rust
//! controllers, mixer, and Mahony estimator, asserting single-precision agreement
//! (ch12_validation.tex: "Golden-trace tests").

use std::fs;
use std::path::PathBuf;

use quadpoc_core::controller::{AttitudeRateController, CascadedController, StateEstimate};
use quadpoc_core::estimator::{MahonyEstimator, SensorMeasurement};
use quadpoc_core::mixer::{mix, mix_with_fallback};
use quadpoc_core::params::DEFAULT_PARAMS;
use quadpoc_core::pid::AntiWindupMode;

fn golden_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("golden_traces")
        .join(name)
}

fn load_csv_rows(name: &str) -> Vec<Vec<f64>> {
    let text = fs::read_to_string(golden_path(name))
        .unwrap_or_else(|e| panic!("failed to read golden trace {name}: {e}"));
    text.lines()
        .skip(1) // skip CSV header
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            line.split(',')
                .map(|cell| cell.trim().parse::<f64>().expect("valid float in CSV"))
                .collect::<Vec<f64>>()
        })
        .collect()
}

fn replay_attitude_trace(filename: &str, desaturate: bool, max_omega_err: f32) {
    let rows = load_csv_rows(filename);
    assert!(!rows.is_empty());

    let p = DEFAULT_PARAMS;
    let mut ctrl = AttitudeRateController::new(&p.gains, AntiWindupMode::Backcalc);
    let mut worst_tau = 0.0_f32;
    let mut worst_omega = 0.0_f32;
    let mut sat_mismatches = 0_usize;

    for row in &rows {
        let run_att = row[2] > 0.5;
        let est = StateEstimate {
            p: [0.0; 3],
            v: [0.0; 3],
            q: [row[3] as f32, row[4] as f32, row[5] as f32, row[6] as f32],
            omega: [row[7] as f32, row[8] as f32, row[9] as f32],
        };
        let q_ref = [
            row[10] as f32,
            row[11] as f32,
            row[12] as f32,
            row[13] as f32,
        ];
        let t_cmd = row[14] as f32;

        if run_att {
            ctrl.update_attitude(&est, q_ref, p.rates.dt_attitude);
        }
        let tau_cmd = ctrl.update_rate(&est, p.rates.dt_imu, None);
        let mix_out = mix(t_cmd, tau_cmd, &p.vehicle, desaturate);
        ctrl.notify_saturation(mix_out.saturated, Some(mix_out.tau_achieved));

        for i in 0..3 {
            let err_wref = (ctrl.omega_ref[i] - row[15 + i] as f32).abs();
            assert!(err_wref < 1e-4, "{filename}: omega_ref[{i}] err {err_wref}");
            worst_tau = worst_tau.max((tau_cmd[i] - row[18 + i] as f32).abs());
        }
        for i in 0..4 {
            worst_omega = worst_omega.max((mix_out.omega_cmd[i] - row[21 + i] as f32).abs());
        }
        let py_sat = row[25] > 0.5;
        if mix_out.saturated != py_sat {
            sat_mismatches += 1;
        }
    }

    assert!(
        worst_tau < 1e-4,
        "{filename}: worst tau_cmd error = {worst_tau}"
    );
    assert!(
        worst_omega < max_omega_err,
        "{filename}: worst omega_cmd error = {worst_omega} rad/s"
    );
    assert_eq!(sat_mismatches, 0, "{filename}: saturation flag mismatch");
}

fn replay_cascade_trace(filename: &str) {
    let rows = load_csv_rows(filename);
    assert!(!rows.is_empty());

    let p = DEFAULT_PARAMS;
    let mut ctrl = CascadedController::new(p, AntiWindupMode::Backcalc);
    let mut worst_t = 0.0_f32;
    let mut worst_tau = 0.0_f32;
    let mut worst_omega = 0.0_f32;

    for row in &rows {
        let run_pos = row[2] > 0.5;
        let run_att = row[3] > 0.5;
        let est = StateEstimate {
            p: [row[4] as f32, row[5] as f32, row[6] as f32],
            v: [row[7] as f32, row[8] as f32, row[9] as f32],
            q: [
                row[10] as f32,
                row[11] as f32,
                row[12] as f32,
                row[13] as f32,
            ],
            omega: [row[14] as f32, row[15] as f32, row[16] as f32],
        };
        let p_ref = [row[17] as f32, row[18] as f32, row[19] as f32];
        let yaw_ref = row[20] as f32;

        if run_pos {
            ctrl.update_position(&est, p_ref, yaw_ref, p.rates.dt_position);
        }
        if run_att {
            ctrl.update_attitude(&est, p.rates.dt_attitude);
        }
        let tau_cmd = ctrl.update_rate(&est, p.rates.dt_imu);
        let mix_out = mix(ctrl.t_cmd, tau_cmd, &p.vehicle, true);
        ctrl.notify_saturation(mix_out.saturated, Some(mix_out.tau_achieved));

        worst_t = worst_t.max((ctrl.t_cmd - row[21] as f32).abs());
        for i in 0..3 {
            worst_tau = worst_tau.max((tau_cmd[i] - row[29 + i] as f32).abs());
        }
        for i in 0..4 {
            worst_omega = worst_omega.max((mix_out.omega_cmd[i] - row[32 + i] as f32).abs());
        }
        assert_eq!(mix_out.saturated, row[36] > 0.5);
    }

    assert!(worst_t < 1e-4, "{filename}: worst T_cmd err = {worst_t}");
    assert!(
        worst_tau < 1e-4,
        "{filename}: worst tau_cmd err = {worst_tau}"
    );
    assert!(
        worst_omega < 0.05,
        "{filename}: worst omega_cmd err = {worst_omega} rad/s"
    );
}

#[test]
fn golden_s2_roll_step_matches_python() {
    replay_attitude_trace("s2_roll_step.csv", true, 0.05);
}

#[test]
fn golden_s6_saturated_step_matches_python() {
    replay_attitude_trace("s6_saturated_step.csv", false, 0.15);
}

#[test]
fn golden_s3_position_step_matches_python() {
    replay_cascade_trace("s3_position_step.csv");
}

#[test]
fn golden_s4_lateral_gust_matches_python() {
    replay_cascade_trace("s4_lateral_gust.csv");
}

#[test]
fn golden_s5_mahony_hover_matches_python() {
    let rows = load_csv_rows("s5_mahony_hover.csv");
    assert!(!rows.is_empty());

    let p = DEFAULT_PARAMS;
    let mut est_mod = MahonyEstimator::new(p, true);
    est_mod.reset([0.0, 0.0, 1.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0]);
    let mut ctrl = AttitudeRateController::new(&p.gains, AntiWindupMode::Backcalc);
    let q_ref = [1.0_f32, 0.0, 0.0, 0.0];

    let mut worst_p = 0.0_f32;
    let mut worst_q = 0.0_f32;
    let mut worst_tau = 0.0_f32;
    let mut worst_omega = 0.0_f32;
    let mut last_valid_omega: Option<[f32; 4]> = None;

    for row in &rows {
        let t = row[1] as f32;
        let has_pos = row[2] > 0.5;
        let run_att = row[3] > 0.5;
        let meas = SensorMeasurement {
            t,
            gyro: [row[4] as f32, row[5] as f32, row[6] as f32],
            accel: [row[7] as f32, row[8] as f32, row[9] as f32],
            yaw: Some(row[10] as f32),
            pos: if has_pos {
                Some([row[11] as f32, row[12] as f32, row[13] as f32])
            } else {
                None
            },
            vel: None,
        };

        let est = est_mod.update(&meas, p.rates.dt_imu);
        if run_att {
            ctrl.update_attitude(&est, q_ref, p.rates.dt_attitude);
        }
        let tau_cmd = ctrl.update_rate(&est, p.rates.dt_imu, None);
        let mix_out = mix_with_fallback(
            p.vehicle.hover_thrust(),
            tau_cmd,
            &p.vehicle,
            true,
            last_valid_omega,
        );
        if mix_out.valid {
            last_valid_omega = Some(mix_out.omega_cmd);
        }
        ctrl.notify_saturation(mix_out.saturated, Some(mix_out.tau_achieved));

        for i in 0..3 {
            worst_p = worst_p.max((est.p[i] - row[14 + i] as f32).abs());
            worst_tau = worst_tau.max((tau_cmd[i] - row[24 + i] as f32).abs());
        }
        // Quaternion sign-invariant distance
        let q_py = [
            row[17] as f32,
            row[18] as f32,
            row[19] as f32,
            row[20] as f32,
        ];
        let dot = est.q[0] * q_py[0] + est.q[1] * q_py[1] + est.q[2] * q_py[2] + est.q[3] * q_py[3];
        let sign = if dot < 0.0 { -1.0 } else { 1.0 };
        for i in 0..4 {
            worst_q = worst_q.max((est.q[i] - sign * q_py[i]).abs());
            worst_omega = worst_omega.max((mix_out.omega_cmd[i] - row[27 + i] as f32).abs());
        }
    }

    assert!(worst_p < 5e-4, "S5 worst p_hat err = {worst_p} m");
    assert!(worst_q < 5e-4, "S5 worst q_hat err = {worst_q}");
    assert!(worst_tau < 5e-4, "S5 worst tau_cmd err = {worst_tau} N*m");
    assert!(
        worst_omega < 0.5,
        "S5 worst omega_cmd err = {worst_omega} rad/s"
    );
}
