//! Unit tests for `#![no_std]` math, attitude, PID, and mixer modules.

use quadpoc_core::attitude::{
    euler_to_quat, quat_conj, quat_exp, quat_mul, quat_to_euler, quat_to_r, r_to_quat,
};
use quadpoc_core::math::{asinf, atan2f, cosf, fabsf, hypotf, sinf, sqrtf, tanf};
use quadpoc_core::mixer::{mix, thrusts_to_wrench};
use quadpoc_core::params::DEFAULT_PARAMS;
use quadpoc_core::pid::{AntiWindupMode, Pid, PidConfig};

#[test]
fn no_std_math_matches_std_f32_precision() {
    // sqrtf & hypotf
    for i in 0..=100 {
        let x = (i as f32) * 0.17;
        assert!((sqrtf(x) - x.sqrt()).abs() < 1e-6, "sqrtf mismatch at {x}");
        let y = ((100 - i) as f32) * 0.13 - 6.0;
        assert!(
            (hypotf(x, y) - x.hypot(y)).abs() < 1e-5,
            "hypotf mismatch at ({x}, {y})"
        );
    }

    // sinf, cosf, tanf across multi-turn range
    for i in -400..=400 {
        let a = (i as f32) * 0.03;
        assert!((sinf(a) - a.sin()).abs() < 2e-6, "sinf mismatch at {a}");
        assert!((cosf(a) - a.cos()).abs() < 2e-6, "cosf mismatch at {a}");
        if a.cos().abs() > 0.2 {
            assert!((tanf(a) - a.tan()).abs() < 2e-5, "tanf mismatch at {a}");
        }
    }

    // atan2f across all 4 quadrants and axis singularities
    for iy in -20..=20 {
        for ix in -20..=20 {
            let y = (iy as f32) * 0.37;
            let x = (ix as f32) * 0.41;
            assert!(
                (atan2f(y, x) - y.atan2(x)).abs() < 2e-6,
                "atan2f mismatch at ({y}, {x})"
            );
        }
    }

    // asinf across [-1, 1]
    for i in -100..=100 {
        let x = (i as f32) / 100.0;
        assert!((asinf(x) - x.asin()).abs() < 2e-6, "asinf mismatch at {x}");
    }
    assert_eq!(fabsf(-3.5), 3.5);
}

#[test]
fn attitude_round_trips_and_180_deg_branches() {
    let cases = [
        (0.0_f32, 0.0_f32, 0.0_f32),
        (0.3, -0.4, 0.7),
        (-1.1, 0.5, -2.0),
        (core::f32::consts::PI, 0.0, 0.0),
        (0.0, 0.0, core::f32::consts::PI),
    ];
    for (phi, theta, psi) in cases {
        let q = euler_to_quat(phi, theta, psi);
        let r = quat_to_r(q);
        let q_rec = r_to_quat(&r);
        let r_rec = quat_to_r(q_rec);
        for row in 0..3 {
            for col in 0..3 {
                assert!((r[row][col] - r_rec[row][col]).abs() < 1e-5);
            }
        }
        let id = quat_mul(q, quat_conj(q));
        assert!((id[0] - 1.0).abs() < 1e-6);
        assert!(id[1].abs() < 1e-6 && id[2].abs() < 1e-6 && id[3].abs() < 1e-6);

        if theta.abs() < 1.0 && phi.abs() < 3.0 && psi.abs() < 3.0 {
            let e = quat_to_euler(q);
            assert!((e[0] - phi).abs() < 1e-5);
            assert!((e[1] - theta).abs() < 1e-5);
            assert!((e[2] - psi).abs() < 1e-5);
        }
    }

    // Small-angle quat_exp keeps unit norm
    let dq = quat_exp([1e-6, -2e-6, 3e-6]);
    let norm = sqrtf(dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2] + dq[3] * dq[3]);
    assert!((norm - 1.0).abs() < 1e-6);
}

#[test]
fn pid_has_no_setpoint_kick_and_guards_zero_ki() {
    let mut cfg = PidConfig::new(10.0);
    cfg.kd = 5.0;
    let mut pid = Pid::new(cfg);
    pid.step(0.0, 0.0, 0.001, None, 0.0);
    let out = pid.step(1.0, 0.0, 0.001, None, 0.0);
    assert_eq!(out.d, 0.0);
    assert!((out.u - 10.0).abs() < 1e-6);

    // P-only channel with kb > 0 never accumulates integral debt under saturation
    let mut p_only = PidConfig::new(2.0);
    p_only.ki = 0.0;
    p_only.kb = 20.0;
    p_only.u_min = Some(-1.0);
    p_only.u_max = Some(1.0);
    p_only.anti_windup = AntiWindupMode::Backcalc;
    let mut pid_p = Pid::new(p_only);
    let out_sat = pid_p.step(5.0, 0.0, 0.01, None, 0.0);
    pid_p.notify_saturation(true, Some(0.5));
    assert!(out_sat.saturated);
    assert_eq!(pid_p.state.integral, 0.0);
}

#[test]
fn mixer_round_trip_and_yaw_first_desaturation() {
    let veh = &DEFAULT_PARAMS.vehicle;
    let thrusts = [1.0_f32, 1.4, 1.1, 1.3];
    let (t_des, tau_des) = thrusts_to_wrench(thrusts, veh);
    let out = mix(t_des, tau_des, veh, true);
    assert!(!out.saturated);
    for (i, &t_exp) in thrusts.iter().enumerate() {
        assert!((out.thrusts[i] - t_exp).abs() < 1e-5);
    }

    // Huge yaw + moderate roll/pitch sacrifices yaw first while preserving roll & pitch
    let tau_big_yaw = [0.12_f32, -0.08, 0.50];
    let out_sat = mix(veh.hover_thrust(), tau_big_yaw, veh, true);
    assert!(out_sat.saturated);
    assert!((out_sat.tau_achieved[0] - tau_big_yaw[0]).abs() < 1e-5);
    assert!((out_sat.tau_achieved[1] - tau_big_yaw[1]).abs() < 1e-5);
    assert!(out_sat.tau_achieved[2] > 0.0 && out_sat.tau_achieved[2] < tau_big_yaw[2]);
}
