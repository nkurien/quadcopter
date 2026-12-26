//! Unit tests for `#![no_std]` math, attitude, PID, and mixer modules.

use quadpoc_core::attitude::{
    euler_to_quat, mat3_t_mul_vec3, quat_conj, quat_exp, quat_mul, quat_to_euler, quat_to_r,
    r_to_quat,
};
use quadpoc_core::controller::{
    quaternion_attitude_error, thrust_vector_to_attitude, AttitudeRateController,
    CascadedController, StateEstimate,
};
use quadpoc_core::estimator::{
    accel_tilt_angles, MahonyEstimator, PositionVelocityKf, SensorMeasurement,
};
use quadpoc_core::math::{asinf, atan2f, cosf, fabsf, hypotf, sinf, sqrtf, tanf};
use quadpoc_core::mixer::{mix, mix_with_fallback, thrusts_to_wrench};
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

    // Roll + pitch overload drops yaw to zero and scales roll/pitch uniformly
    let tau_overload = [2.0_f32, -1.0, 0.2];
    let out_ov = mix(veh.hover_thrust(), tau_overload, veh, true);
    assert!(out_ov.saturated);
    for &t_i in &out_ov.thrusts {
        assert!(t_i >= veh.t_min_per_motor() - 1e-6);
        assert!(t_i <= veh.t_max_per_motor() + 1e-6);
    }
    assert!(out_ov.tau_achieved[2].abs() < 1e-5);
    assert!(out_ov.tau_achieved[0] > 0.0 && out_ov.tau_achieved[1] < 0.0);
    assert!(
        ((out_ov.tau_achieved[0] / out_ov.tau_achieved[1]) - (tau_overload[0] / tau_overload[1]))
            .abs()
            < 1e-4
    );
}

#[test]
fn pid_d_term_sign_d_filter_and_anti_windup_modes() {
    let dt = 0.001_f32;
    let fc = 80.0_f32;
    let kd = 2.0_f32;
    let mut cfg = PidConfig::new(0.0);
    cfg.kd = kd;
    cfg.d_cutoff_hz = Some(fc);
    let mut pid = Pid::new(cfg);

    let alpha = dt / (dt + 1.0 / (core::f32::consts::TAU * fc));
    let mut expected = 0.0_f32;
    for _ in 0..25 {
        let out = pid.step(0.0, 0.0, dt, Some(1.0), 0.0);
        expected += alpha * (-kd * 1.0 - expected);
        assert!(out.d < 0.0, "D-term must oppose positive rate");
        assert!(
            (out.d - expected).abs() < 1e-5,
            "D-filter mismatch: got {} expected {}",
            out.d,
            expected
        );
    }

    // Clamp mode freezes integration while pushing deeper into saturation, unwinds on reversal
    let mut c_cfg = PidConfig::new(10.0);
    c_cfg.ki = 20.0;
    c_cfg.u_min = Some(-5.0);
    c_cfg.u_max = Some(5.0);
    c_cfg.anti_windup = AntiWindupMode::Clamp;
    let mut pid_clamp = Pid::new(c_cfg);
    let out_sat = pid_clamp.step(2.0, 0.0, 0.01, None, 0.0);
    assert!(out_sat.saturated);
    assert_eq!(pid_clamp.state.integral, 0.0);
    // Negative error when saturated positive must integrate to unwind
    let mut n_cfg = c_cfg;
    n_cfg.anti_windup = AntiWindupMode::None;
    let mut pid_none = Pid::new(n_cfg);
    pid_none.step(2.0, 0.0, 0.01, None, 0.0);
    assert!((pid_none.state.integral - 0.4).abs() < 1e-6);
}

#[test]
fn shortest_path_quaternion_error_handles_double_cover() {
    let q_est = [1.0_f32, 0.0, 0.0, 0.0];
    let q_pos = euler_to_quat(0.35, -0.15, 0.2);
    let q_neg = [-q_pos[0], -q_pos[1], -q_pos[2], -q_pos[3]];

    let err_pos = quaternion_attitude_error(q_est, q_pos);
    let err_neg = quaternion_attitude_error(q_est, q_neg);
    assert!(err_pos[0] > 0.3 && err_pos[1] < -0.1);
    for i in 0..3 {
        assert!(
            (err_pos[i] - err_neg[i]).abs() < 1e-6,
            "double-cover mismatch on axis {i}"
        );
    }
}

#[test]
fn thrust_vector_tilt_clamp_floor_and_nonzero_yaw() {
    let veh = &DEFAULT_PARAMS.vehicle;

    // Tilt clamp caps inclination to max_tilt_rad
    let max_tilt = 0.4_f32;
    let (_, _, r_clamped) =
        thrust_vector_to_attitude([20.0, 15.0, 0.0], 0.0, veh, Some(max_tilt), 0.1);
    let tilt = r_clamped[2][2].clamp(-1.0, 1.0).acos();
    assert!((tilt - max_tilt).abs() < 1e-4, "tilt clamp failed: {tilt}");

    // Upward specific-force floor prevents negative/zero thrust
    let (t_floor, _, r_floor) =
        thrust_vector_to_attitude([0.0, 0.0, -20.0], 0.0, veh, Some(0.5), 0.1);
    let expected_t = veh.mass * 0.1 * veh.gravity;
    assert!((t_floor - expected_t).abs() < 1e-5);
    assert!((r_floor[2][2] - 1.0).abs() < 1e-5);

    // Non-zero yaw aligns body +x heading with desired yaw (catches flipped yaw sign)
    let yaw = 1.1_f32;
    let a_des = [1.5_f32, -1.0, 0.5];
    let (t_des, q_ref, r_des) = thrust_vector_to_attitude(a_des, yaw, veh, Some(0.6), 0.1);
    let f_exp = [
        veh.mass * a_des[0],
        veh.mass * a_des[1],
        veh.mass * (a_des[2] + veh.gravity),
    ];
    for i in 0..3 {
        assert!((t_des * r_des[i][2] - f_exp[i]).abs() < 1e-4);
    }
    // Check heading: projection of x_b onto horizontal plane aligns with [cos(yaw), sin(yaw)]
    let yaw_x_b = atan2f(r_des[1][0], r_des[0][0]);
    let heading_dot = r_des[0][0] * cosf(yaw) + r_des[1][0] * sinf(yaw);
    assert!(heading_dot > 0.9, "heading flipped: dot={heading_dot}");
    assert!((yaw_x_b - yaw).abs() < 0.05, "yaw mismatch: {yaw_x_b}");
    let r_from_q = quat_to_r(q_ref);
    for row in 0..3 {
        for col in 0..3 {
            assert!((r_from_q[row][col] - r_des[row][col]).abs() < 1e-5);
        }
    }
}

#[test]
fn velocity_kf_and_accel_tilt_angles_work() {
    let mut kf = PositionVelocityKf::new(0.5, 0.01, 0.02);
    kf.reset([0.0; 3], [2.0, -1.0, 0.5]);
    let v_true = [0.5_f32, 0.3, -0.2];
    for k in 1..=2000 {
        kf.predict([0.0; 3], 0.001);
        if k % 10 == 0 {
            kf.update_velocity(v_true);
        }
    }
    for (i, &v_exp) in v_true.iter().enumerate() {
        assert!(
            (kf.v[i] - v_exp).abs() < 1e-3,
            "velocity KF failed on axis {i}: {}",
            kf.v[i]
        );
    }

    let phi_true = 0.25_f32;
    let theta_true = -0.18_f32;
    let q = euler_to_quat(phi_true, theta_true, 0.7);
    let r = quat_to_r(q);
    let f_body = mat3_t_mul_vec3(&r, [0.0, 0.0, 9.81]);
    let (phi_rec, theta_rec) = accel_tilt_angles(f_body);
    assert!((phi_rec - phi_true).abs() < 1e-5);
    assert!((theta_rec - theta_true).abs() < 1e-5);
}

#[test]
fn mahony_decays_a_ext_on_position_dropout() {
    let p = DEFAULT_PARAMS;
    let mut est = MahonyEstimator::new(p, true);
    est.reset([0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0]);
    for k in 0..100 {
        let t = (k as f32) * 0.01;
        est.accel_tracker
            .update([0.5 * 3.0 * t * t, 0.0, 0.0], t, 0.01);
    }
    assert!(est.accel_tracker.accel()[0] > 2.0);

    // 4 s stationary hover with position dropped out
    let mut last = est.update(
        &SensorMeasurement {
            t: 1.0,
            gyro: [0.0; 3],
            accel: [0.0, 0.0, p.vehicle.gravity],
            yaw: Some(0.0),
            pos: None,
            vel: None,
        },
        0.001,
    );
    for k in 1..4000 {
        last = est.update(
            &SensorMeasurement {
                t: 1.0 + (k as f32) * 0.001,
                gyro: [0.0; 3],
                accel: [0.0, 0.0, p.vehicle.gravity],
                yaw: Some(0.0),
                pos: None,
                vel: None,
            },
            0.001,
        );
    }
    let pitch_deg = quat_to_euler(last.q)[1].to_degrees().abs();
    assert!(
        est.accel_tracker.accel()[0].abs() < 0.05,
        "stale accel not decayed: {}",
        est.accel_tracker.accel()[0]
    );
    assert!(
        pitch_deg < 1.0,
        "attitude corrupted after pos dropout: {pitch_deg} deg"
    );
    assert!(
        est.position_lost,
        "position_lost flag must raise on dropout"
    );
    est.update(
        &SensorMeasurement {
            t: 5.0,
            gyro: [0.0; 3],
            accel: [0.0, 0.0, p.vehicle.gravity],
            yaw: Some(0.0),
            pos: Some([0.0; 3]),
            vel: None,
        },
        0.001,
    );
    assert!(
        !est.position_lost,
        "position_lost flag must clear on valid pos"
    );

    // position_lost must also raise if position never arrives, with aiding on or off
    for aiding in [true, false] {
        let mut e_never = MahonyEstimator::new(p, aiding);
        e_never.reset([0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0]);
        for k in 0..60 {
            e_never.update(
                &SensorMeasurement {
                    t: (k as f32) * 0.001,
                    gyro: [0.0; 3],
                    accel: [0.0, 0.0, p.vehicle.gravity],
                    yaw: Some(0.0),
                    pos: None,
                    vel: None,
                },
                0.001,
            );
        }
        assert!(
            e_never.position_lost,
            "position_lost must raise when pos never arrives (aiding={aiding})"
        );
        e_never.update(
            &SensorMeasurement {
                t: 0.06,
                gyro: [0.0; 3],
                accel: [0.0, 0.0, p.vehicle.gravity],
                yaw: Some(0.0),
                pos: Some([0.0; 3]),
                vel: None,
            },
            0.001,
        );
        assert!(
            !e_never.position_lost,
            "position_lost must clear on valid pos (aiding={aiding})"
        );
    }
}

#[test]
fn fault_guards_handle_nan_zero_dt_subnormals_and_zero_kf_variance() {
    // 1. no_std math NaN propagation and subnormal sqrtf
    assert!(atan2f(1.0, f32::NAN).is_nan());
    assert!(atan2f(f32::NAN, f32::NAN).is_nan());
    assert!(asinf(f32::NAN).is_nan());
    assert!(sqrtf(f32::NAN).is_nan());
    let sub = 1e-40_f32;
    let rel_err = (sqrtf(sub) - sub.sqrt()).abs() / sub.sqrt();
    assert!(rel_err < 1e-5, "subnormal sqrtf rel_err={rel_err}");

    // 2. PID: dt=0 and NaN hold last valid output, latch after 5 ms, and recover on good data
    let mut cfg = PidConfig::new(2.0);
    cfg.ki = 5.0;
    cfg.kd = 0.5;
    let mut pid = Pid::new(cfg);
    let good1 = pid.step(1.0, 0.2, 0.001, None, 0.0);
    assert!(good1.valid);

    let bad_dt = pid.step(1.0, 0.2, 0.0, None, 0.0);
    assert!(!bad_dt.valid);
    assert_eq!(bad_dt.u, good1.u);
    assert!(!pid.state.fault_latched);

    for _ in 0..6 {
        let bad_nan = pid.step(1.0, f32::NAN, 0.001, None, 0.0);
        assert!(!bad_nan.valid);
        assert_eq!(bad_nan.u, good1.u);
    }
    assert!(pid.state.fault_active);
    assert!(pid.state.fault_latched);

    let resumed = pid.step(1.0, 0.2, 0.001, None, 0.0);
    assert!(resumed.valid && resumed.u.is_finite());
    assert!(!pid.state.fault_active);
    assert!(pid.state.fault_latched);
    pid.reset();
    assert!(!pid.state.fault_latched);

    // 3. MahonyEstimator: NaN gyro holds state, latches after 5 ms, recovers on good data
    let p = DEFAULT_PARAMS;
    let mut est = MahonyEstimator::new(p, true);
    est.reset([0.0, 0.0, 1.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0]);
    let good_meas = SensorMeasurement {
        t: 0.0,
        gyro: [0.05, -0.02, 0.01],
        accel: [0.0, 0.0, p.vehicle.gravity],
        yaw: Some(0.0),
        pos: Some([0.0, 0.0, 1.0]),
        vel: None,
    };
    let s0 = est.update(&good_meas, 0.001);
    for k in 1..=6 {
        let bad = est.update(
            &SensorMeasurement {
                t: (k as f32) * 0.001,
                gyro: [f32::NAN, 0.0, 0.0],
                accel: [0.0, 0.0, p.vehicle.gravity],
                yaw: Some(0.0),
                pos: None,
                vel: None,
            },
            0.001,
        );
        assert_eq!(bad.q, s0.q);
    }
    assert!(est.fault_latched);
    let s_ok = est.update(&good_meas, 0.001);
    assert!(s_ok.q.iter().all(|v| v.is_finite()));
    assert!(!est.fault_active && est.fault_latched);

    // 3b. NaN yaw/pos/vel does NOT freeze gyro integration; counts aux fault instead
    est.reset([0.0, 0.0, 1.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0]);
    let mut s_yaw_nan = est.last_estimate;
    for k in 0..50 {
        s_yaw_nan = est.update(
            &SensorMeasurement {
                t: (k as f32) * 0.001,
                gyro: [0.5, 0.0, 0.0],
                accel: [0.0, 0.0, p.vehicle.gravity],
                yaw: Some(f32::NAN),
                pos: Some([f32::NAN, 0.0, 0.0]),
                vel: Some([0.0, f32::NAN, 0.0]),
            },
            0.001,
        );
    }
    assert!(
        quat_to_euler(s_yaw_nan.q)[0] > 0.02,
        "gyro must keep integrating despite NaN yaw"
    );
    assert!(
        !est.fault_latched,
        "NaN yaw must not trigger IMU fault latch"
    );
    assert!(est.aux_fault_count >= 50);

    // 4. Mixer: NaN input marks invalid without cutting motors to zero, and holds last valid
    let m_bad = mix(f32::NAN, [0.0, f32::INFINITY, 0.0], &p.vehicle, true);
    assert!(!m_bad.valid);
    assert!(m_bad.omega_cmd.iter().all(|&w| w.is_finite() && w > 0.0));
    let m_prev = mix(
        1.3 * p.vehicle.hover_thrust(),
        [0.05, -0.03, 0.01],
        &p.vehicle,
        true,
    );
    let m_held = mix_with_fallback(
        f32::NAN,
        [0.0, f32::INFINITY, 0.0],
        &p.vehicle,
        true,
        Some(m_prev.omega_cmd),
    );
    assert!(!m_held.valid);
    assert_eq!(m_held.omega_cmd, m_prev.omega_cmd);

    // 4b. Per-loop fault timers: attitude latches despite good rate ticks; 1 pos tick does not latch
    let mut att_ctrl = AttitudeRateController::with_fault_hold(
        &p.gains,
        AntiWindupMode::Backcalc,
        p.rates.max_fault_hold_s,
    );
    let good_est = StateEstimate::default();
    let bad_att_est = StateEstimate {
        q: [f32::NAN, 0.0, 0.0, 0.0],
        ..StateEstimate::default()
    };
    att_ctrl.update_attitude(&good_est, [1.0, 0.0, 0.0, 0.0], p.rates.dt_attitude);
    for k in 0..20 {
        if k % 2 == 0 {
            att_ctrl.update_attitude(&bad_att_est, [1.0, 0.0, 0.0, 0.0], p.rates.dt_attitude);
        }
        att_ctrl.update_rate(&good_est, p.rates.dt_imu, None);
    }
    assert!(att_ctrl.attitude_fault.latched);
    assert!(!att_ctrl.rate_fault.latched);
    assert!(att_ctrl.fault_latched());

    let mut cas = CascadedController::new(p, AntiWindupMode::Backcalc);
    let bad_pos_est = StateEstimate {
        p: [f32::NAN, 0.0, 1.0],
        ..StateEstimate::default()
    };
    cas.update_position(&good_est, [1.0, 0.0, 1.0], 0.0, p.rates.dt_position);
    cas.update_position(&bad_pos_est, [1.0, 0.0, 1.0], 0.0, p.rates.dt_position);
    assert!(cas.position_fault.active && !cas.position_fault.latched);
    for _ in 0..5 {
        for k in 0..10 {
            if k % 2 == 0 {
                cas.update_attitude(&good_est, p.rates.dt_attitude);
            }
            cas.update_rate(&good_est, p.rates.dt_imu);
        }
        cas.update_position(&bad_pos_est, [1.0, 0.0, 1.0], 0.0, p.rates.dt_position);
    }
    assert!(cas.position_fault.latched && cas.fault_latched());
    assert!(!cas.inner.attitude_fault.latched && !cas.inner.rate_fault.latched);

    // 5. PositionVelocityKf: zero variance does not divide by zero
    let mut kf0 = PositionVelocityKf::new(0.0, 0.0, 0.0);
    kf0.update_position([1.0, 2.0, 3.0]);
    kf0.update_position([1.0, 2.0, 3.0]);
    kf0.update_velocity([0.1, 0.2, 0.3]);
    kf0.update_velocity([0.1, 0.2, 0.3]);
    assert!(kf0.p.iter().all(|v| v.is_finite()));
    assert!(kf0.v.iter().all(|v| v.is_finite()));
}

#[test]
fn velocity_anti_windup_thrust_cap_and_pid_notify_fixes() {
    // 1. PID notify_saturation does not double-count internal limits
    let mut cfg = PidConfig::new(1.0);
    cfg.ki = 10.0;
    cfg.kb = 5.0;
    cfg.u_min = Some(-1.0);
    cfg.u_max = Some(1.0);
    cfg.anti_windup = AntiWindupMode::Backcalc;
    let mut pid = Pid::new(cfg);
    let out = pid.step(3.0, 0.0, 0.1, None, 0.0);
    let i_after = pid.state.integral;
    pid.notify_saturation(true, Some(out.u));
    pid.notify_saturation(true, Some(out.u));
    assert!((pid.state.integral - i_after).abs() < 1e-6);

    // 2. Clamp mode does not freeze axis when u_applied == u
    let mut c_cfg = PidConfig::new(0.08);
    c_cfg.ki = 0.20;
    c_cfg.kb = 20.0;
    c_cfg.anti_windup = AntiWindupMode::Clamp;
    let mut pid_c = Pid::new(c_cfg);
    let out_c = pid_c.step(1.0, 0.0, 0.001, None, 0.0);
    let ic_before = pid_c.state.integral;
    pid_c.notify_saturation(true, Some(out_c.u));
    assert!((pid_c.state.integral - ic_before).abs() < 1e-6);

    // 3. CascadedController caps thrust <= 4 * T_max and limits velocity integrator windup
    let p = DEFAULT_PARAMS;
    let t_max_total = 4.0 * p.vehicle.t_max_per_motor();
    let mut ctrl = CascadedController::new(p, AntiWindupMode::Backcalc);
    let est = StateEstimate::default();
    for _ in 0..200 {
        let (t_cmd, _) = ctrl.update_position(&est, [50.0, 0.0, 25.0], 0.0, p.rates.dt_position);
        assert!(t_cmd <= t_max_total + 1e-4, "thrust exceeded cap: {t_cmd}");
    }
    // Without velocity anti-windup, z integral would grow to ~200 m/s^2; with it, stays bounded
    assert!(
        ctrl.velocity_pids[2].state.integral < 20.0,
        "z velocity integral wound up: {}",
        ctrl.velocity_pids[2].state.integral
    );
    assert!(
        ctrl.velocity_pids[0].state.integral < 20.0,
        "x velocity integral wound up: {}",
        ctrl.velocity_pids[0].state.integral
    );
}
