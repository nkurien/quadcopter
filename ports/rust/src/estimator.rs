//! Mahony SO(3) attitude/bias observer and translational Kalman filters (ch06_estimation.tex).
//!
//! Direct port of `src/quadpoc/estimator.py`: eq:accangle, eq:mahony, eq:kfpred, eq:kfupd.

use crate::attitude::{
    cross3, mat3_mul_vec3, mat3_t_mul_vec3, norm3, quat_exp, quat_mul, quat_normalize,
    quat_to_euler, quat_to_r, Quat, Vec3,
};
use crate::controller::StateEstimate;
use crate::math::{atan2f, fabsf, hypotf, wrap_angle};
use crate::params::Params;

/// One IMU + optional external heading/position/velocity measurement (all SI, `f32`).
#[derive(Debug, Clone, Copy)]
pub struct SensorMeasurement {
    pub t: f32,
    pub gyro: Vec3,
    pub accel: Vec3,
    pub yaw: Option<f32>,
    pub pos: Option<Vec3>,
    pub vel: Option<Vec3>,
}

const KF_MIN_S: f32 = 1e-7;

#[inline]
fn vec3_finite(v: Vec3) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn imu_is_finite(meas: &SensorMeasurement) -> bool {
    meas.t.is_finite() && vec3_finite(meas.gyro) && vec3_finite(meas.accel)
}

#[inline]
fn sanitize_aux(meas: &SensorMeasurement) -> (Option<f32>, Option<Vec3>, Option<Vec3>, u32) {
    let mut aux_faults = 0_u32;
    let yaw = match meas.yaw {
        Some(y) if y.is_finite() => Some(y),
        Some(_) => {
            aux_faults += 1;
            None
        }
        None => None,
    };
    let pos = match meas.pos {
        Some(p) if vec3_finite(p) => Some(p),
        Some(_) => {
            aux_faults += 1;
            None
        }
        None => None,
    };
    let vel = match meas.vel {
        Some(v) if vec3_finite(v) => Some(v),
        Some(_) => {
            aux_faults += 1;
            None
        }
        None => None,
    };
    (yaw, pos, vel, aux_faults)
}

/// Roll and pitch from body-frame specific force under static balance (eq:accangle).
#[inline]
pub fn accel_tilt_angles(accel: Vec3) -> (f32, f32) {
    let phi = atan2f(accel[1], accel[2]);
    let theta = atan2f(-accel[0], hypotf(accel[1], accel[2]));
    (phi, theta)
}

/// Three-axis decoupled 2-state linear KF on `(p, v)` driven by world-frame acceleration.
#[derive(Debug, Clone, Copy)]
pub struct PositionVelocityKf {
    pub accel_var: f32,
    pub r_pos: f32,
    pub r_vel: f32,
    pub p: Vec3,
    pub v: Vec3,
    pub cov: [[[f32; 2]; 2]; 3],
}

impl PositionVelocityKf {
    pub fn new(accel_std: f32, pos_std: f32, vel_std: f32) -> Self {
        let mut s = Self {
            accel_var: accel_std * accel_std,
            r_pos: pos_std * pos_std,
            r_vel: vel_std * vel_std,
            p: [0.0; 3],
            v: [0.0; 3],
            cov: [[[0.1, 0.0], [0.0, 0.1]]; 3],
        };
        s.reset([0.0; 3], [0.0; 3]);
        s
    }

    pub fn reset(&mut self, p0: Vec3, v0: Vec3) {
        self.p = p0;
        self.v = v0;
        self.cov = [[[0.1, 0.0], [0.0, 0.1]]; 3];
    }

    pub fn predict(&mut self, a_world: Vec3, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 || !vec3_finite(a_world) {
            return;
        }
        let dt2 = dt * dt;
        let g0 = 0.5 * dt2;
        let g1 = dt;
        let q00 = self.accel_var * g0 * g0;
        let q01 = self.accel_var * g0 * g1;
        let q11 = self.accel_var * g1 * g1;

        for (i, &a_i) in a_world.iter().enumerate() {
            self.p[i] += self.v[i] * dt + 0.5 * a_i * dt2;
            self.v[i] += a_i * dt;

            let p00 = self.cov[i][0][0];
            let p01 = self.cov[i][0][1];
            let p10 = self.cov[i][1][0];
            let p11 = self.cov[i][1][1];

            // F * P * F^T + Q for F = [[1, dt], [0, 1]]
            let fp00 = p00 + dt * p10;
            let fp01 = p01 + dt * p11;
            self.cov[i][0][0] = fp00 + dt * fp01 + q00;
            self.cov[i][0][1] = fp01 + q01;
            self.cov[i][1][0] = p10 + dt * p11 + q01;
            self.cov[i][1][1] = p11 + q11;
        }
    }

    pub fn update_position(&mut self, pos_meas: Vec3) {
        if !vec3_finite(pos_meas) {
            return;
        }
        for (i, &z_i) in pos_meas.iter().enumerate() {
            let p00 = self.cov[i][0][0];
            let p01 = self.cov[i][0][1];
            let p10 = self.cov[i][1][0];
            let p11 = self.cov[i][1][1];
            let s_val = p00 + self.r_pos;
            if !s_val.is_finite() || s_val <= KF_MIN_S {
                continue;
            }
            let k0 = p00 / s_val;
            let k1 = p10 / s_val;
            let innov = z_i - self.p[i];
            self.p[i] += k0 * innov;
            self.v[i] += k1 * innov;
            self.cov[i][0][0] = (1.0 - k0) * p00;
            self.cov[i][0][1] = (1.0 - k0) * p01;
            self.cov[i][1][0] = -k1 * p00 + p10;
            self.cov[i][1][1] = -k1 * p01 + p11;
        }
    }

    pub fn update_velocity(&mut self, vel_meas: Vec3) {
        if !vec3_finite(vel_meas) {
            return;
        }
        for (i, &z_i) in vel_meas.iter().enumerate() {
            let p00 = self.cov[i][0][0];
            let p01 = self.cov[i][0][1];
            let p10 = self.cov[i][1][0];
            let p11 = self.cov[i][1][1];
            let s_val = p11 + self.r_vel;
            if !s_val.is_finite() || s_val <= KF_MIN_S {
                continue;
            }
            let k0 = p01 / s_val;
            let k1 = p11 / s_val;
            let innov = z_i - self.v[i];
            self.p[i] += k0 * innov;
            self.v[i] += k1 * innov;
            self.cov[i][0][0] = p00 - k0 * p10;
            self.cov[i][0][1] = p01 - k0 * p11;
            self.cov[i][1][0] = (1.0 - k1) * p10;
            self.cov[i][1][1] = (1.0 - k1) * p11;
        }
    }
}

/// Three-axis kinematic `(p, v, a)` Kalman tracker for position-aided gravity alignment.
#[derive(Debug, Clone, Copy)]
pub struct KinematicAccelTracker {
    pub r_pos: f32,
    pub jerk_var: f32,
    pub timeout_s: f32,
    pub decay_tau_s: f32,
    pub x: [[f32; 3]; 3],
    pub cov: [[[f32; 3]; 3]; 3],
    pub last_t: Option<f32>,
    pub time_since_update: f32,
    pub has_sample: bool,
    pub position_lost: bool,
}

impl KinematicAccelTracker {
    pub fn new(pos_std: f32, jerk_std: f32, timeout_s: f32, decay_tau_s: f32) -> Self {
        let mut s = Self {
            r_pos: pos_std * pos_std,
            jerk_var: jerk_std * jerk_std,
            timeout_s,
            decay_tau_s,
            x: [[0.0; 3]; 3],
            cov: [[[0.0; 3]; 3]; 3],
            last_t: None,
            time_since_update: 0.0,
            has_sample: false,
            position_lost: false,
        };
        s.reset([0.0; 3], [0.0; 3]);
        s
    }

    pub fn reset(&mut self, p0: Vec3, v0: Vec3) {
        self.x = [[0.0; 3]; 3];
        for i in 0..3 {
            self.x[i][0] = p0[i];
            self.x[i][1] = v0[i];
        }
        self.cov = [[[0.01, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]]; 3];
        self.last_t = None;
        self.time_since_update = 0.0;
        self.has_sample = false;
        self.position_lost = false;
    }

    #[inline]
    pub fn accel(&self) -> Vec3 {
        [self.x[0][2], self.x[1][2], self.x[2][2]]
    }

    /// Decay stale manoeuvre acceleration toward zero during position dropout.
    pub fn decay(&mut self, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        self.time_since_update += dt;
        if self.time_since_update > self.timeout_s {
            self.position_lost = true;
            if self.has_sample {
                if self.decay_tau_s > 0.0 {
                    let scale = 1.0 / (1.0 + dt / self.decay_tau_s);
                    for axis in &mut self.x {
                        axis[2] *= scale;
                    }
                } else {
                    for axis in &mut self.x {
                        axis[2] = 0.0;
                    }
                }
            }
        }
    }

    pub fn update(&mut self, pos_meas: Vec3, t: f32, default_dt: f32) -> Vec3 {
        if self.has_sample && self.time_since_update > self.timeout_s {
            for (i, &z_i) in pos_meas.iter().enumerate() {
                self.x[i][0] = z_i;
                self.x[i][2] = 0.0;
            }
            self.cov = [[[0.01, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]]; 3];
            self.last_t = Some(t);
            self.time_since_update = 0.0;
            self.position_lost = false;
            return self.accel();
        }
        let dt = if !self.has_sample {
            0.0
        } else {
            match self.last_t {
                Some(prev) if t > prev => t - prev,
                _ => default_dt,
            }
        };
        self.last_t = Some(t);
        self.time_since_update = 0.0;
        self.has_sample = true;
        self.position_lost = false;
        let half_dt2 = 0.5 * dt * dt;
        let f_mat = [[1.0, dt, half_dt2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]];
        let q_diag = if dt == 0.0 {
            [0.0_f32, 0.0, 0.0]
        } else {
            [1e-6_f32, 1e-4_f32, self.jerk_var * dt]
        };

        for (axis, &z_axis) in pos_meas.iter().enumerate() {
            let xa = self.x[axis];
            let xp = [
                xa[0] + dt * xa[1] + half_dt2 * xa[2],
                xa[1] + dt * xa[2],
                xa[2],
            ];

            // fp = F * P, pp = fp * F^T + Q
            let p_old = self.cov[axis];
            let mut fp = [[0.0_f32; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    fp[r][c] = f_mat[r][0] * p_old[0][c]
                        + f_mat[r][1] * p_old[1][c]
                        + f_mat[r][2] * p_old[2][c];
                }
            }
            let mut pp = [[0.0_f32; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    pp[r][c] =
                        fp[r][0] * f_mat[c][0] + fp[r][1] * f_mat[c][1] + fp[r][2] * f_mat[c][2];
                }
                pp[r][r] += q_diag[r];
            }

            let s_val = pp[0][0] + self.r_pos;
            if !s_val.is_finite() || s_val <= KF_MIN_S {
                self.x[axis] = xp;
                self.cov[axis] = pp;
                continue;
            }
            let k = [pp[0][0] / s_val, pp[1][0] / s_val, pp[2][0] / s_val];
            let innov = z_axis - xp[0];
            for r in 0..3 {
                self.x[axis][r] = xp[r] + k[r] * innov;
            }
            let mut p_new = [[0.0_f32; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    p_new[r][c] = pp[r][c] - k[r] * pp[0][c];
                }
            }
            self.cov[axis] = p_new;
        }
        self.accel()
    }
}

/// Nonlinear Mahony observer on `SO(3)` with gyro-bias estimation and position KF (eq:mahony).
#[derive(Debug, Clone, Copy)]
pub struct MahonyEstimator {
    pub params: Params,
    pub use_pos_aiding: bool,
    pub q: Quat,
    pub bias: Vec3,
    pub accel_tracker: KinematicAccelTracker,
    pub pos_kf: PositionVelocityKf,
    pub last_estimate: StateEstimate,
    pub fault_hold_s: f32,
    pub fault_active: bool,
    pub fault_latched: bool,
    pub fault_count: u32,
    pub aux_fault_count: u32,
    pub pos_age_s: f32,
    pub position_lost: bool,
}

impl MahonyEstimator {
    pub fn new(params: Params, use_pos_aiding: bool) -> Self {
        let ep = params.estimator;
        Self {
            params,
            use_pos_aiding,
            q: [1.0, 0.0, 0.0, 0.0],
            bias: [0.0; 3],
            accel_tracker: KinematicAccelTracker::new(
                ep.pos_noise_std,
                ep.pos_aiding_jerk_std,
                ep.pos_aiding_timeout_s,
                ep.pos_aiding_decay_tau_s,
            ),
            pos_kf: PositionVelocityKf::new(
                ep.pos_kf_accel_std,
                ep.pos_noise_std,
                ep.vel_noise_std,
            ),
            last_estimate: StateEstimate::default(),
            fault_hold_s: 0.0,
            fault_active: false,
            fault_latched: false,
            fault_count: 0,
            aux_fault_count: 0,
            pos_age_s: 0.0,
            position_lost: false,
        }
    }

    pub fn reset(&mut self, p0: Vec3, v0: Vec3, q0: Quat) {
        self.q = quat_normalize(q0);
        self.bias = [0.0; 3];
        self.accel_tracker.reset(p0, v0);
        self.pos_kf.reset(p0, v0);
        self.last_estimate = StateEstimate {
            p: p0,
            v: v0,
            q: self.q,
            omega: [0.0; 3],
        };
        self.fault_hold_s = 0.0;
        self.fault_active = false;
        self.fault_latched = false;
        self.fault_count = 0;
        self.aux_fault_count = 0;
        self.pos_age_s = 0.0;
        self.position_lost = false;
    }

    pub fn update(&mut self, meas: &SensorMeasurement, dt: f32) -> StateEstimate {
        if !dt.is_finite() || dt <= 0.0 || !imu_is_finite(meas) {
            let dt_step = if dt.is_finite() && dt > 0.0 {
                dt
            } else {
                self.params.rates.dt_imu
            };
            self.fault_count = self.fault_count.saturating_add(1);
            self.fault_active = true;
            self.fault_hold_s += dt_step;
            if self.fault_hold_s > self.params.rates.max_fault_hold_s {
                self.fault_latched = true;
            }
            return self.last_estimate;
        }
        self.fault_active = false;
        self.fault_hold_s = 0.0;
        let (yaw_meas_opt, pos_meas_opt, vel_meas_opt, aux_faults) = sanitize_aux(meas);
        self.aux_fault_count = self.aux_fault_count.saturating_add(aux_faults);

        let g = self.params.vehicle.gravity;
        let ep = self.params.estimator;
        let r_hat = quat_to_r(self.q);

        if let Some(pos) = pos_meas_opt {
            self.pos_age_s = 0.0;
            self.position_lost = false;
            if self.use_pos_aiding {
                self.accel_tracker
                    .update(pos, meas.t, self.params.rates.dt_position);
            }
        } else {
            self.pos_age_s += dt;
            if self.pos_age_s > ep.pos_aiding_timeout_s {
                self.position_lost = true;
            }
            if self.use_pos_aiding {
                self.accel_tracker.decay(dt);
            }
        }
        let a_ext = if self.use_pos_aiding {
            self.accel_tracker.accel()
        } else {
            [0.0; 3]
        };

        let f_ref_world = [a_ext[0], a_ext[1], a_ext[2] + g];
        let f_ref_norm = norm3(f_ref_world);
        let f_norm = norm3(meas.accel);
        let mut err = [0.0_f32; 3];
        let mut gain_scale = 0.0_f32;

        if f_norm > 1e-6 && f_ref_norm > 1e-6 {
            let rel_dev = fabsf(f_norm - f_ref_norm) / f_ref_norm;
            gain_scale = if ep.mahony_accel_gate <= 0.0 || rel_dev <= ep.mahony_accel_gate {
                1.0
            } else {
                ep.mahony_accel_gate / rel_dev
            };
            let inv_f = 1.0 / f_norm;
            let v_m = [
                meas.accel[0] * inv_f,
                meas.accel[1] * inv_f,
                meas.accel[2] * inv_f,
            ];
            let f_ref_body = mat3_t_mul_vec3(&r_hat, f_ref_world);
            let inv_ref = 1.0 / f_ref_norm;
            let v_hat = [
                f_ref_body[0] * inv_ref,
                f_ref_body[1] * inv_ref,
                f_ref_body[2] * inv_ref,
            ];
            err = cross3(v_m, v_hat);
        }

        // External yaw error projected into body frame (orthogonal to gravity error)
        let mut yaw_err_body = [0.0_f32; 3];
        if let Some(yaw_meas) = yaw_meas_opt {
            if ep.mahony_yaw_kp > 0.0 {
                let psi_hat = quat_to_euler(self.q)[2];
                let yaw_err = wrap_angle(yaw_meas - psi_hat);
                yaw_err_body = mat3_t_mul_vec3(&r_hat, [0.0, 0.0, yaw_err]);
            }
        }

        let has_yaw = yaw_meas_opt.is_some();
        let mut omega_hat = [0.0_f32; 3];
        let mut omega_corr = [0.0_f32; 3];
        for i in 0..3 {
            let err_for_bias = gain_scale * err[i] + if has_yaw { yaw_err_body[i] } else { 0.0 };
            self.bias[i] -= ep.mahony_ki * err_for_bias * dt;
            omega_hat[i] = meas.gyro[i] - self.bias[i];
            omega_corr[i] = omega_hat[i]
                + (ep.mahony_kp * gain_scale) * err[i]
                + ep.mahony_yaw_kp * yaw_err_body[i];
        }

        let step_vec = [omega_corr[0] * dt, omega_corr[1] * dt, omega_corr[2] * dt];
        self.q = quat_normalize(quat_mul(self.q, quat_exp(step_vec)));

        let r_new = quat_to_r(self.q);
        let a_rot = mat3_mul_vec3(&r_new, meas.accel);
        let a_world = [a_rot[0], a_rot[1], a_rot[2] - g];
        self.pos_kf.predict(a_world, dt);
        if let Some(pos) = pos_meas_opt {
            self.pos_kf.update_position(pos);
        }
        if let Some(vel) = vel_meas_opt {
            self.pos_kf.update_velocity(vel);
        }

        self.last_estimate = StateEstimate {
            p: self.pos_kf.p,
            v: self.pos_kf.v,
            q: self.q,
            omega: omega_hat,
        };
        self.last_estimate
    }
}
