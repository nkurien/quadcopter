//! Cascaded attitude-rate and full 4-layer position flight controllers (ch08_cascade.tex).
//!
//! Direct port of `src/quadpoc/controllers.py`:
//! - Shortest-path quaternion error law (eq:attq)
//! - Rate PID loop (eq:rateloop)
//! - Thrust-vector attitude reference (eq:Fdes, eq:Tzdes, eq:Rdes)
//! - Position P and velocity PI outer loops (eq:poscascade)

use crate::attitude::{
    cross3, norm3, quat_conj, quat_mul, quat_normalize, r_to_quat, Mat3, Quat, Vec3,
};
use crate::math::{hypotf, sincosf, tanf};
use crate::params::{GainsParams, Params, VehicleParams};
use crate::pid::{AntiWindupMode, Pid, PidConfig};

/// Estimated 6-DOF vehicle state consumed by controllers (all SI, `f32`).
#[derive(Debug, Clone, Copy)]
pub struct StateEstimate {
    pub p: Vec3,
    pub v: Vec3,
    pub q: Quat,
    pub omega: Vec3,
}

impl Default for StateEstimate {
    fn default() -> Self {
        Self {
            p: [0.0; 3],
            v: [0.0; 3],
            q: [1.0, 0.0, 0.0, 0.0],
            omega: [0.0; 3],
        }
    }
}

/// Shortest-path body-frame attitude error `2 * sgn(w_e) * u_e` (eq:attq).
#[inline]
pub fn quaternion_attitude_error(q_est: Quat, q_ref: Quat) -> Vec3 {
    let q_e = quat_mul(quat_conj(quat_normalize(q_est)), quat_normalize(q_ref));
    let sign = if q_e[0] < 0.0 { -1.0 } else { 1.0 };
    [
        2.0 * sign * q_e[1],
        2.0 * sign * q_e[2],
        2.0 * sign * q_e[3],
    ]
}

/// Convert desired world acceleration and yaw to `(T, q_ref, R_des)` (eq:Fdes, eq:Tzdes, eq:Rdes).
pub fn thrust_vector_to_attitude(
    a_des: Vec3,
    yaw_des: f32,
    veh: &VehicleParams,
    max_tilt_rad: Option<f32>,
    min_specific_force_g: f32,
) -> (f32, Quat, Mat3) {
    let g = veh.gravity;
    let az_plus_g = (a_des[2] + g).max(min_specific_force_g * g);
    let mut ax = a_des[0];
    let mut ay = a_des[1];

    if let Some(max_tilt) = max_tilt_rad {
        if max_tilt > 0.0 {
            let max_horiz = az_plus_g * tanf(max_tilt);
            let horiz = hypotf(ax, ay);
            if horiz > max_horiz && horiz > 0.0 {
                let scale = max_horiz / horiz;
                ax *= scale;
                ay *= scale;
            }
        }
    }

    let f_des = [veh.mass * ax, veh.mass * ay, veh.mass * az_plus_g];
    let thrust_raw = norm3(f_des);
    let inv_t = 1.0 / thrust_raw;
    let z_b = [f_des[0] * inv_t, f_des[1] * inv_t, f_des[2] * inv_t];
    let thrust = thrust_raw.clamp(4.0 * veh.t_min_per_motor(), 4.0 * veh.t_max_per_motor());

    let (sy, cy) = sincosf(yaw_des);
    let x_c = [cy, sy, 0.0];
    let mut y_raw = cross3(z_b, x_c);
    let mut y_norm = norm3(y_raw);
    if y_norm < 1e-6 {
        y_raw = cross3(z_b, [0.0, 1.0, 0.0]);
        y_norm = norm3(y_raw);
    }
    let inv_y = 1.0 / y_norm;
    let y_b = [y_raw[0] * inv_y, y_raw[1] * inv_y, y_raw[2] * inv_y];
    let x_b = cross3(y_b, z_b);

    let r_des = [
        [x_b[0], y_b[0], z_b[0]],
        [x_b[1], y_b[1], z_b[1]],
        [x_b[2], y_b[2], z_b[2]],
    ];
    let q_ref = r_to_quat(&r_des);
    (thrust, q_ref, r_des)
}

#[inline]
fn vec3_finite(v: Vec3) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn quat_finite(q: Quat) -> bool {
    q[0].is_finite() && q[1].is_finite() && q[2].is_finite() && q[3].is_finite()
}

/// Independent per-loop bounded-hold fault timer and supervisor latch.
#[derive(Debug, Clone, Copy)]
pub struct FaultTracker {
    pub max_hold_s: f32,
    pub hold_s: f32,
    pub active: bool,
    pub latched: bool,
    pub count: u32,
}

impl FaultTracker {
    pub fn new(max_hold_s: f32) -> Self {
        Self {
            max_hold_s,
            hold_s: 0.0,
            active: false,
            latched: false,
            count: 0,
        }
    }

    pub fn reset(&mut self) {
        self.hold_s = 0.0;
        self.active = false;
        self.latched = false;
        self.count = 0;
    }

    pub fn record_fault(&mut self, dt: f32, fallback_dt: f32) {
        let dt_step = if dt.is_finite() && dt > 0.0 {
            dt
        } else {
            fallback_dt
        };
        self.count = self.count.saturating_add(1);
        self.active = true;
        self.hold_s += dt_step;
        if self.hold_s > self.max_hold_s {
            self.latched = true;
        }
    }

    pub fn record_valid(&mut self) {
        self.active = false;
        self.hold_s = 0.0;
    }
}

/// Inner attitude-P + rate-PID cascaded controller (eq:attq, eq:rateloop).
#[derive(Debug, Clone, Copy)]
pub struct AttitudeRateController {
    pub attitude_pids: [Pid; 3],
    pub rate_pids: [Pid; 3],
    pub omega_ref: Vec3,
    pub last_tau: Vec3,
    pub attitude_fault: FaultTracker,
    pub rate_fault: FaultTracker,
}

impl AttitudeRateController {
    pub fn new(gains: &GainsParams, anti_windup: AntiWindupMode) -> Self {
        Self::with_fault_hold(gains, anti_windup, 0.005)
    }

    pub fn with_fault_hold(
        gains: &GainsParams,
        anti_windup: AntiWindupMode,
        max_fault_hold_s: f32,
    ) -> Self {
        let mut att = [Pid::new(PidConfig::new(0.0)); 3];
        let mut rate = [Pid::new(PidConfig::new(0.0)); 3];
        for i in 0..3 {
            let mut a_cfg = PidConfig::new(gains.attitude.kp[i]);
            a_cfg.anti_windup = AntiWindupMode::None;
            a_cfg.max_fault_hold_s = max_fault_hold_s;
            att[i] = Pid::new(a_cfg);

            let mut r_cfg = PidConfig::new(gains.rate.kp[i]);
            r_cfg.ki = gains.rate.ki[i];
            r_cfg.kd = gains.rate.kd[i];
            r_cfg.d_cutoff_hz = if gains.rate.kd[i] > 0.0 {
                Some(gains.rate.d_cutoff_hz)
            } else {
                None
            };
            r_cfg.kb = gains.rate.kb[i];
            r_cfg.anti_windup = anti_windup;
            r_cfg.max_fault_hold_s = max_fault_hold_s;
            rate[i] = Pid::new(r_cfg);
        }
        Self {
            attitude_pids: att,
            rate_pids: rate,
            omega_ref: [0.0; 3],
            last_tau: [0.0; 3],
            attitude_fault: FaultTracker::new(max_fault_hold_s),
            rate_fault: FaultTracker::new(max_fault_hold_s),
        }
    }

    #[inline]
    pub fn fault_active(&self) -> bool {
        self.attitude_fault.active || self.rate_fault.active
    }

    #[inline]
    pub fn fault_latched(&self) -> bool {
        self.attitude_fault.latched || self.rate_fault.latched
    }

    #[inline]
    pub fn fault_count(&self) -> u32 {
        self.attitude_fault
            .count
            .saturating_add(self.rate_fault.count)
    }

    pub fn reset(&mut self) {
        for p in &mut self.attitude_pids {
            p.reset();
        }
        for p in &mut self.rate_pids {
            p.reset();
        }
        self.omega_ref = [0.0; 3];
        self.last_tau = [0.0; 3];
        self.attitude_fault.reset();
        self.rate_fault.reset();
    }

    pub fn update_attitude(&mut self, est: &StateEstimate, q_ref: Quat, dt: f32) -> Vec3 {
        if !dt.is_finite() || dt <= 0.0 || !quat_finite(est.q) || !quat_finite(q_ref) {
            self.attitude_fault.record_fault(dt, 0.002);
            return self.omega_ref;
        }
        self.attitude_fault.record_valid();
        let err = quaternion_attitude_error(est.q, q_ref);
        for (i, &e_i) in err.iter().enumerate() {
            self.omega_ref[i] = self.attitude_pids[i].step(e_i, 0.0, dt, None, 0.0).u;
        }
        self.omega_ref
    }

    pub fn update_rate(&mut self, est: &StateEstimate, dt: f32, omega_ref: Option<Vec3>) -> Vec3 {
        let target = omega_ref.unwrap_or(self.omega_ref);
        if !dt.is_finite() || dt <= 0.0 || !vec3_finite(est.omega) || !vec3_finite(target) {
            self.rate_fault.record_fault(dt, 0.001);
            return self.last_tau;
        }
        self.rate_fault.record_valid();
        let mut tau = [0.0_f32; 3];
        for i in 0..3 {
            tau[i] = self.rate_pids[i]
                .step(target[i], est.omega[i], dt, None, 0.0)
                .u;
        }
        self.last_tau = tau;
        tau
    }

    pub fn notify_saturation(&mut self, saturated: bool, tau_applied: Option<Vec3>) {
        if !saturated {
            return;
        }
        for i in 0..3 {
            let applied = tau_applied.map(|t| t[i]);
            self.rate_pids[i].notify_saturation(true, applied);
        }
    }
}

/// Full 4-layer cascaded controller: position -> velocity -> attitude -> rate.
#[derive(Debug, Clone, Copy)]
pub struct CascadedController {
    pub params: Params,
    pub position_pids: [Pid; 3],
    pub velocity_pids: [Pid; 3],
    pub inner: AttitudeRateController,
    pub position_fault: FaultTracker,
    pub v_ref: Vec3,
    pub a_des: Vec3,
    pub t_cmd: f32,
    pub q_ref: Quat,
}

impl CascadedController {
    pub fn new(params: Params, anti_windup: AntiWindupMode) -> Self {
        let gains = &params.gains;
        let pos_hold = params.rates.max_position_fault_hold_s;
        let mut pos_pids = [Pid::new(PidConfig::new(0.0)); 3];
        let mut vel_pids = [Pid::new(PidConfig::new(0.0)); 3];
        for i in 0..3 {
            let mut p_cfg = PidConfig::new(gains.position.kp[i]);
            p_cfg.anti_windup = AntiWindupMode::None;
            p_cfg.max_fault_hold_s = pos_hold;
            pos_pids[i] = Pid::new(p_cfg);

            let mut v_cfg = PidConfig::new(gains.velocity.kp[i]);
            v_cfg.ki = gains.velocity.ki[i];
            v_cfg.kb = gains.velocity.kb[i];
            v_cfg.anti_windup = anti_windup;
            v_cfg.max_fault_hold_s = pos_hold;
            vel_pids[i] = Pid::new(v_cfg);
        }
        Self {
            params,
            position_pids: pos_pids,
            velocity_pids: vel_pids,
            inner: AttitudeRateController::with_fault_hold(
                gains,
                anti_windup,
                params.rates.max_fault_hold_s,
            ),
            position_fault: FaultTracker::new(pos_hold),
            v_ref: [0.0; 3],
            a_des: [0.0; 3],
            t_cmd: params.vehicle.hover_thrust(),
            q_ref: [1.0, 0.0, 0.0, 0.0],
        }
    }

    #[inline]
    pub fn fault_active(&self) -> bool {
        self.position_fault.active || self.inner.fault_active()
    }

    #[inline]
    pub fn fault_latched(&self) -> bool {
        self.position_fault.latched || self.inner.fault_latched()
    }

    #[inline]
    pub fn fault_count(&self) -> u32 {
        self.position_fault
            .count
            .saturating_add(self.inner.fault_count())
    }

    pub fn reset(&mut self) {
        for p in &mut self.position_pids {
            p.reset();
        }
        for p in &mut self.velocity_pids {
            p.reset();
        }
        self.inner.reset();
        self.position_fault.reset();
        self.v_ref = [0.0; 3];
        self.a_des = [0.0; 3];
        self.t_cmd = self.params.vehicle.hover_thrust();
        self.q_ref = [1.0, 0.0, 0.0, 0.0];
    }

    pub fn update_position(
        &mut self,
        est: &StateEstimate,
        p_ref: Vec3,
        yaw_ref: f32,
        dt: f32,
    ) -> (f32, Quat) {
        if !dt.is_finite()
            || dt <= 0.0
            || !vec3_finite(est.p)
            || !vec3_finite(est.v)
            || !vec3_finite(p_ref)
            || !yaw_ref.is_finite()
        {
            self.position_fault
                .record_fault(dt, self.params.rates.dt_position);
            return (self.t_cmd, self.q_ref);
        }
        self.position_fault.record_valid();
        for (i, &p_i) in p_ref.iter().enumerate() {
            self.v_ref[i] = self.position_pids[i].step(p_i, est.p[i], dt, None, 0.0).u;
            self.a_des[i] = self.velocity_pids[i]
                .step(self.v_ref[i], est.v[i], dt, None, 0.0)
                .u;
        }
        let (t, q, r_des) = thrust_vector_to_attitude(
            self.a_des,
            yaw_ref,
            &self.params.vehicle,
            Some(self.params.gains.position.max_tilt_rad),
            self.params.gains.position.min_specific_force_g,
        );
        self.t_cmd = t;
        self.q_ref = q;
        let inv_m = 1.0 / self.params.vehicle.mass;
        let a_ach = [
            t * inv_m * r_des[0][2],
            t * inv_m * r_des[1][2],
            t * inv_m * r_des[2][2] - self.params.vehicle.gravity,
        ];
        for (i, &ach_i) in a_ach.iter().enumerate() {
            if crate::math::fabsf(ach_i - self.a_des[i]) > 1e-6 {
                self.velocity_pids[i].notify_saturation(true, Some(ach_i));
            }
        }
        (t, q)
    }

    pub fn update_attitude(&mut self, est: &StateEstimate, dt: f32) -> Vec3 {
        self.inner.update_attitude(est, self.q_ref, dt)
    }

    pub fn update_rate(&mut self, est: &StateEstimate, dt: f32) -> Vec3 {
        self.inner.update_rate(est, dt, None)
    }

    pub fn notify_saturation(&mut self, saturated: bool, tau_applied: Option<Vec3>) {
        self.inner.notify_saturation(saturated, tau_applied);
    }
}
