//! Reusable single-channel PID controller (ch07_control.tex).
//!
//! Matches `src/quadpoc/controllers.py`:
//! - Derivative on measurement (eq:pid_dom, eq:pid_disc)
//! - First-order D-term low-pass filter (eq:dfilter)
//! - Optional feedforward and setpoint weighting
//! - Back-calculation and clamping anti-windup (sec:windup, eq:backcalc)

use core::f32::consts::TAU;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AntiWindupMode {
    Backcalc,
    Clamp,
    None,
}

#[derive(Debug, Clone, Copy)]
pub struct PidConfig {
    pub kp: f32,
    pub ki: f32,
    pub kd: f32,
    pub kf: f32,
    pub beta: f32,
    pub d_cutoff_hz: Option<f32>,
    pub u_min: Option<f32>,
    pub u_max: Option<f32>,
    pub kb: f32,
    pub anti_windup: AntiWindupMode,
    pub max_fault_hold_s: f32,
}

impl PidConfig {
    pub const fn new(kp: f32) -> Self {
        Self {
            kp,
            ki: 0.0,
            kd: 0.0,
            kf: 0.0,
            beta: 1.0,
            d_cutoff_hz: None,
            u_min: None,
            u_max: None,
            kb: 0.0,
            anti_windup: AntiWindupMode::Backcalc,
            max_fault_hold_s: 0.005,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PidState {
    pub integral: f32,
    pub d_filtered: f32,
    pub prev_meas: Option<f32>,
    pub last_error: f32,
    pub last_u_raw: f32,
    pub last_u: f32,
    pub last_dt: f32,
    pub last_integral_delta: f32,
    pub fault_hold_s: f32,
    pub fault_active: bool,
    pub fault_latched: bool,
    pub fault_count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct PidOutput {
    pub u: f32,
    pub u_raw: f32,
    pub p: f32,
    pub i: f32,
    pub d: f32,
    pub ff: f32,
    pub saturated: bool,
    pub valid: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Pid {
    pub config: PidConfig,
    pub state: PidState,
}

impl Pid {
    pub const fn new(config: PidConfig) -> Self {
        Self {
            config,
            state: PidState {
                integral: 0.0,
                d_filtered: 0.0,
                prev_meas: None,
                last_error: 0.0,
                last_u_raw: 0.0,
                last_u: 0.0,
                last_dt: 0.0,
                last_integral_delta: 0.0,
                fault_hold_s: 0.0,
                fault_active: false,
                fault_latched: false,
                fault_count: 0,
            },
        }
    }

    pub fn reset(&mut self) {
        self.state = PidState::default();
    }

    /// Advance the PID controller by one tick `dt` (seconds).
    pub fn step(
        &mut self,
        r: f32,
        meas: f32,
        dt: f32,
        meas_dot: Option<f32>,
        ref_dot: f32,
    ) -> PidOutput {
        let cfg = self.config;
        let st = &mut self.state;

        let valid_inputs = dt.is_finite()
            && dt > 0.0
            && r.is_finite()
            && meas.is_finite()
            && ref_dot.is_finite()
            && meas_dot.is_none_or(f32::is_finite);
        if !valid_inputs {
            let dt_step = if dt.is_finite() && dt > 0.0 {
                dt
            } else if st.last_dt > 0.0 {
                st.last_dt
            } else {
                0.001
            };
            st.fault_count = st.fault_count.saturating_add(1);
            st.fault_active = true;
            st.fault_hold_s += dt_step;
            if st.fault_hold_s > cfg.max_fault_hold_s {
                st.fault_latched = true;
            }
            return PidOutput {
                u: st.last_u,
                u_raw: st.last_u,
                p: 0.0,
                i: st.integral,
                d: st.d_filtered,
                ff: 0.0,
                saturated: false,
                valid: false,
            };
        }

        st.fault_active = false;
        st.fault_hold_s = 0.0;

        let error = r - meas;
        let p_term = cfg.kp * (cfg.beta * r - meas);

        // Derivative on measurement (eq:pid_dom)
        let rate = match meas_dot {
            Some(rd) => rd,
            None => match st.prev_meas {
                Some(prev) => (meas - prev) / dt,
                None => 0.0,
            },
        };
        let d_raw = -cfg.kd * rate;

        // First-order low-pass filter on D term (eq:dfilter)
        let d_term = match cfg.d_cutoff_hz {
            Some(fc) if fc > 0.0 => {
                let tau_f = 1.0 / (TAU * fc);
                let alpha = dt / (dt + tau_f);
                st.d_filtered + alpha * (d_raw - st.d_filtered)
            }
            _ => d_raw,
        };

        let ff_term = cfg.kf * ref_dot;
        let i_term = st.integral;

        let u_raw = p_term + i_term + d_term + ff_term;
        let mut u = u_raw;
        let (u_min, u_max) = match (cfg.u_min, cfg.u_max) {
            (Some(lo), Some(hi)) if lo > hi => (Some(hi), Some(lo)),
            pair => pair,
        };
        if let Some(lo) = u_min {
            if u < lo {
                u = lo;
            }
        }
        if let Some(hi) = u_max {
            if u > hi {
                u = hi;
            }
        }
        let saturated = u != u_raw;

        // Guard ki == 0 so P-only channels never accumulate back-calc debt
        let delta_i = if cfg.ki == 0.0 {
            0.0
        } else {
            match cfg.anti_windup {
                AntiWindupMode::None => cfg.ki * error * dt,
                AntiWindupMode::Clamp => {
                    let pushing_further =
                        saturated && ((error > 0.0 && u_raw > 0.0) || (error < 0.0 && u_raw < 0.0));
                    if pushing_further {
                        0.0
                    } else {
                        cfg.ki * error * dt
                    }
                }
                AntiWindupMode::Backcalc => (cfg.ki * error + cfg.kb * (u - u_raw)) * dt,
            }
        };

        st.integral += delta_i;
        st.d_filtered = d_term;
        st.prev_meas = Some(meas);
        st.last_error = error;
        st.last_u_raw = u_raw;
        st.last_u = u;
        st.last_dt = dt;
        st.last_integral_delta = delta_i;

        PidOutput {
            u,
            u_raw,
            p: p_term,
            i: i_term,
            d: d_term,
            ff: ff_term,
            saturated,
            valid: true,
        }
    }

    /// Apply external saturation feedback from a downstream mixer (sec:windup).
    pub fn notify_saturation(&mut self, saturated: bool, u_applied: Option<f32>) {
        if !saturated {
            return;
        }
        let cfg = self.config;
        let st = &mut self.state;
        if cfg.ki == 0.0 || cfg.anti_windup == AntiWindupMode::None || st.last_dt <= 0.0 {
            return;
        }
        if let Some(applied) = u_applied {
            if !applied.is_finite() {
                return;
            }
            if cfg.anti_windup == AntiWindupMode::Backcalc {
                st.integral += cfg.kb * (applied - st.last_u) * st.last_dt;
                st.last_u = applied;
                return;
            }
            let residual = st.last_u - applied;
            let pushing_further = (residual > 1e-6 && st.last_error > 0.0)
                || (residual < -1e-6 && st.last_error < 0.0);
            if pushing_further {
                st.integral -= st.last_integral_delta;
                st.last_integral_delta = 0.0;
            }
            st.last_u = applied;
            return;
        }
        let pushing_further = (st.last_error > 0.0 && st.last_u_raw > 0.0)
            || (st.last_error < 0.0 && st.last_u_raw < 0.0);
        if pushing_further {
            st.integral -= st.last_integral_delta;
            st.last_integral_delta = 0.0;
        }
    }
}
