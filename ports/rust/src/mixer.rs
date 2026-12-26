//! Control allocation (orthogonal inverse mixer) with yaw-first desaturation (ch05_allocation.tex).
//!
//! Direct port of `src/quadpoc/mixer.py`: eq:Minv, eq:mixer_inv, eq:cmd, sec:saturation.

use crate::attitude::Vec3;
use crate::math::sqrtf;
use crate::params::VehicleParams;

const TOL: f32 = 1e-6;

#[derive(Debug, Clone, Copy)]
pub struct MixerOutput {
    pub omega_cmd: [f32; 4],
    pub thrusts: [f32; 4],
    pub thrust_achieved: f32,
    pub tau_achieved: Vec3,
    pub saturated: bool,
    pub valid: bool,
}

#[inline]
fn min4(v: [f32; 4]) -> f32 {
    v[0].min(v[1]).min(v[2]).min(v[3])
}

#[inline]
fn max4(v: [f32; 4]) -> f32 {
    v[0].max(v[1]).max(v[2]).max(v[3])
}

#[inline]
fn clip4(v: [f32; 4], lo: f32, hi: f32) -> [f32; 4] {
    [
        v[0].clamp(lo, hi),
        v[1].clamp(lo, hi),
        v[2].clamp(lo, hi),
        v[3].clamp(lo, hi),
    ]
}

fn shift_into_bounds(mut t: [f32; 4], t_min: f32, t_max: f32) -> [f32; 4] {
    let hi = max4(t);
    if hi > t_max {
        let shift = hi - t_max;
        for x in &mut t {
            *x -= shift;
        }
    }
    let lo = min4(t);
    if lo < t_min {
        let shift = t_min - lo;
        for x in &mut t {
            *x += shift;
        }
    }
    clip4(t, t_min, t_max)
}

fn max_yaw_scale(t_rp: [f32; 4], t_yaw: [f32; 4], max_spread: f32) -> f32 {
    let mut lam: f32 = 1.0;
    for i in 0..4 {
        for j in 0..4 {
            if i == j {
                continue;
            }
            let dy = t_yaw[i] - t_yaw[j];
            if dy > TOL {
                let bound = (max_spread - (t_rp[i] - t_rp[j])) / dy;
                if bound < lam {
                    lam = bound;
                }
            }
        }
    }
    lam.clamp(0.0, 1.0)
}

/// Forward mixer `[T, tau_x, tau_y, tau_z] = M @ [T1..T4]` (eq:mixer_forward).
#[inline]
pub fn thrusts_to_wrench(thrusts: [f32; 4], veh: &VehicleParams) -> (f32, Vec3) {
    let a = veh.a();
    let k = veh.kappa();
    let [t1, t2, t3, t4] = thrusts;
    let total_t = t1 + t2 + t3 + t4;
    let tau_x = a * (t1 + t2 - t3 - t4);
    let tau_y = a * (-t1 + t2 + t3 - t4);
    let tau_z = k * (-t1 + t2 - t3 + t4);
    (total_t, [tau_x, tau_y, tau_z])
}

/// Allocate desired wrench `(T, tau)` to four rotor speed commands (eq:mixer_inv, eq:cmd).
pub fn mix(thrust: f32, tau: Vec3, veh: &VehicleParams, desaturate: bool) -> MixerOutput {
    mix_with_fallback(thrust, tau, veh, desaturate, None)
}

/// Allocate desired wrench `(T, tau)` to four rotor speed commands, optionally holding
/// `fallback_omega` (marked `valid = false`) if the input wrench is non-finite.
pub fn mix_with_fallback(
    thrust: f32,
    tau: Vec3,
    veh: &VehicleParams,
    desaturate: bool,
    fallback_omega: Option<[f32; 4]>,
) -> MixerOutput {
    if !thrust.is_finite() || !tau[0].is_finite() || !tau[1].is_finite() || !tau[2].is_finite() {
        let t_min = veh.t_min_per_motor();
        let t_max = veh.t_max_per_motor();
        if let Some(fb) = fallback_omega {
            if fb.iter().all(|w| w.is_finite()) {
                let omega_cmd = [
                    fb[0].clamp(veh.omega_min, veh.omega_max),
                    fb[1].clamp(veh.omega_min, veh.omega_max),
                    fb[2].clamp(veh.omega_min, veh.omega_max),
                    fb[3].clamp(veh.omega_min, veh.omega_max),
                ];
                let thrusts = [
                    veh.k_t * omega_cmd[0] * omega_cmd[0],
                    veh.k_t * omega_cmd[1] * omega_cmd[1],
                    veh.k_t * omega_cmd[2] * omega_cmd[2],
                    veh.k_t * omega_cmd[3] * omega_cmd[3],
                ];
                let (thrust_achieved, tau_achieved) = thrusts_to_wrench(thrusts, veh);
                return MixerOutput {
                    omega_cmd,
                    thrusts,
                    thrust_achieved,
                    tau_achieved,
                    saturated: true,
                    valid: false,
                };
            }
        }
        let t_hover = (0.25_f32 * veh.hover_thrust()).clamp(t_min, t_max);
        let thrusts = [t_hover; 4];
        let w_hover = sqrtf(t_hover.max(0.0) / veh.k_t);
        let (thrust_achieved, tau_achieved) = thrusts_to_wrench(thrusts, veh);
        return MixerOutput {
            omega_cmd: [w_hover; 4],
            thrusts,
            thrust_achieved,
            tau_achieved,
            saturated: true,
            valid: false,
        };
    }
    let a = veh.a();
    let k = veh.kappa();
    let inv_4 = 0.25_f32;
    let inv_4a = 0.25_f32 / a;
    let inv_4k = 0.25_f32 / k;

    let c_coll = inv_4 * thrust;
    let c_rx = inv_4a * tau[0];
    let c_ry = inv_4a * tau[1];
    let c_rz = inv_4k * tau[2];

    // eq:mixer_inv
    let t_coll = [c_coll, c_coll, c_coll, c_coll];
    let t_rp = [c_rx - c_ry, c_rx + c_ry, -c_rx + c_ry, -c_rx - c_ry];
    let t_yaw = [-c_rz, c_rz, -c_rz, c_rz];
    let t_raw = [
        t_coll[0] + t_rp[0] + t_yaw[0],
        t_coll[1] + t_rp[1] + t_yaw[1],
        t_coll[2] + t_rp[2] + t_yaw[2],
        t_coll[3] + t_rp[3] + t_yaw[3],
    ];

    let t_min = veh.t_min_per_motor();
    let t_max = veh.t_max_per_motor();
    let max_spread = t_max - t_min;
    let lo_raw = min4(t_raw);
    let hi_raw = max4(t_raw);
    let feasible = (lo_raw >= t_min - TOL) && (hi_raw <= t_max + TOL);

    let (thrusts, saturated) = if feasible {
        (clip4(t_raw, t_min, t_max), false)
    } else if !desaturate {
        (clip4(t_raw, t_min, t_max), true)
    } else {
        let spread_raw = hi_raw - lo_raw;
        let out = if spread_raw <= max_spread + TOL {
            shift_into_bounds(t_raw, t_min, t_max)
        } else {
            let spread_rp = max4(t_rp) - min4(t_rp);
            if spread_rp <= max_spread + TOL {
                let lam_z = max_yaw_scale(t_rp, t_yaw, max_spread);
                let combined = [
                    t_coll[0] + t_rp[0] + lam_z * t_yaw[0],
                    t_coll[1] + t_rp[1] + lam_z * t_yaw[1],
                    t_coll[2] + t_rp[2] + lam_z * t_yaw[2],
                    t_coll[3] + t_rp[3] + lam_z * t_yaw[3],
                ];
                shift_into_bounds(combined, t_min, t_max)
            } else {
                let lam_rp = max_spread / spread_rp;
                let scaled = [
                    t_rp[0] * lam_rp,
                    t_rp[1] * lam_rp,
                    t_rp[2] * lam_rp,
                    t_rp[3] * lam_rp,
                ];
                let mid = 0.5 * (t_min + t_max);
                let t_mid = 0.5 * (max4(scaled) + min4(scaled));
                let delta = mid - t_mid;
                clip4(
                    [
                        scaled[0] + delta,
                        scaled[1] + delta,
                        scaled[2] + delta,
                        scaled[3] + delta,
                    ],
                    t_min,
                    t_max,
                )
            }
        };
        (out, true)
    };

    let inv_kt = 1.0 / veh.k_t;
    let omega_cmd = [
        sqrtf(thrusts[0].max(0.0) * inv_kt),
        sqrtf(thrusts[1].max(0.0) * inv_kt),
        sqrtf(thrusts[2].max(0.0) * inv_kt),
        sqrtf(thrusts[3].max(0.0) * inv_kt),
    ];
    let (thrust_achieved, tau_achieved) = thrusts_to_wrench(thrusts, veh);
    MixerOutput {
        omega_cmd,
        thrusts,
        thrust_achieved,
        tau_achieved,
        saturated,
        valid: true,
    }
}
