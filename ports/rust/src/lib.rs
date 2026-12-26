//! Embedded `#![no_std]` single-precision (`f32`) flight-controller core.
//!
//! Direct port of the Python reference specification (`docs/quadcopter_theory_poc_design.pdf`):
//! fixed-size arrays, zero dynamic allocation, zero recursion, bounded execution time per tick.
//!
//! # Firmware Loop Pattern (Hold-Last-Valid & Supervisor Faults)
//!
//! Callers should retain the last valid motor command and pass it to
//! [`mixer::mix_with_fallback`] so a transient non-finite wrench holds the previous
//! valid command (marked `valid == false`) rather than cutting motors or snapping to hover.
//! The core never cuts motors on its own; an outer supervisor inspects `fault_latched`
//! and `position_lost` to trigger failsafes.
//!
//! ```
//! use quadpoc_core::controller::CascadedController;
//! use quadpoc_core::estimator::{MahonyEstimator, SensorMeasurement};
//! use quadpoc_core::mixer::mix_with_fallback;
//! use quadpoc_core::params::DEFAULT_PARAMS;
//! use quadpoc_core::pid::AntiWindupMode;
//!
//! let p = DEFAULT_PARAMS;
//! let mut est = MahonyEstimator::new(p, true);
//! let mut ctrl = CascadedController::new(p, AntiWindupMode::Backcalc);
//! let mut last_valid_omega: Option<[f32; 4]> = None;
//!
//! let meas = SensorMeasurement {
//!     t: 0.0,
//!     gyro: [0.0; 3],
//!     accel: [0.0, 0.0, p.vehicle.gravity],
//!     yaw: Some(0.0),
//!     pos: Some([0.0, 0.0, 1.0]),
//!     vel: None,
//! };
//! let state = est.update(&meas, p.rates.dt_imu);
//! if est.position_lost {
//!     // Position fix timed out: drop out of position hold, level attitude, and descend gently.
//!     ctrl.q_ref = [1.0, 0.0, 0.0, 0.0];
//!     ctrl.t_cmd = 0.9 * p.vehicle.hover_thrust();
//! } else {
//!     ctrl.update_position(&state, [0.0, 0.0, 1.0], 0.0, p.rates.dt_position);
//! }
//! ctrl.update_attitude(&state, p.rates.dt_attitude);
//! let tau = ctrl.update_rate(&state, p.rates.dt_imu);
//! let out = mix_with_fallback(ctrl.t_cmd, tau, &p.vehicle, true, last_valid_omega);
//! if out.valid {
//!     last_valid_omega = Some(out.omega_cmd);
//! }
//! ctrl.notify_saturation(out.saturated, Some(out.tau_achieved));
//! assert!(out.valid && !est.fault_latched && !est.position_lost && !ctrl.fault_latched());
//! ```

#![no_std]
#![forbid(unsafe_code)]
#![deny(clippy::all)]

pub mod attitude;
pub mod controller;
pub mod estimator;
pub mod math;
pub mod mixer;
pub mod params;
pub mod pid;
