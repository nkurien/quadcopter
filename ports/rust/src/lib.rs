//! Embedded `#![no_std]` single-precision (`f32`) flight-controller core.
//!
//! Direct port of the Python reference specification (`docs/quadcopter_theory_poc_design.pdf`):
//! fixed-size arrays, zero dynamic allocation, zero recursion, bounded execution time per tick.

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
