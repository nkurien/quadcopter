//! Pure-`core` single-precision (`f32`) elementary math routines for `#![no_std]` targets.
//!
//! Avoids external `libm` dependencies while delivering full `f32` accuracy (`< 1e-6`)
//! using range reduction + minimax/Taylor polynomials and Newton-Raphson `sqrtf`.

use core::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// Absolute value.
#[inline]
pub fn fabsf(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

/// Exact `f32` square root via IEEE-754 bit-level initial guess + 4 Newton-Raphson steps.
/// Propagates `NaN` and normalizes subnormal inputs for full `f32` precision.
#[inline]
pub fn sqrtf(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    // Scale subnormals into normal range (2^24) so exponent halving is accurate
    let (xn, post_scale) = if x < f32::MIN_POSITIVE {
        (x * 16_777_216.0_f32, 1.0_f32 / 4096.0_f32)
    } else {
        (x, 1.0_f32)
    };
    let bits = xn.to_bits();
    let guess_bits = (bits >> 1) + (127_u32 << 22);
    let mut y = f32::from_bits(guess_bits);
    y = 0.5 * (y + xn / y);
    y = 0.5 * (y + xn / y);
    y = 0.5 * (y + xn / y);
    y = 0.5 * (y + xn / y);
    y * post_scale
}

/// Euclidean hypotenuse `sqrt(x^2 + y^2)`.
#[inline]
pub fn hypotf(x: f32, y: f32) -> f32 {
    let ax = fabsf(x);
    let ay = fabsf(y);
    let (hi, lo) = if ax >= ay { (ax, ay) } else { (ay, ax) };
    if hi == 0.0 {
        return 0.0;
    }
    let r = lo / hi;
    hi * sqrtf(1.0 + r * r)
}

/// Reduce angle `x` to quadrant `q in 0..4` and residual `r in [-pi/4, pi/4]`.
#[inline]
fn reduce_trig(x: f32) -> (i32, f32) {
    // Wrap to [-pi, pi] first for numerical precision on multi-turn angles
    let k_turns = if x >= 0.0 {
        ((x + PI) / TAU) as i32
    } else {
        ((x - PI) / TAU) as i32
    };
    let wrapped = x - (k_turns as f32) * TAU;
    let q = if wrapped >= 0.0 {
        ((wrapped + FRAC_PI_4) / FRAC_PI_2) as i32
    } else {
        ((wrapped - FRAC_PI_4) / FRAC_PI_2) as i32
    };
    let r = wrapped - (q as f32) * FRAC_PI_2;
    (q & 3, r)
}

/// Sine polynomial on `[-pi/4, pi/4]` (max error `< 1e-7`).
#[inline]
fn sin_poly(r: f32) -> f32 {
    let r2 = r * r;
    r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 / 362_880.0))))
}

/// Cosine polynomial on `[-pi/4, pi/4]` (max error `< 1e-7`).
#[inline]
fn cos_poly(r: f32) -> f32 {
    let r2 = r * r;
    1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0 + r2 / 40_320.0)))
}

/// Simultaneous `(sin(x), cos(x))` accurate to `< 2e-7`.
#[inline]
pub fn sincosf(x: f32) -> (f32, f32) {
    if !x.is_finite() {
        return (f32::NAN, f32::NAN);
    }
    let (q, r) = reduce_trig(x);
    let s = sin_poly(r);
    let c = cos_poly(r);
    match q {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// Sine `sin(x)` in radians.
#[inline]
pub fn sinf(x: f32) -> f32 {
    sincosf(x).0
}

/// Cosine `cos(x)` in radians.
#[inline]
pub fn cosf(x: f32) -> f32 {
    sincosf(x).1
}

/// Tangent `tan(x)` in radians.
#[inline]
pub fn tanf(x: f32) -> f32 {
    let (s, c) = sincosf(x);
    s / c
}

/// Arctangent `atan(x)` in `[-pi/2, pi/2]` via double range reduction (`|u| <= tan(pi/8)`).
#[inline]
pub fn atanf(x: f32) -> f32 {
    const TAN_PI_8: f32 = 0.414_213_57; // sqrt(2) - 1
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = fabsf(x);
    let (offset, u) = if ax > 2.414_213_5 {
        // |x| > tan(3*pi/8): atan(x) = pi/2 - atan(1/x)
        (FRAC_PI_2, -1.0 / ax)
    } else if ax > TAN_PI_8 {
        // tan(pi/8) < |x| <= tan(3*pi/8): atan(x) = pi/4 + atan((x - 1) / (x + 1))
        (FRAC_PI_4, (ax - 1.0) / (ax + 1.0))
    } else {
        (0.0, ax)
    };
    let u2 = u * u;
    let poly = u
        * (1.0
            + u2 * (-1.0 / 3.0
                + u2 * (1.0 / 5.0
                    + u2 * (-1.0 / 7.0 + u2 * (1.0 / 9.0 + u2 * (-1.0 / 11.0 + u2 / 13.0))))));
    sign * (offset + poly)
}

/// Four-quadrant arctangent `atan2(y, x)` in `[-pi, pi]`.
#[inline]
pub fn atan2f(y: f32, x: f32) -> f32 {
    if y.is_nan() || x.is_nan() {
        return f32::NAN;
    }
    if x > 0.0 {
        atanf(y / x)
    } else if x < 0.0 {
        if y >= 0.0 {
            atanf(y / x) + PI
        } else {
            atanf(y / x) - PI
        }
    } else if y > 0.0 {
        FRAC_PI_2
    } else if y < 0.0 {
        -FRAC_PI_2
    } else {
        0.0
    }
}

/// Arcsine `asin(x)` in `[-pi/2, pi/2]` with input clamped to `[-1, 1]`.
#[inline]
pub fn asinf(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let xc = x.clamp(-1.0, 1.0);
    atan2f(xc, sqrtf(1.0 - xc * xc))
}

/// Wrap angle in radians to `[-pi, pi]`.
#[inline]
pub fn wrap_angle(angle: f32) -> f32 {
    let (s, c) = sincosf(angle);
    atan2f(s, c)
}
