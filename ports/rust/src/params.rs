//! Vehicle, controller, rate, and estimator constants from `configs/vehicle.yaml`.
//!
//! Do not hand-edit constants here; regenerate via `python -m quadpoc.golden` so the
//! Rust firmware core stays locked to the simulator configuration (ch12_validation.tex).

#![allow(clippy::approx_constant)]

/// Rigid-body and rotor constants (tab:vehicle, eq:kTkQ, eq:motorlag).
#[derive(Debug, Clone, Copy)]
pub struct VehicleParams {
    pub gravity: f32,
    pub mass: f32,
    pub arm_length: f32,
    pub inertia: [f32; 3],
    pub k_t: f32,
    pub k_q: f32,
    pub tau_m: f32,
    pub omega_min: f32,
    pub omega_max: f32,
}

impl VehicleParams {
    /// Axis offset `a = ell / sqrt(2)` (eq:layout).
    #[inline]
    pub fn a(&self) -> f32 {
        self.arm_length * core::f32::consts::FRAC_1_SQRT_2
    }

    /// Drag-torque to thrust ratio `kappa = k_q / k_t` (eq:kTkQ).
    #[inline]
    pub fn kappa(&self) -> f32 {
        self.k_q / self.k_t
    }

    /// Total hover thrust `m * g` (N).
    #[inline]
    pub fn hover_thrust(&self) -> f32 {
        self.mass * self.gravity
    }

    /// Maximum thrust per motor `k_t * omega_max^2` (N).
    #[inline]
    pub fn t_max_per_motor(&self) -> f32 {
        self.k_t * self.omega_max * self.omega_max
    }

    /// Minimum thrust per motor `k_t * omega_min^2` (N).
    #[inline]
    pub fn t_min_per_motor(&self) -> f32 {
        self.k_t * self.omega_min * self.omega_min
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RateGains {
    pub kp: [f32; 3],
    pub ki: [f32; 3],
    pub kd: [f32; 3],
    pub d_cutoff_hz: f32,
    pub kb: [f32; 3],
}

#[derive(Debug, Clone, Copy)]
pub struct AttitudeGains {
    pub kp: [f32; 3],
}

#[derive(Debug, Clone, Copy)]
pub struct VelocityGains {
    pub kp: [f32; 3],
    pub ki: [f32; 3],
    pub kb: [f32; 3],
}

#[derive(Debug, Clone, Copy)]
pub struct PositionGains {
    pub kp: [f32; 3],
    pub max_tilt_rad: f32,
    pub min_specific_force_g: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct GainsParams {
    pub rate: RateGains,
    pub attitude: AttitudeGains,
    pub velocity: VelocityGains,
    pub position: PositionGains,
}

#[derive(Debug, Clone, Copy)]
pub struct RatesParams {
    pub dt: f32,
    pub dt_imu: f32,
    pub dt_attitude: f32,
    pub dt_position: f32,
    pub latency_s: f32,
    pub max_fault_hold_s: f32,
    pub max_position_fault_hold_s: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct EstimatorParams {
    pub mahony_kp: f32,
    pub mahony_ki: f32,
    pub mahony_yaw_kp: f32,
    pub mahony_accel_gate: f32,
    pub pos_kf_accel_std: f32,
    pub pos_aiding_jerk_std: f32,
    pub pos_aiding_timeout_s: f32,
    pub pos_aiding_decay_tau_s: f32,
    pub pos_noise_std: f32,
    pub vel_noise_std: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Params {
    pub vehicle: VehicleParams,
    pub gains: GainsParams,
    pub rates: RatesParams,
    pub estimator: EstimatorParams,
}

/// Default parameters exported directly from `configs/vehicle.yaml`.
pub const DEFAULT_PARAMS: Params = Params {
    vehicle: VehicleParams {
        gravity: 9.81_f32,
        mass: 0.5_f32,
        arm_length: 0.125_f32,
        inertia: [0.003_f32, 0.003_f32, 0.0055_f32],
        k_t: 3e-07_f32,
        k_q: 4.8e-09_f32,
        tau_m: 0.02_f32,
        omega_min: 0.0_f32,
        omega_max: 3000.0_f32,
    },
    gains: GainsParams {
        rate: RateGains {
            kp: [0.08_f32, 0.08_f32, 0.148_f32],
            ki: [0.2_f32, 0.2_f32, 0.0_f32],
            kd: [0.0_f32, 0.0_f32, 0.0_f32],
            d_cutoff_hz: 80.0_f32,
            kb: [20.0_f32, 20.0_f32, 20.0_f32],
        },
        attitude: AttitudeGains {
            kp: [8.0_f32, 8.0_f32, 3.0_f32],
        },
        velocity: VelocityGains {
            kp: [2.0_f32, 2.0_f32, 4.0_f32],
            ki: [0.5_f32, 0.5_f32, 2.0_f32],
            kb: [2.0_f32, 2.0_f32, 4.0_f32],
        },
        position: PositionGains {
            kp: [0.5_f32, 0.5_f32, 1.0_f32],
            max_tilt_rad: 0.5235988_f32,
            min_specific_force_g: 0.1_f32,
        },
    },
    rates: RatesParams {
        dt: 0.0005_f32,
        dt_imu: 0.001_f32,
        dt_attitude: 0.002_f32,
        dt_position: 0.01_f32,
        latency_s: 0.003_f32,
        max_fault_hold_s: 0.005_f32,
        max_position_fault_hold_s: 0.05_f32,
    },
    estimator: EstimatorParams {
        mahony_kp: 2.0_f32,
        mahony_ki: 1.0_f32,
        mahony_yaw_kp: 2.0_f32,
        mahony_accel_gate: 0.25_f32,
        pos_kf_accel_std: 0.5_f32,
        pos_aiding_jerk_std: 1.5_f32,
        pos_aiding_timeout_s: 0.05_f32,
        pos_aiding_decay_tau_s: 0.2_f32,
        pos_noise_std: 0.01_f32,
        vel_noise_std: 0.02_f32,
    },
};
