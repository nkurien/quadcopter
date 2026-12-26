"""State estimation interfaces and attitude/position estimators.

Design rule (CLAUDE.md, ch11_simulation.tex):
The controller sees only ``StateEstimate`` and references, never the true
``RigidBodyState``. ``PerfectEstimator`` is a named, deliberate exception
used to isolate controller behavior before adding sensor noise and bias.

References:
- Accelerometer tilt angle: ch06_estimation.tex (eq:accangle)
- Complementary filter & steady-state bias offset: ch06_estimation.tex (eq:cfdiscrete, eq:cfbias)
- Mahony nonlinear observer on SO(3): ch06_estimation.tex (eq:mahony)
- Linear Kalman filter & two-state angle+bias filter: ch06_estimation.tex (eq:kfpred, eq:kfupd)
- Position/velocity Kalman filter: ch06_estimation.tex
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np

from quadpoc.attitude import (
    euler_to_quat,
    quat_exp,
    quat_mul,
    quat_normalize,
    quat_to_euler,
    quat_to_R,
)
from quadpoc.dynamics import RigidBodyState
from quadpoc.params import Params
from quadpoc.sensors import SensorMeasurement

_E3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def accel_tilt_angles(accel: np.ndarray) -> tuple[float, float]:
    """Compute roll (phi) and pitch (theta) from specific force (eq:accangle)."""
    fx, fy, fz = float(accel[0]), float(accel[1]), float(accel[2])
    phi = math.atan2(fy, fz)
    theta = math.atan2(-fx, math.hypot(fy, fz))
    return phi, theta


@dataclass(frozen=True)
class StateEstimate:
    """Estimated 6-DOF vehicle state passed to controllers (all SI)."""

    p: np.ndarray
    v: np.ndarray
    q: np.ndarray
    omega: np.ndarray


class Estimator(Protocol):
    """Common interface shared by Perfect, Complementary, Mahony, and Kalman estimators."""

    def reset(self, initial_state: RigidBodyState | None = None) -> None: ...

    def update(self, meas: object, dt: float) -> StateEstimate: ...


class PerfectEstimator:
    """Deliberate truth pass-through estimator for controller debugging (ch06_estimation.tex)."""

    def __init__(self) -> None:
        self._estimate: StateEstimate | None = None

    def reset(self, initial_state: RigidBodyState | None = None) -> None:
        if initial_state is None:
            self._estimate = None
        else:
            self._estimate = self._from_true_state(initial_state)

    @staticmethod
    def _from_true_state(state: RigidBodyState) -> StateEstimate:
        return StateEstimate(
            p=state.p.copy(),
            v=state.v.copy(),
            q=quat_normalize(state.q.copy()),
            omega=state.omega.copy(),
        )

    def update(self, meas: RigidBodyState, dt: float) -> StateEstimate:
        """Return an exact copy of the true state as a StateEstimate."""
        _ = dt
        self._estimate = self._from_true_state(meas)
        return self._estimate


class ComplementaryFilter1D:
    """Single-axis discrete complementary filter (eq:cfdiscrete, eq:cfbias)."""

    def __init__(self, tau: float, *, angle0: float = 0.0) -> None:
        if tau <= 0.0:
            raise ValueError(f"tau must be positive, got {tau}")
        self.tau = float(tau)
        self.angle = float(angle0)

    def reset(self, angle0: float = 0.0) -> None:
        self.angle = float(angle0)

    def update(self, gyro_rate: float, accel_angle: float, dt: float) -> float:
        """Fuse gyro rate and accelerometer angle over step dt (eq:cfdiscrete)."""
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        alpha = self.tau / (self.tau + dt)
        self.angle = alpha * (self.angle + gyro_rate * dt) + (1.0 - alpha) * accel_angle
        return self.angle


class KalmanAttitudeFilter1D:
    """Two-state linear Kalman filter estimating (angle, gyro_bias) (eq:kfpred, eq:kfupd)."""

    def __init__(
        self,
        *,
        sigma_gyro: float,
        sigma_bias_walk: float,
        sigma_accel_angle: float,
        angle0: float = 0.0,
        bias0: float = 0.0,
        p0_angle: float = 1.0,
        p0_bias: float = 1.0,
    ) -> None:
        self.sigma_gyro = float(sigma_gyro)
        self.sigma_bias_walk = float(sigma_bias_walk)
        self.r_meas = float(sigma_accel_angle) ** 2
        self._p0 = np.diag([float(p0_angle), float(p0_bias)])
        self.x = np.array([float(angle0), float(bias0)], dtype=np.float64)
        self.P = self._p0.copy()

    @property
    def angle(self) -> float:
        return float(self.x[0])

    @property
    def bias(self) -> float:
        return float(self.x[1])

    def reset(self, angle0: float = 0.0, bias0: float = 0.0) -> None:
        self.x = np.array([float(angle0), float(bias0)], dtype=np.float64)
        self.P = self._p0.copy()

    def update(
        self,
        gyro_rate: float,
        accel_angle: float,
        dt: float,
        *,
        r_meas: float | None = None,
    ) -> tuple[float, float]:
        """Predict with gyro input and update with accel tilt angle (eq:kfpred, eq:kfupd)."""
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        F = np.array([[1.0, -dt], [0.0, 1.0]], dtype=np.float64)
        B = np.array([dt, 0.0], dtype=np.float64)
        Q = np.diag([(self.sigma_gyro**2) * dt, (self.sigma_bias_walk**2) * dt])

        # Predict (eq:kfpred)
        x_pred = F @ self.x + B * float(gyro_rate)
        P_pred = F @ self.P @ F.T + Q

        # Update with H = [1, 0] (eq:kfupd)
        innov = float(accel_angle) - float(x_pred[0])
        r_val = self.r_meas if r_meas is None else float(r_meas)
        s_val = float(P_pred[0, 0]) + r_val
        if not math.isfinite(s_val) or s_val <= 1e-12:
            self.x = x_pred
            self.P = P_pred
            return self.angle, self.bias
        K = P_pred[:, 0] / s_val
        self.x = x_pred + K * innov
        eye_kh = np.eye(2, dtype=np.float64) - np.outer(K, np.array([1.0, 0.0]))
        self.P = eye_kh @ P_pred
        return self.angle, self.bias


class PositionVelocityKF:
    """Three-axis decoupled linear Kalman filter on (p, v) driven by world-frame accel."""

    def __init__(
        self,
        *,
        accel_std: float,
        pos_std: float,
        vel_std: float,
    ) -> None:
        self.accel_var = float(accel_std) ** 2
        self.r_pos = float(pos_std) ** 2
        self.r_vel = float(vel_std) ** 2
        self.p = np.zeros(3, dtype=np.float64)
        self.v = np.zeros(3, dtype=np.float64)
        self.P = np.repeat(np.diag([0.1, 0.1])[None, :, :], 3, axis=0)

    def reset(
        self,
        p0: np.ndarray | None = None,
        v0: np.ndarray | None = None,
    ) -> None:
        self.p = (
            np.zeros(3, dtype=np.float64) if p0 is None else np.asarray(p0, dtype=np.float64).copy()
        )
        self.v = (
            np.zeros(3, dtype=np.float64) if v0 is None else np.asarray(v0, dtype=np.float64).copy()
        )
        self.P = np.repeat(np.diag([0.1, 0.1])[None, :, :], 3, axis=0)

    def predict(self, a_world: np.ndarray, dt: float) -> None:
        """Propagate (p, v) using estimated world-frame linear acceleration (eq:kfpred)."""
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        g_vec = np.array([0.5 * dt * dt, dt], dtype=np.float64)
        Q = self.accel_var * np.outer(g_vec, g_vec)
        a = np.asarray(a_world, dtype=np.float64)

        self.p = self.p + self.v * dt + 0.5 * a * (dt * dt)
        self.v = self.v + a * dt
        for i in range(3):
            self.P[i] = F @ self.P[i] @ F.T + Q

    def update_position(self, pos_meas: np.ndarray) -> None:
        """Fuse world-frame position measurement H = [1, 0] (eq:kfupd)."""
        z = np.asarray(pos_meas, dtype=np.float64)
        for i in range(3):
            P_i = self.P[i]
            s_val = float(P_i[0, 0]) + self.r_pos
            if not math.isfinite(s_val) or s_val <= 1e-12:
                continue
            k0 = float(P_i[0, 0]) / s_val
            k1 = float(P_i[1, 0]) / s_val
            innov = float(z[i]) - float(self.p[i])
            self.p[i] += k0 * innov
            self.v[i] += k1 * innov
            eye_kh = np.array([[1.0 - k0, 0.0], [-k1, 1.0]], dtype=np.float64)
            self.P[i] = eye_kh @ P_i

    def update_velocity(self, vel_meas: np.ndarray) -> None:
        """Fuse world-frame velocity measurement H = [0, 1] (eq:kfupd)."""
        z = np.asarray(vel_meas, dtype=np.float64)
        for i in range(3):
            P_i = self.P[i]
            s_val = float(P_i[1, 1]) + self.r_vel
            if not math.isfinite(s_val) or s_val <= 1e-12:
                continue
            k0 = float(P_i[0, 1]) / s_val
            k1 = float(P_i[1, 1]) / s_val
            innov = float(z[i]) - float(self.v[i])
            self.p[i] += k0 * innov
            self.v[i] += k1 * innov
            eye_kh = np.array([[1.0, -k0], [0.0, 1.0 - k1]], dtype=np.float64)
            self.P[i] = eye_kh @ P_i


class KinematicAccelTracker:
    """Three-axis kinematic (p, v, a) Kalman tracker from external position measurements.

    Estimates world-frame manoeuvre acceleration independently of attitude so
    drag-free quadcopter attitude estimators can separate thrust-induced
    acceleration from gravity (ch06_estimation.tex, ch12_validation.tex).
    """

    def __init__(
        self,
        *,
        pos_std: float,
        jerk_std: float,
        timeout_s: float = 0.05,
        decay_tau_s: float = 0.20,
    ) -> None:
        self.r_pos = float(pos_std) ** 2
        self.jerk_var = float(jerk_std) ** 2
        self.timeout_s = float(timeout_s)
        self.decay_tau_s = float(decay_tau_s)
        self.x = np.zeros((3, 3), dtype=np.float64)
        self.P = np.repeat(np.diag([0.01, 0.1, 1.0])[None, :, :], 3, axis=0)
        self._last_t: float | None = None
        self._time_since_update: float = 0.0
        self._has_sample: bool = False
        self.position_lost: bool = False

    @property
    def accel(self) -> np.ndarray:
        """Current world-frame manoeuvre acceleration estimate (m/s^2)."""
        return self.x[:, 2].copy()

    def reset(self, p0: np.ndarray | None = None, v0: np.ndarray | None = None) -> None:
        self.x = np.zeros((3, 3), dtype=np.float64)
        if p0 is not None:
            self.x[:, 0] = np.asarray(p0, dtype=np.float64)
        if v0 is not None:
            self.x[:, 1] = np.asarray(v0, dtype=np.float64)
        self.P = np.repeat(np.diag([0.01, 0.1, 1.0])[None, :, :], 3, axis=0)
        self._last_t = None
        self._time_since_update = 0.0
        self._has_sample = False
        self.position_lost = False

    def decay(self, dt: float) -> None:
        """Decay stale acceleration estimate toward zero during position dropout."""
        if dt <= 0.0:
            return
        self._time_since_update += float(dt)
        if self._time_since_update > self.timeout_s:
            self.position_lost = True
            if self._has_sample:
                if self.decay_tau_s > 0.0:
                    scale = 1.0 / (1.0 + float(dt) / self.decay_tau_s)
                    self.x[:, 2] *= scale
                else:
                    self.x[:, 2] = 0.0

    def update(self, pos_meas: np.ndarray, t: float, default_dt: float) -> np.ndarray:
        """Update kinematic state with a new world-frame position sample."""
        z = np.asarray(pos_meas, dtype=np.float64)
        if self._has_sample and self._time_since_update > self.timeout_s:
            # Re-anchor tracker after dropout so a large elapsed dt does not spike accel
            self.x[:, 0] = z
            self.x[:, 2] = 0.0
            self.P = np.repeat(np.diag([0.01, 0.1, 1.0])[None, :, :], 3, axis=0)
            self._last_t = float(t)
            self._time_since_update = 0.0
            self.position_lost = False
            return self.accel

        if not self._has_sample:
            dt = 0.0
        elif self._last_t is not None and t > self._last_t:
            dt = t - self._last_t
        else:
            dt = default_dt
        self._last_t = float(t)
        self._time_since_update = 0.0
        self._has_sample = True
        self.position_lost = False
        F = np.array(
            [
                [1.0, dt, 0.5 * dt * dt],
                [0.0, 1.0, dt],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        Q = (
            np.zeros((3, 3), dtype=np.float64)
            if dt == 0.0
            else np.diag([1e-6, 1e-4, self.jerk_var * dt])
        )

        for i in range(3):
            xp = F @ self.x[i]
            Pp = F @ self.P[i] @ F.T + Q
            s_val = float(Pp[0, 0]) + self.r_pos
            if not math.isfinite(s_val) or s_val <= 1e-12:
                self.x[i] = xp
                self.P[i] = Pp
                continue
            K = Pp[:, 0] / s_val
            self.x[i] = xp + K * (float(z[i]) - float(xp[0]))
            eye_kh = np.eye(3, dtype=np.float64) - np.outer(K, np.array([1.0, 0.0, 0.0]))
            self.P[i] = eye_kh @ Pp
        return self.accel


def _imu_is_finite(meas: SensorMeasurement) -> bool:
    return (
        math.isfinite(meas.t)
        and bool(np.all(np.isfinite(meas.gyro)))
        and bool(np.all(np.isfinite(meas.accel)))
    )


def _sanitize_aux_measurements(
    meas: SensorMeasurement,
) -> tuple[float | None, np.ndarray | None, np.ndarray | None, int]:
    """Treat non-finite optional aiding sensors (yaw, pos, vel) as missing and count faults."""
    aux_faults = 0
    yaw_val = meas.yaw
    if yaw_val is not None and not math.isfinite(yaw_val):
        yaw_val = None
        aux_faults += 1
    pos_val = meas.pos
    if pos_val is not None and not bool(np.all(np.isfinite(pos_val))):
        pos_val = None
        aux_faults += 1
    vel_val = meas.vel
    if vel_val is not None and not bool(np.all(np.isfinite(vel_val))):
        vel_val = None
        aux_faults += 1
    return yaw_val, pos_val, vel_val, aux_faults


class ComplementaryEstimator:
    """3-D complementary attitude estimator + translational KF (ch06_estimation.tex)."""

    def __init__(self, params: Params, *, tau: float | None = None) -> None:
        self.params = params
        t_const = params.estimator.complementary_tau if tau is None else float(tau)
        self.roll_filter = ComplementaryFilter1D(t_const)
        self.pitch_filter = ComplementaryFilter1D(t_const)
        self.yaw = 0.0
        self.pos_kf = PositionVelocityKF(
            accel_std=params.estimator.pos_kf_accel_std,
            pos_std=params.sensors.pos_noise_std,
            vel_std=params.sensors.vel_noise_std,
        )
        self.max_fault_hold_s = params.rates.max_fault_hold_s
        self.fault_hold_s = 0.0
        self.fault_active = False
        self.fault_latched = False
        self.fault_count = 0
        self.aux_fault_count = 0
        self._pos_age_s = 0.0
        self.position_lost = False
        self._last_est = StateEstimate(
            p=np.zeros(3, dtype=np.float64),
            v=np.zeros(3, dtype=np.float64),
            q=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            omega=np.zeros(3, dtype=np.float64),
        )

    def reset(self, initial_state: RigidBodyState | None = None) -> None:
        self.fault_hold_s = 0.0
        self.fault_active = False
        self.fault_latched = False
        self.fault_count = 0
        self.aux_fault_count = 0
        self._pos_age_s = 0.0
        self.position_lost = False
        if initial_state is None:
            self.roll_filter.reset(0.0)
            self.pitch_filter.reset(0.0)
            self.yaw = 0.0
            self.pos_kf.reset()
            self._last_est = StateEstimate(
                p=np.zeros(3, dtype=np.float64),
                v=np.zeros(3, dtype=np.float64),
                q=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                omega=np.zeros(3, dtype=np.float64),
            )
        else:
            phi, theta, psi = quat_to_euler(initial_state.q)
            self.roll_filter.reset(float(phi))
            self.pitch_filter.reset(float(theta))
            self.yaw = float(psi)
            self.pos_kf.reset(initial_state.p, initial_state.v)
            self._last_est = StateEstimate(
                p=initial_state.p.copy(),
                v=initial_state.v.copy(),
                q=quat_normalize(initial_state.q.copy()),
                omega=initial_state.omega.copy(),
            )

    def update(self, meas: SensorMeasurement, dt: float) -> StateEstimate:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        if not _imu_is_finite(meas):
            self.fault_count += 1
            self.fault_active = True
            self.fault_hold_s += dt
            if self.fault_hold_s > self.max_fault_hold_s:
                self.fault_latched = True
            return self._last_est
        self.fault_active = False
        self.fault_hold_s = 0.0
        yaw_meas, pos_meas, vel_meas, aux_faults = _sanitize_aux_measurements(meas)
        self.aux_fault_count += aux_faults

        phi_acc, theta_acc = accel_tilt_angles(meas.accel)
        phi = self.roll_filter.update(float(meas.gyro[0]), phi_acc, dt)
        theta = self.pitch_filter.update(float(meas.gyro[1]), theta_acc, dt)
        if yaw_meas is not None:
            self.yaw = float(yaw_meas)
        else:
            self.yaw = _wrap_angle(self.yaw + float(meas.gyro[2]) * dt)

        q_hat = euler_to_quat(phi, theta, self.yaw)
        a_world = quat_to_R(q_hat) @ meas.accel - self.params.vehicle.gravity * _E3
        self.pos_kf.predict(a_world, dt)
        if pos_meas is not None:
            self._pos_age_s = 0.0
            self.position_lost = False
            self.pos_kf.update_position(pos_meas)
        else:
            self._pos_age_s += dt
            if self._pos_age_s > self.params.estimator.pos_aiding_timeout_s:
                self.position_lost = True
        if vel_meas is not None:
            self.pos_kf.update_velocity(vel_meas)

        self._last_est = StateEstimate(
            p=self.pos_kf.p.copy(),
            v=self.pos_kf.v.copy(),
            q=q_hat,
            omega=meas.gyro.copy(),
        )
        return self._last_est


class MahonyEstimator:
    """Nonlinear Mahony observer on SO(3) with gyro-bias estimation (eq:mahony)."""

    def __init__(
        self,
        params: Params,
        *,
        kp: float | None = None,
        ki: float | None = None,
        yaw_kp: float | None = None,
        accel_gate: float | None = None,
        use_pos_aiding: bool = True,
    ) -> None:
        self.params = params
        ep = params.estimator
        self.kp = ep.mahony_kp if kp is None else float(kp)
        self.ki = ep.mahony_ki if ki is None else float(ki)
        self.yaw_kp = ep.mahony_yaw_kp if yaw_kp is None else float(yaw_kp)
        self.accel_gate = ep.mahony_accel_gate if accel_gate is None else float(accel_gate)
        self.use_pos_aiding = use_pos_aiding
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.bias = np.zeros(3, dtype=np.float64)
        self.accel_tracker = KinematicAccelTracker(
            pos_std=params.sensors.pos_noise_std,
            jerk_std=ep.pos_aiding_jerk_std,
            timeout_s=ep.pos_aiding_timeout_s,
            decay_tau_s=ep.pos_aiding_decay_tau_s,
        )
        self.pos_kf = PositionVelocityKF(
            accel_std=ep.pos_kf_accel_std,
            pos_std=params.sensors.pos_noise_std,
            vel_std=params.sensors.vel_noise_std,
        )
        self.max_fault_hold_s = params.rates.max_fault_hold_s
        self.fault_hold_s = 0.0
        self.fault_active = False
        self.fault_latched = False
        self.fault_count = 0
        self.aux_fault_count = 0
        self._pos_age_s = 0.0
        self.position_lost = False
        self._last_est = StateEstimate(
            p=np.zeros(3, dtype=np.float64),
            v=np.zeros(3, dtype=np.float64),
            q=self.q.copy(),
            omega=np.zeros(3, dtype=np.float64),
        )

    def reset(self, initial_state: RigidBodyState | None = None) -> None:
        self.bias = np.zeros(3, dtype=np.float64)
        self.fault_hold_s = 0.0
        self.fault_active = False
        self.fault_latched = False
        self.fault_count = 0
        self.aux_fault_count = 0
        self._pos_age_s = 0.0
        self.position_lost = False
        if initial_state is None:
            self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self.accel_tracker.reset()
            self.pos_kf.reset()
            self._last_est = StateEstimate(
                p=np.zeros(3, dtype=np.float64),
                v=np.zeros(3, dtype=np.float64),
                q=self.q.copy(),
                omega=np.zeros(3, dtype=np.float64),
            )
        else:
            self.q = quat_normalize(initial_state.q.copy())
            self.accel_tracker.reset(initial_state.p, initial_state.v)
            self.pos_kf.reset(initial_state.p, initial_state.v)
            self._last_est = StateEstimate(
                p=initial_state.p.copy(),
                v=initial_state.v.copy(),
                q=self.q.copy(),
                omega=initial_state.omega.copy(),
            )

    def update(self, meas: SensorMeasurement, dt: float) -> StateEstimate:
        """Advance Mahony attitude + bias estimate and translational KF (eq:mahony)."""
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        if not _imu_is_finite(meas):
            self.fault_count += 1
            self.fault_active = True
            self.fault_hold_s += dt
            if self.fault_hold_s > self.max_fault_hold_s:
                self.fault_latched = True
            return self._last_est
        self.fault_active = False
        self.fault_hold_s = 0.0
        yaw_meas, pos_meas, vel_meas, aux_faults = _sanitize_aux_measurements(meas)
        self.aux_fault_count += aux_faults

        g = self.params.vehicle.gravity
        R_hat = quat_to_R(self.q)

        if pos_meas is not None:
            self._pos_age_s = 0.0
            self.position_lost = False
            if self.use_pos_aiding:
                self.accel_tracker.update(pos_meas, meas.t, self.params.rates.dt_position)
        else:
            self._pos_age_s += dt
            if self._pos_age_s > self.params.estimator.pos_aiding_timeout_s:
                self.position_lost = True
            if self.use_pos_aiding:
                self.accel_tracker.decay(dt)
        a_ext = self.accel_tracker.accel if self.use_pos_aiding else np.zeros(3, dtype=np.float64)

        # Specific-force alignment e = v_m x v_hat; reduces to eq:mahony when a_ext == 0
        f_ref_world = a_ext + g * _E3
        f_ref_norm = float(np.linalg.norm(f_ref_world))
        f_norm = float(np.linalg.norm(meas.accel))
        err = np.zeros(3, dtype=np.float64)
        gain_scale = 0.0
        if f_norm > 1e-6 and f_ref_norm > 1e-6:
            rel_dev = abs(f_norm - f_ref_norm) / f_ref_norm
            if self.accel_gate <= 0.0 or rel_dev <= self.accel_gate:
                gain_scale = 1.0
            else:
                gain_scale = self.accel_gate / rel_dev
            v_m = meas.accel / f_norm
            v_hat = (R_hat.T @ f_ref_world) / f_ref_norm
            err = np.cross(v_m, v_hat)

        # Optional external yaw error projected into body frame (orthogonal to gravity error)
        yaw_err_body = np.zeros(3, dtype=np.float64)
        if yaw_meas is not None and self.yaw_kp > 0.0:
            psi_hat = float(quat_to_euler(self.q)[2])
            yaw_err = _wrap_angle(float(yaw_meas) - psi_hat)
            yaw_err_body = R_hat.T @ np.array([0.0, 0.0, yaw_err], dtype=np.float64)

        # Bias integration and exact quaternion exponential step (eq:mahony, eq:qexp)
        err_for_bias = gain_scale * err + (yaw_err_body if yaw_meas is not None else 0.0)
        self.bias = self.bias - self.ki * err_for_bias * dt
        omega_hat = meas.gyro - self.bias
        omega_corr = omega_hat + (self.kp * gain_scale) * err + self.yaw_kp * yaw_err_body
        self.q = quat_normalize(quat_mul(self.q, quat_exp(omega_corr * dt)))

        a_world = quat_to_R(self.q) @ meas.accel - g * _E3
        self.pos_kf.predict(a_world, dt)
        if pos_meas is not None:
            self.pos_kf.update_position(pos_meas)
        if vel_meas is not None:
            self.pos_kf.update_velocity(vel_meas)

        self._last_est = StateEstimate(
            p=self.pos_kf.p.copy(),
            v=self.pos_kf.v.copy(),
            q=self.q.copy(),
            omega=omega_hat,
        )
        return self._last_est


class ComplementaryKFEstimator:
    """Two-state (angle, gyro bias) Kalman filter per tilt axis + translational KF."""

    def __init__(
        self,
        params: Params,
        *,
        sigma_accel_angle: float | None = None,
        use_pos_aiding: bool = True,
    ) -> None:
        self.params = params
        sp = params.sensors
        ep = params.estimator
        self.use_pos_aiding = use_pos_aiding
        self._fixed_sigma_accel: float | None = (
            None if sigma_accel_angle is None else float(sigma_accel_angle)
        )
        self._accel_angle_density = ep.kf_accel_angle_density
        sig_acc_init = (
            self._accel_angle_density / math.sqrt(params.rates.dt_imu)
            if self._fixed_sigma_accel is None
            else self._fixed_sigma_accel
        )
        # Keep non-zero floor for Q so KF stays responsive even when noise is zeroed in unit tests
        sig_g = max(sp.gyro_noise_density, 1e-4)
        sig_b = max(sp.gyro_bias_walk, 1e-4)
        self.roll_kf = KalmanAttitudeFilter1D(
            sigma_gyro=sig_g,
            sigma_bias_walk=sig_b,
            sigma_accel_angle=sig_acc_init,
            p0_angle=ep.kf_p0_angle,
            p0_bias=ep.kf_p0_bias,
        )
        self.pitch_kf = KalmanAttitudeFilter1D(
            sigma_gyro=sig_g,
            sigma_bias_walk=sig_b,
            sigma_accel_angle=sig_acc_init,
            p0_angle=ep.kf_p0_angle,
            p0_bias=ep.kf_p0_bias,
        )
        self.yaw = 0.0
        self.accel_tracker = KinematicAccelTracker(
            pos_std=sp.pos_noise_std,
            jerk_std=ep.pos_aiding_jerk_std,
            timeout_s=ep.pos_aiding_timeout_s,
            decay_tau_s=ep.pos_aiding_decay_tau_s,
        )
        self.pos_kf = PositionVelocityKF(
            accel_std=ep.pos_kf_accel_std,
            pos_std=sp.pos_noise_std,
            vel_std=sp.vel_noise_std,
        )
        self.max_fault_hold_s = params.rates.max_fault_hold_s
        self.fault_hold_s = 0.0
        self.fault_active = False
        self.fault_latched = False
        self.fault_count = 0
        self.aux_fault_count = 0
        self._pos_age_s = 0.0
        self.position_lost = False
        self._last_est = StateEstimate(
            p=np.zeros(3, dtype=np.float64),
            v=np.zeros(3, dtype=np.float64),
            q=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            omega=np.zeros(3, dtype=np.float64),
        )

    @property
    def bias(self) -> np.ndarray:
        """Estimated body gyro bias [b_x, b_y, 0] (rad/s)."""
        return np.array([self.roll_kf.bias, self.pitch_kf.bias, 0.0], dtype=np.float64)

    def reset(self, initial_state: RigidBodyState | None = None) -> None:
        self.fault_hold_s = 0.0
        self.fault_active = False
        self.fault_latched = False
        self.fault_count = 0
        self.aux_fault_count = 0
        self._pos_age_s = 0.0
        self.position_lost = False
        if initial_state is None:
            self.roll_kf.reset(0.0, 0.0)
            self.pitch_kf.reset(0.0, 0.0)
            self.yaw = 0.0
            self.accel_tracker.reset()
            self.pos_kf.reset()
            self._last_est = StateEstimate(
                p=np.zeros(3, dtype=np.float64),
                v=np.zeros(3, dtype=np.float64),
                q=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                omega=np.zeros(3, dtype=np.float64),
            )
        else:
            phi, theta, psi = quat_to_euler(initial_state.q)
            self.roll_kf.reset(float(phi), 0.0)
            self.pitch_kf.reset(float(theta), 0.0)
            self.yaw = float(psi)
            self.accel_tracker.reset(initial_state.p, initial_state.v)
            self.pos_kf.reset(initial_state.p, initial_state.v)
            self._last_est = StateEstimate(
                p=initial_state.p.copy(),
                v=initial_state.v.copy(),
                q=quat_normalize(initial_state.q.copy()),
                omega=initial_state.omega.copy(),
            )

    def update(self, meas: SensorMeasurement, dt: float) -> StateEstimate:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        if not _imu_is_finite(meas):
            self.fault_count += 1
            self.fault_active = True
            self.fault_hold_s += dt
            if self.fault_hold_s > self.max_fault_hold_s:
                self.fault_latched = True
            return self._last_est
        self.fault_active = False
        self.fault_hold_s = 0.0
        yaw_meas, pos_meas, vel_meas, aux_faults = _sanitize_aux_measurements(meas)
        self.aux_fault_count += aux_faults

        if pos_meas is not None:
            self._pos_age_s = 0.0
            self.position_lost = False
            if self.use_pos_aiding:
                self.accel_tracker.update(pos_meas, meas.t, self.params.rates.dt_position)
        else:
            self._pos_age_s += dt
            if self._pos_age_s > self.params.estimator.pos_aiding_timeout_s:
                self.position_lost = True
            if self.use_pos_aiding:
                self.accel_tracker.decay(dt)
        q_prev = euler_to_quat(self.roll_kf.angle, self.pitch_kf.angle, self.yaw)
        a_ext = self.accel_tracker.accel if self.use_pos_aiding else np.zeros(3, dtype=np.float64)
        f_grav = meas.accel - quat_to_R(q_prev).T @ a_ext
        phi_acc, theta_acc = accel_tilt_angles(f_grav)
        r_meas = (
            (self._accel_angle_density**2) / dt
            if self._fixed_sigma_accel is None
            else (self._fixed_sigma_accel**2)
        )
        phi, b_x = self.roll_kf.update(float(meas.gyro[0]), phi_acc, dt, r_meas=r_meas)
        theta, b_y = self.pitch_kf.update(float(meas.gyro[1]), theta_acc, dt, r_meas=r_meas)
        if yaw_meas is not None:
            self.yaw = float(yaw_meas)
        else:
            self.yaw = _wrap_angle(self.yaw + float(meas.gyro[2]) * dt)

        q_hat = euler_to_quat(phi, theta, self.yaw)
        omega_hat = np.array(
            [float(meas.gyro[0]) - b_x, float(meas.gyro[1]) - b_y, float(meas.gyro[2])],
            dtype=np.float64,
        )
        a_world = quat_to_R(q_hat) @ meas.accel - self.params.vehicle.gravity * _E3
        self.pos_kf.predict(a_world, dt)
        if pos_meas is not None:
            self.pos_kf.update_position(pos_meas)
        if vel_meas is not None:
            self.pos_kf.update_velocity(vel_meas)

        self._last_est = StateEstimate(
            p=self.pos_kf.p.copy(),
            v=self.pos_kf.v.copy(),
            q=q_hat,
            omega=omega_hat,
        )
        return self._last_est
