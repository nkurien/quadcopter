"""Reusable PID controller implementation.

Implements the discrete-time PID law from ch07_control.tex:
- Derivative on measurement (eq:pid_dom)
- Discrete backward-difference PID (eq:pid_disc)
- First-order D-term low-pass filter (eq:dfilter)
- Optional feedforward and setpoint weighting (ch07_control.tex)
- Back-calculation and clamping anti-windup (sec:windup, eq:backcalc)

Kept as pure arithmetic over an explicit state dataclass so the core
ports mechanically to C++ or Rust (ch12_validation.tex).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from quadpoc.attitude import R_to_quat, quat_conj, quat_mul, quat_normalize
from quadpoc.estimator import StateEstimate
from quadpoc.params import GainsParams, Params, VehicleParams

AntiWindupMode = Literal["backcalc", "clamp", "none"]


@dataclass
class PIDState:
    """Explicit mutable state for a single PID channel."""

    integral: float = 0.0
    d_filtered: float = 0.0
    prev_meas: float | None = None
    last_error: float = 0.0
    last_u_raw: float = 0.0
    last_u: float = 0.0
    last_dt: float = 0.0
    last_integral_delta: float = 0.0
    fault_hold_s: float = 0.0
    fault_active: bool = False
    fault_latched: bool = False
    fault_count: int = 0


@dataclass(frozen=True)
class PIDConfig:
    """Immutable gains and options for a single PID channel."""

    kp: float
    ki: float = 0.0
    kd: float = 0.0
    kf: float = 0.0
    beta: float = 1.0
    d_cutoff_hz: float | None = None
    u_min: float | None = None
    u_max: float | None = None
    kb: float = 0.0
    anti_windup: AntiWindupMode = "backcalc"
    max_fault_hold_s: float = 0.005


@dataclass(frozen=True)
class PIDOutput:
    """Per-step PID output and term breakdown (all SI)."""

    u: float
    u_raw: float
    p: float
    i: float
    d: float
    ff: float
    saturated: bool
    valid: bool = True


class PID:
    """Single-channel PID controller reused across all cascade loops.

    References:
        eq:pid, eq:pid_dom, eq:pid_disc, eq:dfilter, eq:backcalc.
    """

    def __init__(self, config: PIDConfig) -> None:
        if config.u_min is not None and config.u_max is not None and config.u_min > config.u_max:
            raise ValueError("u_min must be <= u_max")
        if config.anti_windup not in ("backcalc", "clamp", "none"):
            raise ValueError(f"Unsupported anti_windup mode: {config.anti_windup}")
        self.config = config
        self.state = PIDState()

    def reset(self) -> None:
        """Reset integrator and filter state."""
        self.state = PIDState()

    def step(
        self,
        ref: float,
        meas: float,
        dt: float,
        *,
        meas_dot: float | None = None,
        ref_dot: float = 0.0,
    ) -> PIDOutput:
        """Advance the PID controller by one tick of size dt (seconds).

        Args:
            ref: Reference setpoint.
            meas: Measured output (never ground truth outside Perfect estimator).
            dt: Control sample period in seconds (must be > 0).
            meas_dot: Optional direct measurement of dy/dt (e.g., gyro rate).
                If None, backward difference (y_k - y_{k-1}) / dt is used (eq:pid_disc).
            ref_dot: Optional reference derivative for feedforward (K_f * ref_dot).
        """
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")

        cfg = self.config
        st = self.state

        inputs_finite = (
            math.isfinite(ref)
            and math.isfinite(meas)
            and math.isfinite(ref_dot)
            and (meas_dot is None or math.isfinite(meas_dot))
        )
        if not inputs_finite:
            st.fault_count += 1
            st.fault_active = True
            st.fault_hold_s += dt
            if st.fault_hold_s > cfg.max_fault_hold_s:
                st.fault_latched = True
            return PIDOutput(
                u=st.last_u,
                u_raw=st.last_u,
                p=0.0,
                i=st.integral,
                d=st.d_filtered,
                ff=0.0,
                saturated=False,
                valid=False,
            )

        st.fault_active = False
        st.fault_hold_s = 0.0

        error = ref - meas
        p_term = cfg.kp * (cfg.beta * ref - meas)

        # Derivative on measurement (eq:pid_dom)
        if meas_dot is not None:
            rate = meas_dot
        elif st.prev_meas is not None:
            rate = (meas - st.prev_meas) / dt
        else:
            rate = 0.0
        d_raw = -cfg.kd * rate

        # First-order low-pass filter on D term (eq:dfilter)
        if cfg.d_cutoff_hz is not None and cfg.d_cutoff_hz > 0.0:
            tau_f = 1.0 / (2.0 * math.pi * cfg.d_cutoff_hz)
            alpha = dt / (dt + tau_f)
            d_term = st.d_filtered + alpha * (d_raw - st.d_filtered)
        else:
            d_term = d_raw

        ff_term = cfg.kf * ref_dot
        i_term = st.integral

        u_raw = p_term + i_term + d_term + ff_term
        u = u_raw
        if cfg.u_min is not None and u < cfg.u_min:
            u = cfg.u_min
        if cfg.u_max is not None and u > cfg.u_max:
            u = cfg.u_max
        saturated = u != u_raw

        # Advance integral state with selected anti-windup strategy (sec:windup).
        # A controller with ki == 0 has no integrator; never accumulate back-calc offset.
        if cfg.ki == 0.0:
            delta_i = 0.0
        elif cfg.anti_windup == "none":
            delta_i = cfg.ki * error * dt
        elif cfg.anti_windup == "clamp":
            pushing_further = saturated and (
                (error > 0.0 and u_raw > 0.0) or (error < 0.0 and u_raw < 0.0)
            )
            delta_i = 0.0 if pushing_further else cfg.ki * error * dt
        else:  # "backcalc" (eq:backcalc)
            delta_i = (cfg.ki * error + cfg.kb * (u - u_raw)) * dt

        st.integral += delta_i
        st.d_filtered = d_term
        st.prev_meas = meas
        st.last_error = error
        st.last_u_raw = u_raw
        st.last_u = u
        st.last_dt = dt
        st.last_integral_delta = delta_i

        return PIDOutput(
            u=u,
            u_raw=u_raw,
            p=p_term,
            i=i_term,
            d=d_term,
            ff=ff_term,
            saturated=saturated,
            valid=True,
        )

    def notify_saturation(
        self,
        saturated: bool,
        *,
        u_applied: float | None = None,
    ) -> None:
        """Apply external saturation feedback from a downstream mixer (sec:windup).

        When the mixer saturates the command produced by the most recent step:
        - If ``u_applied`` is given and mode is ``backcalc``, applies the
          back-calculation correction ``K_b * (u_applied - u_raw) * dt`` (eq:backcalc).
        - If ``u_applied`` is None (boolean flag only), unwinds any integration
          from the last tick that pushed further into saturation.
        """
        if not saturated:
            return
        cfg = self.config
        st = self.state
        if cfg.ki == 0.0 or cfg.anti_windup == "none" or st.last_dt <= 0.0:
            return

        if u_applied is not None:
            if not math.isfinite(u_applied):
                return
            if cfg.anti_windup == "backcalc":
                st.integral += cfg.kb * (u_applied - st.last_u) * st.last_dt
                st.last_u = u_applied
                return
            residual = st.last_u - u_applied
            pushing_further = (residual > 1e-9 and st.last_error > 0.0) or (
                residual < -1e-9 and st.last_error < 0.0
            )
            if pushing_further:
                st.integral -= st.last_integral_delta
                st.last_integral_delta = 0.0
            st.last_u = u_applied
            return

        pushing_further = (st.last_error > 0.0 and st.last_u_raw > 0.0) or (
            st.last_error < 0.0 and st.last_u_raw < 0.0
        )
        if pushing_further:
            st.integral -= st.last_integral_delta
            st.last_integral_delta = 0.0


def quaternion_attitude_error(q_est: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """Shortest-path body-frame attitude error 2 * sgn(w_e) * u_e (eq:attq).

    With q_e = q_est* (*) q_ref = (w_e, u_e) and sgn(0) := +1, returns the
    small-angle-equivalent body-axis rotation vector driving q_est toward q_ref.
    """
    q_e = quat_mul(quat_conj(quat_normalize(q_est)), quat_normalize(q_ref))
    sign = -1.0 if float(q_e[0]) < 0.0 else 1.0
    return 2.0 * sign * q_e[1:4]


@dataclass
class FaultTracker:
    """Independent per-loop bounded-hold fault timer and supervisor latch."""

    max_hold_s: float = 0.005
    hold_s: float = 0.0
    active: bool = False
    latched: bool = False
    count: int = 0

    def reset(self) -> None:
        self.hold_s = 0.0
        self.active = False
        self.latched = False
        self.count = 0

    def record_fault(self, dt: float, *, fallback_dt: float = 0.001) -> None:
        self.count += 1
        self.active = True
        self.hold_s += dt if (math.isfinite(dt) and dt > 0.0) else fallback_dt
        if self.hold_s > self.max_hold_s:
            self.latched = True

    def record_valid(self) -> None:
        self.active = False
        self.hold_s = 0.0


class AttitudeRateController:
    """Cascaded attitude (outer P) and angular-rate (inner PID) controller.

    Reuses the single ``PID`` class for every axis in both loops (CLAUDE.md).
    Sees only ``StateEstimate`` and attitude/rate references, never true state.

    References:
        eq:attq, eq:rateloop, eq:backcalc, tab:gains.
    """

    def __init__(
        self,
        params: Params | GainsParams,
        *,
        anti_windup: AntiWindupMode = "backcalc",
        enable_rate_integrator: bool = True,
        enable_rate_d: bool = True,
        enable_d_filter: bool = True,
    ) -> None:
        gains = params.gains if isinstance(params, Params) else params
        max_hold = params.rates.max_fault_hold_s if isinstance(params, Params) else 0.005
        self.gains = gains
        self.max_fault_hold_s = max_hold
        self.anti_windup: AntiWindupMode = anti_windup
        self.enable_rate_integrator = bool(enable_rate_integrator)
        self.enable_rate_d = bool(enable_rate_d)
        self.enable_d_filter = bool(enable_d_filter)
        self.attitude_pids = [
            PID(PIDConfig(kp=gains.attitude.kp[i], anti_windup="none", max_fault_hold_s=max_hold))
            for i in range(3)
        ]
        self.rate_pids = [
            PID(
                PIDConfig(
                    kp=gains.rate.kp[i],
                    ki=gains.rate.ki[i] if enable_rate_integrator else 0.0,
                    kd=gains.rate.kd[i] if enable_rate_d else 0.0,
                    d_cutoff_hz=(
                        gains.rate.d_cutoff_hz
                        if (enable_d_filter and enable_rate_d and gains.rate.kd[i] > 0.0)
                        else None
                    ),
                    kb=gains.rate.kb[i],
                    anti_windup=anti_windup,
                    max_fault_hold_s=max_hold,
                )
            )
            for i in range(3)
        ]
        self.omega_ref = np.zeros(3, dtype=np.float64)
        self.last_tau = np.zeros(3, dtype=np.float64)
        self.attitude_fault = FaultTracker(max_hold_s=max_hold)
        self.rate_fault = FaultTracker(max_hold_s=max_hold)

    @property
    def fault_active(self) -> bool:
        return self.attitude_fault.active or self.rate_fault.active

    @property
    def fault_latched(self) -> bool:
        return self.attitude_fault.latched or self.rate_fault.latched

    @property
    def fault_count(self) -> int:
        return self.attitude_fault.count + self.rate_fault.count

    def reset(self) -> None:
        """Reset all loop integrators, D filters, and held references."""
        for pid in self.attitude_pids:
            pid.reset()
        for pid in self.rate_pids:
            pid.reset()
        self.omega_ref = np.zeros(3, dtype=np.float64)
        self.last_tau = np.zeros(3, dtype=np.float64)
        self.attitude_fault.reset()
        self.rate_fault.reset()

    def update_attitude(
        self,
        est: StateEstimate,
        q_ref: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Compute body-rate setpoint omega_ref from quaternion attitude error (eq:attq)."""
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        q_ref_arr = np.asarray(q_ref, dtype=np.float64)
        if not (bool(np.all(np.isfinite(est.q))) and bool(np.all(np.isfinite(q_ref_arr)))):
            self.attitude_fault.record_fault(dt)
            return self.omega_ref.copy()
        self.attitude_fault.record_valid()
        att_err = quaternion_attitude_error(est.q, q_ref_arr)
        self.omega_ref = np.array(
            [self.attitude_pids[i].step(float(att_err[i]), 0.0, dt).u for i in range(3)],
            dtype=np.float64,
        )
        return self.omega_ref.copy()

    def update_rate(
        self,
        est: StateEstimate,
        dt: float,
        *,
        omega_ref: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute body torque command tau from rate error (eq:rateloop)."""
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        target = self.omega_ref if omega_ref is None else np.asarray(omega_ref, dtype=np.float64)
        if not (bool(np.all(np.isfinite(est.omega))) and bool(np.all(np.isfinite(target)))):
            self.rate_fault.record_fault(dt)
            return self.last_tau.copy()
        self.rate_fault.record_valid()
        self.last_tau = np.array(
            [self.rate_pids[i].step(float(target[i]), float(est.omega[i]), dt).u for i in range(3)],
            dtype=np.float64,
        )
        return self.last_tau.copy()

    def notify_saturation(
        self,
        saturated: bool,
        *,
        tau_applied: np.ndarray | None = None,
    ) -> None:
        """Feed mixer saturation back to the rate-loop integrators (eq:backcalc)."""
        if not saturated:
            return
        for i in range(3):
            u_app = None if tau_applied is None else float(tau_applied[i])
            self.rate_pids[i].notify_saturation(True, u_applied=u_app)


class SingleLoopPDController:
    """Direct single-loop attitude PD controller tau = Kp * e_q - Kd * omega (eq:KpKd, S8).

    Reuses the single ``PID`` class per axis with derivative on body rate.
    """

    def __init__(
        self,
        kp: tuple[float, float, float],
        kd: tuple[float, float, float],
    ) -> None:
        self.pids = [
            PID(PIDConfig(kp=float(kp[i]), ki=0.0, kd=float(kd[i]), anti_windup="none"))
            for i in range(3)
        ]

    def reset(self) -> None:
        for pid in self.pids:
            pid.reset()

    def update(self, est: StateEstimate, q_ref: np.ndarray, dt: float) -> np.ndarray:
        """Compute body torque command directly from attitude error and body rate."""
        att_err = quaternion_attitude_error(est.q, q_ref)
        return np.array(
            [
                self.pids[i].step(float(att_err[i]), 0.0, dt, meas_dot=float(est.omega[i])).u
                for i in range(3)
            ],
            dtype=np.float64,
        )


def thrust_vector_to_attitude(
    a_des: np.ndarray,
    yaw_des: float,
    params: Params | VehicleParams,
    *,
    max_tilt_rad: float | None = None,
    min_specific_force_g: float | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Convert desired world acceleration and yaw to (T, q_ref, R_des) (eq:Fdes, eq:Tzdes, eq:Rdes).

    Applies optional tilt clamping to the horizontal acceleration component so the
    thrust vector stays within ``max_tilt_rad`` of vertical and strictly upward.
    """
    veh = params.vehicle if isinstance(params, Params) else params
    a_vec = np.asarray(a_des, dtype=np.float64).copy()
    g = veh.gravity

    # Ensure positive upward specific force so z_B_des stays well-defined
    if min_specific_force_g is None:
        if not isinstance(params, Params):
            raise ValueError(
                "min_specific_force_g must be provided explicitly when passing VehicleParams"
            )
        floor_g = params.gains.position.min_specific_force_g
    else:
        floor_g = float(min_specific_force_g)
    if not math.isfinite(floor_g) or floor_g <= 0.0:
        raise ValueError(f"min_specific_force_g must be finite and > 0, got {floor_g}")
    if max_tilt_rad is not None and (
        not math.isfinite(max_tilt_rad) or max_tilt_rad < 0.0 or max_tilt_rad >= 0.5 * math.pi
    ):
        raise ValueError(f"max_tilt_rad must be in [0, pi/2), got {max_tilt_rad}")
    az_plus_g = max(float(a_vec[2]) + g, floor_g * g)
    ax, ay = float(a_vec[0]), float(a_vec[1])
    if max_tilt_rad is not None and max_tilt_rad > 0.0:
        max_horiz = az_plus_g * math.tan(max_tilt_rad)
        horiz = math.hypot(ax, ay)
        if horiz > max_horiz and horiz > 0.0:
            scale = max_horiz / horiz
            ax *= scale
            ay *= scale

    f_des = veh.mass * np.array([ax, ay, az_plus_g], dtype=np.float64)
    thrust_raw = float(np.linalg.norm(f_des))
    z_b = f_des / thrust_raw
    t_min_total = 4.0 * veh.k_t * (veh.omega_min**2)
    t_max_total = 4.0 * veh.t_max_per_motor
    thrust = min(max(thrust_raw, t_min_total), t_max_total)

    x_c = np.array([math.cos(yaw_des), math.sin(yaw_des), 0.0], dtype=np.float64)
    y_raw = np.cross(z_b, x_c)
    y_norm = float(np.linalg.norm(y_raw))
    if y_norm < 1e-9:
        # Degenerate case: thrust vector nearly parallel to heading; fall back to orthogonal axis
        y_raw = np.cross(z_b, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        y_norm = float(np.linalg.norm(y_raw))
    y_b = y_raw / y_norm
    x_b = np.cross(y_b, z_b)

    R_des = np.column_stack((x_b, y_b, z_b))
    q_ref = R_to_quat(R_des)
    return thrust, q_ref, R_des


class CascadedController:
    """Full 4-layer cascaded controller: position -> velocity -> attitude -> rate.

    Reuses the single ``PID`` class across every loop (CLAUDE.md, ch08_cascade.tex).
    Sees only ``StateEstimate`` and references, never true ``RigidBodyState``.

    References:
        eq:poscascade, eq:Fdes, eq:Tzdes, eq:Rdes, eq:attq, eq:rateloop, tab:gains.
    """

    def __init__(
        self,
        params: Params,
        *,
        anti_windup: AntiWindupMode = "backcalc",
        enable_rate_integrator: bool = True,
        enable_rate_d: bool = True,
        enable_d_filter: bool = True,
        max_tilt_rad: float | None = None,
    ) -> None:
        self.params = params
        gains = params.gains
        self.max_tilt_rad = (
            gains.position.max_tilt_rad if max_tilt_rad is None else float(max_tilt_rad)
        )
        pos_hold = params.rates.max_position_fault_hold_s
        self.position_pids = [
            PID(PIDConfig(kp=gains.position.kp[i], anti_windup="none", max_fault_hold_s=pos_hold))
            for i in range(3)
        ]
        self.velocity_pids = [
            PID(
                PIDConfig(
                    kp=gains.velocity.kp[i],
                    ki=gains.velocity.ki[i],
                    kb=gains.velocity.kb[i],
                    anti_windup=anti_windup,
                    max_fault_hold_s=pos_hold,
                )
            )
            for i in range(3)
        ]
        self.inner = AttitudeRateController(
            params,
            anti_windup=anti_windup,
            enable_rate_integrator=enable_rate_integrator,
            enable_rate_d=enable_rate_d,
            enable_d_filter=enable_d_filter,
        )
        self.position_fault = FaultTracker(max_hold_s=pos_hold)
        self.v_ref = np.zeros(3, dtype=np.float64)
        self.a_des = np.zeros(3, dtype=np.float64)
        self.t_cmd = params.vehicle.hover_thrust
        self.q_ref = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    @property
    def omega_ref(self) -> np.ndarray:
        return self.inner.omega_ref

    @property
    def fault_active(self) -> bool:
        return self.position_fault.active or self.inner.fault_active

    @property
    def fault_latched(self) -> bool:
        return self.position_fault.latched or self.inner.fault_latched

    @property
    def fault_count(self) -> int:
        return self.position_fault.count + self.inner.fault_count

    def reset(self) -> None:
        for pid in self.position_pids:
            pid.reset()
        for pid in self.velocity_pids:
            pid.reset()
        self.inner.reset()
        self.position_fault.reset()
        self.v_ref = np.zeros(3, dtype=np.float64)
        self.a_des = np.zeros(3, dtype=np.float64)
        self.t_cmd = self.params.vehicle.hover_thrust
        self.q_ref = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def update_position(
        self,
        est: StateEstimate,
        p_ref: np.ndarray,
        yaw_ref: float,
        dt: float,
        *,
        v_ff: np.ndarray | None = None,
        a_ff: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """Run position P and velocity PI loops and compute (T, q_ref) (eq:poscascade, eq:Rdes)."""
        p_t = np.asarray(p_ref, dtype=np.float64)
        v_feed = (
            np.zeros(3, dtype=np.float64) if v_ff is None else np.asarray(v_ff, dtype=np.float64)
        )
        a_feed = (
            np.zeros(3, dtype=np.float64) if a_ff is None else np.asarray(a_ff, dtype=np.float64)
        )
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        inputs_ok = (
            bool(np.all(np.isfinite(est.p)))
            and bool(np.all(np.isfinite(est.v)))
            and bool(np.all(np.isfinite(p_t)))
            and bool(np.all(np.isfinite(v_feed)))
            and bool(np.all(np.isfinite(a_feed)))
            and math.isfinite(float(yaw_ref))
        )
        if not inputs_ok:
            self.position_fault.record_fault(dt, fallback_dt=self.params.rates.dt_position)
            return self.t_cmd, self.q_ref.copy()
        self.position_fault.record_valid()

        self.v_ref = np.array(
            [
                self.position_pids[i].step(float(p_t[i]), float(est.p[i]), dt).u + float(v_feed[i])
                for i in range(3)
            ],
            dtype=np.float64,
        )
        a_pid = np.array(
            [
                self.velocity_pids[i].step(float(self.v_ref[i]), float(est.v[i]), dt).u
                for i in range(3)
            ],
            dtype=np.float64,
        )
        self.a_des = a_pid + a_feed
        self.t_cmd, self.q_ref, R_des = thrust_vector_to_attitude(
            self.a_des,
            float(yaw_ref),
            self.params,
            max_tilt_rad=self.max_tilt_rad,
            min_specific_force_g=self.params.gains.position.min_specific_force_g,
        )
        # Feed 3-D post-clamp (tilt + specific-force floor + thrust cap) acceleration back
        veh = self.params.vehicle
        a_achieved = (self.t_cmd / veh.mass) * R_des[:, 2] - np.array(
            [0.0, 0.0, veh.gravity], dtype=np.float64
        )
        a_pid_achieved = a_achieved - a_feed
        for i in range(3):
            if abs(float(a_pid_achieved[i] - a_pid[i])) > 1e-9:
                self.velocity_pids[i].notify_saturation(True, u_applied=float(a_pid_achieved[i]))
        return self.t_cmd, self.q_ref.copy()

    def update_attitude(
        self,
        est: StateEstimate,
        dt: float,
        *,
        q_ref: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run attitude P loop using held or overridden q_ref (eq:attq)."""
        target = self.q_ref if q_ref is None else np.asarray(q_ref, dtype=np.float64)
        return self.inner.update_attitude(est, target, dt)

    def update_rate(
        self,
        est: StateEstimate,
        dt: float,
        *,
        omega_ref: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run rate PID loop (eq:rateloop)."""
        return self.inner.update_rate(est, dt, omega_ref=omega_ref)

    def notify_saturation(
        self,
        saturated: bool,
        *,
        tau_applied: np.ndarray | None = None,
    ) -> None:
        """Propagate mixer saturation to inner rate-loop integrators."""
        self.inner.notify_saturation(saturated, tau_applied=tau_applied)
