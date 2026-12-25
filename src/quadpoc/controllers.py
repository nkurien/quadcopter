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

from quadpoc.attitude import quat_conj, quat_mul, quat_normalize
from quadpoc.estimator import StateEstimate
from quadpoc.params import GainsParams, Params

AntiWindupMode = Literal["backcalc", "clamp", "none"]


@dataclass
class PIDState:
    """Explicit mutable state for a single PID channel."""

    integral: float = 0.0
    d_filtered: float = 0.0
    prev_meas: float | None = None
    last_error: float = 0.0
    last_u_raw: float = 0.0
    last_dt: float = 0.0
    last_integral_delta: float = 0.0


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
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")

        cfg = self.config
        st = self.state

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

        if u_applied is not None and cfg.anti_windup == "backcalc":
            st.integral += cfg.kb * (u_applied - st.last_u_raw) * st.last_dt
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
        self.gains = gains
        self.attitude_pids = [
            PID(PIDConfig(kp=gains.attitude.kp[i], anti_windup="none")) for i in range(3)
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
                )
            )
            for i in range(3)
        ]
        self.omega_ref = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        """Reset all loop integrators, D filters, and held references."""
        for pid in self.attitude_pids:
            pid.reset()
        for pid in self.rate_pids:
            pid.reset()
        self.omega_ref = np.zeros(3, dtype=np.float64)

    def update_attitude(
        self,
        est: StateEstimate,
        q_ref: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Compute body-rate setpoint omega_ref from quaternion attitude error (eq:attq)."""
        att_err = quaternion_attitude_error(est.q, q_ref)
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
        target = self.omega_ref if omega_ref is None else np.asarray(omega_ref, dtype=np.float64)
        return np.array(
            [self.rate_pids[i].step(float(target[i]), float(est.omega[i]), dt).u for i in range(3)],
            dtype=np.float64,
        )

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
