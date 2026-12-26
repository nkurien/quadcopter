"""Control allocation (inverse mixer) with torque-preserving desaturation.

References:
- Orthogonal inverse mixer M^-1 = M^T D^-1: ch05_allocation.tex (eq:Minv, eq:mixer_inv)
- Thrust-to-speed conversion: ch05_allocation.tex (eq:cmd)
- Authority limits and shift-then-scale-yaw-first desaturation:
  ch05_allocation.tex (sec:saturation, eq:authority)

Pure function of (T, tau, params) with no internal state so it ports directly to C++/Rust.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from quadpoc.motor import mixing_matrix
from quadpoc.params import Params, VehicleParams

_TOL = 1e-12


def _vehicle(params: Params | VehicleParams) -> VehicleParams:
    return params.vehicle if isinstance(params, Params) else params


@dataclass(frozen=True)
class MixerOutput:
    """Output of control allocation."""

    omega_cmd: np.ndarray
    thrusts: np.ndarray
    thrust_achieved: float
    tau_achieved: np.ndarray
    saturated: bool
    valid: bool = True


def inverse_mixing_matrix(params: Params | VehicleParams) -> np.ndarray:
    """Return closed-form inverse M^-1 = M^T @ diag(4, 4a^2, 4a^2, 4*kappa^2)^-1 (eq:Minv)."""
    veh = _vehicle(params)
    m_fwd = mixing_matrix(veh)
    a = veh.a
    kappa = veh.kappa
    d_inv = np.diag(
        [1.0 / 4.0, 1.0 / (4.0 * a * a), 1.0 / (4.0 * a * a), 1.0 / (4.0 * kappa * kappa)]
    )
    return m_fwd.T @ d_inv


def _shift_into_bounds(thrusts: np.ndarray, t_min: float, t_max: float) -> np.ndarray:
    """Shift collective thrust to place thrusts within [t_min, t_max] while preserving torque."""
    t_out = thrusts.copy()
    hi = float(np.max(t_out))
    if hi > t_max:
        t_out -= hi - t_max
    lo = float(np.min(t_out))
    if lo < t_min:
        t_out += t_min - lo
    return np.clip(t_out, t_min, t_max)


def _max_yaw_scale(t_rp: np.ndarray, t_yaw: np.ndarray, max_spread: float) -> float:
    """Return largest lambda_z in [0, 1] such that spread(t_rp + lambda_z * t_yaw) <= max_spread."""
    lam = 1.0
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            dy = float(t_yaw[i] - t_yaw[j])
            if dy > _TOL:
                bound = (max_spread - float(t_rp[i] - t_rp[j])) / dy
                if bound < lam:
                    lam = bound
    return max(0.0, min(1.0, lam))


def mix(
    T: float,
    tau: np.ndarray,
    params: Params | VehicleParams,
    *,
    desaturate: bool = True,
    last_valid: MixerOutput | None = None,
) -> MixerOutput:
    """Allocate desired wrench (T, tau) to four rotor speed commands (eq:mixer_inv, eq:cmd).

    When ``desaturate=True`` and raw thrusts exceed [T_min, T_max] (sec:saturation):
    1. If the thrust spread fits within T_max - T_min, shift collective thrust to preserve
       all three torque components exactly.
    2. Otherwise, sacrifice yaw torque first (scaling tau_z by the largest feasible factor
       in [0, 1]) while keeping roll and pitch intact, then shift collective thrust.
    3. If roll and pitch alone exceed T_max - T_min, drop yaw to zero, uniformly scale
       roll and pitch to fit T_max - T_min, and center collective thrust.
    """
    veh = _vehicle(params)
    tau_arr = np.asarray(tau, dtype=np.float64)
    if not (math.isfinite(float(T)) and bool(np.all(np.isfinite(tau_arr)))):
        if (
            last_valid is not None
            and bool(np.all(np.isfinite(last_valid.omega_cmd)))
            and bool(np.all(np.isfinite(last_valid.thrusts)))
            and math.isfinite(float(last_valid.thrust_achieved))
            and bool(np.all(np.isfinite(last_valid.tau_achieved)))
        ):
            return MixerOutput(
                omega_cmd=last_valid.omega_cmd.copy(),
                thrusts=last_valid.thrusts.copy(),
                thrust_achieved=float(last_valid.thrust_achieved),
                tau_achieved=last_valid.tau_achieved.copy(),
                saturated=True,
                valid=False,
            )
        t_hover = veh.hover_thrust_per_motor
        thrusts = np.clip(
            np.full(4, t_hover, dtype=np.float64),
            veh.k_t * (veh.omega_min**2),
            veh.t_max_per_motor,
        )
        omega_cmd = np.sqrt(np.maximum(thrusts, 0.0) / veh.k_t)
        achieved = mixing_matrix(veh) @ thrusts
        return MixerOutput(
            omega_cmd=omega_cmd,
            thrusts=thrusts,
            thrust_achieved=float(achieved[0]),
            tau_achieved=achieved[1:4].copy(),
            saturated=True,
            valid=False,
        )
    wrench_des = np.array(
        [float(T), float(tau_arr[0]), float(tau_arr[1]), float(tau_arr[2])], dtype=np.float64
    )

    m_fwd = mixing_matrix(veh)
    m_inv = inverse_mixing_matrix(veh)
    t_min = veh.k_t * (veh.omega_min**2)
    t_max = veh.t_max_per_motor
    max_spread = t_max - t_min

    t_raw = m_inv @ wrench_des
    lo_raw = float(np.min(t_raw))
    hi_raw = float(np.max(t_raw))
    feasible = (lo_raw >= t_min - _TOL) and (hi_raw <= t_max + _TOL)

    if feasible:
        thrusts = np.clip(t_raw, t_min, t_max)
        saturated = False
    elif not desaturate:
        thrusts = np.clip(t_raw, t_min, t_max)
        saturated = True
    else:
        saturated = True
        spread_raw = hi_raw - lo_raw
        if spread_raw <= max_spread + _TOL:
            # Collective shift alone preserves (tau_x, tau_y, tau_z) exactly
            thrusts = _shift_into_bounds(t_raw, t_min, t_max)
        else:
            t_coll = m_inv[:, 0] * float(T)
            t_rp = m_inv[:, 1] * float(tau_arr[0]) + m_inv[:, 2] * float(tau_arr[1])
            t_yaw = m_inv[:, 3] * float(tau_arr[2])
            spread_rp = float(np.max(t_rp) - np.min(t_rp))

            if spread_rp <= max_spread + _TOL:
                lam_z = _max_yaw_scale(t_rp, t_yaw, max_spread)
                thrusts = _shift_into_bounds(t_coll + t_rp + lam_z * t_yaw, t_min, t_max)
            else:
                # Even with zero yaw, roll+pitch exceeds range: drop yaw, scale roll/pitch uniformly
                lam_rp = max_spread / spread_rp
                t_scaled = t_rp * lam_rp
                # Center within [t_min, t_max]
                mid = 0.5 * (t_min + t_max)
                t_mid = 0.5 * (float(np.max(t_scaled)) + float(np.min(t_scaled)))
                thrusts = np.clip(t_scaled + (mid - t_mid), t_min, t_max)

    omega_cmd = np.sqrt(np.maximum(thrusts, 0.0) / veh.k_t)
    achieved = m_fwd @ thrusts
    return MixerOutput(
        omega_cmd=omega_cmd,
        thrusts=thrusts,
        thrust_achieved=float(achieved[0]),
        tau_achieved=achieved[1:4].copy(),
        saturated=saturated,
    )
