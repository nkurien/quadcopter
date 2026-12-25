"""Rotor thrust/torque model, X-frame mixing matrix, and first-order motor dynamics.

References:
- Quadratic thrust and drag-torque law: ch04_actuators.tex (eq:kTkQ)
- Reaction torque & spin handedness: ch04_actuators.tex (eq:reaction)
- X-configuration motor layout & forward mixer M: ch04_actuators.tex (eq:layout, eq:wrench, eq:mixer_forward)
- First-order motor lag & limits: ch04_actuators.tex (eq:motorlag)
"""

from __future__ import annotations

import math

import numpy as np

from quadpoc.params import Params, VehicleParams

# Spin directions d_i: +1 anticlockwise (M1, M3), -1 clockwise (M2, M4) (eq:layout)
SPIN_DIRECTIONS = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)


def _vehicle(params: Params | VehicleParams) -> VehicleParams:
    return params.vehicle if isinstance(params, Params) else params


def mixing_matrix(params: Params | VehicleParams) -> np.ndarray:
    """Return 4x4 forward mixing matrix M mapping [T1..T4] -> [T, tau_x, tau_y, tau_z] (eq:mixer_forward)."""
    veh = _vehicle(params)
    a = veh.a
    kappa = veh.kappa
    return np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [a, a, -a, -a],
            [-a, a, a, -a],
            [-kappa, kappa, -kappa, kappa],
        ],
        dtype=np.float64,
    )


def rotor_thrusts(omega: np.ndarray, params: Params | VehicleParams) -> np.ndarray:
    """Compute per-rotor thrusts T_i = k_T * omega_i^2 (eq:kTkQ)."""
    veh = _vehicle(params)
    w = np.asarray(omega, dtype=np.float64)
    return veh.k_t * (w * w)


def thrusts_to_wrench(
    thrusts: np.ndarray,
    params: Params | VehicleParams,
    *,
    omega_dot: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Map rotor thrusts [T1..T4] to total thrust T and body torque tau (eq:wrench, eq:mixer_forward).

    If ``omega_dot`` is provided and ``vehicle.rotor_inertia > 0``, adds the
    rotor angular-acceleration reaction torque -sum(d_i * J_r * omega_dot_i) to tau_z.
    """
    veh = _vehicle(params)
    wrench = mixing_matrix(veh) @ np.asarray(thrusts, dtype=np.float64)
    T = float(wrench[0])
    tau = wrench[1:4].copy()
    if omega_dot is not None and veh.rotor_inertia > 0.0:
        tau[2] -= float(np.dot(SPIN_DIRECTIONS, veh.rotor_inertia * np.asarray(omega_dot, dtype=np.float64)))
    return T, tau


def motor_step(
    omega_cmd: np.ndarray,
    omega: np.ndarray,
    dt: float,
    params: Params | VehicleParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance four rotor speeds by dt under exact first-order lag (eq:motorlag).

    Clamps the command to [omega_min, omega_max] and applies:
        omega^+ = omega_cmd + (omega - omega_cmd) * exp(-dt / tau_m)

    Returns:
        (omega_next, omega_dot_avg) where omega_dot_avg = (omega_next - omega) / dt.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    veh = _vehicle(params)
    w = np.asarray(omega, dtype=np.float64)
    cmd = np.clip(np.asarray(omega_cmd, dtype=np.float64), veh.omega_min, veh.omega_max)

    if veh.tau_m > 0.0:
        decay = math.exp(-dt / veh.tau_m)
        w_next = cmd + (w - cmd) * decay
    else:
        w_next = cmd.copy()

    w_dot_avg = (w_next - w) / dt
    return w_next, w_dot_avg


class MotorBank:
    """Four-rotor actuator bank holding rotor speed state (ch04_actuators.tex)."""

    def __init__(
        self,
        params: Params | VehicleParams,
        *,
        omega0: np.ndarray | float | None = None,
        include_rotor_inertia: bool = False,
    ) -> None:
        self.vehicle = _vehicle(params)
        self.include_rotor_inertia = include_rotor_inertia
        self.omega = self._init_omega(omega0)

    def _init_omega(self, omega0: np.ndarray | float | None) -> np.ndarray:
        if omega0 is None:
            return np.full(4, self.vehicle.omega_hover, dtype=np.float64)
        if np.ndim(omega0) == 0:
            return np.full(4, float(omega0), dtype=np.float64)
        arr = np.asarray(omega0, dtype=np.float64).copy()
        if arr.shape != (4,):
            raise ValueError(f"Expected 4 rotor speeds, got shape {arr.shape}")
        return arr

    def reset(self, omega0: np.ndarray | float | None = None) -> None:
        self.omega = self._init_omega(omega0)

    def wrench(self) -> tuple[float, np.ndarray]:
        """Current static thrust and torque (T, tau) from current rotor speeds."""
        return thrusts_to_wrench(rotor_thrusts(self.omega, self.vehicle), self.vehicle)

    def step(self, omega_cmd: np.ndarray, dt: float) -> tuple[float, np.ndarray]:
        """Advance rotor speeds by dt and return resulting (T, tau)."""
        self.omega, w_dot = motor_step(omega_cmd, self.omega, dt, self.vehicle)
        thrusts = rotor_thrusts(self.omega, self.vehicle)
        return thrusts_to_wrench(
            thrusts,
            self.vehicle,
            omega_dot=w_dot if self.include_rotor_inertia else None,
        )
