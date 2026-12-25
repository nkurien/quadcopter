"""Six-degree-of-freedom rigid-body quadcopter dynamics.

This is the sole module containing the nonlinear 6-DOF plant model (ch03_dynamics.tex).
Controllers never import or inspect this module; they operate strictly on estimates.

References:
- Translational dynamics: ch03_dynamics.tex (eq:trans, eq:thrustdir)
- Euler's rotation equation: ch03_dynamics.tex (eq:euler, eq:euler_comp)
- Complete 13-state model: ch03_dynamics.tex (eq:fullmodel)
- Conserved torque-free quantities: ch03_dynamics.tex (sec:conserved)
- RK4 and quaternion exponential propagation: ch11_simulation.tex (eq:rk4, eq:qexp)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from quadpoc.attitude import quat_dot, quat_exp, quat_mul, quat_normalize, quat_to_R
from quadpoc.params import Params, VehicleParams

_E3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
IntegrationMethod = Literal["rk4", "rk4_qexp"]


def rk4_step(
    rhs: Callable[[np.ndarray], np.ndarray],
    state: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Advance ODE state by dt using classical fourth-order Runge-Kutta (eq:rk4)."""
    k1 = rhs(state)
    k2 = rhs(state + 0.5 * dt * k1)
    k3 = rhs(state + 0.5 * dt * k2)
    k4 = rhs(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _vehicle(params: Params | VehicleParams) -> VehicleParams:
    return params.vehicle if isinstance(params, Params) else params


@dataclass(frozen=True)
class RigidBodyState:
    """13-element rigid-body state (p, v in world frame; q body->world; omega in body frame)."""

    p: np.ndarray
    v: np.ndarray
    q: np.ndarray
    omega: np.ndarray

    @classmethod
    def hover(
        cls,
        p: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
        q: np.ndarray | tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    ) -> RigidBodyState:
        """Create a zero-velocity, zero-rate state at position p and attitude q."""
        return cls(
            p=np.asarray(p, dtype=np.float64).copy(),
            v=np.zeros(3, dtype=np.float64),
            q=quat_normalize(np.asarray(q, dtype=np.float64)),
            omega=np.zeros(3, dtype=np.float64),
        )

    def to_array(self) -> np.ndarray:
        """Pack into a flat 13-element float64 array [p(3), v(3), q(4), omega(3)]."""
        return np.concatenate((self.p, self.v, self.q, self.omega)).astype(np.float64, copy=False)

    @classmethod
    def from_array(cls, x: np.ndarray, *, renormalize: bool = True) -> RigidBodyState:
        """Unpack a 13-element state vector into a RigidBodyState."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (13,):
            raise ValueError(f"Expected 13-element state vector, got shape {arr.shape}")
        q = quat_normalize(arr[6:10]) if renormalize else arr[6:10].copy()
        return cls(
            p=arr[0:3].copy(),
            v=arr[3:6].copy(),
            q=q,
            omega=arr[10:13].copy(),
        )


def f(
    x: RigidBodyState | np.ndarray,
    T: float,
    tau: np.ndarray,
    params: Params | VehicleParams,
    *,
    f_ext: np.ndarray | None = None,
) -> np.ndarray:
    """Compute state time derivative x_dot = f(x, T, tau, params) (eq:fullmodel).

    Args:
        x: RigidBodyState or flat 13-vector [p(3), v(3), q(4), omega(3)].
        T: Total thrust along body +z axis (N).
        tau: Body-frame torque vector [tau_x, tau_y, tau_z] (N*m).
        params: Params or VehicleParams.
        f_ext: Optional external world-frame disturbance force (N), e.g., wind gust (S4).
    """
    veh = _vehicle(params)
    arr = x.to_array() if isinstance(x, RigidBodyState) else np.asarray(x, dtype=np.float64)
    v = arr[3:6]
    q = arr[6:10]
    omega = arr[10:13]
    tau_arr = np.asarray(tau, dtype=np.float64)

    # Normalize q when forming R so intermediate RK4 stages remain strictly on SO(3)
    R = quat_to_R(quat_normalize(q))
    thrust_world = float(T) * R[:, 2]
    drag_world = -veh.drag_coeff * v
    v_dot = -veh.gravity * _E3 + (thrust_world + drag_world) / veh.mass
    if f_ext is not None:
        v_dot = v_dot + np.asarray(f_ext, dtype=np.float64) / veh.mass

    q_dot = quat_dot(q, omega)

    inertia = np.array(veh.inertia, dtype=np.float64)
    j_omega = inertia * omega
    omega_dot = (tau_arr - np.cross(omega, j_omega)) / inertia

    return np.concatenate((v, v_dot, q_dot, omega_dot))


def step_rigid_body(
    state: RigidBodyState,
    T: float,
    tau: np.ndarray,
    dt: float,
    params: Params | VehicleParams,
    *,
    method: IntegrationMethod = "rk4",
    f_ext: np.ndarray | None = None,
) -> RigidBodyState:
    """Advance rigid-body state by dt with constant thrust T and body torque tau.

    Methods (ch11_simulation.tex):
    - "rk4": Fourth-order Runge-Kutta on all 13 states (eq:rk4) with quaternion renormalisation.
    - "rk4_qexp": RK4 on (p, v, omega) with midpoint exact quaternion exponential (eq:qexp).
    """
    if method == "rk4":
        x_next = rk4_step(lambda x: f(x, T, tau, params, f_ext=f_ext), state.to_array(), dt)
        return RigidBodyState.from_array(x_next, renormalize=True)

    if method == "rk4_qexp":
        x0 = state.to_array()
        k1 = f(x0, T, tau, params, f_ext=f_ext)
        k2 = f(x0 + 0.5 * dt * k1, T, tau, params, f_ext=f_ext)
        k3 = f(x0 + 0.5 * dt * k2, T, tau, params, f_ext=f_ext)
        k4 = f(x0 + dt * k3, T, tau, params, f_ext=f_ext)
        x_rk4 = x0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # Midpoint body rate for second-order-accurate exact SO(3) increment (eq:qexp)
        omega_mid = 0.5 * (state.omega + x_rk4[10:13])
        q_next = quat_normalize(quat_mul(state.q, quat_exp(omega_mid * dt)))
        return RigidBodyState(
            p=x_rk4[0:3].copy(),
            v=x_rk4[3:6].copy(),
            q=q_next,
            omega=x_rk4[10:13].copy(),
        )

    raise ValueError(f"Unsupported integration method: {method}")


def rotational_energy(omega: np.ndarray, params: Params | VehicleParams) -> float:
    """Rotational kinetic energy E_r = 0.5 * omega^T @ J @ omega (sec:conserved)."""
    inertia = np.array(_vehicle(params).inertia, dtype=np.float64)
    w = np.asarray(omega, dtype=np.float64)
    return 0.5 * float(np.dot(w, inertia * w))


def angular_momentum_body(omega: np.ndarray, params: Params | VehicleParams) -> np.ndarray:
    """Body-frame angular momentum L_B = J @ omega (sec:conserved)."""
    inertia = np.array(_vehicle(params).inertia, dtype=np.float64)
    return inertia * np.asarray(omega, dtype=np.float64)
