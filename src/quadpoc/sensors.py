"""Simulated IMU (gyroscope, accelerometer) and external position/yaw sensors.

References:
- Gyroscope noise and bias random walk: ch06_estimation.tex (eq:gyro, eq:noisedisc)
- Accelerometer specific force: ch06_estimation.tex (eq:accel)
- Position sensor and fixed latency buffer: ch06_estimation.tex, ch11_simulation.tex
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from quadpoc.attitude import quat_to_euler, quat_to_R
from quadpoc.dynamics import RigidBodyState
from quadpoc.params import Params, ceil_ticks

_E3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)


@dataclass(frozen=True)
class SensorMeasurement:
    """One IMU + optional external heading/position/velocity measurement (all SI)."""

    t: float
    gyro: np.ndarray
    accel: np.ndarray
    yaw: float | None = None
    pos: np.ndarray | None = None
    vel: np.ndarray | None = None


class SensorSuite:
    """Seeded IMU + external position/heading sensor generator (ch06_estimation.tex)."""

    def __init__(
        self,
        params: Params,
        *,
        seed: int = 0,
        gyro_bias_init: np.ndarray | tuple[float, float, float] | None = None,
        accel_bias_init: np.ndarray | tuple[float, float, float] | None = None,
        sensor_latency_s: float = 0.0,
        include_yaw_ref: bool = True,
    ) -> None:
        self.params = params
        self.seed = int(seed)
        self.include_yaw_ref = include_yaw_ref
        self.sensor_latency_s = float(sensor_latency_s)
        if not math.isfinite(self.sensor_latency_s) or self.sensor_latency_s < 0.0:
            raise ValueError(
                f"sensor_latency_s must be finite and >= 0, got {self.sensor_latency_s}"
            )
        self._gyro_bias_init = (
            np.array(params.sensors.gyro_bias_init, dtype=np.float64)
            if gyro_bias_init is None
            else np.asarray(gyro_bias_init, dtype=np.float64).copy()
        )
        self._accel_bias_init = (
            np.array(params.sensors.accel_bias_init, dtype=np.float64)
            if accel_bias_init is None
            else np.asarray(accel_bias_init, dtype=np.float64).copy()
        )
        self.rng = np.random.default_rng(self.seed)
        self.gyro_bias = self._gyro_bias_init.copy()
        self.accel_bias = self._accel_bias_init.copy()
        self._delay_depth = ceil_ticks(self.sensor_latency_s, params.rates.dt_imu)
        self._delay_buf: deque[SensorMeasurement] = deque()

    @property
    def gyro_bias_init(self) -> np.ndarray:
        """Initial gyroscope bias vector (rad/s)."""
        return self._gyro_bias_init.copy()

    @property
    def accel_bias_init(self) -> np.ndarray:
        """Initial accelerometer bias vector (m/s^2)."""
        return self._accel_bias_init.copy()

    def reset(self, seed: int | None = None) -> None:
        """Reset RNG, biases, and any pending delay buffer."""
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.gyro_bias = self._gyro_bias_init.copy()
        self.accel_bias = self._accel_bias_init.copy()
        self._delay_buf.clear()

    def sample(
        self,
        state: RigidBodyState,
        v_dot: np.ndarray,
        dt: float,
        *,
        t: float = 0.0,
        include_pos: bool = False,
        include_vel: bool = False,
    ) -> SensorMeasurement:
        """Generate noisy, biased IMU and optional external measurements (eq:gyro, eq:accel).

        Args:
            state: True rigid-body state.
            v_dot: True world-frame linear acceleration dv/dt (from dynamics.f).
            dt: IMU sampling interval in seconds (used for discrete noise scaling eq:noisedisc).
            t: Current simulation timestamp (s).
            include_pos: Emit noisy external position measurement on this tick (100 Hz).
            include_vel: Emit noisy external velocity measurement on this tick.
        """
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        if self._delay_depth > 0 and not math.isclose(
            dt, self.params.rates.dt_imu, rel_tol=1e-6, abs_tol=1e-9
        ):
            raise ValueError(
                f"dt ({dt}) must match configured dt_imu ({self.params.rates.dt_imu}) "
                "when sensor_latency_s > 0"
            )
        sens = self.params.sensors
        g = self.params.vehicle.gravity

        inv_sqrt_dt = 1.0 / math.sqrt(dt)
        sqrt_dt = math.sqrt(dt)

        # Gyroscope: omega_m = omega + b_g + n_g; bias random walk (eq:gyro, eq:noisedisc)
        sigma_g_d = sens.gyro_noise_density * inv_sqrt_dt
        gyro_noise = self.rng.normal(0.0, sigma_g_d, size=3) if sigma_g_d > 0.0 else np.zeros(3)
        gyro_meas = state.omega + self.gyro_bias + gyro_noise
        if sens.gyro_bias_walk > 0.0:
            self.gyro_bias = self.gyro_bias + self.rng.normal(
                0.0, sens.gyro_bias_walk * sqrt_dt, size=3
            )

        # Accelerometer: specific force f_m = R^T (v_dot + g e_3) + b_a + n_a (eq:accel)
        R = quat_to_R(state.q)
        specific_force = R.T @ (np.asarray(v_dot, dtype=np.float64) + g * _E3)
        sigma_a_d = sens.accel_noise_density * inv_sqrt_dt
        accel_noise = self.rng.normal(0.0, sigma_a_d, size=3) if sigma_a_d > 0.0 else np.zeros(3)
        accel_meas = specific_force + self.accel_bias + accel_noise

        yaw_meas: float | None = None
        if self.include_yaw_ref:
            yaw_true = float(quat_to_euler(state.q)[2])
            yaw_noise = (
                float(self.rng.normal(0.0, sens.yaw_noise_std)) if sens.yaw_noise_std > 0.0 else 0.0
            )
            yaw_meas = yaw_true + yaw_noise
        pos_meas: np.ndarray | None = None
        if include_pos:
            pos_noise = (
                self.rng.normal(0.0, sens.pos_noise_std, size=3)
                if sens.pos_noise_std > 0.0
                else np.zeros(3)
            )
            pos_meas = state.p + pos_noise

        vel_meas: np.ndarray | None = None
        if include_vel:
            vel_noise = (
                self.rng.normal(0.0, sens.vel_noise_std, size=3)
                if sens.vel_noise_std > 0.0
                else np.zeros(3)
            )
            vel_meas = state.v + vel_noise

        meas = SensorMeasurement(
            t=float(t),
            gyro=gyro_meas,
            accel=accel_meas,
            yaw=yaw_meas,
            pos=pos_meas,
            vel=vel_meas,
        )

        if self._delay_depth == 0:
            return meas
        if not self._delay_buf:
            init_fill = SensorMeasurement(
                t=meas.t,
                gyro=meas.gyro.copy(),
                accel=meas.accel.copy(),
                yaw=meas.yaw,
                pos=None,
                vel=None,
            )
            for _ in range(self._delay_depth):
                self._delay_buf.append(init_fill)
        oldest = self._delay_buf.popleft()
        self._delay_buf.append(meas)
        return oldest
