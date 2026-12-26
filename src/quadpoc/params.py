"""Configuration loading and derived vehicle parameters.

Implements the parameter tables from the theory document:
- Vehicle constants and derived quantities: ch01_intro.tex (tab:vehicle), ch04_actuators.tex
- Controller gains: ch09_tuning.tex (tab:gains)
- Multi-rate scheduler periods: ch11_simulation.tex
- Sensor noise specifications: ch06_estimation.tex
- Milestone M0 single-axis benchmark configurations: ch07_control.tex
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "vehicle.yaml"


def _vec3(values: list[float] | tuple[float, ...], name: str) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError(f"{name} must have length 3, got {len(values)}")
    return (float(values[0]), float(values[1]), float(values[2]))


@dataclass(frozen=True)
class VehicleParams:
    """Rigid-body and rotor constants (tab:vehicle, eq:kTkQ, eq:motorlag)."""

    gravity: float
    mass: float
    arm_length: float
    inertia: tuple[float, float, float]
    k_t: float
    k_q: float
    tau_m: float
    omega_min: float
    omega_max: float
    drag_coeff: float = 0.0
    rotor_inertia: float = 0.0

    @property
    def a(self) -> float:
        """Axis offset a = ell / sqrt(2) for X-configuration layout (eq:layout)."""
        return self.arm_length / math.sqrt(2.0)

    @property
    def kappa(self) -> float:
        """Drag-torque to thrust ratio kappa = k_Q / k_T (eq:kTkQ)."""
        return self.k_q / self.k_t

    @property
    def j_xx(self) -> float:
        return self.inertia[0]

    @property
    def j_yy(self) -> float:
        return self.inertia[1]

    @property
    def j_zz(self) -> float:
        return self.inertia[2]

    @property
    def hover_thrust(self) -> float:
        """Total hover thrust mg (N)."""
        return self.mass * self.gravity

    @property
    def hover_thrust_per_motor(self) -> float:
        """Per-rotor hover thrust mg/4 (N)."""
        return self.hover_thrust / 4.0

    @property
    def omega_hover(self) -> float:
        """Hover rotor speed sqrt(mg / (4 k_T)) (rad/s)."""
        return math.sqrt(self.hover_thrust_per_motor / self.k_t)

    @property
    def t_max_per_motor(self) -> float:
        """Maximum thrust per rotor k_T * omega_max^2 (N)."""
        return self.k_t * (self.omega_max**2)

    @property
    def twr(self) -> float:
        """Thrust-to-weight ratio 4 * T_max / (m g)."""
        return 4.0 * self.t_max_per_motor / self.hover_thrust


@dataclass(frozen=True)
class RateGains:
    kp: tuple[float, float, float]
    ki: tuple[float, float, float]
    kd: tuple[float, float, float]
    d_cutoff_hz: float
    kb: tuple[float, float, float]


@dataclass(frozen=True)
class AttitudeGains:
    kp: tuple[float, float, float]


@dataclass(frozen=True)
class VelocityGains:
    kp: tuple[float, float, float]
    ki: tuple[float, float, float]
    kb: tuple[float, float, float] = (2.0, 2.0, 4.0)


@dataclass(frozen=True)
class PositionGains:
    kp: tuple[float, float, float]
    max_tilt_rad: float
    min_specific_force_g: float


@dataclass(frozen=True)
class GainsParams:
    """Default cascaded controller gains (tab:gains)."""

    rate: RateGains
    attitude: AttitudeGains
    velocity: VelocityGains
    position: PositionGains


@dataclass(frozen=True)
class RatesParams:
    """Multi-rate scheduler ticks and loop latency (ch11_simulation.tex)."""

    dt: float
    imu_ticks: int
    attitude_ticks: int
    position_ticks: int
    latency_s: float
    max_fault_hold_s: float = 0.005
    max_position_fault_hold_s: float = 0.05

    @property
    def dt_imu(self) -> float:
        return self.dt * self.imu_ticks

    @property
    def dt_attitude(self) -> float:
        return self.dt * self.attitude_ticks

    @property
    def dt_position(self) -> float:
        return self.dt * self.position_ticks


@dataclass(frozen=True)
class SensorParams:
    """IMU and position sensor noise parameters (ch06_estimation.tex)."""

    gyro_noise_density: float
    gyro_bias_init: tuple[float, float, float]
    gyro_bias_walk: float
    accel_noise_density: float
    accel_bias_init: tuple[float, float, float]
    pos_noise_std: float
    vel_noise_std: float


@dataclass(frozen=True)
class EstimatorParams:
    """Estimator gains and noise covariance settings (ch06_estimation.tex)."""

    complementary_tau: float
    mahony_kp: float
    mahony_ki: float
    mahony_yaw_kp: float
    mahony_accel_gate: float
    kf_accel_angle_density: float
    kf_p0_angle: float
    kf_p0_bias: float
    pos_kf_accel_std: float
    pos_aiding_jerk_std: float
    pos_aiding_timeout_s: float
    pos_aiding_decay_tau_s: float


@dataclass(frozen=True)
class OneAxisPidTermsConfig:
    """Single-axis PID comparison benchmark (fig:pid_terms, ch07_control.tex). All SI."""

    t_end: float
    step_time: float
    step_rad: float
    disturbance_time: float
    disturbance_rad_s2: float
    kp: float
    ki: float
    kd: float


@dataclass(frozen=True)
class OneAxisWindupConfig:
    """Single-axis windup benchmark (fig:windup, sec:windup). All SI."""

    t_end: float
    step_rad: float
    kp: float
    ki: float
    kd: float
    u_max_rad_s2: float
    kb: float


@dataclass(frozen=True)
class OneAxisBodeConfig:
    """Rate-loop Bode benchmark (fig:bode, eq:Lreal)."""

    kw: float
    w_min: float
    w_max: float
    n_points: int


@dataclass(frozen=True)
class OneAxisParams:
    """Milestone M0 single-axis plant and benchmark settings (eq:plant)."""

    inertia: float
    damping: float
    dt: float
    pid_terms: OneAxisPidTermsConfig
    windup: OneAxisWindupConfig
    bode: OneAxisBodeConfig


@dataclass(frozen=True)
class S6ScenarioParams:
    """Scenario S6 saturated step configuration (ch12_validation.tex, tab:scenarios)."""

    step_deg: float
    thrust_fraction: float
    desaturate: bool


@dataclass(frozen=True)
class ScenariosParams:
    """Acceptance scenario parameters (ch12_validation.tex)."""

    s6: S6ScenarioParams


@dataclass(frozen=True)
class Params:
    """Top-level immutable configuration container."""

    vehicle: VehicleParams
    gains: GainsParams
    rates: RatesParams
    sensors: SensorParams
    estimator: EstimatorParams
    one_axis: OneAxisParams
    scenarios: ScenariosParams

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_params(path: Path | str | None = None) -> Params:
    """Load parameters from YAML config file into typed immutable dataclasses."""
    cfg_path = DEFAULT_CONFIG_PATH if path is None else Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    v = raw["vehicle"]
    vehicle = VehicleParams(
        gravity=float(v["gravity"]),
        mass=float(v["mass"]),
        arm_length=float(v["arm_length"]),
        inertia=_vec3(v["inertia"], "vehicle.inertia"),
        k_t=float(v["k_t"]),
        k_q=float(v["k_q"]),
        tau_m=float(v["tau_m"]),
        omega_min=float(v["omega_min"]),
        omega_max=float(v["omega_max"]),
        drag_coeff=float(v.get("drag_coeff", 0.0)),
        rotor_inertia=float(v.get("rotor_inertia", 0.0)),
    )

    g = raw["gains"]
    gains = GainsParams(
        rate=RateGains(
            kp=_vec3(g["rate"]["kp"], "gains.rate.kp"),
            ki=_vec3(g["rate"]["ki"], "gains.rate.ki"),
            kd=_vec3(g["rate"]["kd"], "gains.rate.kd"),
            d_cutoff_hz=float(g["rate"]["d_cutoff_hz"]),
            kb=_vec3(g["rate"]["kb"], "gains.rate.kb"),
        ),
        attitude=AttitudeGains(
            kp=_vec3(g["attitude"]["kp"], "gains.attitude.kp"),
        ),
        velocity=VelocityGains(
            kp=_vec3(g["velocity"]["kp"], "gains.velocity.kp"),
            ki=_vec3(g["velocity"]["ki"], "gains.velocity.ki"),
            kb=_vec3(g["velocity"].get("kb", [2.0, 2.0, 4.0]), "gains.velocity.kb"),
        ),
        position=PositionGains(
            kp=_vec3(g["position"]["kp"], "gains.position.kp"),
            max_tilt_rad=math.radians(float(g["position"]["max_tilt_deg"])),
            min_specific_force_g=float(g["position"]["min_specific_force_g"]),
        ),
    )

    r = raw["rates"]
    rates = RatesParams(
        dt=float(r["dt"]),
        imu_ticks=int(r["imu_ticks"]),
        attitude_ticks=int(r["attitude_ticks"]),
        position_ticks=int(r["position_ticks"]),
        latency_s=float(r["latency_s"]),
        max_fault_hold_s=float(r.get("max_fault_hold_s", 0.005)),
        max_position_fault_hold_s=float(r.get("max_position_fault_hold_s", 0.05)),
    )

    s = raw["sensors"]
    sensors = SensorParams(
        gyro_noise_density=float(s["gyro_noise_density"]),
        gyro_bias_init=_vec3(s["gyro_bias_init"], "sensors.gyro_bias_init"),
        gyro_bias_walk=float(s["gyro_bias_walk"]),
        accel_noise_density=float(s["accel_noise_density"]),
        accel_bias_init=_vec3(s["accel_bias_init"], "sensors.accel_bias_init"),
        pos_noise_std=float(s["pos_noise_std"]),
        vel_noise_std=float(s["vel_noise_std"]),
    )

    e = raw["estimator"]
    estimator = EstimatorParams(
        complementary_tau=float(e["complementary_tau"]),
        mahony_kp=float(e["mahony_kp"]),
        mahony_ki=float(e["mahony_ki"]),
        mahony_yaw_kp=float(e["mahony_yaw_kp"]),
        mahony_accel_gate=float(e["mahony_accel_gate"]),
        kf_accel_angle_density=float(e["kf_accel_angle_density"]),
        kf_p0_angle=float(e["kf_p0_angle"]),
        kf_p0_bias=float(e["kf_p0_bias"]),
        pos_kf_accel_std=float(e["pos_kf_accel_std"]),
        pos_aiding_jerk_std=float(e["pos_aiding_jerk_std"]),
        pos_aiding_timeout_s=float(e["pos_aiding_timeout_s"]),
        pos_aiding_decay_tau_s=float(e["pos_aiding_decay_tau_s"]),
    )

    oa = raw["one_axis"]
    pt = oa["pid_terms"]
    wu = oa["windup"]
    bd = oa["bode"]
    one_axis = OneAxisParams(
        inertia=float(oa["inertia"]),
        damping=float(oa["damping"]),
        dt=float(oa["dt"]),
        pid_terms=OneAxisPidTermsConfig(
            t_end=float(pt["t_end"]),
            step_time=float(pt["step_time"]),
            step_rad=math.radians(float(pt["step_deg"])),
            disturbance_time=float(pt["disturbance_time"]),
            disturbance_rad_s2=math.radians(float(pt["disturbance_deg_s2"])),
            kp=float(pt["kp"]),
            ki=float(pt["ki"]),
            kd=float(pt["kd"]),
        ),
        windup=OneAxisWindupConfig(
            t_end=float(wu["t_end"]),
            step_rad=math.radians(float(wu["step_deg"])),
            kp=float(wu["kp"]),
            ki=float(wu["ki"]),
            kd=float(wu["kd"]),
            u_max_rad_s2=math.radians(float(wu["u_max_deg_s2"])),
            kb=float(wu["kb"]),
        ),
        bode=OneAxisBodeConfig(
            kw=float(bd["kw"]),
            w_min=float(bd["w_min"]),
            w_max=float(bd["w_max"]),
            n_points=int(bd["n_points"]),
        ),
    )

    s6_raw = raw["scenarios"]["s6"]
    scenarios = ScenariosParams(
        s6=S6ScenarioParams(
            step_deg=float(s6_raw["step_deg"]),
            thrust_fraction=float(s6_raw["thrust_fraction"]),
            desaturate=bool(s6_raw["desaturate"]),
        ),
    )

    return Params(
        vehicle=vehicle,
        gains=gains,
        rates=rates,
        sensors=sensors,
        estimator=estimator,
        one_axis=one_axis,
        scenarios=scenarios,
    )
