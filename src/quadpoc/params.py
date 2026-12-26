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
from importlib import resources
import math
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "vehicle.yaml"


def ceil_ticks(delay_s: float, dt: float) -> int:
    """Convert non-negative delay duration to integer ticks without FP overshoot."""
    if not math.isfinite(delay_s) or delay_s < 0.0:
        raise ValueError(f"delay_s must be finite and >= 0, got {delay_s}")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    if delay_s == 0.0:
        return 0
    return max(1, math.ceil(delay_s / dt - 1e-12))


def _require_mapping(obj: Any, name: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"{name} must be a mapping, got {type(obj).__name__}")
    return obj


def _check_keys(
    mapping: Any,
    name: str,
    required: set[str] | frozenset[str],
    optional: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    data = _require_mapping(mapping, name)
    allowed = required | optional
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in {name}: {unknown}")
    missing = sorted(required - set(data.keys()))
    if missing:
        raise ValueError(f"Missing required keys in {name}: {missing}")
    return data


def _strict_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {val!r} ({type(val).__name__})")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return out


def _strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer, got {val!r} ({type(val).__name__})")
    return val


def _strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a boolean, got {val!r} ({type(val).__name__})")
    return val


def _check_pos(val: float, name: str) -> None:
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or val <= 0.0
    ):
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")


def _check_nonneg(val: float, name: str) -> None:
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or val < 0.0
    ):
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")


def _check_finite(val: float, name: str) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {val!r}")


def _check_vec3(
    vals: tuple[float, float, float],
    name: str,
    *,
    positive: bool = False,
    nonneg: bool = False,
) -> None:
    if not isinstance(vals, tuple) or len(vals) != 3:
        raise ValueError(f"{name} must be a 3-tuple, got {vals!r}")
    for i, x in enumerate(vals):
        elem_name = f"{name}[{i}]"
        if positive:
            _check_pos(x, elem_name)
        elif nonneg:
            _check_nonneg(x, elem_name)
        else:
            _check_finite(x, elem_name)


def _vec3(values: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError(f"{name} must have length 3, got {values!r}")
    return (
        _strict_float(values[0], f"{name}[0]"),
        _strict_float(values[1], f"{name}[1]"),
        _strict_float(values[2], f"{name}[2]"),
    )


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

    def __post_init__(self) -> None:
        _check_pos(self.gravity, "vehicle.gravity")
        _check_pos(self.mass, "vehicle.mass")
        _check_pos(self.arm_length, "vehicle.arm_length")
        _check_vec3(self.inertia, "vehicle.inertia", positive=True)
        _check_pos(self.k_t, "vehicle.k_t")
        _check_pos(self.k_q, "vehicle.k_q")
        _check_nonneg(self.tau_m, "vehicle.tau_m")
        _check_nonneg(self.omega_min, "vehicle.omega_min")
        _check_pos(self.omega_max, "vehicle.omega_max")
        if self.omega_min > self.omega_max:
            raise ValueError(
                f"vehicle.omega_min ({self.omega_min}) must be <= "
                f"vehicle.omega_max ({self.omega_max})"
            )
        _check_nonneg(self.drag_coeff, "vehicle.drag_coeff")
        _check_nonneg(self.rotor_inertia, "vehicle.rotor_inertia")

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

    def __post_init__(self) -> None:
        _check_vec3(self.kp, "gains.rate.kp", nonneg=True)
        _check_vec3(self.ki, "gains.rate.ki", nonneg=True)
        _check_vec3(self.kd, "gains.rate.kd", nonneg=True)
        _check_pos(self.d_cutoff_hz, "gains.rate.d_cutoff_hz")
        _check_vec3(self.kb, "gains.rate.kb", nonneg=True)


@dataclass(frozen=True)
class AttitudeGains:
    kp: tuple[float, float, float]

    def __post_init__(self) -> None:
        _check_vec3(self.kp, "gains.attitude.kp", nonneg=True)


@dataclass(frozen=True)
class VelocityGains:
    kp: tuple[float, float, float]
    ki: tuple[float, float, float]
    kb: tuple[float, float, float] = (2.0, 2.0, 4.0)

    def __post_init__(self) -> None:
        _check_vec3(self.kp, "gains.velocity.kp", nonneg=True)
        _check_vec3(self.ki, "gains.velocity.ki", nonneg=True)
        _check_vec3(self.kb, "gains.velocity.kb", nonneg=True)


@dataclass(frozen=True)
class PositionGains:
    kp: tuple[float, float, float]
    max_tilt_rad: float
    min_specific_force_g: float

    def __post_init__(self) -> None:
        _check_vec3(self.kp, "gains.position.kp", nonneg=True)
        _check_pos(self.max_tilt_rad, "gains.position.max_tilt_rad")
        if self.max_tilt_rad >= 0.5 * math.pi:
            raise ValueError(
                f"gains.position.max_tilt_rad must be in (0, pi/2), got {self.max_tilt_rad}"
            )
        _check_pos(self.min_specific_force_g, "gains.position.min_specific_force_g")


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

    def __post_init__(self) -> None:
        _check_pos(self.dt, "rates.dt")
        _check_nonneg(self.latency_s, "rates.latency_s")
        _check_nonneg(self.max_fault_hold_s, "rates.max_fault_hold_s")
        _check_nonneg(self.max_position_fault_hold_s, "rates.max_position_fault_hold_s")
        for attr in ("imu_ticks", "attitude_ticks", "position_ticks"):
            val = getattr(self, attr)
            _strict_int(val, f"rates.{attr}")
            if val < 1:
                raise ValueError(f"rates.{attr} must be >= 1, got {val}")
        if self.attitude_ticks % self.imu_ticks != 0:
            raise ValueError(
                f"rates.attitude_ticks ({self.attitude_ticks}) must be a multiple of "
                f"rates.imu_ticks ({self.imu_ticks})"
            )
        if self.position_ticks % self.imu_ticks != 0:
            raise ValueError(
                f"rates.position_ticks ({self.position_ticks}) must be a multiple of "
                f"rates.imu_ticks ({self.imu_ticks})"
            )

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
    yaw_noise_std: float = 0.0

    def __post_init__(self) -> None:
        _check_nonneg(self.gyro_noise_density, "sensors.gyro_noise_density")
        _check_vec3(self.gyro_bias_init, "sensors.gyro_bias_init")
        _check_nonneg(self.gyro_bias_walk, "sensors.gyro_bias_walk")
        _check_nonneg(self.accel_noise_density, "sensors.accel_noise_density")
        _check_vec3(self.accel_bias_init, "sensors.accel_bias_init")
        _check_nonneg(self.pos_noise_std, "sensors.pos_noise_std")
        _check_nonneg(self.vel_noise_std, "sensors.vel_noise_std")
        _check_nonneg(self.yaw_noise_std, "sensors.yaw_noise_std")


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

    def __post_init__(self) -> None:
        _check_pos(self.complementary_tau, "estimator.complementary_tau")
        _check_nonneg(self.mahony_kp, "estimator.mahony_kp")
        _check_nonneg(self.mahony_ki, "estimator.mahony_ki")
        _check_nonneg(self.mahony_yaw_kp, "estimator.mahony_yaw_kp")
        _check_nonneg(self.mahony_accel_gate, "estimator.mahony_accel_gate")
        _check_pos(self.kf_accel_angle_density, "estimator.kf_accel_angle_density")
        _check_nonneg(self.kf_p0_angle, "estimator.kf_p0_angle")
        _check_nonneg(self.kf_p0_bias, "estimator.kf_p0_bias")
        _check_nonneg(self.pos_kf_accel_std, "estimator.pos_kf_accel_std")
        _check_nonneg(self.pos_aiding_jerk_std, "estimator.pos_aiding_jerk_std")
        _check_pos(self.pos_aiding_timeout_s, "estimator.pos_aiding_timeout_s")
        _check_pos(self.pos_aiding_decay_tau_s, "estimator.pos_aiding_decay_tau_s")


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

    def __post_init__(self) -> None:
        _check_pos(self.t_end, "one_axis.pid_terms.t_end")
        _check_nonneg(self.step_time, "one_axis.pid_terms.step_time")
        _check_finite(self.step_rad, "one_axis.pid_terms.step_rad")
        _check_nonneg(self.disturbance_time, "one_axis.pid_terms.disturbance_time")
        _check_finite(self.disturbance_rad_s2, "one_axis.pid_terms.disturbance_rad_s2")
        _check_nonneg(self.kp, "one_axis.pid_terms.kp")
        _check_nonneg(self.ki, "one_axis.pid_terms.ki")
        _check_nonneg(self.kd, "one_axis.pid_terms.kd")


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

    def __post_init__(self) -> None:
        _check_pos(self.t_end, "one_axis.windup.t_end")
        _check_finite(self.step_rad, "one_axis.windup.step_rad")
        _check_nonneg(self.kp, "one_axis.windup.kp")
        _check_nonneg(self.ki, "one_axis.windup.ki")
        _check_nonneg(self.kd, "one_axis.windup.kd")
        _check_pos(self.u_max_rad_s2, "one_axis.windup.u_max_rad_s2")
        _check_nonneg(self.kb, "one_axis.windup.kb")


@dataclass(frozen=True)
class OneAxisBodeConfig:
    """Rate-loop Bode benchmark (fig:bode, eq:Lreal)."""

    kw: float
    w_min: float
    w_max: float
    n_points: int

    def __post_init__(self) -> None:
        _check_pos(self.kw, "one_axis.bode.kw")
        _check_pos(self.w_min, "one_axis.bode.w_min")
        _check_pos(self.w_max, "one_axis.bode.w_max")
        if self.w_max <= self.w_min:
            raise ValueError(f"one_axis.bode.w_max ({self.w_max}) must be > w_min ({self.w_min})")
        _strict_int(self.n_points, "one_axis.bode.n_points")
        if self.n_points < 2:
            raise ValueError(f"one_axis.bode.n_points must be >= 2, got {self.n_points}")


@dataclass(frozen=True)
class OneAxisParams:
    """Milestone M0 single-axis plant and benchmark settings (eq:plant)."""

    inertia: float
    damping: float
    dt: float
    pid_terms: OneAxisPidTermsConfig
    windup: OneAxisWindupConfig
    bode: OneAxisBodeConfig

    def __post_init__(self) -> None:
        _check_pos(self.inertia, "one_axis.inertia")
        _check_nonneg(self.damping, "one_axis.damping")
        _check_pos(self.dt, "one_axis.dt")


@dataclass(frozen=True)
class S6ScenarioParams:
    """Scenario S6 saturated step configuration (ch12_validation.tex, tab:scenarios)."""

    step_deg: float
    thrust_fraction: float
    desaturate: bool

    def __post_init__(self) -> None:
        _check_finite(self.step_deg, "scenarios.s6.step_deg")
        _check_pos(self.thrust_fraction, "scenarios.s6.thrust_fraction")
        if self.thrust_fraction > 1.0:
            raise ValueError(
                f"scenarios.s6.thrust_fraction must be in (0, 1], got {self.thrust_fraction}"
            )
        _strict_bool(self.desaturate, "scenarios.s6.desaturate")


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


def _read_yaml_text(path: Path | str | None) -> str:
    if path is not None:
        return Path(path).read_text(encoding="utf-8")
    if DEFAULT_CONFIG_PATH.is_file():
        return DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    packaged = resources.files("quadpoc").joinpath("data", "vehicle.yaml")
    if packaged.is_file():
        return packaged.read_text(encoding="utf-8")
    raise FileNotFoundError(
        f"Default config not found at {DEFAULT_CONFIG_PATH} or packaged quadpoc/data/vehicle.yaml"
    )


def load_params(path: Path | str | None = None) -> Params:
    """Load parameters from YAML config file into typed immutable dataclasses."""
    raw = _check_keys(
        yaml.safe_load(_read_yaml_text(path)),
        "config",
        {"vehicle", "gains", "rates", "sensors", "estimator", "one_axis", "scenarios"},
    )

    v = _check_keys(
        raw["vehicle"],
        "vehicle",
        {
            "gravity",
            "mass",
            "arm_length",
            "inertia",
            "k_t",
            "k_q",
            "tau_m",
            "omega_min",
            "omega_max",
        },
        {"drag_coeff", "rotor_inertia"},
    )
    vehicle = VehicleParams(
        gravity=_strict_float(v["gravity"], "vehicle.gravity"),
        mass=_strict_float(v["mass"], "vehicle.mass"),
        arm_length=_strict_float(v["arm_length"], "vehicle.arm_length"),
        inertia=_vec3(v["inertia"], "vehicle.inertia"),
        k_t=_strict_float(v["k_t"], "vehicle.k_t"),
        k_q=_strict_float(v["k_q"], "vehicle.k_q"),
        tau_m=_strict_float(v["tau_m"], "vehicle.tau_m"),
        omega_min=_strict_float(v["omega_min"], "vehicle.omega_min"),
        omega_max=_strict_float(v["omega_max"], "vehicle.omega_max"),
        drag_coeff=_strict_float(v.get("drag_coeff", 0.0), "vehicle.drag_coeff"),
        rotor_inertia=_strict_float(v.get("rotor_inertia", 0.0), "vehicle.rotor_inertia"),
    )

    g = _check_keys(raw["gains"], "gains", {"rate", "attitude", "velocity", "position"})
    g_rate = _check_keys(g["rate"], "gains.rate", {"kp", "ki", "kd", "d_cutoff_hz", "kb"})
    g_att = _check_keys(g["attitude"], "gains.attitude", {"kp"})
    g_vel = _check_keys(g["velocity"], "gains.velocity", {"kp", "ki"}, {"kb"})
    g_pos = _check_keys(
        g["position"],
        "gains.position",
        {"kp", "max_tilt_deg", "min_specific_force_g"},
    )
    gains = GainsParams(
        rate=RateGains(
            kp=_vec3(g_rate["kp"], "gains.rate.kp"),
            ki=_vec3(g_rate["ki"], "gains.rate.ki"),
            kd=_vec3(g_rate["kd"], "gains.rate.kd"),
            d_cutoff_hz=_strict_float(g_rate["d_cutoff_hz"], "gains.rate.d_cutoff_hz"),
            kb=_vec3(g_rate["kb"], "gains.rate.kb"),
        ),
        attitude=AttitudeGains(
            kp=_vec3(g_att["kp"], "gains.attitude.kp"),
        ),
        velocity=VelocityGains(
            kp=_vec3(g_vel["kp"], "gains.velocity.kp"),
            ki=_vec3(g_vel["ki"], "gains.velocity.ki"),
            kb=_vec3(g_vel.get("kb", [2.0, 2.0, 4.0]), "gains.velocity.kb"),
        ),
        position=PositionGains(
            kp=_vec3(g_pos["kp"], "gains.position.kp"),
            max_tilt_rad=math.radians(
                _strict_float(g_pos["max_tilt_deg"], "gains.position.max_tilt_deg")
            ),
            min_specific_force_g=_strict_float(
                g_pos["min_specific_force_g"], "gains.position.min_specific_force_g"
            ),
        ),
    )

    r = _check_keys(
        raw["rates"],
        "rates",
        {"dt", "imu_ticks", "attitude_ticks", "position_ticks", "latency_s"},
        {"max_fault_hold_s", "max_position_fault_hold_s"},
    )
    rates = RatesParams(
        dt=_strict_float(r["dt"], "rates.dt"),
        imu_ticks=_strict_int(r["imu_ticks"], "rates.imu_ticks"),
        attitude_ticks=_strict_int(r["attitude_ticks"], "rates.attitude_ticks"),
        position_ticks=_strict_int(r["position_ticks"], "rates.position_ticks"),
        latency_s=_strict_float(r["latency_s"], "rates.latency_s"),
        max_fault_hold_s=_strict_float(r.get("max_fault_hold_s", 0.005), "rates.max_fault_hold_s"),
        max_position_fault_hold_s=_strict_float(
            r.get("max_position_fault_hold_s", 0.05), "rates.max_position_fault_hold_s"
        ),
    )

    s = _check_keys(
        raw["sensors"],
        "sensors",
        {
            "gyro_noise_density",
            "gyro_bias_init",
            "gyro_bias_walk",
            "accel_noise_density",
            "accel_bias_init",
            "pos_noise_std",
            "vel_noise_std",
        },
        {"yaw_noise_std"},
    )
    sensors = SensorParams(
        gyro_noise_density=_strict_float(s["gyro_noise_density"], "sensors.gyro_noise_density"),
        gyro_bias_init=_vec3(s["gyro_bias_init"], "sensors.gyro_bias_init"),
        gyro_bias_walk=_strict_float(s["gyro_bias_walk"], "sensors.gyro_bias_walk"),
        accel_noise_density=_strict_float(s["accel_noise_density"], "sensors.accel_noise_density"),
        accel_bias_init=_vec3(s["accel_bias_init"], "sensors.accel_bias_init"),
        pos_noise_std=_strict_float(s["pos_noise_std"], "sensors.pos_noise_std"),
        vel_noise_std=_strict_float(s["vel_noise_std"], "sensors.vel_noise_std"),
        yaw_noise_std=_strict_float(s.get("yaw_noise_std", 0.0), "sensors.yaw_noise_std"),
    )

    e = _check_keys(
        raw["estimator"],
        "estimator",
        {
            "complementary_tau",
            "mahony_kp",
            "mahony_ki",
            "mahony_yaw_kp",
            "mahony_accel_gate",
            "kf_accel_angle_density",
            "kf_p0_angle",
            "kf_p0_bias",
            "pos_kf_accel_std",
            "pos_aiding_jerk_std",
            "pos_aiding_timeout_s",
            "pos_aiding_decay_tau_s",
        },
    )
    estimator = EstimatorParams(
        complementary_tau=_strict_float(e["complementary_tau"], "estimator.complementary_tau"),
        mahony_kp=_strict_float(e["mahony_kp"], "estimator.mahony_kp"),
        mahony_ki=_strict_float(e["mahony_ki"], "estimator.mahony_ki"),
        mahony_yaw_kp=_strict_float(e["mahony_yaw_kp"], "estimator.mahony_yaw_kp"),
        mahony_accel_gate=_strict_float(e["mahony_accel_gate"], "estimator.mahony_accel_gate"),
        kf_accel_angle_density=_strict_float(
            e["kf_accel_angle_density"], "estimator.kf_accel_angle_density"
        ),
        kf_p0_angle=_strict_float(e["kf_p0_angle"], "estimator.kf_p0_angle"),
        kf_p0_bias=_strict_float(e["kf_p0_bias"], "estimator.kf_p0_bias"),
        pos_kf_accel_std=_strict_float(e["pos_kf_accel_std"], "estimator.pos_kf_accel_std"),
        pos_aiding_jerk_std=_strict_float(
            e["pos_aiding_jerk_std"], "estimator.pos_aiding_jerk_std"
        ),
        pos_aiding_timeout_s=_strict_float(
            e["pos_aiding_timeout_s"], "estimator.pos_aiding_timeout_s"
        ),
        pos_aiding_decay_tau_s=_strict_float(
            e["pos_aiding_decay_tau_s"], "estimator.pos_aiding_decay_tau_s"
        ),
    )

    oa = _check_keys(
        raw["one_axis"],
        "one_axis",
        {"inertia", "damping", "dt", "pid_terms", "windup", "bode"},
    )
    pt = _check_keys(
        oa["pid_terms"],
        "one_axis.pid_terms",
        {
            "t_end",
            "step_time",
            "step_deg",
            "disturbance_time",
            "disturbance_deg_s2",
            "kp",
            "ki",
            "kd",
        },
    )
    wu = _check_keys(
        oa["windup"],
        "one_axis.windup",
        {"t_end", "step_deg", "kp", "ki", "kd", "u_max_deg_s2", "kb"},
    )
    bd = _check_keys(oa["bode"], "one_axis.bode", {"kw", "w_min", "w_max", "n_points"})
    one_axis = OneAxisParams(
        inertia=_strict_float(oa["inertia"], "one_axis.inertia"),
        damping=_strict_float(oa["damping"], "one_axis.damping"),
        dt=_strict_float(oa["dt"], "one_axis.dt"),
        pid_terms=OneAxisPidTermsConfig(
            t_end=_strict_float(pt["t_end"], "one_axis.pid_terms.t_end"),
            step_time=_strict_float(pt["step_time"], "one_axis.pid_terms.step_time"),
            step_rad=math.radians(_strict_float(pt["step_deg"], "one_axis.pid_terms.step_deg")),
            disturbance_time=_strict_float(
                pt["disturbance_time"], "one_axis.pid_terms.disturbance_time"
            ),
            disturbance_rad_s2=math.radians(
                _strict_float(pt["disturbance_deg_s2"], "one_axis.pid_terms.disturbance_deg_s2")
            ),
            kp=_strict_float(pt["kp"], "one_axis.pid_terms.kp"),
            ki=_strict_float(pt["ki"], "one_axis.pid_terms.ki"),
            kd=_strict_float(pt["kd"], "one_axis.pid_terms.kd"),
        ),
        windup=OneAxisWindupConfig(
            t_end=_strict_float(wu["t_end"], "one_axis.windup.t_end"),
            step_rad=math.radians(_strict_float(wu["step_deg"], "one_axis.windup.step_deg")),
            kp=_strict_float(wu["kp"], "one_axis.windup.kp"),
            ki=_strict_float(wu["ki"], "one_axis.windup.ki"),
            kd=_strict_float(wu["kd"], "one_axis.windup.kd"),
            u_max_rad_s2=math.radians(
                _strict_float(wu["u_max_deg_s2"], "one_axis.windup.u_max_deg_s2")
            ),
            kb=_strict_float(wu["kb"], "one_axis.windup.kb"),
        ),
        bode=OneAxisBodeConfig(
            kw=_strict_float(bd["kw"], "one_axis.bode.kw"),
            w_min=_strict_float(bd["w_min"], "one_axis.bode.w_min"),
            w_max=_strict_float(bd["w_max"], "one_axis.bode.w_max"),
            n_points=_strict_int(bd["n_points"], "one_axis.bode.n_points"),
        ),
    )

    sc = _check_keys(raw["scenarios"], "scenarios", {"s6"})
    s6_raw = _check_keys(sc["s6"], "scenarios.s6", {"step_deg", "thrust_fraction", "desaturate"})
    scenarios = ScenariosParams(
        s6=S6ScenarioParams(
            step_deg=_strict_float(s6_raw["step_deg"], "scenarios.s6.step_deg"),
            thrust_fraction=_strict_float(
                s6_raw["thrust_fraction"], "scenarios.s6.thrust_fraction"
            ),
            desaturate=_strict_bool(s6_raw["desaturate"], "scenarios.s6.desaturate"),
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
