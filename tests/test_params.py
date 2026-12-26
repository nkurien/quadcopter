"""Tests for parameter loading and derived vehicle quantities (tab:vehicle, tab:gains)."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from quadpoc.controllers import thrust_vector_to_attitude
from quadpoc.params import (
    DEFAULT_CONFIG_PATH,
    Params,
    RatesParams,
    VehicleParams,
    load_params,
)


class TestVehicleParams:
    """Reference vehicle constants and derived physical properties (tab:vehicle)."""

    @pytest.mark.parametrize(
        ("attr", "expected", "rel"),
        [
            ("gravity", 9.81, 1e-12),
            ("mass", 0.50, 1e-12),
            ("arm_length", 0.125, 1e-12),
            ("a", 0.125 / math.sqrt(2.0), 1e-12),
            ("kappa", 0.016, 1e-12),
            ("hover_thrust_per_motor", 0.50 * 9.81 / 4.0, 1e-12),
            ("omega_hover", 2021.75666, 1e-5),
            ("t_max_per_motor", 2.70, 1e-12),
            ("twr", 4.0 * 2.70 / (0.50 * 9.81), 1e-12),
        ],
    )
    def test_derived_vehicle_quantity(
        self,
        vehicle: VehicleParams,
        attr: str,
        expected: float,
        rel: float,
    ) -> None:
        # Arrange / Act
        actual = getattr(vehicle, attr)

        # Assert
        assert actual == pytest.approx(expected, rel=rel)


class TestDefaultGainsAndRates:
    """Default cascaded gains (tab:gains) and multi-rate scheduler ticks (ch11_simulation.tex)."""

    @pytest.mark.parametrize(
        ("loop", "field", "expected"),
        [
            ("rate", "kp", (0.080, 0.080, 0.148)),
            ("rate", "ki", (0.20, 0.20, 0.0)),
            ("attitude", "kp", (8.0, 8.0, 3.0)),
            ("velocity", "kp", (2.0, 2.0, 4.0)),
            ("velocity", "ki", (0.5, 0.5, 2.0)),
            ("position", "kp", (0.5, 0.5, 1.0)),
        ],
    )
    def test_default_loop_gains(
        self,
        params: Params,
        loop: str,
        field: str,
        expected: tuple[float, float, float],
    ) -> None:
        # Arrange / Act
        loop_gains = getattr(params.gains, loop)
        actual = getattr(loop_gains, field)

        # Assert
        assert actual == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("attr", "expected_s"),
        [
            ("dt", 0.0005),
            ("dt_imu", 0.001),
            ("dt_attitude", 0.002),
            ("dt_position", 0.010),
            ("latency_s", 0.003),
        ],
    )
    def test_scheduler_periods_and_latency(
        self,
        params: Params,
        attr: str,
        expected_s: float,
    ) -> None:
        # Arrange / Act
        actual = getattr(params.rates, attr)

        # Assert
        assert actual == pytest.approx(expected_s)


def _write_mutated_yaml(tmp_path: Path, mutator) -> Path:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    mutated = copy.deepcopy(raw)
    mutator(mutated)
    out = tmp_path / "vehicle_bad.yaml"
    out.write_text(yaml.safe_dump(mutated), encoding="utf-8")
    return out


class TestStrictConfigValidation:
    """Reject unknown keys, wrong types, non-finite values, and bad scheduler ratios (P1.1)."""

    def test_rejects_unknown_top_level_and_nested_keys(self, tmp_path: Path) -> None:
        p_top = _write_mutated_yaml(tmp_path, lambda d: d.__setitem__("vehlice", {}))
        with pytest.raises(ValueError, match="Unknown"):
            load_params(p_top)

        p_nested = _write_mutated_yaml(tmp_path, lambda d: d["vehicle"].__setitem__("mas", 0.5))
        with pytest.raises(ValueError, match="Unknown"):
            load_params(p_nested)

    @pytest.mark.parametrize(
        ("mutator", "pattern"),
        [
            (lambda d: d["vehicle"].__setitem__("mass", -0.5), "mass"),
            (lambda d: d["vehicle"].__setitem__("mass", float("nan")), "mass"),
            (lambda d: d["vehicle"].__setitem__("gravity", 0.0), "gravity"),
            (lambda d: d["vehicle"].__setitem__("inertia", [0.003, -0.001, 0.0055]), "inertia"),
            (lambda d: d["vehicle"].__setitem__("omega_min", 3500.0), "omega_min"),
            (lambda d: d["vehicle"].__setitem__("tau_m", -0.01), "tau_m"),
            (lambda d: d["vehicle"].__setitem__("drag_coeff", -0.1), "drag_coeff"),
            (lambda d: d["vehicle"].__setitem__("rotor_inertia", -1e-5), "rotor_inertia"),
            (lambda d: d["rates"].__setitem__("dt", 0.0), "dt"),
            (lambda d: d["rates"].__setitem__("latency_s", -0.001), "latency_s"),
            (lambda d: d["rates"].__setitem__("imu_ticks", 2.9), "imu_ticks"),
            (lambda d: d["rates"].__setitem__("imu_ticks", True), "imu_ticks"),
            (lambda d: d["rates"].__setitem__("attitude_ticks", 3), "multiple"),
            (lambda d: d["rates"].__setitem__("position_ticks", 5), "multiple"),
            (lambda d: d["gains"]["position"].__setitem__("max_tilt_deg", 90.0), "max_tilt_rad"),
            (
                lambda d: d["gains"]["position"].__setitem__("min_specific_force_g", 0.0),
                "min_specific_force_g",
            ),
            (lambda d: d["sensors"].__setitem__("pos_noise_std", -0.01), "pos_noise_std"),
            (lambda d: d["scenarios"]["s6"].__setitem__("desaturate", "false"), "desaturate"),
        ],
    )
    def test_load_params_rejects_invalid_values_and_types(
        self,
        tmp_path: Path,
        mutator,
        pattern: str,
    ) -> None:
        bad_cfg = _write_mutated_yaml(tmp_path, mutator)
        with pytest.raises(ValueError, match=pattern):
            load_params(bad_cfg)

    def test_dataclass_post_init_rejects_direct_invalid_construction(
        self,
        params: Params,
    ) -> None:
        with pytest.raises(ValueError, match="mass"):
            VehicleParams(**{**params.vehicle.__dict__, "mass": -1.0})
        with pytest.raises(ValueError, match="omega_min"):
            VehicleParams(**{**params.vehicle.__dict__, "omega_min": 4000.0})
        with pytest.raises(ValueError, match="multiple"):
            RatesParams(dt=0.0005, imu_ticks=4, attitude_ticks=6, position_ticks=20, latency_s=0.0)

    def test_thrust_vector_to_attitude_requires_floor_when_passed_vehicle_params(
        self,
        vehicle: VehicleParams,
    ) -> None:
        with pytest.raises(ValueError, match="min_specific_force_g"):
            thrust_vector_to_attitude(np.zeros(3), 0.0, vehicle)
        # Passing explicit min_specific_force_g works cleanly
        thrust, _, _ = thrust_vector_to_attitude(
            np.zeros(3), 0.0, vehicle, min_specific_force_g=0.1
        )
        assert thrust == pytest.approx(vehicle.hover_thrust)

    def test_load_params_falls_back_to_packaged_resource_when_repo_config_absent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import quadpoc.params as params_mod

        # Simulate non-editable wheel install where repo-root configs/vehicle.yaml does not exist
        packaged_dir = tmp_path / "pkg"
        (packaged_dir / "data").mkdir(parents=True)
        (packaged_dir / "data" / "vehicle.yaml").write_text(
            DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        monkeypatch.setattr(
            params_mod, "DEFAULT_CONFIG_PATH", tmp_path / "missing" / "vehicle.yaml"
        )
        monkeypatch.setattr(params_mod.resources, "files", lambda _pkg: packaged_dir)

        loaded = params_mod.load_params()
        assert loaded.vehicle.mass == pytest.approx(0.50)

    def test_pyproject_force_includes_vehicle_yaml_in_wheel(self) -> None:
        import tomllib

        pyproject = DEFAULT_CONFIG_PATH.parents[1] / "pyproject.toml"
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        force_inc = (
            data.get("tool", {})
            .get("hatch", {})
            .get("build", {})
            .get("targets", {})
            .get("wheel", {})
            .get("force-include", {})
        )
        assert force_inc.get("configs/vehicle.yaml") == "quadpoc/data/vehicle.yaml"
