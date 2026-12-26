"""Tests for seed preservation, archive reproducibility metadata, and sim input guards (P1.2)."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess

import numpy as np
import pytest

from quadpoc.controllers import PID, AttitudeRateController, PIDConfig
from quadpoc.estimator import MahonyEstimator
from quadpoc.params import Params
from quadpoc.sensors import SensorSuite
from quadpoc.sim import (
    RunArchive,
    get_git_revision,
    load_archive,
    run_attitude_sim,
    run_one_axis,
    run_rate_sim,
    run_scenario_s5,
    run_scenario_s6,
    run_scenario_s8,
    run_sim,
    save_archive,
)


class TestSeedPreservation:
    """Simulators must preserve caller-provided SensorSuite seeds when seed is omitted."""

    def test_run_sim_preserves_sensor_suite_seed(self, params: Params) -> None:
        p0 = np.array([0.0, 0.0, 1.0])
        a7 = run_sim(
            params,
            p_ref_fn=lambda _t: p0,
            t_end=0.05,
            sensors=SensorSuite(params, seed=7),
            estimator=MahonyEstimator(params),
        )
        a99 = run_sim(
            params,
            p_ref_fn=lambda _t: p0,
            t_end=0.05,
            sensors=SensorSuite(params, seed=99),
            estimator=MahonyEstimator(params),
        )
        assert a7.metadata["seed"] == 7
        assert a99.metadata["seed"] == 99
        assert not np.allclose(a7.series["omega_hat"], a99.series["omega_hat"])

    def test_run_attitude_sim_preserves_sensor_suite_seed(self, params: Params) -> None:
        q0 = np.array([1.0, 0.0, 0.0, 0.0])
        a7 = run_attitude_sim(
            params,
            q_ref_fn=lambda _t: q0,
            t_end=0.05,
            sensors=SensorSuite(params, seed=7),
            estimator=MahonyEstimator(params),
        )
        a99 = run_attitude_sim(
            params,
            q_ref_fn=lambda _t: q0,
            t_end=0.05,
            sensors=SensorSuite(params, seed=99),
            estimator=MahonyEstimator(params),
        )
        assert a7.metadata["seed"] == 7
        assert a99.metadata["seed"] == 99
        assert not np.allclose(a7.series["omega_hat"], a99.series["omega_hat"])

    def test_run_rate_sim_preserves_sensor_suite_seed(self, params: Params) -> None:
        w0 = np.zeros(3)
        a7 = run_rate_sim(
            params,
            omega_ref_fn=lambda _t: w0,
            t_end=0.05,
            sensors=SensorSuite(params, seed=7),
        )
        a99 = run_rate_sim(
            params,
            omega_ref_fn=lambda _t: w0,
            t_end=0.05,
            sensors=SensorSuite(params, seed=99),
        )
        assert a7.metadata["seed"] == 7
        assert a99.metadata["seed"] == 99
        assert not np.allclose(a7.series["tau_cmd"], a99.series["tau_cmd"])


class TestReproducibleRunMetadata:
    """Archives must capture all effective scenario, sensor, controller, and git metadata."""

    def test_s5_logs_injected_gyro_bias_and_controller_options(self, params: Params) -> None:
        bias_deg = (1.5, -1.0, 0.5)
        arch = run_scenario_s5(params, gyro_bias_deg_s=bias_deg, t_end=0.05, seed=3)
        assert arch.metadata["seed"] == 3
        sens_meta = arch.metadata["sensors"]
        np.testing.assert_allclose(
            sens_meta["gyro_bias_init"],
            [math.radians(b) for b in bias_deg],
            atol=1e-12,
        )
        ctrl_meta = arch.metadata["controller"]
        assert ctrl_meta["anti_windup"] == "backcalc"
        assert ctrl_meta["enable_rate_integrator"] is True

    def test_s6_logs_thrust_step_desaturate_and_anti_windup(self, params: Params) -> None:
        arch = run_scenario_s6(
            params,
            anti_windup="clamp",
            step_deg=45.0,
            thrust_fraction=0.90,
            desaturate=False,
            t_end=0.05,
        )
        sp = arch.metadata["scenario_params"]
        assert sp["step_deg"] == pytest.approx(45.0)
        assert sp["thrust_fraction"] == pytest.approx(0.90)
        assert sp["T_cmd"] == pytest.approx(0.90 * 4.0 * params.vehicle.t_max_per_motor)
        assert sp["desaturate"] is False
        assert sp["anti_windup"] == "clamp"
        assert arch.metadata["controller"]["anti_windup"] == "clamp"

    def test_s8_logs_zero_effective_latency(self, params: Params) -> None:
        arch = run_scenario_s8(
            params, tau_m=0.02, kp=0.1, kd=0.02, yaw_kp=0.2, yaw_kd=0.08, t_end=0.02
        )
        assert arch.metadata["latency_s"] == pytest.approx(0.0)
        assert arch.metadata["yaw_kp"] == pytest.approx(0.2)
        assert arch.metadata["yaw_kd"] == pytest.approx(0.08)

    def test_ceil_ticks_avoids_floating_point_overshoot(self) -> None:
        from quadpoc.params import ceil_ticks

        # 0.0003 / 0.0001 == 3.0000000000000004 in IEEE-754 (raw math.ceil gives 4)
        assert ceil_ticks(0.0003, 0.0001) == 3
        assert ceil_ticks(0.003, 0.0005) == 6
        assert ceil_ticks(0.0, 0.0005) == 0
        assert ceil_ticks(0.00031, 0.0001) == 4

    def test_get_git_revision_anchors_to_repo_root_and_flags_dirty(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls: list[tuple[list[str], Path | None]] = []

        def fake_check_output(cmd, **kwargs):
            calls.append((list(cmd), kwargs.get("cwd")))
            if "rev-parse" in cmd:
                return "abc1234\n"
            return " M src/quadpoc/sim.py\n"

        get_git_revision.cache_clear()  # type: ignore[attr-defined]
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(subprocess, "check_output", fake_check_output)

        rev = get_git_revision()
        get_git_revision.cache_clear()  # type: ignore[attr-defined]

        assert rev == "abc1234-dirty"
        assert all(cwd is not None and Path(cwd) != tmp_path for _, cwd in calls)

    def test_get_git_revision_returns_package_version_when_installed_in_other_repo(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import quadpoc.sim as sim_mod

        # Simulate wheel installed in a venv inside an unrelated git repo
        other_repo = tmp_path / "other_repo"
        (other_repo / ".git").mkdir(parents=True)
        fake_site_root = other_repo / ".venv" / "lib" / "python3.12"
        fake_site_root.mkdir(parents=True)

        def fail_if_git_called(*_args, **_kwargs):
            raise AssertionError("git must not be called outside the quadpoc source checkout")

        get_git_revision.cache_clear()  # type: ignore[attr-defined]
        monkeypatch.setattr(sim_mod, "_REPO_ROOT", fake_site_root)
        monkeypatch.setattr(subprocess, "check_output", fail_if_git_called)

        rev = get_git_revision()
        get_git_revision.cache_clear()  # type: ignore[attr-defined]

        assert rev.startswith("pkg-")

    def test_archive_logs_sensor_suite_own_noise_params(self, params: Params) -> None:
        import dataclasses

        custom_sens = dataclasses.replace(params.sensors, gyro_noise_density=0.05)
        custom_params = dataclasses.replace(params, sensors=custom_sens)
        suite = SensorSuite(custom_params, seed=5)
        arch = run_sim(
            params,
            p_ref_fn=lambda _t: np.array([0.0, 0.0, 1.0]),
            t_end=0.02,
            sensors=suite,
            estimator=MahonyEstimator(params),
        )
        assert arch.metadata["sensors"]["gyro_noise_density"] == pytest.approx(0.05)
        assert arch.metadata["sensors"]["accel_noise_density"] == pytest.approx(
            custom_sens.accel_noise_density
        )

    def test_save_archive_guards_reserved_key_and_serializes_numpy_and_path(
        self,
        tmp_path: Path,
    ) -> None:
        bad = RunArchive(metadata={}, series={"__metadata__": np.array([1.0])})
        with pytest.raises(ValueError, match="__metadata__"):
            save_archive(bad, tmp_path / "bad.npz")

        good = RunArchive(
            metadata={
                "scalar_f": np.float64(1.25),
                "scalar_i": np.int64(7),
                "path": tmp_path / "cfg.yaml",
                "arr": np.array([1.0, 2.0]),
            },
            series={"t": np.array([0.0, 0.5])},
        )
        out = save_archive(good, tmp_path / "good.npz")
        loaded = load_archive(out)
        assert loaded.metadata["scalar_f"] == pytest.approx(1.25)
        assert loaded.metadata["scalar_i"] == 7
        assert loaded.metadata["path"] == str(tmp_path / "cfg.yaml")
        assert loaded.metadata["arr"] == [1.0, 2.0]


class TestSimArgumentValidation:
    """Sim entry points must reject negative t_end, negative latency_s, and dt <= 0."""

    def test_invalid_sim_arguments_raise_value_error(self, params: Params) -> None:
        pid = PID(PIDConfig(kp=1.0))
        with pytest.raises(ValueError, match="t_end"):
            run_one_axis(pid, ref_fn=lambda _t: 0.0, inertia=1.0, damping=0.0, dt=0.001, t_end=-1.0)
        with pytest.raises(ValueError, match="dt"):
            run_one_axis(pid, ref_fn=lambda _t: 0.0, inertia=1.0, damping=0.0, dt=0.0, t_end=0.1)
        with pytest.raises(ValueError, match="t_end"):
            run_attitude_sim(params, q_ref_fn=lambda _t: np.array([1.0, 0.0, 0.0, 0.0]), t_end=-0.1)
        with pytest.raises(ValueError, match="latency_s"):
            run_attitude_sim(
                params,
                q_ref_fn=lambda _t: np.array([1.0, 0.0, 0.0, 0.0]),
                t_end=0.01,
                latency_s=-0.001,
                controller=AttitudeRateController(params),
            )
        with pytest.raises(ValueError, match="latency_s"):
            run_rate_sim(params, omega_ref_fn=lambda _t: np.zeros(3), t_end=0.01, latency_s=-0.001)
        with pytest.raises(ValueError, match="t_end"):
            run_sim(params, p_ref_fn=lambda _t: np.zeros(3), t_end=-0.5)
        with pytest.raises(ValueError, match="latency_s"):
            run_sim(params, p_ref_fn=lambda _t: np.zeros(3), t_end=0.01, latency_s=-0.01)
        with pytest.raises(ValueError, match="t_end"):
            run_scenario_s8(params, tau_m=0.02, kp=0.1, kd=0.02, t_end=-0.1)
