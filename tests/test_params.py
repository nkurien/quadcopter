"""Tests for parameter loading and derived vehicle quantities (tab:vehicle, tab:gains)."""

from __future__ import annotations

import math

import pytest

from quadpoc.params import Params, VehicleParams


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
