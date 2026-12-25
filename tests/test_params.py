"""Tests for parameter loading and derived vehicle quantities (tab:vehicle, tab:gains)."""

from __future__ import annotations

import math

import pytest

from quadpoc.params import load_params


def test_reference_vehicle_derived_quantities() -> None:
    params = load_params()
    v = params.vehicle

    assert v.gravity == pytest.approx(9.81)
    assert v.mass == pytest.approx(0.50)
    assert v.arm_length == pytest.approx(0.125)
    assert v.a == pytest.approx(0.125 / math.sqrt(2.0), rel=1e-12)
    assert v.kappa == pytest.approx(0.016, rel=1e-12)
    assert v.hover_thrust_per_motor == pytest.approx(0.50 * 9.81 / 4.0, rel=1e-12)
    assert v.omega_hover == pytest.approx(2021.75666, rel=1e-5)
    assert v.t_max_per_motor == pytest.approx(2.70, rel=1e-12)
    assert v.twr == pytest.approx(4.0 * 2.70 / (0.50 * 9.81), rel=1e-12)


def test_default_gains_and_scheduler_rates() -> None:
    params = load_params()

    assert params.gains.rate.kp == pytest.approx((0.080, 0.080, 0.148))
    assert params.gains.rate.ki == pytest.approx((0.20, 0.20, 0.0))
    assert params.gains.attitude.kp == pytest.approx((8.0, 8.0, 3.0))
    assert params.gains.velocity.kp == pytest.approx((2.0, 2.0, 4.0))
    assert params.gains.velocity.ki == pytest.approx((0.5, 0.5, 2.0))
    assert params.gains.position.kp == pytest.approx((0.5, 0.5, 1.0))

    r = params.rates
    assert r.dt == pytest.approx(0.0005)
    assert r.dt_imu == pytest.approx(0.001)
    assert r.dt_attitude == pytest.approx(0.002)
    assert r.dt_position == pytest.approx(0.010)
    assert r.latency_s == pytest.approx(0.003)
