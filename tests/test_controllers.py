"""Unit tests for the reusable PID controller (ch07_control.tex)."""

from __future__ import annotations

import math

import pytest

from quadpoc.controllers import PID, PIDConfig


def test_derivative_on_measurement_has_no_setpoint_kick() -> None:
    """A reference step with constant measurement must produce zero D term (eq:pid_dom)."""
    pid = PID(PIDConfig(kp=10.0, ki=0.0, kd=5.0))
    dt = 0.001

    out0 = pid.step(ref=0.0, meas=0.0, dt=dt)
    assert out0.d == 0.0

    # Step reference from 0 -> 1 rad while measurement stays 0
    out1 = pid.step(ref=1.0, meas=0.0, dt=dt)
    assert out1.d == 0.0
    assert out1.p == pytest.approx(10.0)
    assert out1.u == pytest.approx(10.0)


def test_backward_difference_matches_direct_rate() -> None:
    """Backward-difference derivative (eq:pid_disc) matches analytic ramp rate."""
    pid_diff = PID(PIDConfig(kp=0.0, ki=0.0, kd=4.0))
    pid_rate = PID(PIDConfig(kp=0.0, ki=0.0, kd=4.0))
    dt = 0.002
    slope = 3.5

    pid_diff.step(ref=0.0, meas=0.0, dt=dt)
    pid_rate.step(ref=0.0, meas=0.0, dt=dt, meas_dot=slope)

    out_diff = pid_diff.step(ref=0.0, meas=slope * dt, dt=dt)
    out_rate = pid_rate.step(ref=0.0, meas=slope * dt, dt=dt, meas_dot=slope)
    assert out_diff.d == pytest.approx(-4.0 * slope, rel=1e-12)
    assert out_diff.d == pytest.approx(out_rate.d, rel=1e-12)


def test_d_term_first_order_filter() -> None:
    """First-order D filter matches eq:dfilter exactly on a step in rate."""
    f_c = 50.0
    dt = 0.001
    kd = 2.0
    pid = PID(PIDConfig(kp=0.0, ki=0.0, kd=kd, d_cutoff_hz=f_c))

    alpha = dt / (dt + 1.0 / (2.0 * math.pi * f_c))
    expected = 0.0
    for _ in range(25):
        out = pid.step(ref=0.0, meas=0.0, dt=dt, meas_dot=1.0)
        expected = expected + alpha * (-kd * 1.0 - expected)
        assert out.d == pytest.approx(expected, rel=1e-12)


def test_setpoint_weighting_and_feedforward() -> None:
    pid = PID(PIDConfig(kp=10.0, beta=0.5, kf=2.0))
    out = pid.step(ref=2.0, meas=0.4, dt=0.01, meas_dot=0.0, ref_dot=3.0)
    assert out.p == pytest.approx(10.0 * (0.5 * 2.0 - 0.4))
    assert out.ff == pytest.approx(6.0)
    assert out.u == pytest.approx(out.p + out.ff)


def test_external_saturation_notification_unwinds_integral() -> None:
    """Mixer saturation feedback prevents integral growth when pushing into saturation."""
    dt = 0.01
    pid_flag = PID(PIDConfig(kp=1.0, ki=10.0, kb=5.0, anti_windup="backcalc"))
    pid_flag.step(ref=1.0, meas=0.0, dt=dt)
    assert pid_flag.state.integral == pytest.approx(0.1)
    pid_flag.notify_saturation(True)
    assert pid_flag.state.integral == pytest.approx(0.0)

    pid_applied = PID(PIDConfig(kp=1.0, ki=10.0, kb=5.0, anti_windup="backcalc"))
    out = pid_applied.step(ref=2.0, meas=0.0, dt=dt)
    # Without mixer saturation, integral increased by ki * e * dt = 0.2
    # With mixer limiting u_applied = 1.0 vs u_raw = 2.0, backcalc pulls integral by kb * (1 - 2) * dt = -0.05
    pid_applied.notify_saturation(True, u_applied=1.0)
    assert pid_applied.state.integral == pytest.approx(10.0 * 2.0 * dt + 5.0 * (1.0 - out.u_raw) * dt)
