"""Unit tests for the reusable PID controller (ch07_control.tex)."""

from __future__ import annotations

import math

import pytest

from quadpoc.controllers import PID, PIDConfig


class TestPIDDerivativeAndFiltering:
    """Derivative on measurement (eq:pid_dom), backward difference (eq:pid_disc), and D filter."""

    @pytest.mark.parametrize("step_ref", [0.5, 1.0, -2.5])
    def test_derivative_on_measurement_has_no_setpoint_kick(self, step_ref: float) -> None:
        # Arrange
        pid = PID(PIDConfig(kp=10.0, ki=0.0, kd=5.0))
        dt = 0.001
        pid.step(ref=0.0, meas=0.0, dt=dt)

        # Act
        out = pid.step(ref=step_ref, meas=0.0, dt=dt)

        # Assert
        assert out.d == 0.0
        assert out.p == pytest.approx(10.0 * step_ref)
        assert out.u == pytest.approx(10.0 * step_ref)

    @pytest.mark.parametrize(("kd", "slope", "dt"), [(4.0, 3.5, 0.002), (1.5, -2.0, 0.001)])
    def test_backward_difference_matches_direct_rate(
        self,
        kd: float,
        slope: float,
        dt: float,
    ) -> None:
        # Arrange
        pid_diff = PID(PIDConfig(kp=0.0, ki=0.0, kd=kd))
        pid_rate = PID(PIDConfig(kp=0.0, ki=0.0, kd=kd))
        pid_diff.step(ref=0.0, meas=0.0, dt=dt)
        pid_rate.step(ref=0.0, meas=0.0, dt=dt, meas_dot=slope)

        # Act
        out_diff = pid_diff.step(ref=0.0, meas=slope * dt, dt=dt)
        out_rate = pid_rate.step(ref=0.0, meas=slope * dt, dt=dt, meas_dot=slope)

        # Assert
        assert out_diff.d == pytest.approx(-kd * slope, rel=1e-12)
        assert out_diff.d == pytest.approx(out_rate.d, rel=1e-12)

    @pytest.mark.parametrize(("f_c", "dt"), [(50.0, 0.001), (80.0, 0.0005)])
    def test_d_term_first_order_filter_response(self, f_c: float, dt: float) -> None:
        # Arrange
        kd = 2.0
        pid = PID(PIDConfig(kp=0.0, ki=0.0, kd=kd, d_cutoff_hz=f_c))
        alpha = dt / (dt + 1.0 / (2.0 * math.pi * f_c))
        expected = 0.0

        # Act / Assert
        for _ in range(25):
            out = pid.step(ref=0.0, meas=0.0, dt=dt, meas_dot=1.0)
            expected = expected + alpha * (-kd * 1.0 - expected)
            assert out.d == pytest.approx(expected, rel=1e-12)


class TestPIDFeedforwardAndAntiWindup:
    """Setpoint weighting, feedforward, and external mixer saturation feedback (sec:windup)."""

    @pytest.mark.parametrize(
        ("kp", "beta", "kf", "ref", "meas", "ref_dot"),
        [
            (10.0, 0.5, 2.0, 2.0, 0.4, 3.0),
            (5.0, 1.0, 0.0, -1.0, 0.5, 4.0),
            (8.0, 0.0, 1.5, 3.0, 1.0, -2.0),
        ],
    )
    def test_setpoint_weighting_and_feedforward(
        self,
        kp: float,
        beta: float,
        kf: float,
        ref: float,
        meas: float,
        ref_dot: float,
    ) -> None:
        # Arrange
        pid = PID(PIDConfig(kp=kp, beta=beta, kf=kf))

        # Act
        out = pid.step(ref=ref, meas=meas, dt=0.01, meas_dot=0.0, ref_dot=ref_dot)

        # Assert
        expected_p = kp * (beta * ref - meas)
        expected_ff = kf * ref_dot
        assert out.p == pytest.approx(expected_p)
        assert out.ff == pytest.approx(expected_ff)
        assert out.u == pytest.approx(expected_p + expected_ff)

    @pytest.mark.parametrize(
        ("ref", "u_applied", "expected_integral"),
        [
            (1.0, None, 0.0),
            (2.0, 1.0, 10.0 * 2.0 * 0.01 + 5.0 * (1.0 - 2.0) * 0.01),
        ],
    )
    def test_external_saturation_notification_adjusts_integral(
        self,
        ref: float,
        u_applied: float | None,
        expected_integral: float,
    ) -> None:
        # Arrange
        dt = 0.01
        pid = PID(PIDConfig(kp=1.0, ki=10.0, kb=5.0, anti_windup="backcalc"))
        pid.step(ref=ref, meas=0.0, dt=dt)

        # Act
        pid.notify_saturation(True, u_applied=u_applied)

        # Assert
        assert pid.state.integral == pytest.approx(expected_integral)

    def test_zero_ki_controller_never_accumulates_integral_under_saturation(self) -> None:
        # Arrange
        pid = PID(PIDConfig(kp=2.0, ki=0.0, kb=20.0, u_min=-1.0, u_max=1.0, anti_windup="backcalc"))

        # Act
        out = pid.step(ref=5.0, meas=0.0, dt=0.01)
        pid.notify_saturation(True, u_applied=0.5)

        # Assert
        assert out.saturated
        assert pid.state.integral == 0.0

    def test_invalid_config_and_dt_raise_and_reset_clears_state(self) -> None:
        # Arrange
        pid = PID(PIDConfig(kp=1.0, ki=5.0, kd=0.5, d_cutoff_hz=20.0))
        pid.step(ref=1.0, meas=0.2, dt=0.01, meas_dot=1.0)

        # Act
        pid.reset()

        # Assert
        assert pid.state.integral == 0.0
        assert pid.state.d_filtered == 0.0
        assert pid.state.prev_meas is None
        with pytest.raises(ValueError, match="u_min must be <= u_max"):
            PID(PIDConfig(kp=1.0, u_min=2.0, u_max=1.0))
        with pytest.raises(ValueError, match="Unsupported anti_windup"):
            PID(PIDConfig(kp=1.0, anti_windup="invalid"))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="dt must be positive"):
            pid.step(ref=0.0, meas=0.0, dt=0.0)
