"""Unit tests for the reusable PID controller (ch07_control.tex)."""

from __future__ import annotations

import math

import pytest

from quadpoc.controllers import (
    PID,
    AttitudeRateController,
    CascadedController,
    PIDConfig,
)
from quadpoc.estimator import StateEstimate
from quadpoc.params import load_params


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


class TestPIDFaultHandling:
    """Bounded-hold fault contract for non-finite inputs (P0.3)."""

    def test_single_nan_holds_last_output_and_recovers_immediately(self) -> None:
        # Arrange
        pid = PID(PIDConfig(kp=2.0, ki=5.0, kd=0.5, max_fault_hold_s=0.005))
        good1 = pid.step(ref=1.0, meas=0.2, dt=0.001)
        i_before = pid.state.integral

        # Act: inject one NaN sample, then resume good data
        bad = pid.step(ref=1.0, meas=float("nan"), dt=0.001)
        good2 = pid.step(ref=1.0, meas=0.2, dt=0.001)

        # Assert: held valid output without poisoning integrator, recovered cleanly
        assert good1.valid
        assert not bad.valid
        assert bad.u == pytest.approx(good1.u)
        assert pid.state.integral != pytest.approx(float("nan"))
        assert math.isfinite(pid.state.integral)
        assert good2.valid
        assert math.isfinite(good2.u)
        assert not pid.state.fault_active
        assert not pid.state.fault_latched
        assert pid.state.fault_count == 1
        assert i_before != 0.0

    def test_sustained_nan_exceeding_hold_limit_latches_fault_until_reset(self) -> None:
        # Arrange
        pid = PID(PIDConfig(kp=2.0, ki=5.0, max_fault_hold_s=0.005))
        first = pid.step(ref=1.0, meas=0.0, dt=0.001)

        # Act: 6 consecutive 1 ms NaN ticks (> 5 ms hold limit), then valid data returns
        for _ in range(6):
            out = pid.step(ref=1.0, meas=float("nan"), dt=0.001)
            assert not out.valid
            assert out.u == pytest.approx(first.u)

        assert pid.state.fault_active
        assert pid.state.fault_latched

        # Good data returns: normal control resumes immediately, latch stays set for supervisor
        resumed = pid.step(ref=1.0, meas=0.0, dt=0.001)
        assert resumed.valid
        assert math.isfinite(resumed.u)
        assert not pid.state.fault_active
        assert pid.state.fault_latched

        # Explicit reset clears the latch
        pid.reset()
        assert not pid.state.fault_latched
        assert pid.state.fault_count == 0


class TestPIDNotifySaturationEdgeCases:
    """Anti-windup double-count and clamp-desaturation edge cases (P0.4)."""

    def test_backcalc_does_not_double_count_internal_limits_and_external_notify(self) -> None:
        # Arrange: PID saturates internally at u_max=1.0, then receives u_applied=1.0
        pid = PID(PIDConfig(kp=1.0, ki=10.0, kb=5.0, u_min=-1.0, u_max=1.0, anti_windup="backcalc"))
        out = pid.step(ref=3.0, meas=0.0, dt=0.1)
        assert out.saturated
        i_after_step = pid.state.integral

        # Act: notifying with u_applied == out.u (and calling twice) must be a no-op
        pid.notify_saturation(True, u_applied=out.u)
        pid.notify_saturation(True, u_applied=out.u)

        # Assert
        assert pid.state.integral == pytest.approx(i_after_step, abs=1e-12)

    def test_clamp_mode_does_not_freeze_axis_when_u_applied_matches_command(self) -> None:
        # Arrange: simulates mixer collective-shift desaturation where tau_achieved == tau_cmd
        pid = PID(PIDConfig(kp=0.08, ki=0.20, kb=20.0, anti_windup="clamp"))
        out = pid.step(ref=1.0, meas=0.0, dt=0.001)
        i_before = pid.state.integral
        assert i_before > 0.0

        # Act: mixer reports saturated=True, but this axis received its exact requested command
        pid.notify_saturation(True, u_applied=out.u)

        # Assert: integrator must NOT be unwound on an unsaturated axis
        assert pid.state.integral == pytest.approx(i_before, abs=1e-12)


class TestPerLoopControllerFaultTimers:
    """Each cascade loop must maintain an independent fault timer and hold limit."""

    def test_attitude_fault_latches_despite_good_rate_ticks(self) -> None:
        # Arrange
        import numpy as np

        p = load_params()
        ctrl = AttitudeRateController(p)
        q_ref = np.array([1.0, 0.0, 0.0, 0.0])
        good_est = StateEstimate(p=np.zeros(3), v=np.zeros(3), q=q_ref.copy(), omega=np.zeros(3))
        bad_att_est = StateEstimate(
            p=np.zeros(3),
            v=np.zeros(3),
            q=np.array([float("nan"), 0.0, 0.0, 0.0]),
            omega=np.zeros(3),
        )
        ctrl.update_attitude(good_est, q_ref, p.rates.dt_attitude)

        # Act: 20 ms of NaN attitude at 500 Hz interleaved with good 1 kHz rate ticks
        for k in range(20):
            if k % 2 == 0:
                ctrl.update_attitude(bad_att_est, q_ref, p.rates.dt_attitude)
            ctrl.update_rate(good_est, p.rates.dt_imu)

        # Assert: good rate ticks must NOT reset the attitude loop's fault timer
        assert ctrl.attitude_fault.active
        assert ctrl.attitude_fault.latched
        assert not ctrl.rate_fault.latched
        assert ctrl.fault_latched

    def test_position_loop_uses_50ms_hold_limit_independently_of_inner_loops(self) -> None:
        # Arrange
        import numpy as np

        p = load_params()
        ctrl = CascadedController(p)
        p_ref = np.array([1.0, 0.0, 1.0])
        good_est = StateEstimate(
            p=np.array([0.0, 0.0, 1.0]),
            v=np.zeros(3),
            q=np.array([1.0, 0.0, 0.0, 0.0]),
            omega=np.zeros(3),
        )
        bad_pos_est = StateEstimate(
            p=np.array([float("nan"), 0.0, 1.0]),
            v=np.zeros(3),
            q=np.array([1.0, 0.0, 0.0, 0.0]),
            omega=np.zeros(3),
        )
        t0, q0 = ctrl.update_position(good_est, p_ref, 0.0, p.rates.dt_position)

        # Act 1: single bad 10 ms position tick must hold without latching (< 50 ms limit)
        t1, q1 = ctrl.update_position(bad_pos_est, p_ref, 0.0, p.rates.dt_position)
        assert t1 == pytest.approx(t0)
        np.testing.assert_array_equal(q1, q0)
        assert ctrl.position_fault.active
        assert not ctrl.position_fault.latched
        assert not ctrl.fault_latched

        # Act 2: 5 more bad 10 ms ticks (total 60 ms > 50 ms) interleaved with good inner loops
        for _ in range(5):
            for k in range(10):
                if k % 2 == 0:
                    ctrl.update_attitude(good_est, p.rates.dt_attitude)
                ctrl.update_rate(good_est, p.rates.dt_imu)
            ctrl.update_position(bad_pos_est, p_ref, 0.0, p.rates.dt_position)

        # Assert: position fault latches despite good inner ticks
        assert ctrl.position_fault.latched
        assert ctrl.fault_latched
        assert not ctrl.inner.attitude_fault.latched
        assert not ctrl.inner.rate_fault.latched
