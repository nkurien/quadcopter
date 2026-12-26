# Embedded Firmware Ports (`ports/rust` & `ports/cpp`)

Single-precision (`f32`), allocation-free ports of the flight-controller core (`quadpoc`) for embedded targets:

- **Rust (`ports/rust`):** `#![no_std]`, `#![forbid(unsafe_code)]`, zero external dependencies.
- **C++17 (`ports/cpp`):** header-only, `-fno-exceptions -fno-rtti`, compiled with `-Wall -Wextra -Wpedantic -Wconversion -Wdouble-promotion -Wshadow -Werror`.

Parameter constants (`ports/rust/src/params.rs` and `ports/cpp/include/quadpoc/params.hpp`) and golden replay traces (`golden_traces/*.csv`) are generated from `configs/vehicle.yaml` via:

```bash
python -m quadpoc.golden
```

## Firmware Loop & Fault-Handling Contract

Both ports implement a bounded-hold fault contract so transient bad inputs never poison integrator/filter state and the core never cuts motors on its own:

1. **Hold-last-valid mixer command:** Maintain `last_valid_omega` across ticks and pass it into `mix_with_fallback(...)` (Rust) or `quadpoc::mix(..., last_valid_omega)` (C++). Update `last_valid_omega` only when `mix_out.valid` is `true`. On a non-finite wrench, the mixer holds `last_valid_omega` (or hover thrust if none exists yet) with `valid == false`.
2. **IMU vs. auxiliary-sensor isolation:** In `MahonyEstimator`, non-finite `yaw`, `pos`, or `vel` is treated as missing and counted via `aux_fault_count` without freezing gyro integration. Only non-finite IMU data (`t`, `gyro`, `accel`) or `dt <= 0` triggers the bounded-hold IMU fault timer (`rates.max_fault_hold_s`, default `5 ms`).
3. **Per-loop controller fault timers:** `AttitudeRateController` (`attitude_fault`, `rate_fault`, `5 ms` limit) and `CascadedController` (`position_fault`, `50 ms` limit for the 100 Hz loop) track bad-input hold durations independently. Exceeding a loop's limit sets its `latched` flag (and the aggregate `fault_latched()`), which stays set until an explicit `reset()` while normal control resumes immediately once valid data returns.
4. **Position loss flag:** `MahonyEstimator::position_lost` raises whenever no valid position fix arrives within `estimator.pos_aiding_timeout_s` (whether position drops out mid-flight, never arrives, or position aiding is disabled) and clears on the next valid position sample.

### C++17 1 kHz Tick Example

```cpp
const auto& p = quadpoc::kDefaultParams;
quadpoc::MahonyEstimator est(p, /*use_pos_aiding=*/true);
quadpoc::CascadedController ctrl(p, quadpoc::AntiWindupMode::Backcalc);
std::optional<std::array<float, 4>> last_valid_omega = std::nullopt;

// Inside the 1 kHz control ISR / task:
const auto state = est.update(meas, p.rates.dt_imu);
if (est.position_lost) {
    // Position fix timed out: drop out of position hold, level attitude, and descend gently.
    ctrl.q_ref = {1.0f, 0.0f, 0.0f, 0.0f};
    ctrl.t_cmd = 0.9f * p.vehicle.hover_thrust();
} else if (run_pos_100hz) {
    ctrl.update_position(state, p_ref, yaw_ref, p.rates.dt_position);
}
if (run_att_500hz) {
    ctrl.update_attitude(state, p.rates.dt_attitude);
}
const auto tau_cmd = ctrl.update_rate(state, p.rates.dt_imu);
const auto mix_out = quadpoc::mix(ctrl.t_cmd, tau_cmd, p.vehicle, true, last_valid_omega);
if (mix_out.valid) {
    last_valid_omega = mix_out.omega_cmd;
}
ctrl.notify_saturation(mix_out.saturated, mix_out.tau_achieved);

// Outer supervisor handles latched sensor/controller faults separately from position loss:
if (est.fault_latched || ctrl.fault_latched() || !mix_out.valid) {
    // Transition flight mode / failsafe at supervisor layer.
}
```

(See `ports/rust/src/lib.rs` for the equivalent Rust `#![no_std]` doc-tested example.)

## Build & Verification

```bash
# Rust
cargo fmt --manifest-path ports/rust/Cargo.toml --check
cargo clippy --manifest-path ports/rust/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path ports/rust/Cargo.toml

# C++17 (release + ASan/UBSan)
make -C ports/cpp test
make -C ports/cpp test-san
```
