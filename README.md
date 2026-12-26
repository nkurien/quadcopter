# quadcopter-poc

Python simulator and cascaded PID flight controller for a 6-DOF quadcopter.

The theory document in [`docs/quadcopter_theory_poc_design.pdf`](docs/quadcopter_theory_poc_design.pdf) is the specification. Every module implements the equations derived there and is tested against analytic results before moving on. The controller, mixer, and estimator are kept as pure functions with small explicit state so they can later be ported to C++ or Rust and flown on a small real quad.

## Setup

Core simulation depends only on `numpy` and `pyyaml`. Analysis and plotting use `scipy` and `matplotlib`.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[analysis,dev]"
```

Run tests and lint checks:

```bash
pytest -v
pytest --cov=quadpoc --cov-report=term-missing
ruff check src tests
ruff format --check src tests
```

Regenerate the M0 logs and figures (`runs/m0/figs/`):

```bash
python -m quadpoc.analysis
```

Run the Rust `#![no_std]` and C++17 (`-fno-exceptions -fno-rtti`) controller ports and golden-trace replay tests:

```bash
python -m quadpoc.golden
cargo test --manifest-path ports/rust/Cargo.toml
cargo clippy --manifest-path ports/rust/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path ports/rust/Cargo.toml --check
make -C ports/cpp test
```

Rebuild the theory PDF from LaTeX (needs XeLaTeX and Latin Modern fonts):

```bash
cd docs/theory && latexmk -xelatex main.tex
```

## Layout

- [`configs/vehicle.yaml`](configs/vehicle.yaml): vehicle parameters, default gains, loop rates, sensor noise, and M0 benchmarks.
- [`docs/theory/`](docs/theory/): LaTeX source (12 chapters, 2 appendices) plus [`make_figures.py`](docs/theory/figs/make_figures.py) and [`verify.py`](docs/theory/figs/verify.py).
- `src/quadpoc/`:
  - `params.py`: config loader and derived vehicle quantities.
  - `attitude.py`: Hamilton quaternions (scalar first), `SO(3)` matrices, ZYX Euler angles, kinematics.
  - `dynamics.py`: 6-DOF rigid-body ODE (`f(x, T, tau, params)`) and RK4 / quaternion-exponential steppers.
  - `motor.py`: X-frame mixing matrix `M`, quadratic thrust model, first-order motor lag.
  - `mixer.py`: orthogonal inverse mixer and shift-then-scale desaturation (yaw scaled first).
  - `sensors.py`: seeded IMU (gyro noise/bias random walk, accelerometer specific force) and external position/yaw sensors.
  - `estimator.py`: `PerfectEstimator`, `ComplementaryEstimator`, `MahonyEstimator` on `SO(3)`, two-state `ComplementaryKFEstimator`, and translational `(p, v)` Kalman filter.
  - `controllers.py`: single `PID` class, `AttitudeRateController`, `SingleLoopPDController`, thrust-vector law (`eq:Rdes`), and full 4-layer `CascadedController`.
  - `sim.py`: RK4 integrator, one-axis and full multi-rate 6-DOF simulators (`run_sim`), ring-buffer latency, scenarios S1-S8, `.npz` archive logging.
  - `analysis.py`: automatic 12/16-state hover linearisation, Routh/LQR checks, cascade Bode & margins, predicted-vs-simulated comparisons, log-only plots and 3-D animation.
  - `golden.py`: golden-trace CSV exporter (`golden_traces/`) and static config generator for embedded ports.
- `ports/rust/`: `#![no_std]`, zero-allocation `f32` Rust port of the controller, mixer, and Mahony estimator verified against `golden_traces/`.
- `ports/cpp/`: header-only C++17 (`-fno-exceptions -fno-rtti`, `float`) port verified against the same `golden_traces/`.
- `tests/`: parametrised unit and analytic tests.

## Conventions

- World frame: `x`/`y` horizontal, `z` up (`g = 9.81 m/s^2` along `-z`).
- Body frame: `x` forward, `y` left, `z` up (thrust axis), right-handed.
- Euler angles: ZYX (`Rz(yaw) @ Ry(pitch) @ Rx(roll)`). Positive pitch is nose down.
- Quaternion: Hamilton, scalar first `(w, x, y, z)`, body-to-world.
- Units: SI everywhere; degrees only in labelled plots.
- Reference vehicle (5-inch class, illustrative): `m = 0.50 kg`, `ell = 0.125 m`, `J = diag(3.0e-3, 3.0e-3, 5.5e-3) kg m^2`, `tau_m = 20 ms`, `omega_max = 3000 rad/s` (hover ~2022 rad/s, TWR 2.2).
- Loop rates: physics RK4 at 2 kHz (0.5 ms); IMU, rate loop, and mixer at 1 kHz; attitude at 500 Hz; velocity, position, and altitude at 100 Hz.

## Milestones

- [x] **M0**: one-axis simulator, Routh and LQR checks, reproduced `fig_pid_terms`, `fig_windup`, `fig_bode`.
- [x] **M1**: open-loop 6-DOF plant (`attitude.py`, `dynamics.py`, `motor.py`, `mixer.py`) and analytic tests.
- [x] **M2**: rate and attitude control with a `Perfect` estimator, scenarios S1 and S2, 3-D animation.
- [x] **M3**: noisy/biased IMU, complementary, Mahony, and 2-state Kalman filters, scenario S5.
- [x] **M4**: D filter, latency ring buffer, saturation and anti-windup, scenarios S6, S7, S8.
- [x] **M5**: thrust-vector attitude reference, velocity and position loops, scenarios S3 and S4.
- [x] **M6**: automatic linearisation, Bode plots, and predicted vs simulated step responses.
- [x] **M7**: `#![no_std]` Rust and C++17 (`-fno-exceptions -fno-rtti`) ports of controller, mixer, and estimator verified with shared golden-trace replay.
- [ ] **M8**: hardware parameter identification, test stand, first flights.
