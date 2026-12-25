# Quadcopter PoC

A first-principles Python proof-of-concept for 6-DOF quadcopter flight dynamics, state estimation, and cascaded PID control. The specification lives in the accompanying LaTeX theory document (`docs/quadcopter_theory_poc_design.pdf`); every module implements and tests those equations directly, structured so the controller, mixer, and estimator can later be ported mechanically to C++ or Rust for flight hardware.

## Goals

1. **6-DOF rigid-body simulation** with quadratic rotor aerodynamics, first-order motor lag, and actuator saturation.
2. **Realistic sensing and estimation** (noisy, biased IMU with latency; complementary, Mahony, and Kalman estimators).
3. **Cascaded flight control** (`rate -> attitude -> velocity -> position` with altitude hold) built around one reusable `PID` core.
4. **Faithful failure modes** — motor lag, loop delay, D-term noise amplification, integral windup, and mixer saturation.
5. **Embedded portability** — pure controller/mixer/estimator functions over small explicit state structs, ready for golden-trace validation against a C++ or Rust port.

## Theory Specification

- Human-readable PDF: [`docs/quadcopter_theory_poc_design.pdf`](docs/quadcopter_theory_poc_design.pdf)
- LaTeX source (12 chapters + 2 appendices): [`docs/theory/main.tex`](docs/theory/main.tex)
- Reference figure generator & numeric equation checks: [`docs/theory/figs/make_figures.py`](docs/theory/figs/make_figures.py), [`docs/theory/figs/verify.py`](docs/theory/figs/verify.py)

Rebuild the PDF (requires XeLaTeX and Latin Modern fonts):

```bash
cd docs/theory && latexmk -xelatex main.tex
```

## Conventions & Reference Vehicle

All physical parameters live in [`configs/vehicle.yaml`](configs/vehicle.yaml) in **SI units** (degrees appear only in labelled plots):

- **World frame:** East-North-Up style (`z` up, gravity `-g * e3`, `g = 9.81 m/s²`).
- **Body frame:** Forward-Left-Up (`x` forward, `y` left, `z` up along thrust axis; right-handed).
- **Attitude:** Hamilton unit quaternion, **scalar first** `(w, x, y, z)`, body-to-world. ZYX Euler angles (`R = Rz(psi) @ Ry(theta) @ Rx(phi)`) with **positive pitch = nose down**.
- **Angular velocity:** `omega = (p, q, r)` in the **body** frame (`q_dot = 0.5 * q ⊗ (0, omega)`).
- **X-frame motors (top view):** `M1` front-left `(a, a)` CCW, `M2` rear-left `(-a, a)` CW, `M3` rear-right `(-a, -a)` CCW, `M4` front-right `(a, -a)` CW, with `a = ell / sqrt(2)`.
- **Reference 5-inch class quad:** `m = 0.50 kg`, `ell = 0.125 m`, `J = diag(3.0e-3, 3.0e-3, 5.5e-3) kg·m²`, `k_T = 3.0e-7`, `k_Q = 4.8e-9`, `tau_m = 20 ms`, `omega_max = 3000 rad/s` (derived hover `~2022 rad/s`, `T_max = 2.70 N/motor`, `TWR = 2.2`).
- **Multi-rate schedule:** physics RK4 at `0.5 ms` (2 kHz); IMU + rate loop + mixer at `1 kHz`; attitude loop at `500 Hz`; velocity/position/altitude at `100 Hz`.

## Project Layout

```text
quadcopter-poc/
├── configs/
│   └── vehicle.yaml          # Single source of truth for all parameters
├── docs/
│   ├── quadcopter_theory_poc_design.pdf
│   └── theory/               # LaTeX specification & verification scripts
├── src/quadpoc/
│   ├── params.py             # Config loader & derived vehicle quantities
│   ├── attitude.py           # Quaternions, SO(3), ZYX Euler & kinematics
│   ├── dynamics.py           # Nonlinear 6-DOF rigid-body model (RK4 / q-exp)
│   ├── motor.py              # Forward mixer M, quadratic thrust, first-order motor lag
│   ├── mixer.py              # Orthogonal inverse mixer & yaw-first desaturation
│   ├── controllers.py        # Reusable PID (D-on-meas, D filter, anti-windup)
│   ├── sim.py                # RK4 stepper, one-axis sim, reproducible .npz log archives
│   └── analysis.py           # Margins, Routh/LQR checks, log-driven plotting
├── tests/                    # Parametrised A-A-A analytic verification suite
└── pyproject.toml
```

*(Upcoming modules: `sensors.py`, `estimator.py`, and full multi-rate 6-DOF closed-loop scheduling in `sim.py`.)*

## Quickstart

Create a virtual environment and install dependencies (core simulator uses only `numpy` and `pyyaml`; `scipy` and `matplotlib` are used for analysis and plotting):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[analysis,dev]"
```

Run the analytic test suite and Ruff checks:

```bash
pytest -v
ruff check src tests
ruff format --check src tests
```

Reproduce the Milestone M0 logs and figures (`fig_pid_terms.pdf`, `fig_windup.pdf`, `fig_bode.pdf`) under `runs/m0/`:

```bash
python -m quadpoc.analysis
```

## Roadmap

- [x] **M0 — One-axis simulator:** Reusable PID, Routh-Hurwitz (`eq:routh_pid`) & LQR (`eq:lqr_pd`) verification, reproducible `.npz` logs, and log-driven reproduction of `fig_pid_terms`, `fig_windup`, and `fig_bode`.
- [x] **M1 — Open-loop 6-DOF plant:** `attitude.py`, `dynamics.py`, `motor.py`, `mixer.py` verified against analytic invariants (free fall, hover, torque-free energy/`|L|` conservation, constant torque, linearisation agreement, motor step, mixer round-trip & desaturation).
- [ ] **M2 — Rate & attitude control:** `Perfect` estimator, multi-rate 6-DOF loop, scenarios **S1** (hover) & **S2** (10° roll step vs ~0.37 s linear settling prediction), and 3-D animation.
- [ ] **M3 — Sensors & estimators:** Noisy/biased IMU model, complementary filter, Mahony filter on `SO(3)`, two-state Kalman filter, scenario **S5**.
- [ ] **M4 — Realism:** D-term filtering, ring-buffer latency, saturation & anti-windup under large steps (**S6**), latency sweep (**S7**), motor-lag stability boundary sweep (**S8**).
- [ ] **M5 — Position control:** Thrust-vector attitude reference (`eq:Rdes`), velocity & position loops, scenarios **S3** (1 m step) & **S4** (lateral gust rejection).
- [ ] **M6 — Analysis tooling:** Automatic linearisation, Bode plots, and predicted vs simulated step comparisons.
- [ ] **M7 — C++ / Rust port:** Embedded-friendly port of controller, mixer, and estimator validated via golden-trace replay against Python logs.
- [ ] **M8 — Hardware:** Parameter identification (bifilar pendulum, thrust stand, Allan deviation), pivoted test rig, and small real quadcopter flight.
