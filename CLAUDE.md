# Quadcopter PoC

Python proof-of-concept for quadcopter flight dynamics, state estimation and cascaded PID control. The goal is to understand the theory end to end, then port the controller to C++ or Rust and eventually fly a small real quad.

The theory document is the specification. Code implements it; it does not reinvent it.

## Project layout

```
quadcopter-poc/
├── CLAUDE.md
├── docs/
│   ├── quadcopter_theory_poc_design.pdf   # for human reading
│   └── theory/                            # LaTeX source (extracted zip)
│       ├── main.tex
│       ├── chapters/ch01_intro.tex ... ch12_validation.tex, appA, appB
│       └── figs/make_figures.py, verify.py, *.pdf
├── configs/vehicle.yaml                   # single source of all parameters
├── src/quadpoc/                           # modules listed below
├── tests/
└── pyproject.toml
```

Read the `.tex` chapters, not the PDF. They are plain text, greppable, and every equation has a stable label (for example `eq:mixer_inv`). Cite equations in docstrings by label, not by number: numbers change when the document is rebuilt, labels do not.

Rebuild the PDF: `cd docs/theory && latexmk -xelatex main.tex` (needs XeLaTeX and Latin Modern fonts).

## Where to look

| Need | Chapter file |
|---|---|
| Frames, quaternions, Euler angles | `ch02_frames.tex` |
| Rigid-body equations, linearisation | `ch03_dynamics.tex` |
| Rotor model, motor lag, motor layout | `ch04_actuators.tex` |
| Mixer, saturation, desaturation | `ch05_allocation.tex` |
| IMU model, complementary / Mahony / Kalman | `ch06_estimation.tex` |
| PID, stability, margins, anti-windup | `ch07_control.tex` |
| Cascade, attitude law, thrust vector | `ch08_cascade.tex` |
| Gains, tuning procedure, predictions | `ch09_tuning.tex` |
| Integrators, scheduler, module table, tests | `ch11_simulation.tex` |
| Acceptance scenarios, milestones, porting | `ch12_validation.tex` |

## Conventions (do not change without updating the document)

- World frame: x/y horizontal, **z up**. Gravity is `-g * e3`, g = 9.81.
- Body frame: **x forward, y left, z up (thrust axis)**. Right-handed.
- Euler angles: ZYX, `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`. **Positive pitch is nose down.**
- Quaternion: Hamilton, **scalar first** `(w, x, y, z)`, body-to-world. Renormalise after integration.
- Angular velocity `omega = (p, q, r)` is in the **body** frame. `q_dot = 0.5 * q ⊗ (0, omega)`.
- SI units everywhere; degrees only in plots and labelled.
- Motors (top view): M1 front-left `(a, a)` CCW; M2 rear-left `(-a, a)` CW; M3 rear-right `(-a, -a)` CCW; M4 front-right `(a, -a)` CW. `a = ell / sqrt(2)`.
- Mixer: `[T, tau_x, tau_y, tau_z] = M @ [T1..T4]` with rows `[1,1,1,1]`, `[a,a,-a,-a]`, `[-a,a,a,-a]`, `[-k,k,-k,k]`, `k = kQ/kT`. Rows are orthogonal, so `M^-1 = M.T @ diag(4, 4a², 4a², 4k²)^-1`.

## Reference vehicle (illustrative, in `configs/vehicle.yaml`)

m = 0.50 kg, ell = 0.125 m, Jxx = Jyy = 3.0e-3, Jzz = 5.5e-3 kg·m², kT = 3.0e-7, kQ = 4.8e-9, motor lag tau_m = 0.020 s, omega_max = 3000 rad/s. Derived: hover omega ≈ 2022 rad/s, T_max = 2.70 N per motor, thrust-to-weight 2.2.

## Default gains and rates (ch09, ch08)

- Rate loop: Kω = 0.080 N·m·s/rad, Kiω = 0.20 N·m/rad (roll/pitch); yaw Kω = 0.148.
- Attitude P: 8 s⁻¹ (roll/pitch), 3 s⁻¹ (yaw). Velocity: Kvp = 2, Kvi = 0.5; position Kpp = 0.5. Vertical: Kvp = 4, Kvi = 2, Kpp = 1.0.
- Rule: each outer loop's bandwidth is at most about 1/4 of the next inner loop (`eq:cascade_rule`).
- Scheduler: physics RK4 at 0.5 ms; IMU + rate loop + mixer at 1 kHz; attitude loop 500 Hz; velocity/position/altitude 100 Hz. All rates are integer multiples of the base tick. Controller output is zero-order held.

## Module plan (`src/quadpoc/`)

`params.py`, `attitude.py`, `dynamics.py`, `motor.py`, `mixer.py`, `sensors.py`, `estimator.py`, `controllers.py`, `sim.py`, `analysis.py`. Responsibilities and interfaces are in the module table in `ch11_simulation.tex`.

## Design rules

1. **The controller never sees true state.** It gets the estimate and references only. A `Perfect` estimator exists as a named, deliberate exception for debugging.
2. `dynamics.py` is the only place the nonlinear model lives. Keep controller, mixer and estimator as pure functions of inputs plus a small explicit state (integrators, filter states), so they port to C++/Rust unchanged.
3. Single `PID` class reused by every loop: derivative on measurement, first-order D filter, optional feedforward, back-calculation anti-windup fed by the mixer's `saturated` flag and achieved torque (`tau_achieved`).
4. Mixer desaturation shifts collective thrust to preserve torque, then scales yaw first (`ch05`).
5. Seed every random generator. Every run writes config, seed and git revision with its log. Plots come from logs only.
6. All parameters come from the config file. No magic numbers in modules.
7. Dependencies: NumPy for the simulator; SciPy and Matplotlib for analysis and plots. Keep the core free of heavier dependencies.

## Testing

Write tests alongside each module, each against an **analytic** result (full table in `ch11_simulation.tex`): free fall, hover equilibrium, torque-free energy and |L| conservation, constant-torque rotation, motor step response (63.2% at tau_m), mixer round trip, attitude conversion round trips, linearised-model agreement, complementary-filter bias offset `b·tau`, closed-loop step vs predictions.

Closed-loop acceptance scenarios S1 to S8 are in `ch12_validation.tex`. Key prediction for S2: a small roll step has near-zero overshoot and a 2% settling time of about 0.37 s for the P rate loop (`Ki_omega = 0`) or 0.42 s with the default PI rate integrator (`Ki_omega = 0.20`), matching the linear model with motor lag and delay.

Run: `pytest -q`. A change that breaks an analytic test is a bug in the code or in the derivation: find out which, and fix the document too if it is the latter.

## Milestones

M0 one-axis sim reproducing the document figures · M1 rigid body + motors + mixer (open loop) · M2 rate/attitude control with perfect estimator · M3 sensors and estimators · M4 D term, filters, latency, saturation, anti-windup · M5 position control · M6 analysis tooling (Bode, predicted steps) · M7 C++/Rust port with golden-trace tests · M8 hardware.

Work one milestone at a time. Finish and test it before starting the next. Start with M0 unless told otherwise.

## Known caveats

- A drag-free quadcopter's accelerometer senses the thrust axis, not the vertical, so it is only a slow, low-gain tilt correction (`ch06`).
- Yaw is unobservable without a magnetometer; treat yaw as externally referenced.
- Parameters are illustrative until measured on hardware (`ch12` lists how).
- Do not use explicit Euler for attitude or oscillatory dynamics; it adds energy (`ch11`).

## Working agreements

- If the code and the document disagree, stop and say so rather than silently picking one.
- If a derivation looks wrong, show the check (a numeric test is ideal) before changing the document. `docs/theory/figs/verify.py` has examples.
- Prefer small, reviewable commits, one concern each.
- Ask before adding a dependency or changing a convention above.
