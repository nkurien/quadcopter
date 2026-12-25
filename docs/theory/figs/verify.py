"""Numerical checks for claims made in the theory document."""
import numpy as np
from scipy.linalg import solve_continuous_are
from scipy import signal

np.set_printoptions(precision=5, suppress=True)

# ---- reference vehicle ------------------------------------------------------
m, g = 0.5, 9.81
ell = 0.125
a = ell / np.sqrt(2)
Ixx = Iyy = 3.0e-3
Izz = 5.5e-3
kT = 3.0e-7
kQ = 4.8e-9
kappa = kQ / kT
tau_m = 0.02
w_max = 3000.0
print("a =", a, " kappa =", kappa)
T_hover = m * g / 4
w_hover = np.sqrt(T_hover / kT)
print("hover thrust/motor", T_hover, " omega_hover", w_hover, "rpm", w_hover * 60 / 2 / np.pi)
T_max = kT * w_max**2
print("T_max/motor", T_max, " TWR", 4 * T_max / (m * g))
print("max roll torque (2 motors up, 2 at 0 -> full)", a * 2 * T_max)
print("max roll accel (rad/s^2)", a * 2 * T_max / Ixx)

# ---- mixer -----------------------------------------------------------------
M = np.array([[1, 1, 1, 1],
              [a, a, -a, -a],
              [-a, a, a, -a],
              [-kappa, kappa, -kappa, kappa]])
Minv = np.linalg.inv(M)
D = np.diag([4, 4 * a**2, 4 * a**2, 4 * kappa**2])
print("orthogonal rows check:", np.allclose(M @ M.T, D))
print("Minv == M^T D^-1:", np.allclose(Minv, M.T @ np.linalg.inv(D)))

# ---- LQR double integrator -------------------------------------------------
q, r = 4.0, 1.0
A = np.array([[0, 1], [0, 0.0]]); B = np.array([[0], [1.0]])
P = solve_continuous_are(A, B, np.diag([q, 0]), np.array([[r]]))
K = (B.T @ P) / r
rho = np.sqrt(q / r)
print("LQR K", K, " closed form", [rho, np.sqrt(2 * rho)])

# ---- stability bound with motor lag: Kp < Kd / tau ---------------------------
I = Ixx
for Kd in [0.02, 0.05]:
    for Kp in [0.5 * Kd / tau_m, 0.99 * Kd / tau_m, 1.05 * Kd / tau_m]:
        # I*tau s^3 + I s^2 + Kd s + Kp
        rts = np.roots([I * tau_m, I, Kd, Kp])
        print(f"Kd={Kd} Kp={Kp:.3f} bound={Kd/tau_m:.3f} max Re={rts.real.max():.4f}")

# ---- phase margin with lag + delay -----------------------------------------
Td = 0.003
for wc in [15, 20, 24, 30, 40]:
    pm = 90 - np.degrees(np.arctan(wc * tau_m)) - np.degrees(wc * Td)
    print("wc", wc, "PM", pm)
from scipy.optimize import brentq
f = lambda w: np.arctan(w * tau_m) + w * Td - np.radians(30)
print("wc for PM=60:", brentq(f, 1, 100))

# ---- cascade: zeta = 1/(2 sqrt(tau_c K)) ------------------------------------
for x in [0.1, 0.25, 0.5, 1.0]:
    print("K*tau_c =", x, " zeta =", 1 / (2 * np.sqrt(x)))

# ---- Routh boundary check for PID (b+Kd) Kp = Ki ----------------------------
b, Kd, Kp = 0.5, 8, 60
Ki_crit = (b + Kd) * Kp
for Ki in [0.9 * Ki_crit, 1.1 * Ki_crit]:
    rts = np.roots([1, b + Kd, Kp, Ki])
    print("Ki", Ki, "crit", Ki_crit, "max Re", rts.real.max())

# ---- RK4 amplification factor -----------------------------------------------
z = np.linspace(-3, 0, 7)
print("Euler |1+z|", np.abs(1 + z))
print("RK4 R(z)", 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24)
