"""Generate all data-driven figures for the theory document."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, VIOLET, RED, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#d03b3b", "#898781"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6,
    "pdf.fonttype": 42, "figure.dpi": 150, "lines.linewidth": 1.6,
})
W = 6.3


# ----------------------------------------------------------------- Fig 1
def pid_sim(kp, ki, kd, b=0.5, T=4.0, dt=0.001, dist=-25.0, tdist=2.0, tstep=0.2, sp=10.0):
    n = int(T / dt)
    th = w = integ = 0.0
    t = np.arange(n + 1) * dt
    out = {k: np.zeros(n + 1) for k in ("th", "P", "I", "D", "r")}
    for k in range(n + 1):
        r = sp if t[k] >= tstep else 0.0
        e = r - th
        integ += e * dt
        P, I, D = kp * e, ki * integ, -kd * w
        tau = dist if t[k] >= tdist else 0.0
        out["th"][k], out["P"][k], out["I"][k], out["D"][k], out["r"][k] = th, P, I, D, r
        w += (P + I + D + tau - b * w) * dt
        th += w * dt
    return t, out


def fig_pid_terms():
    cfgs = [("P only", (60, 0, 0), ORANGE, "-"),
            ("P + D", (60, 0, 8), VIOLET, "--"),
            ("PID", (60, 30, 8), BLUE, "-")]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.9))
    for name, (kp, ki, kd), c, ls in cfgs:
        t, o = pid_sim(kp, ki, kd)
        ax[0].plot(t, o["th"], color=c, ls=ls, label=name)
    ax[0].plot(t, o["r"], color=GRAY, lw=1, ls=":", label="setpoint")
    ax[0].axvline(2.0, color=GRAY, lw=0.6)
    ax[0].text(2.05, 1.0, "disturbance", color=GRAY, fontsize=7)
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("angle (deg)")
    ax[0].set_ylim(-1, 22); ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False, fontsize=7, columnspacing=0.8, handlelength=1.6)
    t, o = pid_sim(60, 30, 8)
    ax[1].plot(t, o["P"], color=ORANGE, label="P term")
    ax[1].plot(t, o["I"], color=AQUA, ls="--", label="I term")
    ax[1].plot(t, o["D"], color=VIOLET, ls=":", label="D term")
    ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("command contribution (deg/s$^2$)")
    ax[1].set_ylim(-150, 650); ax[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=7)
    ax[1].axvline(2.0, color=GRAY, lw=0.6)
    fig.tight_layout()
    fig.savefig("fig_pid_terms.pdf"); plt.close(fig)


# ----------------------------------------------------------------- Fig 2
def windup_sim(mode, kp=40.0, ki=60.0, kd=6.0, b=0.5, umax=40.0, kb=20.0, T=6.0, dt=0.001, sp=60.0):
    n = int(T / dt)
    th = w = integ = 0.0
    t = np.arange(n + 1) * dt
    th_h, I_h, u_h = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    for k in range(n + 1):
        e = sp - th
        u_raw = kp * e + integ - kd * w
        u = np.clip(u_raw, -umax, umax)
        th_h[k], I_h[k], u_h[k] = th, integ, u
        if mode == "none":
            integ += ki * e * dt
        elif mode == "clamp":
            if not (u_raw != u and np.sign(e) == np.sign(u_raw)):
                integ += ki * e * dt
        elif mode == "backcalc":
            integ += (ki * e + kb * (u - u_raw)) * dt
        w += (u - b * w) * dt
        th += w * dt
    return t, th_h, I_h, u_h


def fig_windup():
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5))
    for mode, c, ls, lab in [("none", RED, "-", "no anti-windup"),
                             ("clamp", ORANGE, "--", "clamping"),
                             ("backcalc", BLUE, "-", "back-calculation")]:
        t, th, I, u = windup_sim(mode)
        ax[0].plot(t, th, color=c, ls=ls, label=lab)
        ax[1].plot(t, I, color=c, ls=ls, label=lab)
    ax[0].axhline(60, color=GRAY, lw=1, ls=":")
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("angle (deg)"); ax[0].legend(frameon=False, loc="lower right")
    ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("integral state (deg/s$^2$)")
    fig.tight_layout(); fig.savefig("fig_windup.pdf"); plt.close(fig)


# ----------------------------------------------------------------- Fig 3
def fig_bode():
    I, tau_m, Td = 3.0e-3, 0.02, 0.003
    Kw = 0.0799
    w = np.logspace(0, 3, 800)
    s = 1j * w
    L_ideal = Kw / (I * s)
    L_real = Kw / (I * s) / (tau_m * s + 1) * np.exp(-s * Td)
    mag = lambda L: 20 * np.log10(np.abs(L))
    ph = lambda L: np.degrees(np.unwrap(np.angle(L)))
    fig, ax = plt.subplots(2, 1, figsize=(W, 4.0), sharex=True)
    ax[0].semilogx(w, mag(L_ideal), color=GRAY, ls="--", label="ideal $K_\\omega/(Js)$")
    ax[0].semilogx(w, mag(L_real), color=BLUE, label="with motor lag and delay")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("magnitude (dB)"); ax[0].legend(frameon=False)
    ax[1].semilogx(w, ph(L_ideal), color=GRAY, ls="--")
    ax[1].semilogx(w, ph(L_real), color=BLUE)
    ax[1].axhline(-180, color="k", lw=0.6)
    ax[1].set_ylabel("phase (deg)"); ax[1].set_xlabel("frequency (rad/s)")
    # crossover and margins of the real loop
    i = np.argmin(np.abs(mag(L_real)))
    wc, pm = w[i], 180 + ph(L_real)[i]
    ax[0].plot([wc], [0], "o", color=BLUE, ms=4)
    ax[1].plot([wc, wc], [-180, -180 + pm], color=ORANGE, lw=2)
    ax[1].annotate(
        f"PM = {pm:.0f}$^\\circ$ at {wc:.0f} rad/s",
        (wc, -180 + pm / 2),
        xytext=(wc * 0.14, -222),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8),
    )
    j = np.argmin(np.abs(ph(L_real) + 180))
    wpc = w[j]; gm = -mag(L_real)[j]
    ax[0].plot([wpc, wpc], [0, -gm], color=ORANGE, lw=2)
    ax[0].annotate(
        f"GM = {gm:.0f} dB at {wpc:.0f} rad/s",
        (wpc, -gm / 2),
        xytext=(wpc * 0.12, -32),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8),
    )
    ax[1].set_ylim(-250, -60)
    fig.tight_layout(); fig.savefig("fig_bode.pdf"); plt.close(fig)
    print("bode: wc", wc, "PM", pm, "wpc", wpc, "GM", gm)


# ----------------------------------------------------------------- Fig 4
def fig_cascade():
    from scipy import signal
    fig, ax = plt.subplots(1, 1, figsize=(W * 0.62, 2.7))
    tt = np.linspace(0, 30, 800)
    for x, c in [(0.1, VIOLET), (0.25, AQUA), (0.5, BLUE), (1.0, ORANGE), (2.0, RED)]:
        sys = signal.TransferFunction([x], [1, 1, x])      # time normalised by tau_c
        t, y = signal.step(sys, T=tt)
        ax.plot(t, y, color=c, label=f"$K_\\phi\\tau_c={x}$")
    ax.axhline(1, color=GRAY, lw=0.8, ls=":")
    ax.set_xlabel("$t/\\tau_c$"); ax.set_ylabel("angle response")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig("fig_cascade.pdf"); plt.close(fig)


# ----------------------------------------------------------------- Fig 5
def fig_estimators():
    rng = np.random.default_rng(3)
    dt, T = 0.002, 30.0
    n = int(T / dt)
    t = np.arange(n) * dt
    th = np.radians(25) * np.sin(2 * np.pi * 0.25 * t) + np.radians(10) * (t > 15)
    om = np.gradient(th, dt)
    bias = np.radians(2.0)
    sig_g = np.radians(0.35) / np.sqrt(dt) * np.sqrt(dt) * 3.0     # per-sample gyro noise
    sig_a = np.radians(4.0)                                        # accel-derived angle noise
    gyro = om + bias + rng.normal(0, np.radians(0.5), n)
    acc = th + rng.normal(0, sig_a, n)
    # gyro only
    g_only = np.cumsum(gyro) * dt
    # complementary
    tau = 1.5
    alpha = tau / (tau + dt)
    cf = np.zeros(n)
    for k in range(1, n):
        cf[k] = alpha * (cf[k - 1] + gyro[k] * dt) + (1 - alpha) * acc[k]
    # 2-state Kalman filter (angle, gyro bias)
    x = np.zeros(2)
    P = np.diag([1.0, 1.0])
    Qd = np.diag([np.radians(0.5) ** 2 * dt, (np.radians(0.05)) ** 2 * dt])
    R = sig_a ** 2
    kf = np.zeros(n)
    F = np.array([[1, -dt], [0, 1.0]]); Bm = np.array([dt, 0.0]); H = np.array([[1.0, 0.0]])
    for k in range(1, n):
        x = F @ x + Bm * gyro[k]
        P = F @ P @ F.T + Qd
        S = H @ P @ H.T + R
        K = (P @ H.T) / S
        x = x + (K * (acc[k] - H @ x)).ravel()
        P = (np.eye(2) - K @ H) @ P
        kf[k] = x[0]
    d = np.degrees
    fig, ax = plt.subplots(2, 1, figsize=(W, 4.2), sharex=True)
    ax[0].plot(t, d(acc), color="#c3c2b7", lw=0.6, label="accelerometer only")
    ax[0].plot(t, d(g_only), color=ORANGE, label="gyro integration only")
    ax[0].plot(t, d(th), color="k", lw=1.0, ls=":", label="truth")
    ax[0].plot(t, d(cf), color=BLUE, label="complementary filter")
    ax[0].set_ylabel("angle (deg)"); ax[0].legend(frameon=False, ncol=2, fontsize=7, loc="upper left")
    ax[0].set_ylim(-50, 115)
    ax[1].plot(t, d(g_only - th), color=ORANGE, label="gyro only")
    ax[1].plot(t, d(cf - th), color=BLUE, label="complementary")
    ax[1].plot(t, d(kf - th), color=AQUA, label="Kalman (angle + bias)")
    ax[1].set_ylabel("error (deg)"); ax[1].set_xlabel("time (s)"); ax[1].legend(frameon=False, ncol=3, fontsize=7)
    ax[1].set_ylim(-12, 65)
    fig.tight_layout(); fig.savefig("fig_estimators.pdf"); plt.close(fig)
    m = t > 5
    print("rms err (deg) after 5 s: gyro", np.sqrt(np.mean(d(g_only - th)[m] ** 2)),
          "CF", np.sqrt(np.mean(d(cf - th)[m] ** 2)), "KF", np.sqrt(np.mean(d(kf - th)[m] ** 2)))


# ----------------------------------------------------------------- Fig 6
def fig_integrators():
    def exact(T): return np.array([np.cos(T), -np.sin(T)])
    def f(y): return np.array([y[1], -y[0]])
    T = 10.0
    hs = np.array([0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002])
    errs = {"explicit Euler": [], "semi-implicit Euler": [], "RK4": []}
    for h in hs:
        n = int(round(T / h))
        y = np.array([1.0, 0.0])
        for _ in range(n): y = y + h * f(y)
        errs["explicit Euler"].append(np.linalg.norm(y - exact(T)))
        x, v = 1.0, 0.0
        for _ in range(n):
            v = v - h * x
            x = x + h * v
        errs["semi-implicit Euler"].append(np.linalg.norm(np.array([x, v]) - exact(T)))
        y = np.array([1.0, 0.0])
        for _ in range(n):
            k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        errs["RK4"].append(np.linalg.norm(y - exact(T)))
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.7))
    for (k, v), c, mk in zip(errs.items(), [ORANGE, VIOLET, BLUE], ["o", "s", "^"]):
        ax.loglog(hs, v, marker=mk, ms=3.5, color=c, label=k)
    ax.loglog(hs, 0.3 * hs, color=GRAY, ls=":", lw=1); ax.text(0.0023, 0.00028, "slope 1", color=GRAY, fontsize=7)
    ax.loglog(hs, 0.4 * hs ** 4 * 4, color=GRAY, ls=":", lw=1); ax.text(0.025, 1.5e-9, "slope 4", color=GRAY, fontsize=7)
    ax.set_xlabel("step size $h$ (s)"); ax.set_ylabel("global error at $t=10$ s")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig("fig_integrators.pdf"); plt.close(fig)
    for k, v in errs.items():
        sl = np.polyfit(np.log(hs), np.log(v), 1)[0]
        print(k, "observed slope", round(sl, 2))


if __name__ == "__main__":
    fig_pid_terms(); fig_windup(); fig_bode(); fig_cascade(); fig_estimators(); fig_integrators()
    print("figures done")
