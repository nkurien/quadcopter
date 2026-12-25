"""Linear control analysis, margins, LQR verification, and log-driven plots.

References:
- Second-order response & overshoot: ch07_control.tex (eq:secondorder, eq:overshoot)
- Closed-loop PID polynomial & Routh-Hurwitz: ch07_control.tex (eq:closedloop, eq:routh_pid)
- Frequency response, phase/gain margin, lag+delay: ch07_control.tex (eq:Lreal, eq:pmdelay)
- Rate-loop gain design & PD motor-lag bound: ch09_tuning.tex (eq:Kw, eq:KpKd)
- Double-integrator LQR & ARE: ch10_beyond.tex (eq:are, eq:lqr_pd)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.optimize import brentq

from quadpoc.controllers import PID, PIDConfig
from quadpoc.params import Params, load_params
from quadpoc.sim import RunArchive, get_git_revision, load_archive, run_one_axis, save_archive


@dataclass(frozen=True)
class SecondOrderMetrics:
    """Analytic metrics for a standard second-order PD loop (eq:secondorder, eq:overshoot)."""

    wn: float
    zeta: float
    overshoot: float
    settling_time_2pct: float


@dataclass(frozen=True)
class BodeMargins:
    """Frequency-domain stability margins from an open-loop frequency response (sec:margins)."""

    wc: float | None
    pm_deg: float | None
    wpc: float | None
    gm_db: float | None


def second_order_metrics(kp: float, kd: float, b: float = 0.0) -> SecondOrderMetrics:
    """Compute natural frequency, damping ratio, overshoot, and 2% settling time.

    References: eq:secondorder, eq:overshoot.
    """
    if kp <= 0.0:
        raise ValueError(f"kp must be positive, got {kp}")
    wn = math.sqrt(kp)
    zeta = (b + kd) / (2.0 * wn)
    overshoot = math.exp(-math.pi * zeta / math.sqrt(1.0 - zeta**2)) if 0.0 <= zeta < 1.0 else 0.0
    settling_time = 4.0 / (zeta * wn) if zeta > 0.0 else math.inf
    return SecondOrderMetrics(
        wn=wn,
        zeta=zeta,
        overshoot=overshoot,
        settling_time_2pct=settling_time,
    )


def routh_pid_limit(b: float, kd: float, kp: float) -> float:
    """Return the Routh-Hurwitz upper stability bound on K_i: K_i < (b + K_d) K_p (eq:routh_pid)."""
    return (b + kd) * kp


def pid_closed_loop_poles(b: float, kp: float, ki: float, kd: float) -> np.ndarray:
    """Return roots of chi(s) = s^3 + (b + K_d) s^2 + K_p s + K_i (eq:closedloop)."""
    return np.roots([1.0, b + kd, kp, ki])


def pd_motor_lag_limit(kd: float, tau_m: float) -> float:
    """Return the Routh-Hurwitz upper stability bound K_p < K_d / tau_m (eq:KpKd)."""
    if tau_m <= 0.0:
        raise ValueError(f"tau_m must be positive, got {tau_m}")
    return kd / tau_m


def pd_motor_lag_poles(inertia: float, tau_m: float, kp: float, kd: float) -> np.ndarray:
    """Return roots of J * tau_m * s^3 + J * s^2 + K_d * s + K_p = 0 (ch09_tuning.tex)."""
    return np.roots([inertia * tau_m, inertia, kd, kp])


def lqr_double_integrator(q: float, r: float) -> np.ndarray:
    """Closed-form LQR gain K = [rho, sqrt(2 * rho)] with rho = sqrt(q / r) (eq:lqr_pd)."""
    if q <= 0.0 or r <= 0.0:
        raise ValueError("q and r must be positive")
    rho = math.sqrt(q / r)
    return np.array([rho, math.sqrt(2.0 * rho)], dtype=np.float64)


def solve_lqr_double_integrator_are(q: float, r: float) -> np.ndarray:
    """Solve the continuous-time ARE numerically for the unit double integrator (eq:are)."""
    if q <= 0.0 or r <= 0.0:
        raise ValueError("q and r must be positive")
    a_mat = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    b_mat = np.array([[0.0], [1.0]], dtype=np.float64)
    q_mat = np.diag([q, 0.0])
    r_mat = np.array([[r]], dtype=np.float64)
    p_mat = solve_continuous_are(a_mat, b_mat, q_mat, r_mat)
    return ((b_mat.T @ p_mat) / r).ravel()


def rate_loop_tf(
    omega: np.ndarray,
    inertia: float,
    kw: float,
    tau_m: float = 0.0,
    td: float = 0.0,
) -> np.ndarray:
    """Evaluate open-loop rate transfer function L(jw) (eq:Lreal)."""
    s = 1j * np.asarray(omega, dtype=np.float64)
    l_jw = kw / (inertia * s)
    if tau_m > 0.0:
        l_jw = l_jw / (tau_m * s + 1.0)
    if td > 0.0:
        l_jw = l_jw * np.exp(-s * td)
    return l_jw


def analytic_phase_margin_deg(wc: float, tau_m: float, td: float) -> float:
    """Analytic phase margin in degrees at crossover wc (eq:pmdelay)."""
    return 90.0 - math.degrees(math.atan(wc * tau_m)) - math.degrees(wc * td)


def design_rate_gain(
    inertia: float,
    tau_m: float,
    td: float,
    pm_deg: float = 60.0,
) -> tuple[float, float]:
    """Solve eq:pmdelay for crossover wc and eq:Kw for proportional rate gain K_omega."""
    if not (0.0 < pm_deg < 90.0):
        raise ValueError(f"pm_deg must be in (0, 90), got {pm_deg}")
    target_lag_rad = math.radians(90.0 - pm_deg)

    def residual(w: float) -> float:
        return math.atan(w * tau_m) + w * td - target_lag_rad

    hi = 1.0
    while residual(hi) < 0.0:
        hi *= 2.0
    wc = float(brentq(residual, 1e-6, hi))
    kw = inertia * wc * math.sqrt(1.0 + (wc * tau_m) ** 2)
    return wc, kw


def _interp_crossing(x: np.ndarray, y: np.ndarray, target: float) -> float | None:
    """Linearly interpolate the first crossing where y passes through target."""
    diff = y - target
    idx = np.where(np.diff(np.signbit(diff)))[0]
    if idx.size == 0:
        return None
    i = int(idx[0])
    y0, y1 = float(diff[i]), float(diff[i + 1])
    if y1 == y0:
        return float(x[i])
    frac = -y0 / (y1 - y0)
    return float(x[i] + frac * (x[i + 1] - x[i]))


def bode_margins(omega: np.ndarray, l_jw: np.ndarray) -> BodeMargins:
    """Compute gain/phase crossover frequencies and stability margins (sec:margins)."""
    w = np.asarray(omega, dtype=np.float64)
    mag_db = 20.0 * np.log10(np.abs(l_jw))
    phase_deg = np.degrees(np.unwrap(np.angle(l_jw)))
    # Shift unwrapped phase so low-frequency integrator starts near -90 deg
    while phase_deg[0] > 0.0:
        phase_deg -= 360.0

    wc = _interp_crossing(w, mag_db, 0.0)
    pm_deg = float(180.0 + np.interp(wc, w, phase_deg)) if wc is not None else None

    wpc = _interp_crossing(w, phase_deg, -180.0)
    gm_db = float(-np.interp(wpc, w, mag_db)) if wpc is not None else None

    return BodeMargins(wc=wc, pm_deg=pm_deg, wpc=wpc, gm_db=gm_db)


def run_bode_analysis(params: Params, seed: int = 0) -> RunArchive:
    """Evaluate ideal and real rate-loop frequency responses and return a RunArchive."""
    bd = params.one_axis.bode
    veh = params.vehicle
    td = params.rates.latency_s

    omega = np.logspace(math.log10(bd.w_min), math.log10(bd.w_max), bd.n_points)
    l_ideal = rate_loop_tf(omega, veh.j_xx, bd.kw, tau_m=0.0, td=0.0)
    l_real = rate_loop_tf(omega, veh.j_xx, bd.kw, tau_m=veh.tau_m, td=td)

    margins = bode_margins(omega, l_real)
    mag_ideal_db = 20.0 * np.log10(np.abs(l_ideal))
    ph_ideal_deg = np.degrees(np.unwrap(np.angle(l_ideal)))
    mag_real_db = 20.0 * np.log10(np.abs(l_real))
    ph_real_deg = np.degrees(np.unwrap(np.angle(l_real)))
    while ph_ideal_deg[0] > 0.0:
        ph_ideal_deg -= 360.0
    while ph_real_deg[0] > 0.0:
        ph_real_deg -= 360.0

    metadata: dict[str, Any] = {
        "scenario": "m0_bode",
        "seed": int(seed),
        "git_revision": get_git_revision(),
        "kw": float(bd.kw),
        "inertia": float(veh.j_xx),
        "tau_m": float(veh.tau_m),
        "td": float(td),
        "wc": margins.wc,
        "pm_deg": margins.pm_deg,
        "wpc": margins.wpc,
        "gm_db": margins.gm_db,
        "config": params.to_dict(),
    }
    series = {
        "omega": omega,
        "mag_ideal_db": mag_ideal_db,
        "phase_ideal_deg": ph_ideal_deg,
        "mag_real_db": mag_real_db,
        "phase_real_deg": ph_real_deg,
    }
    return RunArchive(metadata=metadata, series=series)


def _configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e1e0d9",
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "figure.dpi": 150,
            "lines.linewidth": 1.6,
        }
    )
    return plt


def plot_pid_terms_from_logs(
    p_only_log: Path | str,
    pd_log: Path | str,
    pid_log: Path | str,
    out_path: Path | str,
) -> Path:
    """Reproduce fig:pid_terms strictly from saved RunArchive logs (degrees labelled)."""
    plt = _configure_matplotlib()
    blue, orange, aqua, violet, gray = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#898781"

    a_p = load_archive(p_only_log)
    a_pd = load_archive(pd_log)
    a_pid = load_archive(pid_log)

    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.9))
    for name, arch, color, ls in [
        ("P only", a_p, orange, "-"),
        ("P + D", a_pd, violet, "--"),
        ("PID", a_pid, blue, "-"),
    ]:
        ax[0].plot(
            arch.series["t"], np.degrees(arch.series["theta"]), color=color, ls=ls, label=name
        )

    t = a_pid.series["t"]
    ax[0].plot(t, np.degrees(a_pid.series["ref"]), color=gray, lw=1.0, ls=":", label="setpoint")
    dist_idx = np.nonzero(a_pid.series["disturbance"] != 0.0)[0]
    t_dist = float(t[dist_idx[0]]) if dist_idx.size > 0 else None
    if t_dist is not None:
        ax[0].axvline(t_dist, color=gray, lw=0.6)
        ax[0].text(t_dist + 0.05, 1.0, "disturbance", color=gray, fontsize=7)
    ax[0].set_xlabel("time (s)")
    ax[0].set_ylabel("angle (deg)")
    ax[0].set_ylim(-1, 22)
    ax[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
        fontsize=7,
        columnspacing=0.8,
        handlelength=1.6,
    )

    ax[1].plot(t, np.degrees(a_pid.series["p"]), color=orange, label="P term")
    ax[1].plot(t, np.degrees(a_pid.series["i"]), color=aqua, ls="--", label="I term")
    ax[1].plot(t, np.degrees(a_pid.series["d"]), color=violet, ls=":", label="D term")
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("command contribution (deg/s$^2$)")
    ax[1].set_ylim(-150, 650)
    ax[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=7)
    if t_dist is not None:
        ax[1].axvline(t_dist, color=gray, lw=0.6)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_windup_from_logs(
    none_log: Path | str,
    clamp_log: Path | str,
    backcalc_log: Path | str,
    out_path: Path | str,
) -> Path:
    """Reproduce fig:windup strictly from saved RunArchive logs (degrees labelled)."""
    plt = _configure_matplotlib()
    blue, orange, red, gray = "#2a78d6", "#eb6834", "#d03b3b", "#898781"

    logs = [
        (load_archive(none_log), red, "-", "no anti-windup"),
        (load_archive(clamp_log), orange, "--", "clamping"),
        (load_archive(backcalc_log), blue, "-", "back-calculation"),
    ]

    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for arch, color, ls, label in logs:
        t = arch.series["t"]
        ax[0].plot(t, np.degrees(arch.series["theta"]), color=color, ls=ls, label=label)
        ax[1].plot(t, np.degrees(arch.series["i"]), color=color, ls=ls, label=label)

    ref_deg = float(np.degrees(logs[0][0].series["ref"][-1]))
    ax[0].axhline(ref_deg, color=gray, lw=1.0, ls=":")
    ax[0].set_xlabel("time (s)")
    ax[0].set_ylabel("angle (deg)")
    ax[0].legend(frameon=False, loc="lower right")
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("integral state (deg/s$^2$)")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_bode_from_log(bode_log: Path | str, out_path: Path | str) -> Path:
    """Reproduce fig:bode strictly from a saved RunArchive log."""
    plt = _configure_matplotlib()
    blue, orange, gray = "#2a78d6", "#eb6834", "#898781"

    arch = load_archive(bode_log)
    w = arch.series["omega"]
    mag_ideal = arch.series["mag_ideal_db"]
    ph_ideal = arch.series["phase_ideal_deg"]
    mag_real = arch.series["mag_real_db"]
    ph_real = arch.series["phase_real_deg"]
    wc = arch.metadata["wc"]
    pm = arch.metadata["pm_deg"]
    wpc = arch.metadata["wpc"]
    gm = arch.metadata["gm_db"]

    fig, ax = plt.subplots(2, 1, figsize=(6.3, 4.0), sharex=True)
    ax[0].semilogx(w, mag_ideal, color=gray, ls="--", label="ideal $K_\\omega/(Is)$")
    ax[0].semilogx(w, mag_real, color=blue, label="with motor lag and delay")
    ax[0].axhline(0.0, color="k", lw=0.6)
    ax[0].set_ylabel("magnitude (dB)")
    ax[0].legend(frameon=False)

    ax[1].semilogx(w, ph_ideal, color=gray, ls="--")
    ax[1].semilogx(w, ph_real, color=blue)
    ax[1].axhline(-180.0, color="k", lw=0.6)
    ax[1].set_ylabel("phase (deg)")
    ax[1].set_xlabel("frequency (rad/s)")
    ax[1].set_ylim(-250, -60)

    if wc is not None and pm is not None:
        ax[0].plot([wc], [0.0], "o", color=blue, ms=4)
        ax[1].plot([wc, wc], [-180.0, -180.0 + pm], color=orange, lw=2.0)
        ax[1].annotate(
            f"PM = {pm:.0f}$^\\circ$ at {wc:.0f} rad/s",
            (wc, -180.0 + pm / 2.0),
            xytext=(wc * 1.5, -150.0),
            fontsize=8,
        )
    if wpc is not None and gm is not None:
        ax[0].plot([wpc, wpc], [0.0, -gm], color=orange, lw=2.0)
        ax[0].annotate(
            f"GM = {gm:.0f} dB at {wpc:.0f} rad/s",
            (wpc, -gm / 2.0),
            xytext=(wpc * 1.15, 10.0),
            fontsize=8,
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def reproduce_m0_figures(
    params: Params | None = None,
    out_dir: Path | str = "runs/m0",
    seed: int = 0,
) -> dict[str, Path]:
    """Run all M0 simulations/analyses, write logs, and plot fig:pid_terms, fig:windup, fig:bode."""
    p = load_params() if params is None else params
    root = Path(out_dir)
    log_dir = root / "logs"
    fig_dir = root / "figs"
    cfg_dict = p.to_dict()
    oa = p.one_axis

    # 1. PID terms comparison (fig:pid_terms)
    pt = oa.pid_terms

    def ref_pt(t: float) -> float:
        return pt.step_rad if t >= pt.step_time else 0.0

    def dist_pt(t: float) -> float:
        return pt.disturbance_rad_s2 if t >= pt.disturbance_time else 0.0

    pid_term_logs: dict[str, Path] = {}
    for label, ki, kd in [
        ("p_only", 0.0, 0.0),
        ("pd", 0.0, pt.kd),
        ("pid", pt.ki, pt.kd),
    ]:
        ctrl = PID(PIDConfig(kp=pt.kp, ki=ki, kd=kd, anti_windup="none"))
        arch = run_one_axis(
            ctrl,
            ref_fn=ref_pt,
            dist_fn=dist_pt,
            inertia=oa.inertia,
            damping=oa.damping,
            dt=oa.dt,
            t_end=pt.t_end,
            seed=seed,
            config=cfg_dict,
            scenario=f"m0_pid_{label}",
        )
        pid_term_logs[label] = save_archive(arch, log_dir / f"m0_pid_{label}.npz")

    fig_pid = plot_pid_terms_from_logs(
        pid_term_logs["p_only"],
        pid_term_logs["pd"],
        pid_term_logs["pid"],
        fig_dir / "fig_pid_terms.pdf",
    )

    # 2. Anti-windup comparison (fig:windup)
    wu = oa.windup

    def ref_wu(_t: float) -> float:
        return wu.step_rad

    windup_logs: dict[str, Path] = {}
    for mode in ("none", "clamp", "backcalc"):
        ctrl = PID(
            PIDConfig(
                kp=wu.kp,
                ki=wu.ki,
                kd=wu.kd,
                u_min=-wu.u_max_rad_s2,
                u_max=wu.u_max_rad_s2,
                kb=wu.kb,
                anti_windup=mode,
            )
        )
        arch = run_one_axis(
            ctrl,
            ref_fn=ref_wu,
            inertia=oa.inertia,
            damping=oa.damping,
            dt=oa.dt,
            t_end=wu.t_end,
            seed=seed,
            config=cfg_dict,
            scenario=f"m0_windup_{mode}",
        )
        windup_logs[mode] = save_archive(arch, log_dir / f"m0_windup_{mode}.npz")

    fig_wu = plot_windup_from_logs(
        windup_logs["none"],
        windup_logs["clamp"],
        windup_logs["backcalc"],
        fig_dir / "fig_windup.pdf",
    )

    # 3. Rate-loop Bode plot (fig:bode)
    bode_arch = run_bode_analysis(p, seed=seed)
    bode_log = save_archive(bode_arch, log_dir / "m0_bode.npz")
    fig_bode = plot_bode_from_log(bode_log, fig_dir / "fig_bode.pdf")

    return {
        "fig_pid_terms": fig_pid,
        "fig_windup": fig_wu,
        "fig_bode": fig_bode,
        "log_dir": log_dir,
    }


if __name__ == "__main__":
    outputs = reproduce_m0_figures()
    for name, path in outputs.items():
        print(f"{name}: {path}")
