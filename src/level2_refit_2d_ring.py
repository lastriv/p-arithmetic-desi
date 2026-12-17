"""
Local 2D elliptical-ring + broadband refit of DESI DR1 LRG xi(theta, Delta z) grids.

Fits the full 2D correlation matrix saved from Kaggle GPU with:
    xi(theta, dz) = broadband(r) + A * exp(-0.5 * ((s - 1) / sigma_s)^2)
where:
    s = sqrt((theta / theta_BAO)^2 + (dz / dz_BAO)^2)
    r = sqrt(theta^2 + (kappa * dz)^2)

Usage:
    python src/level2_refit_2d_ring.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from p_arithmetic import PLANCK_LCDM, VACUUM_P_DEFAULT

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "kaggle_dr1"


def refit_npz(npz_path: Path, r_min_frac: float = 0.45, r_max_frac: float = 1.65) -> None:
    d = np.load(npz_path)
    xi = d["xi"]
    theta_edges = d["theta_edges"]
    dz_edges = d["dz_edges"]
    z_eff = float(d["z_eff"])

    th_c = 0.5 * (theta_edges[:-1] + theta_edges[1:])
    dz_c = 0.5 * (dz_edges[:-1] + dz_edges[1:])
    th_grid, dz_grid = np.meshgrid(th_c, dz_c, indexing="ij")

    th_vp, dz_vp = VACUUM_P_DEFAULT.theta_bao_deg(z_eff), VACUUM_P_DEFAULT.dz_bao(z_eff)
    th_pl, dz_pl = PLANCK_LCDM.theta_bao_deg(z_eff), PLANCK_LCDM.dz_bao(z_eff)
    th0, dz0 = 0.5 * (th_vp + th_pl), 0.5 * (dz_vp + dz_pl)
    kappa = th0 / dz0

    r_grid = np.sqrt(th_grid**2 + (kappa * dz_grid) ** 2)
    s0_grid = np.sqrt((th_grid / th0) ** 2 + (dz_grid / dz0) ** 2)

    # Fit region around the BAO ring (exclude very small scales where nonlinear clustering dominates)
    mask = (s0_grid >= r_min_frac) & (s0_grid <= r_max_frac) & np.isfinite(xi) & (xi != 0.0)
    th_f = th_grid[mask]
    dz_f = dz_grid[mask]
    r_f = r_grid[mask]
    xi_f = xi[mask]

    # Pair-count Poisson uncertainty scales roughly as 1 / sqrt(theta)
    sigma_w = 1.0 / np.sqrt(np.maximum(th_f, 0.5))

    def model_2d(
        coords: tuple[np.ndarray, np.ndarray, np.ndarray],
        a0: float,
        a1: float,
        a2: float,
        q0: float,
        q1: float,
        q2: float,
        amp: float,
        th_bao: float,
        dz_bao: float,
        sig_s: float,
    ) -> np.ndarray:
        th, dz, r = coords
        s = np.sqrt((th / th_bao) ** 2 + (dz / dz_bao) ** 2)
        mu_rsd = (kappa * dz) / r
        p2 = 0.5 * (3.0 * mu_rsd**2 - 1.0)
        broadband = (a0 + a1 / r + a2 / (r**2)) + p2 * (q0 + q1 / r + q2 / (r**2))
        ring = amp * np.exp(-0.5 * ((s - 1.0) / sig_s) ** 2)
        return broadband + ring

    p0 = [0.0, 0.01, 0.05, 0.0, 0.0, 0.0, 0.005, th0, dz0, 0.08]
    bounds = (
        [-0.5, -2.0, -5.0, -0.5, -2.0, -5.0, 0.0, th0 * 0.75, dz0 * 0.75, 0.02],
        [0.5, 2.0, 5.0, 0.5, 2.0, 5.0, 0.5, th0 * 1.25, dz0 * 1.25, 0.25],
    )

    popt, pcov = curve_fit(
        model_2d,
        (th_f, dz_f, r_f),
        xi_f,
        p0=p0,
        sigma=sigma_w,
        absolute_sigma=False,
        bounds=bounds,
        maxfev=30000,
    )
    perr = np.sqrt(np.diag(pcov))

    a0, a1, a2, q0, q1, q2, amp, th_fit, dz_fit, sig_s = popt
    _, _, _, _, _, _, amp_err, th_err, dz_err, sig_err = perr

    # Compare against null (broadband-only) model to estimate BAO ring detection significance
    def model_null(
        coords: tuple[np.ndarray, np.ndarray, np.ndarray],
        b0: float,
        b1: float,
        b2: float,
        c0: float,
        c1: float,
        c2: float,
    ) -> np.ndarray:
        _, dz, r = coords
        mu_rsd = (kappa * dz) / r
        p2 = 0.5 * (3.0 * mu_rsd**2 - 1.0)
        return (b0 + b1 / r + b2 / (r**2)) + p2 * (c0 + c1 / r + c2 / (r**2))

    popt_null, _ = curve_fit(
        model_null,
        (th_f, dz_f, r_f),
        xi_f,
        p0=[0.0, 0.01, 0.05, 0.0, 0.0, 0.0],
        sigma=sigma_w,
        absolute_sigma=False,
    )
    res_ring = (xi_f - model_2d((th_f, dz_f, r_f), *popt)) / sigma_w
    res_null = (xi_f - model_null((th_f, dz_f, r_f), *popt_null)) / sigma_w
    rss_ring = float(np.sum(res_ring**2))
    rss_null = float(np.sum(res_null**2))
    dof_ring = len(xi_f) - len(popt)
    f_stat = ((rss_null - rss_ring) / 4.0) / (rss_ring / dof_ring)

    print(f"=== 2D Ring Refit (with RSD Quadrupole Broadband): {npz_path.name} (z_eff = {z_eff:.4f}, N_bins = {len(xi_f)}) ===")
    print(f"  theta_BAO = {th_fit:.4f} +/- {th_err:.4f} deg  (Vacuum-P: {th_vp:.4f}, Planck-LCDM: {th_pl:.4f})")
    print(f"  dz_BAO    = {dz_fit:.5f} +/- {dz_err:.5f}      (Vacuum-P: {dz_vp:.5f}, Planck-LCDM: {dz_pl:.5f})")
    print(f"  Ring amp  = {amp:.5f} +/- {amp_err:.5f}, sigma_s = {sig_s:.4f} +/- {sig_err:.4f}")
    print(f"  Pull vs Vacuum-P:    d_theta = {(th_fit - th_vp) / th_err:+.2f} sigma, d_dz = {(dz_fit - dz_vp) / dz_err:+.2f} sigma")
    print(f"  Pull vs Planck-LCDM: d_theta = {(th_fit - th_pl) / th_err:+.2f} sigma, d_dz = {(dz_fit - dz_pl) / dz_err:+.2f} sigma")
    print(f"  Ring vs Broadband-only: RSS {rss_null:.4e} -> {rss_ring:.4e} (F = {f_stat:.2f})\n")

    # Diagnostic plot: broadband-subtracted 2D map + 1D s-profile
    mu_grid = (kappa * dz_grid) / r_grid
    p2_grid = 0.5 * (3.0 * mu_grid**2 - 1.0)
    bb_grid = (a0 + a1 / r_grid + a2 / (r_grid**2)) + p2_grid * (q0 + q1 / r_grid + q2 / (r_grid**2))
    xi_sub = xi - bb_grid
    s_fit_grid = np.sqrt((th_grid / th_fit) ** 2 + (dz_grid / dz_fit) ** 2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    vmax = float(np.percentile(np.abs(xi_sub[mask]), 95))
    im = axes[0].pcolormesh(dz_edges, theta_edges, xi_sub, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    phi = np.linspace(0.0, 0.5 * np.pi, 100)
    axes[0].plot(dz_fit * np.cos(phi), th_fit * np.sin(phi), "k-", lw=2, label=f"Fit ({th_fit:.2f}°, {dz_fit:.4f})")
    axes[0].plot(dz_vp * np.cos(phi), th_vp * np.sin(phi), "g--", lw=1.5, label=f"Vacuum-P ({th_vp:.2f}°, {dz_vp:.4f})")
    axes[0].plot(dz_pl * np.cos(phi), th_pl * np.sin(phi), "b:", lw=1.5, label=f"Planck ({th_pl:.2f}°, {dz_pl:.4f})")
    axes[0].set_xlabel("Delta z")
    axes[0].set_ylabel("theta (deg)")
    axes[0].set_title(f"Broadband-subtracted xi(theta, dz) [z_eff={z_eff:.3f}]")
    axes[0].legend(fontsize=8)
    fig.colorbar(im, ax=axes[0], label="xi - broadband")

    # 1D binned profile in s
    s_bins = np.linspace(r_min_frac, r_max_frac, 18)
    s_vals = s_fit_grid[mask]
    y_vals = xi_sub[mask]
    s_mid, y_mean, y_se = [], [], []
    for i in range(len(s_bins) - 1):
        m_i = (s_vals >= s_bins[i]) & (s_vals < s_bins[i + 1])
        if np.sum(m_i) >= 2:
            s_mid.append(0.5 * (s_bins[i] + s_bins[i + 1]))
            y_mean.append(float(np.mean(y_vals[m_i])))
            y_se.append(float(np.std(y_vals[m_i]) / np.sqrt(np.sum(m_i))))
    axes[1].errorbar(s_mid, y_mean, yerr=y_se, fmt="ko", capsize=3, label="Data (xi - broadband)")
    s_dense = np.linspace(r_min_frac, r_max_frac, 200)
    axes[1].plot(s_dense, amp * np.exp(-0.5 * ((s_dense - 1.0) / sig_s) ** 2), "r-", lw=2, label="Fitted BAO ring")
    axes[1].axvline(1.0, color="gray", ls="--", alpha=0.6)
    axes[1].axhline(0.0, color="gray", ls=":", alpha=0.6)
    axes[1].set_xlabel("Dimensionless ring radius s")
    axes[1].set_ylabel("xi - broadband")
    axes[1].set_title("1D Elliptical Ring Profile")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out_png = RESULTS_DIR / f"refit_2d_ring_{npz_path.stem}.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  Saved diagnostic plot to {out_png}\n")


def main() -> None:
    for fname in ("desi_dr1_lrg_xi2d_0.4_0.6.npz", "desi_dr1_lrg_xi2d_0.6_0.8.npz"):
        p = RESULTS_DIR / fname
        if p.exists():
            refit_npz(p)
        else:
            print(f"Missing {p}")


if __name__ == "__main__":
    main()
