"""
Strict Jackknife-variance-weighted 2D BAO refit on saved DESI DR1 2M-random grids.

Uses the 24 leave-one-out `xi_jk` matrices from `results/kaggle_dr1_v4/` to:
  1. Weight each (theta, Delta z) pixel by its exact Jackknife variance sigma_JK^2(i, j)
     (avoiding inversion of the rank-23 2D covariance matrix).
  2. Constrain the ring width sigma_s to the physical BAO range [0.05, 0.12].
  3. Test window sensitivity: s0 in [0.45, 1.65] vs focused s0 in [0.60, 1.40].
  4. Propagate full pixel-to-pixel correlations by running the identical fit
     across all 24 Jackknife realizations `xi_jk[k]`.

Usage:
    python src/level2_refit_jk_v4.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from p_arithmetic import PLANCK_LCDM, VACUUM_P_DEFAULT

V4_DIR = Path(__file__).resolve().parent.parent / "results" / "kaggle_dr1_v5"


def fit_single_grid(
    xi: np.ndarray,
    sigma_px: np.ndarray,
    theta_edges: np.ndarray,
    dz_edges: np.ndarray,
    z_eff: float,
    s_min: float,
    s_max: float,
    sig_s_bounds: tuple[float, float] = (0.05, 0.12),
) -> tuple[float, float, float, float, np.ndarray]:
    th_c = 0.5 * (theta_edges[:-1] + theta_edges[1:])
    dz_c = 0.5 * (dz_edges[:-1] + dz_edges[1:])
    th_grid, dz_grid = np.meshgrid(th_c, dz_c, indexing="ij")

    th_vp, dz_vp = VACUUM_P_DEFAULT.theta_bao_deg(z_eff), VACUUM_P_DEFAULT.dz_bao(z_eff)
    th_pl, dz_pl = PLANCK_LCDM.theta_bao_deg(z_eff), PLANCK_LCDM.dz_bao(z_eff)
    th0, dz0 = 0.5 * (th_vp + th_pl), 0.5 * (dz_vp + dz_pl)
    kappa = th0 / dz0

    r_grid = np.sqrt(th_grid**2 + (kappa * dz_grid) ** 2)
    s0_grid = np.sqrt((th_grid / th0) ** 2 + (dz_grid / dz0) ** 2)
    mask = (s0_grid >= s_min) & (s0_grid <= s_max) & np.isfinite(xi) & (xi != 0.0) & (sigma_px > 0.0)

    th_f, dz_f, r_f, xi_f, sig_f = th_grid[mask], dz_grid[mask], r_grid[mask], xi[mask], sigma_px[mask]

    def model_2d(coords, a0, a1, a2, q0, q1, q2, amp, th_bao, dz_bao, sig_s):
        th, dz, r = coords
        s = np.sqrt((th / th_bao) ** 2 + (dz / dz_bao) ** 2)
        mu_rsd = (kappa * dz) / r
        p2 = 0.5 * (3.0 * mu_rsd**2 - 1.0)
        bb = (a0 + a1 / r + a2 / (r**2)) + p2 * (q0 + q1 / r + q2 / (r**2))
        return bb + amp * np.exp(-0.5 * ((s - 1.0) / sig_s) ** 2)

    p0 = [0.0, 0.01, 0.05, 0.0, 0.0, 0.0, 0.005, th0, dz0, 0.08]
    bounds = (
        [-0.5, -2.0, -5.0, -0.5, -2.0, -5.0, 0.0, th0 * 0.75, dz0 * 0.75, sig_s_bounds[0]],
        [0.5, 2.0, 5.0, 0.5, 2.0, 5.0, 0.5, th0 * 1.25, dz0 * 1.25, sig_s_bounds[1]],
    )
    popt, _ = curve_fit(
        model_2d,
        (th_f, dz_f, r_f),
        xi_f,
        p0=p0,
        sigma=sig_f,
        absolute_sigma=True,
        bounds=bounds,
        maxfev=30000,
    )

    mu_grid = (kappa * dz_grid) / r_grid
    p2_grid = 0.5 * (3.0 * mu_grid**2 - 1.0)
    bb_grid = (popt[0] + popt[1] / r_grid + popt[2] / (r_grid**2)) + p2_grid * (
        popt[3] + popt[4] / r_grid + popt[5] / (r_grid**2)
    )
    return float(popt[7]), float(popt[8]), float(popt[6]), float(popt[9]), xi - bb_grid


def analyze_bin(npz_path: Path, s_min: float, s_max: float) -> None:
    d = np.load(npz_path)
    xi_all = d["xi_all"]
    xi_ngc = d["xi_ngc"]
    xi_sgc = d["xi_sgc"]
    xi_jk = d["xi_jk"]  # shape (24, 28, 20)
    theta_edges = d["theta_edges"]
    dz_edges = d["dz_edges"]
    z_eff = float(d["z_eff"])

    n_jk = len(xi_jk)
    xi_jk_mean = np.mean(xi_jk, axis=0)
    var_jk = ((n_jk - 1) / n_jk) * np.sum((xi_jk - xi_jk_mean) ** 2, axis=0)
    sigma_px = np.sqrt(np.maximum(var_jk, 1e-12))

    th_vp, dz_vp = VACUUM_P_DEFAULT.theta_bao_deg(z_eff), VACUUM_P_DEFAULT.dz_bao(z_eff)
    th_pl, dz_pl = PLANCK_LCDM.theta_bao_deg(z_eff), PLANCK_LCDM.dz_bao(z_eff)

    th_all, dz_all, amp_all, sig_s_all, xi_sub = fit_single_grid(
        xi_all, sigma_px, theta_edges, dz_edges, z_eff, s_min, s_max
    )
    th_ngc, dz_ngc, amp_ngc, _, _ = fit_single_grid(
        xi_ngc, sigma_px * np.sqrt(1.4), theta_edges, dz_edges, z_eff, s_min, s_max
    )
    th_sgc, dz_sgc, amp_sgc, _, _ = fit_single_grid(
        xi_sgc, sigma_px * np.sqrt(2.0), theta_edges, dz_edges, z_eff, s_min, s_max
    )

    jk_th, jk_dz = [], []
    for k in range(n_jk):
        try:
            tk, dk, _, _, _ = fit_single_grid(xi_jk[k], sigma_px, theta_edges, dz_edges, z_eff, s_min, s_max)
            jk_th.append(tk)
            jk_dz.append(dk)
        except Exception:
            pass

    jk_th_a = np.asarray(jk_th, dtype=np.float64)
    jk_dz_a = np.asarray(jk_dz, dtype=np.float64)
    m = len(jk_th_a)
    sig_th = float(np.sqrt((m - 1) / m * np.sum((jk_th_a - np.mean(jk_th_a)) ** 2)))
    sig_dz = float(np.sqrt((m - 1) / m * np.sum((jk_dz_a - np.mean(jk_dz_a)) ** 2)))

    print(f"=== {npz_path.name} | window s in [{s_min:.2f}, {s_max:.2f}] | z_eff = {z_eff:.4f} ===")
    print(f"  [NGC only]  theta = {th_ngc:.4f} deg, dz = {dz_ngc:.5f} (amp={amp_ngc:.5f})")
    print(f"  [SGC only]  theta = {th_sgc:.4f} deg, dz = {dz_sgc:.5f} (amp={amp_sgc:.5f})")
    print(f"  [COMBINED]  theta = {th_all:.4f} +/- {sig_th:.4f} deg (JK N={m})")
    print(f"              dz    = {dz_all:.5f} +/- {sig_dz:.5f} (JK N={m})")
    print(f"              amp   = {amp_all:.5f}, sigma_s = {sig_s_all:.4f}")
    print(f"  Vacuum-P    ({th_vp:.4f} deg, {dz_vp:.5f}): d_theta = {(th_all - th_vp)/sig_th:+.2f} sigma, d_dz = {(dz_all - dz_vp)/sig_dz:+.2f} sigma")
    print(f"  Planck-LCDM ({th_pl:.4f} deg, {dz_pl:.5f}): d_theta = {(th_all - th_pl)/sig_th:+.2f} sigma, d_dz = {(dz_all - dz_pl)/sig_dz:+.2f} sigma\n")

    if abs(s_min - 0.60) < 0.01:
        th_c = 0.5 * (theta_edges[:-1] + theta_edges[1:])
        dz_c = 0.5 * (dz_edges[:-1] + dz_edges[1:])
        th_g, dz_g = np.meshgrid(th_c, dz_c, indexing="ij")
        s_g = np.sqrt((th_g / th_all) ** 2 + (dz_g / dz_all) ** 2)
        msk = (s_g >= s_min) & (s_g <= s_max)
        s_bins = np.linspace(s_min, s_max, 15)
        s_mid, y_m, y_e = [], [], []
        for i in range(len(s_bins) - 1):
            mi = msk & (s_g >= s_bins[i]) & (s_g < s_bins[i + 1])
            if np.sum(mi) >= 2:
                w_i = 1.0 / (sigma_px[mi] ** 2)
                s_mid.append(0.5 * (s_bins[i] + s_bins[i + 1]))
                y_m.append(float(np.sum(w_i * xi_sub[mi]) / np.sum(w_i)))
                y_e.append(float(1.0 / np.sqrt(np.sum(w_i))))
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.errorbar(s_mid, y_m, yerr=y_e, fmt="ko", capsize=3, label="DESI DR1 (JK-weighted)")
        sd = np.linspace(s_min, s_max, 200)
        ax.plot(sd, amp_all * np.exp(-0.5 * ((sd - 1.0) / sig_s_all) ** 2), "r-", lw=2, label="Fitted BAO ring")
        ax.axvline(1.0, color="gray", ls="--", alpha=0.6)
        ax.axhline(0.0, color="gray", ls=":", alpha=0.6)
        ax.set_xlabel("Dimensionless ring radius s")
        ax.set_ylabel("xi - broadband")
        ax.set_title(f"DESI DR1 LRG z_eff={z_eff:.3f}: theta={th_all:.3f}+/-{sig_th:.3f} deg")
        ax.legend(fontsize=8)
        fig.tight_layout()
        out_png = V4_DIR / f"jk_weighted_profile_{npz_path.stem}.png"
        fig.savefig(out_png, dpi=150)
        plt.close(fig)


def main() -> None:
    for fname in ("desi_dr1_lrg_2m_jk_0.4_0.6.npz", "desi_dr1_lrg_2m_jk_0.6_0.8.npz"):
        p = V4_DIR / fname
        for s_min, s_max in ((0.45, 1.65), (0.60, 1.40)):
            analyze_bin(p, s_min, s_max)


if __name__ == "__main__":
    main()
