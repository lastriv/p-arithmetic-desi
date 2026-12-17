"""
Method 1 & Method 2: Injection-recovery bias calibration and lognormal template refit
for DESI DR1 LRG 2D BAO grids (`results/kaggle_dr1_v4/desi_dr1_lrg_2m_jk_*.npz`).

Method 1 (Injection-Recovery):
  Generates noiseless 2D mock matrices xi_mock(theta, Delta z) with 10-subslice
  redshift integration, power-law + Kaiser quadrupole broadband, and lognormal BAO peak
  under BOTH Vacuum-P and Planck-LCDM truths, then runs the exact Gaussian fitter
  in s in [0.60, 1.40] with Jackknife pixel weights to measure (b_theta, b_z).

Method 2 (Lognormal Template Refit):
  Replaces the symmetric Gaussian ring exp(-0.5 * ((s - 1)/sig_s)^2) with the
  lognormal ring exp(-0.5 * (ln(s)/sig_s)^2) directly on the real DESI DR1 data
  and all 24 Jackknife realizations.

Usage:
    python src/level2_calibrate_bias.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from p_arithmetic import PLANCK_LCDM, VACUUM_P_DEFAULT, CosmologyParams

V4_DIR = Path(__file__).resolve().parent.parent / "results" / "kaggle_dr1_v5"


def build_mock_xi2d(
    th_grid: np.ndarray,
    dz_grid: np.ndarray,
    z_min: float,
    z_max: float,
    cosmo: CosmologyParams,
    r0: float = 5.5,
    gamma: float = 1.8,
    amp_bao: float = 0.0045,
) -> np.ndarray:
    """Noiseless 2D mock with 10-subslice z integration, power-law+Kaiser, and lognormal BAO."""
    z_sub = np.linspace(z_min + 0.01, z_max - 0.01, 10)
    xi_mock = np.zeros_like(th_grid, dtype=np.float64)

    for z in z_sub:
        th_b = cosmo.theta_bao_deg(float(z))
        dz_b = cosmo.dz_bao(float(z))
        s_trans = th_grid / th_b
        s_rad = dz_grid / dz_b
        s = np.sqrt(s_trans**2 + s_rad**2)
        mu = s_rad / np.maximum(s, 1e-6)
        p2 = 0.5 * (3.0 * mu**2 - 1.0)

        r_mpc = np.maximum(s * cosmo.r_d, 1.0)
        xi_nw = (r_mpc / r0) ** (-gamma) * (1.0 - 0.35 * p2)
        xi_bao = amp_bao * np.exp(-0.5 * (np.log(np.maximum(s, 1e-4)) / 0.085) ** 2)
        xi_mock += (xi_nw + xi_bao) / len(z_sub)

    return xi_mock


def fit_2d_template(
    xi: np.ndarray,
    sigma_px: np.ndarray,
    theta_edges: np.ndarray,
    dz_edges: np.ndarray,
    z_eff: float,
    template: str = "gaussian",
    s_min: float = 0.60,
    s_max: float = 1.40,
) -> tuple[float, float, float, float]:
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
        if template == "gaussian":
            ring = amp * np.exp(-0.5 * ((s - 1.0) / sig_s) ** 2)
        else:
            ring = amp * np.exp(-0.5 * (np.log(np.maximum(s, 1e-4)) / sig_s) ** 2)
        return bb + ring

    p0 = [0.0, 0.01, 0.05, 0.0, 0.0, 0.0, 0.005, th0, dz0, 0.085]
    bounds = (
        [-0.5, -2.0, -5.0, -0.5, -2.0, -5.0, 0.0, th0 * 0.75, dz0 * 0.75, 0.05],
        [0.5, 2.0, 5.0, 0.5, 2.0, 5.0, 0.5, th0 * 1.25, dz0 * 1.25, 0.12],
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
    return float(popt[7]), float(popt[8]), float(popt[6]), float(popt[9])


def run_bin(npz_path: Path, z_min: float, z_max: float) -> None:
    d = np.load(npz_path)
    xi_all = d["xi_all"]
    xi_jk = d["xi_jk"]
    theta_edges = d["theta_edges"]
    dz_edges = d["dz_edges"]
    z_eff = float(d["z_eff"])

    n_jk = len(xi_jk)
    xi_jk_mean = np.mean(xi_jk, axis=0)
    var_jk = ((n_jk - 1) / n_jk) * np.sum((xi_jk - xi_jk_mean) ** 2, axis=0)
    sigma_px = np.sqrt(np.maximum(var_jk, 1e-12))

    th_c = 0.5 * (theta_edges[:-1] + theta_edges[1:])
    dz_c = 0.5 * (dz_edges[:-1] + dz_edges[1:])
    th_grid, dz_grid = np.meshgrid(th_c, dz_c, indexing="ij")

    th_vp, dz_vp = VACUUM_P_DEFAULT.theta_bao_deg(z_eff), VACUUM_P_DEFAULT.dz_bao(z_eff)
    th_pl, dz_pl = PLANCK_LCDM.theta_bao_deg(z_eff), PLANCK_LCDM.dz_bao(z_eff)

    print(f"================ {npz_path.name} (z_eff = {z_eff:.4f}) ================")

    # Method 1: Injection-Recovery calibration on Vacuum-P and Planck-LCDM mocks
    b_thetas, b_dzs = [], []
    for cosmo in (VACUUM_P_DEFAULT, PLANCK_LCDM):
        xi_mock = build_mock_xi2d(th_grid, dz_grid, z_min, z_max, cosmo)
        th_true, dz_true = cosmo.theta_bao_deg(z_eff), cosmo.dz_bao(z_eff)
        th_rec, dz_rec, _, _ = fit_2d_template(xi_mock, sigma_px, theta_edges, dz_edges, z_eff, template="gaussian")
        b_th = th_rec / th_true
        b_dz = dz_rec / dz_true
        b_thetas.append(b_th)
        b_dzs.append(b_dz)
        print(f"  [Method 1 Mock: {cosmo.name}] b_theta = {b_th:.4f} ({th_rec:.4f}/{th_true:.4f}), b_dz = {b_dz:.4f} ({dz_rec:.5f}/{dz_true:.5f})")

    b_th_mean = float(np.mean(b_thetas))
    b_dz_mean = float(np.mean(b_dzs))

    # Real data: Gaussian template + Jackknife errors
    th_g, dz_g, amp_g, _ = fit_2d_template(xi_all, sigma_px, theta_edges, dz_edges, z_eff, template="gaussian")
    jk_g = [fit_2d_template(xi_jk[k], sigma_px, theta_edges, dz_edges, z_eff, template="gaussian")[:2] for k in range(n_jk)]
    jk_g_a = np.asarray(jk_g)
    sig_th_g = float(np.sqrt((n_jk - 1) / n_jk * np.sum((jk_g_a[:, 0] - np.mean(jk_g_a[:, 0])) ** 2)))
    sig_dz_g = float(np.sqrt((n_jk - 1) / n_jk * np.sum((jk_g_a[:, 1] - np.mean(jk_g_a[:, 1])) ** 2)))

    th_corr = th_g / b_th_mean
    dz_corr = dz_g / b_dz_mean
    sig_th_corr = sig_th_g / b_th_mean
    sig_dz_corr = sig_dz_g / b_dz_mean

    print(f"\n  [Method 1 Calibrated Real Data] (b_theta={b_th_mean:.4f}, b_dz={b_dz_mean:.4f})")
    print(f"    Raw Gaussian:    theta = {th_g:.4f} +/- {sig_th_g:.4f} deg, dz = {dz_g:.5f} +/- {sig_dz_g:.5f}")
    print(f"    Bias-Corrected:  theta = {th_corr:.4f} +/- {sig_th_corr:.4f} deg, dz = {dz_corr:.5f} +/- {sig_dz_corr:.5f}")
    print(f"    Pull vs Vacuum-P:    d_theta = {(th_corr - th_vp)/sig_th_corr:+.2f} sigma, d_dz = {(dz_corr - dz_vp)/sig_dz_corr:+.2f} sigma")
    print(f"    Pull vs Planck-LCDM: d_theta = {(th_corr - th_pl)/sig_th_corr:+.2f} sigma, d_dz = {(dz_corr - dz_pl)/sig_dz_corr:+.2f} sigma")

    # Method 2: Lognormal template directly on real data + 24 Jackknife realizations
    th_ln, dz_ln, amp_ln, sig_ln = fit_2d_template(xi_all, sigma_px, theta_edges, dz_edges, z_eff, template="lognormal")
    jk_ln = [fit_2d_template(xi_jk[k], sigma_px, theta_edges, dz_edges, z_eff, template="lognormal")[:2] for k in range(n_jk)]
    jk_ln_a = np.asarray(jk_ln)
    sig_th_ln = float(np.sqrt((n_jk - 1) / n_jk * np.sum((jk_ln_a[:, 0] - np.mean(jk_ln_a[:, 0])) ** 2)))
    sig_dz_ln = float(np.sqrt((n_jk - 1) / n_jk * np.sum((jk_ln_a[:, 1] - np.mean(jk_ln_a[:, 1])) ** 2)))

    print(f"\n  [Method 2 Lognormal Real Data] (amp={amp_ln:.5f}, sigma_ln={sig_ln:.4f})")
    print(f"    theta = {th_ln:.4f} +/- {sig_th_ln:.4f} deg, dz = {dz_ln:.5f} +/- {sig_dz_ln:.5f}")
    print(f"    Pull vs Vacuum-P:    d_theta = {(th_ln - th_vp)/sig_th_ln:+.2f} sigma, d_dz = {(dz_ln - dz_vp)/sig_dz_ln:+.2f} sigma")
    print(f"    Pull vs Planck-LCDM: d_theta = {(th_ln - th_pl)/sig_th_ln:+.2f} sigma, d_dz = {(dz_ln - dz_pl)/sig_dz_ln:+.2f} sigma\n")


def main() -> None:
    run_bin(V4_DIR / "desi_dr1_lrg_2m_jk_0.4_0.6.npz", 0.4, 0.6)
    run_bin(V4_DIR / "desi_dr1_lrg_2m_jk_0.6_0.8.npz", 0.6, 0.8)


if __name__ == "__main__":
    main()
