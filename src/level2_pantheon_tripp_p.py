"""
Level 2 (Pantheon+): P-arithmetic Tripp standardization test on raw SALT2 parameters.

Instead of using the pre-standardized `MU_SH0ES` column, this script reconstructs
distance moduli from raw SALT2 parameters (`mB`, `x1`, `c`, `HOST_LOGMASS`,
and optional `biasCor_m_b`) using:
  1. Classical linear Tripp formula: mu = mB + alpha*x1 - beta*c - gamma*step - bias
  2. P-arithmetic Tripp formula: replacing linear addition of standardization
     terms with exact P-addition (oplus_K) across scales K.

Compares chi2 against Planck-LCDM and Vacuum-P (with M_B analytically marginalized).

Usage:
    python src/level2_pantheon_tripp_p.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from p_arithmetic import PLANCK_LCDM, VACUUM_P_DEFAULT, CosmologyParams, oplus_k

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "pantheon_plus"


def load_pantheon_raw(z_min: float = 0.01) -> dict[str, np.ndarray]:
    """Load raw SALT2 parameters and STAT+SYS covariance for zHD > z_min."""
    dat_path = DATA_DIR / "Pantheon+SH0ES.dat"
    cov_path = DATA_DIR / "Pantheon+SH0ES_STAT+SYS.cov"
    raw = np.genfromtxt(dat_path, names=True, dtype=None, encoding="utf-8")
    mask = raw["zHD"] > z_min

    with cov_path.open("r", encoding="utf-8") as fh:
        n_tot = int(fh.readline().strip())
        flat_cov = np.loadtxt(fh, dtype=np.float64)
    full_cov = flat_cov.reshape((n_tot, n_tot))
    cov = full_cov[np.ix_(mask, mask)]

    c_fac = cho_factor(cov)
    n_sn = int(np.sum(mask))
    cinv = cho_solve(c_fac, np.eye(n_sn, dtype=np.float64))
    ones = np.ones(n_sn, dtype=np.float64)
    cinv_ones = cinv @ ones
    ones_cinv_ones = float(ones @ cinv_ones)

    host_mass = raw["HOST_LOGMASS"][mask].astype(np.float64)
    mass_step = np.where((host_mass > 10.0) & (host_mass < 99.0), 1.0, 0.0)

    return {
        "z_cmb": raw["zHD"][mask].astype(np.float64),
        "z_hel": raw["zHEL"][mask].astype(np.float64),
        "mu_pub": raw["MU_SH0ES"][mask].astype(np.float64),
        "mB": raw["mB"][mask].astype(np.float64),
        "x1": raw["x1"][mask].astype(np.float64),
        "c": raw["c"][mask].astype(np.float64),
        "bias": raw["biasCor_m_b"][mask].astype(np.float64),
        "mass_step": mass_step,
        "cinv": cinv,
        "ones_cinv_ones": ones_cinv_ones,
    }


def chi2_marg(mu_obs: np.ndarray, mu_th: np.ndarray, data: dict[str, np.ndarray]) -> float:
    """Compute chi2 with M_B analytically marginalized."""
    delta = mu_obs - mu_th
    cinv_delta = data["cinv"] @ delta
    chi2_raw = float(delta @ cinv_delta)
    ones_cinv_delta = float(np.sum(cinv_delta))
    return float(chi2_raw - (ones_cinv_delta**2) / data["ones_cinv_ones"])


def mu_theory(cosmo: CosmologyParams, data: dict[str, np.ndarray]) -> np.ndarray:
    """Model distance modulus including heliocentric redshift correction."""
    return cosmo.mu_array(data["z_cmb"]) + 5.0 * np.log10((1.0 + data["z_hel"]) / (1.0 + data["z_cmb"]))


def tripp_linear(
    data: dict[str, np.ndarray],
    alpha_t: float,
    beta_t: float,
    gamma_m: float,
    use_bias: bool = True,
) -> np.ndarray:
    """Standard linear Tripp standardization."""
    corr = alpha_t * data["x1"] - beta_t * data["c"] - gamma_m * data["mass_step"]
    if use_bias:
        corr -= data["bias"]
    return data["mB"] + corr


def tripp_p_arith(
    data: dict[str, np.ndarray],
    alpha_t: float,
    beta_t: float,
    gamma_m: float,
    k_scale: float,
    use_bias: bool = True,
) -> np.ndarray:
    """
    P-arithmetic Tripp standardization: combines the SALT2 correction terms
    via exact scalar P-addition oplus_K(a, b, K) = K^2 (a + b) / (K^2 - a*b)
    before adding to mB (or combining with centered mB).
    """
    t_x1 = alpha_t * data["x1"]
    t_c = -beta_t * data["c"]
    t_m = -gamma_m * data["mass_step"]

    corr = oplus_k(t_x1, t_c, k_scale)
    corr = oplus_k(corr, t_m, k_scale)
    if use_bias:
        corr = oplus_k(corr, -data["bias"], k_scale)

    # Combine centered mB with corr via P-addition, then restore mean mB offset
    # (constant offset cancels under analytical M_B marginalization anyway)
    mb_centered = data["mB"] - float(np.mean(data["mB"]))
    return oplus_k(mb_centered, corr, k_scale)


def fit_tripp(
    data: dict[str, np.ndarray],
    mu_th: np.ndarray,
    p_mode: bool = False,
    use_bias: bool = True,
) -> tuple[float, tuple[float, ...]]:
    """Optimize Tripp nuisance parameters (alpha_T, beta_T, gamma_M[, K])."""
    if not p_mode:
        def obj(theta: np.ndarray) -> float:
            a_t, b_t, g_m = theta
            if not (0.0 < a_t < 0.5 and 1.0 < b_t < 6.0 and -0.3 < g_m < 0.3):
                return 1e12
            mu_obs = tripp_linear(data, a_t, b_t, g_m, use_bias=use_bias)
            return chi2_marg(mu_obs, mu_th, data)

        res = minimize(obj, x0=np.array([0.148, 3.11, 0.05]), method="Nelder-Mead", options={"xatol": 1e-3})
        return float(res.fun), tuple(float(x) for x in res.x)

    def obj_p(theta: np.ndarray) -> float:
        a_t, b_t, g_m, k_val = theta
        if not (0.0 < a_t < 0.5 and 1.0 < b_t < 6.0 and -0.3 < g_m < 0.3 and 0.5 < k_val < 50.0):
            return 1e12
        mu_obs = tripp_p_arith(data, a_t, b_t, g_m, k_val, use_bias=use_bias)
        return chi2_marg(mu_obs, mu_th, data)

    res = minimize(obj_p, x0=np.array([0.148, 3.11, 0.05, 5.0]), method="Nelder-Mead", options={"xatol": 1e-3})
    return float(res.fun), tuple(float(x) for x in res.x)


def main() -> None:
    data = load_pantheon_raw(z_min=0.01)
    print(f"Loaded Pantheon+ raw SALT2 catalog: N = {len(data['z_cmb'])}\n")

    models = [PLANCK_LCDM, VACUUM_P_DEFAULT]
    for model in models:
        mu_th = mu_theory(model, data)
        chi2_pub = chi2_marg(data["mu_pub"], mu_th, data)
        chi2_lin, p_lin = fit_tripp(data, mu_th, p_mode=False, use_bias=True)
        chi2_p, p_p = fit_tripp(data, mu_th, p_mode=True, use_bias=True)
        chi2_lin_nobias, p_lin_nb = fit_tripp(data, mu_th, p_mode=False, use_bias=False)
        chi2_p_nobias, p_p_nb = fit_tripp(data, mu_th, p_mode=True, use_bias=False)

        print(f"[{model.name}] (H0={model.h0}, Om={model.omega_m}, alpha={model.alpha})")
        print(f"  Published MU_SH0ES:          chi2 = {chi2_pub:.4f}")
        print(f"  Linear Tripp (with bias):    chi2 = {chi2_lin:.4f}  (a={p_lin[0]:.3f}, b={p_lin[1]:.3f}, g={p_lin[2]:.3f})")
        print(f"  P-Arith Tripp (with bias):   chi2 = {chi2_p:.4f}  (a={p_p[0]:.3f}, b={p_p[1]:.3f}, g={p_p[2]:.3f}, K={p_p[3]:.2f})")
        print(f"  Linear Tripp (NO biasCor):   chi2 = {chi2_lin_nobias:.4f}  (a={p_lin_nb[0]:.3f}, b={p_lin_nb[1]:.3f}, g={p_lin_nb[2]:.3f})")
        print(f"  P-Arith Tripp (NO biasCor):  chi2 = {chi2_p_nobias:.4f}  (a={p_p_nb[0]:.3f}, b={p_p_nb[1]:.3f}, g={p_p_nb[2]:.3f}, K={p_p_nb[3]:.2f})")
        print()


if __name__ == "__main__":
    main()
