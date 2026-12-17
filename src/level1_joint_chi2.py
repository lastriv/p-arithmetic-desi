"""
Level 1 Extended: Joint chi-squared analysis for DESI DR1 + BOSS/eBOSS + Pantheon+.

Compares fixed Planck LCDM against the Vacuum P-addition model (and optional
best-fit optimization) using full covariance matrices and analytic nuisance
marginalization for Pantheon+ SNe Ia.

Usage:
    python src/level1_joint_chi2.py --datasets desi_dr1
    python src/level1_joint_chi2.py --datasets desi_dr1 eboss_dr16 pantheon_plus --fit
    python src/level1_joint_chi2.py --fetch
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from p_arithmetic import PLANCK_LCDM, VACUUM_P_DEFAULT, CosmologyParams

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Public data URLs for --fetch
PANTHEON_DATA_URL = (
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/"
    "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat"
)
PANTHEON_COV_URL = (
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/"
    "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov"
)


@dataclass
class BAODataset:
    """BAO measurements with full covariance matrix."""

    name: str
    z_eff: np.ndarray
    obs_type: list[str]  # 'DV_rd', 'DM_rd', 'DH_rd'
    values: np.ndarray
    cov: np.ndarray

    def predict(self, cosmo: CosmologyParams) -> np.ndarray:
        preds = np.empty(len(self.z_eff), dtype=np.float64)
        for i, (z, kind) in enumerate(zip(self.z_eff, self.obs_type)):
            if kind == "DV_rd":
                preds[i] = cosmo.d_v(z) / cosmo.r_d
            elif kind == "DM_rd":
                preds[i] = cosmo.d_m(z) / cosmo.r_d
            elif kind == "DH_rd":
                preds[i] = cosmo.d_h(z) / cosmo.r_d
            else:
                raise ValueError(f"Unknown BAO observable type: {kind}")
        return preds

    def chi2(self, cosmo: CosmologyParams) -> float:
        delta = self.values - self.predict(cosmo)
        c_fac = cho_factor(self.cov)
        return float(delta @ cho_solve(c_fac, delta))


@dataclass
class SNDataset:
    """Supernova Ia distance-modulus dataset with full covariance matrix."""

    name: str
    z_cmb: np.ndarray
    z_hel: np.ndarray
    mu_obs: np.ndarray
    cov: np.ndarray

    def __post_init__(self) -> None:
        self._c_fac = cho_factor(self.cov)
        ones = np.ones(len(self.z_cmb), dtype=np.float64)
        self._cinv_ones = cho_solve(self._c_fac, ones)
        self._ones_cinv_ones = float(ones @ self._cinv_ones)

    def chi2(self, cosmo: CosmologyParams, marginalize_mb: bool = True) -> float:
        mu_th = cosmo.mu_array(self.z_cmb)
        # Apply standard (1+z_hel)/(1+z_cmb) luminosity-distance correction when distinct
        mu_th += 5.0 * np.log10((1.0 + self.z_hel) / (1.0 + self.z_cmb))
        delta = self.mu_obs - mu_th

        cinv_delta = cho_solve(self._c_fac, delta)
        chi2_raw = float(delta @ cinv_delta)
        if not marginalize_mb:
            return chi2_raw

        ones_cinv_delta = float(np.sum(cinv_delta))
        return float(chi2_raw - (ones_cinv_delta**2) / self._ones_cinv_ones)


@dataclass
class SH0ESPrior:
    """Local H0 measurement from SH0ES (Riess et al. 2022): 73.04 +/- 1.04 km/s/Mpc."""

    h0_obs: float = 73.04
    h0_err: float = 1.04
    name: str = "SH0ES H0 prior"

    def chi2(self, cosmo: CosmologyParams) -> float:
        return float(((cosmo.h0 - self.h0_obs) / self.h0_err) ** 2)


def load_desi_dr1_bao() -> BAODataset:
    """
    DESI 2024 DR1 BAO measurements (arXiv:2404.03002, Table 1).
    Includes BGS, LRG1, LRG2, LRG3+ELG1, ELG2, QSO, and Lya QSO with exact
    DM/rd - DH/rd cross-correlations.
    """
    entries = [
        # (z_eff, type, val, err)
        (0.295, "DV_rd", 7.93, 0.15),
        (0.510, "DM_rd", 13.62, 0.25),
        (0.510, "DH_rd", 20.98, 0.61),
        (0.706, "DM_rd", 16.85, 0.32),
        (0.706, "DH_rd", 20.08, 0.60),
        (0.930, "DM_rd", 21.71, 0.28),
        (0.930, "DH_rd", 17.88, 0.35),
        (1.317, "DM_rd", 27.79, 0.69),
        (1.317, "DH_rd", 13.82, 0.42),
        (1.491, "DV_rd", 26.07, 0.67),
        (2.330, "DM_rd", 39.71, 0.94),
        (2.330, "DH_rd", 8.52, 0.17),
    ]
    # Cross-correlations r(DM/rd, DH/rd) per redshift bin from DESI 2024 Table 1
    corrs = {
        (1, 2): -0.445,
        (3, 4): -0.420,
        (5, 6): -0.389,
        (7, 8): -0.444,
        (10, 11): -0.477,
    }
    n = len(entries)
    cov = np.zeros((n, n), dtype=np.float64)
    for i, (_, _, _, err) in enumerate(entries):
        cov[i, i] = err**2
    for (i, j), r in corrs.items():
        cov[i, j] = cov[j, i] = r * entries[i][3] * entries[j][3]

    return BAODataset(
        name="DESI DR1 BAO",
        z_eff=np.array([e[0] for e in entries]),
        obs_type=[e[1] for e in entries],
        values=np.array([e[2] for e in entries]),
        cov=cov,
    )


def load_eboss_dr16_bao() -> BAODataset:
    """
    BOSS DR12 + eBOSS DR16 BAO summary (Alam et al. 2021, PRD 103, 083533).
    """
    entries = [
        (0.15, "DV_rd", 4.47, 0.17),   # SDSS MGS
        (0.38, "DM_rd", 10.23, 0.17),  # BOSS Galaxies bin 1
        (0.38, "DH_rd", 25.00, 0.76),
        (0.51, "DM_rd", 13.36, 0.21),  # BOSS Galaxies bin 2
        (0.51, "DH_rd", 22.33, 0.58),
        (0.70, "DM_rd", 17.86, 0.33),  # eBOSS LRG
        (0.70, "DH_rd", 19.33, 0.53),
        (0.85, "DV_rd", 18.33, 0.57),  # eBOSS ELG
        (1.48, "DM_rd", 30.69, 0.80),  # eBOSS QSO
        (1.48, "DH_rd", 13.26, 0.55),
        (2.33, "DM_rd", 37.6, 1.9),    # eBOSS Lya
        (2.33, "DH_rd", 8.93, 0.28),
    ]
    n = len(entries)
    cov = np.diag([e[3] ** 2 for e in entries])
    return BAODataset(
        name="BOSS/eBOSS DR16 BAO",
        z_eff=np.array([e[0] for e in entries]),
        obs_type=[e[1] for e in entries],
        values=np.array([e[2] for e in entries]),
        cov=cov,
    )


def load_pantheon_plus(z_min: float = 0.01) -> SNDataset:
    """
    Load Pantheon+ SNe Ia data and full STAT+SYS covariance matrix from `data/pantheon_plus/`.
    """
    p_dir = DATA_DIR / "pantheon_plus"
    dat_path = p_dir / "Pantheon+SH0ES.dat"
    cov_path = p_dir / "Pantheon+SH0ES_STAT+SYS.cov"
    if not dat_path.exists() or not cov_path.exists():
        raise FileNotFoundError(
            f"Pantheon+ files not found in {p_dir}. Run with --fetch to download them."
        )

    raw = np.genfromtxt(dat_path, names=True, dtype=None, encoding="utf-8")
    mask = raw["zHD"] > z_min
    z_cmb = raw["zHD"][mask].astype(np.float64)
    z_hel = raw["zHEL"][mask].astype(np.float64)
    mu_obs = raw["MU_SH0ES"][mask].astype(np.float64)

    with cov_path.open("r", encoding="utf-8") as fh:
        n_tot = int(fh.readline().strip())
        flat_cov = np.loadtxt(fh, dtype=np.float64)
    full_cov = flat_cov.reshape((n_tot, n_tot))
    cov = full_cov[np.ix_(mask, mask)]

    return SNDataset(
        name=f"Pantheon+ (z>{z_min}, N={len(z_cmb)})",
        z_cmb=z_cmb,
        z_hel=z_hel,
        mu_obs=mu_obs,
        cov=cov,
    )


def fetch_pantheon_plus() -> None:
    """Download official Pantheon+ data and STAT+SYS covariance matrix."""
    import requests

    p_dir = DATA_DIR / "pantheon_plus"
    p_dir.mkdir(parents=True, exist_ok=True)
    for url, fname in [
        (PANTHEON_DATA_URL, "Pantheon+SH0ES.dat"),
        (PANTHEON_COV_URL, "Pantheon+SH0ES_STAT+SYS.cov"),
    ]:
        dest = p_dir / fname
        print(f"Downloading {fname}...")
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        print(f"  Saved to {dest} ({dest.stat().st_size / 1e6:.2f} MB)")


def evaluate_joint_chi2(datasets: Iterable[BAODataset | SNDataset], cosmo: CosmologyParams) -> dict[str, float]:
    """Compute per-dataset and total chi2 for a given cosmology."""
    results: dict[str, float] = {}
    total = 0.0
    for ds in datasets:
        val = ds.chi2(cosmo)
        results[ds.name] = val
        total += val
    results["TOTAL"] = total
    return results


def fit_vacuum_p(
    datasets: list[BAODataset | SNDataset],
    h0_fixed: float = 73.0,
    rd_fixed: float = 142.50,
) -> CosmologyParams:
    """Fit (Omega_m, alpha) of the Vacuum P-addition model on the joint datasets."""

    def objective(theta: np.ndarray) -> float:
        omega_m, alpha = theta
        if not (0.05 < omega_m < 0.8 and 0.2 < alpha < 2.0):
            return 1e12
        c = CosmologyParams(h0=h0_fixed, omega_m=omega_m, r_d=rd_fixed, alpha=alpha, name="Vacuum-P-Fit")
        return sum(ds.chi2(c) for ds in datasets)

    res = minimize(objective, x0=np.array([0.294, 0.94]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4})
    return CosmologyParams(
        h0=h0_fixed,
        omega_m=float(res.x[0]),
        r_d=rd_fixed,
        alpha=float(res.x[1]),
        name="Vacuum-P (Best-Fit)",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Level 1 Joint Chi-Squared: DESI DR1 + BOSS/eBOSS + Pantheon+")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["desi_dr1"],
        choices=["desi_dr1", "eboss_dr16", "pantheon_plus"],
        help="Datasets to include in joint chi2",
    )
    parser.add_argument("--fetch", action="store_true", help="Download Pantheon+ public data files")
    parser.add_argument("--with-shoes", action="store_true", help="Include SH0ES H0 = 73.04 +/- 1.04 prior")
    parser.add_argument("--fit", action="store_true", help="Optimize (Omega_m, alpha) on selected datasets")
    args = parser.parse_args()

    if args.fetch:
        fetch_pantheon_plus()
        return

    loaded: list[BAODataset | SNDataset | SH0ESPrior] = []
    for name in args.datasets:
        if name == "desi_dr1":
            loaded.append(load_desi_dr1_bao())
        elif name == "eboss_dr16":
            loaded.append(load_eboss_dr16_bao())
        elif name == "pantheon_plus":
            loaded.append(load_pantheon_plus())
    if args.with_shoes:
        loaded.append(SH0ESPrior())

    models = [PLANCK_LCDM, VACUUM_P_DEFAULT]
    if args.fit:
        models.append(fit_vacuum_p(loaded))

    print(f"Joint datasets: {', '.join(ds.name for ds in loaded)}\n")
    for model in models:
        scores = evaluate_joint_chi2(loaded, model)
        print(
            f"[{model.name}] H0={model.h0:.2f}, rd={model.r_d:.2f}, "
            f"Om={model.omega_m:.4f}, alpha={model.alpha:.4f}"
        )
        for k, v in scores.items():
            print(f"  {k}: chi2 = {v:.4f}")
        print()


if __name__ == "__main__":
    main()
