# P-Arithmetic DESI & BAO Cosmology (`p-arithmetic-desi`)

Numerical verification of the vacuum P-addition cosmological model on BAO datasets (**DESI DR1**, **BOSS/eBOSS DR16**) and Type Ia supernovae (**Pantheon+ + SH0ES**), including a cosmology-free Level 2 pipeline that computes the 2D correlation function $\xi(\theta, \Delta z)$ directly from raw DESI DR1 FITS catalogs without a fiducial $\Lambda\text{CDM}$ distance-redshift conversion.

---

## Cosmological Model

In [src/p_arithmetic.py](src/p_arithmetic.py), the vacuum P-addition expansion rate is parameterized as:
$$E^2(z) = \Omega_m (1+z)^3 + (1 - \Omega_m)\left(\frac{\tanh(\alpha \ln(1+z))}{\alpha \ln(1+z)}\right)^2$$
with baseline parameters $H_0 = 73.0\text{ km/s/Mpc}$, $r_d^{(P)} = 142.50\text{ Mpc}$, $\Omega_m = 0.294$, $\alpha = 0.94$, compared against fixed flat Planck $\Lambda\text{CDM}$ ($H_0 = 67.36\text{ km/s/Mpc}$, $r_d = 147.09\text{ Mpc}$, $\Omega_m = 0.3153$).

The exact P-addition operator $\boxplus_K$ (`oplus_k`) formalized in `p-arithmetic-lean/PArithmetic/Operation.lean` is also implemented for non-associativity and saturation checks.

---

## Level 1: Joint $\chi^2$ (`DESI DR1 + Pantheon+ + SH0ES`)

Implemented in [src/level1_joint_chi2.py](src/level1_joint_chi2.py) using full DESI DR1 BAO covariances, Pantheon+ `STAT+SYS` covariance ($N = 1590$, $z > 0.01$, $M_B$ analytically marginalized), and the SH0ES local $H_0 = 73.04 \pm 1.04\text{ km/s/Mpc}$ prior:

| Model | Parameters | DESI DR1 BAO | Pantheon+ | SH0ES $H_0$ | **Total (no SH0ES)** | **Total (with SH0ES)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Planck-LCDM** | $H_0=67.36,\ r_d=147.09,\ \Omega_m=0.3153$ | `21.15` | `1403.74` | `29.83` | `1424.89` | `1454.72` |
| **Vacuum-P (fixed)** | $H_0=73.00,\ r_d=142.50,\ \Omega_m=0.2940,\ \alpha=0.9400$ | **`14.29`** | `1415.77` | `0.0015` | `1430.06` | **`1430.06`** ($\Delta\chi^2 = -24.66$) |
| **Vacuum-P (Best-Fit)** | $H_0=73.00,\ r_d=142.50,\ \Omega_m=0.2854,\ \alpha=0.5511$ | `15.93` | `1412.86` | `0.0015` | `1428.79` | **`1428.80`** ($\Delta\chi^2 = -25.92$) |

---

## Level 2: Raw Catalog Tests (Without $\Lambda\text{CDM}$ Filter)

### 1. Pantheon+ SALT2 Tripp Standardization via $\boxplus_K$
In [src/level2_pantheon_tripp_p.py](src/level2_pantheon_tripp_p.py), the linear Tripp formula ($m_B + \alpha_T x_1 - \beta_T c - \gamma_M \mathbb{I}(M_{\text{host}} > 10) - \delta_{\text{bias}}$) is replaced with $\boxplus_K$. The optimizer drives $K \to 50.00$ (the linear limit), leaving the Pantheon+ geometric shape penalty ($\Delta\chi^2 \approx +11.2\text{ to }+11.5$) unchanged.

### 2. Direct 2D BAO Correlation $\xi(\theta, \Delta z)$ on DESI DR1 LRG
Instead of converting $(\text{RA}, \text{Dec}, z)$ into 3D Mpc coordinates via a fiducial $\Lambda\text{CDM}$ cosmology, [notebooks/kaggle_desi_dr1_2d_bao.py](file:///E:/projects/p-arithmetic-desi/notebooks/kaggle_desi_dr1_2d_bao.py) (and [src/level2_raw_bao_2d.py](src/level2_raw_bao_2d.py)) computes the Landy–Szalay estimator:
$$\xi(\theta, \Delta z) = \frac{DD - 2DR + RR}{RR}$$
directly in $(\theta, \Delta z)$ bins on CUDA GPUs (2× Tesla T4, FP32, up to 2M randoms per cap, 24 spatial Jackknife regions: 16 NGC + 8 SGC).

Local 2D elliptical-ring + RSD quadrupole broadband refits ([src/level2_refit_jk_v4.py](src/level2_refit_jk_v4.py)) and noiseless injection-recovery bias calibration + lognormal template checks ([src/level2_calibrate_bias.py](src/level2_calibrate_bias.py)) on the saved `results/kaggle_dr1_v5/` grids ($s_0 \in [0.60, 1.40]$) yield:

- **$0.4 \le z \le 0.6$ ($z_{\text{eff}} = 0.5098$, `506,911` LRGs + `3,177,451` randoms)**:
  - Calibrated Gaussian: $\theta_{\text{BAO}} = 4.411 \pm 0.190^\circ$ ($+0.12\sigma$ vs Vacuum-P `4.388°`, $+0.87\sigma$ vs Planck-LCDM `4.245°`)
  - Lognormal template: $\theta_{\text{BAO}} = 4.499 \pm 0.189^\circ$ ($+0.59\sigma$ vs Vacuum-P, $+1.34\sigma$ vs Planck-LCDM)
- **$0.6 \le z \le 0.8$ ($z_{\text{eff}} = 0.7063$, `771,894` LRGs + `3,786,301` randoms)**:
  - Calibrated Gaussian: $\theta_{\text{BAO}} = 3.369 \pm 0.210^\circ$ ($+0.21\sigma$ vs Vacuum-P `3.326°`, $+0.63\sigma$ vs Planck-LCDM `3.236°`)
  - Lognormal template: $\theta_{\text{BAO}} = 3.428 \pm 0.249^\circ$ ($+0.41\sigma$ vs Vacuum-P, $+0.77\sigma$ vs Planck-LCDM)

---

## Repository Structure

- `src/` — Level 1 and Level 2 Python scripts
  - `p_arithmetic.py` — Exact $\boxplus_K$ (`oplus_k`), `p_sum`, and cosmological observables
  - `level1_joint_chi2.py` — DESI DR1 + BOSS/eBOSS + Pantheon+ + SH0ES joint $\chi^2$
  - `level2_pantheon_tripp_p.py` — P-arithmetic Tripp standardization test on raw SALT2 parameters
  - `level2_raw_bao_2d.py` — Local cosmology-free 2D BAO $\xi(\theta, \Delta z)$ (PyTorch / cKDTree)
  - `level2_refit_2d_ring.py`, `level2_refit_jk_v4.py`, `level2_calibrate_bias.py` — 2D elliptical ring refit, Jackknife error propagation, and injection-recovery calibration
- `notebooks/` — Self-contained Kaggle 2× T4 GPU script (`kaggle_desi_dr1_2d_bao.py`) and metadata
- `results/` — Saved 2D correlation grids (`.npz`), diagnostic plots (`.png`), and Kaggle execution logs (`.log`)
- `data/` — Local cache for downloaded FITS catalogs and Pantheon+ covariance matrices (gitignored)

## Quick Start

```bash
pip install -r requirements.txt

# Level 1: Fetch Pantheon+ and run joint DESI DR1 + Pantheon+ + SH0ES fit
python src/level1_joint_chi2.py --fetch
python src/level1_joint_chi2.py --datasets desi_dr1 pantheon_plus --with-shoes --fit

# Level 2: Run Jackknife-weighted 2D refit & bias calibration on included DESI DR1 grids
python src/level2_refit_jk_v4.py
python src/level2_calibrate_bias.py
```
