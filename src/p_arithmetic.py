"""
Core P-arithmetic operations and cosmological distance/BAO predictors.

Implements the exact P-addition operation (⊞_K) formalized in
`p-arithmetic-lean/PArithmetic/Operation.lean` along with cosmological
background observables for Level 1 (chi-squared) and Level 2 (raw 2D BAO).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.integrate import quad

C_KM_S = 299792.458


def p_denominator(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Compute D_K(a, b) = K^4 + |a|^2 |b|^2 - 2 K^2 (a . b)."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.ndim == 0 or (a_arr.ndim == 1 and b_arr.ndim == 1 and a_arr.shape != b_arr.shape):
        nsq_a = a_arr**2
        nsq_b = b_arr**2
        dot_ab = a_arr * b_arr
    elif a_arr.ndim == 1 and b_arr.ndim == 1:
        # Treat 1D equal-length arrays as elementwise scalars unless vector_dot is needed
        nsq_a = a_arr**2
        nsq_b = b_arr**2
        dot_ab = a_arr * b_arr
    else:
        nsq_a = np.sum(a_arr**2, axis=-1)
        nsq_b = np.sum(b_arr**2, axis=-1)
        dot_ab = np.sum(a_arr * b_arr, axis=-1)
    return k**4 + nsq_a * nsq_b - 2.0 * (k**2) * dot_ab


def oplus_k(a: np.ndarray | float, b: np.ndarray | float, k: float) -> np.ndarray | float:
    """
    Exact P-addition a ⊞_K b from PArithmetic/Operation.lean:
        a ⊞_K b = K^2 [ (K^2 + |a|^2) b + (K^2 - |b|^2 - 2 a.b) a ] / D_K(a, b)

    Works for scalar values (1D) as well as N-D vector arrays (last axis = vector coords).
    """
    if k == 0.0:
        raise ValueError("Scale parameter K must be non-zero.")

    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    scalar_input = a_arr.ndim == 0 and b_arr.ndim == 0

    if a_arr.ndim <= 1 and b_arr.ndim <= 1:
        nsq_a = a_arr**2
        nsq_b = b_arr**2
        dot_ab = a_arr * b_arr
        denom = k**4 + nsq_a * nsq_b - 2.0 * (k**2) * dot_ab
        num = (k**2) * ((k**2 + nsq_a) * b_arr + (k**2 - nsq_b - 2.0 * dot_ab) * a_arr)
    else:
        nsq_a = np.sum(a_arr**2, axis=-1, keepdims=True)
        nsq_b = np.sum(b_arr**2, axis=-1, keepdims=True)
        dot_ab = np.sum(a_arr * b_arr, axis=-1, keepdims=True)
        denom = k**4 + nsq_a * nsq_b - 2.0 * (k**2) * dot_ab
        num = (k**2) * ((k**2 + nsq_a) * b_arr + (k**2 - nsq_b - 2.0 * dot_ab) * a_arr)

    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(denom != 0.0, num / denom, 0.0)

    return float(res) if scalar_input else res


def p_sum(
    values: np.ndarray,
    k: float,
    order: Literal["left", "right", "pairwise"] = "left",
) -> np.ndarray | float:
    """
    Reduce a sequence of scalars or vectors using P-addition ⊞_K.

    Because vector ⊞_K is non-associative, comparing `left`, `right`, and `pairwise`
    reductions directly probes non-associativity sensitivity.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0
    if n == 1:
        return arr[0]

    if order == "left":
        acc = arr[0]
        for i in range(1, n):
            acc = oplus_k(acc, arr[i], k)
        return acc
    if order == "right":
        acc = arr[-1]
        for i in range(n - 2, -1, -1):
            acc = oplus_k(arr[i], acc, k)
        return acc
    if order == "pairwise":
        cur = arr
        while len(cur) > 1:
            pairs = [oplus_k(cur[i], cur[i + 1], k) for i in range(0, len(cur) - 1, 2)]
            if len(cur) % 2 == 1:
                pairs.append(cur[-1])
            cur = np.asarray(pairs, dtype=np.float64)
        return cur[0]
    raise ValueError(f"Unknown reduction order: {order}")


@dataclass(frozen=True)
class CosmologyParams:
    """Parameters for flat LCDM or Vacuum P-addition cosmology."""

    h0: float = 73.0
    omega_m: float = 0.294
    r_d: float = 142.50
    alpha: float = 0.94
    name: str = "Vacuum-P"
    use_p_vacuum: bool = True

    def e_z(self, z: float) -> float:
        """
        Dimensionless Hubble parameter E(z) = H(z) / H0.

        For standard flat LCDM (use_p_vacuum=False or alpha=0):
            E^2(z) = Omega_m (1+z)^3 + (1 - Omega_m)
        For Vacuum P-addition (use_p_vacuum=True):
            E^2(z) = Omega_m (1+z)^3 + (1 - Omega_m) * (tanh(alpha * eps) / (alpha * eps))^2
        where eps = ln(1 + z).
        """
        zp1 = 1.0 + z
        omega_de = 1.0 - self.omega_m
        if not self.use_p_vacuum or self.alpha == 0.0 or z == 0.0:
            de_factor = 1.0
        else:
            ae = self.alpha * float(np.log(zp1))
            de_factor = (float(np.tanh(ae)) / ae) ** 2
        return float(np.sqrt(self.omega_m * zp1**3 + omega_de * de_factor))

    def h_z(self, z: float) -> float:
        """Hubble parameter H(z) in km/s/Mpc."""
        return self.h0 * self.e_z(z)

    def d_h(self, z: float) -> float:
        """Hubble distance D_H(z) = c / H(z) in Mpc."""
        return C_KM_S / self.h_z(z)

    def d_m(self, z: float) -> float:
        """Transverse comoving distance D_M(z) in Mpc (flat universe)."""
        val, _ = quad(lambda zp: 1.0 / self.e_z(zp), 0.0, float(z), epsrel=1e-9)
        return (C_KM_S / self.h0) * val

    def d_v(self, z: float) -> float:
        """Isotropic BAO volume-averaged distance D_V(z) in Mpc."""
        dm = self.d_m(z)
        dh = self.d_h(z)
        return float((z * dm**2 * dh) ** (1.0 / 3.0))

    def d_l(self, z: float) -> float:
        """Luminosity distance D_L(z) = (1+z) D_M(z) in Mpc."""
        return (1.0 + z) * self.d_m(z)

    def mu(self, z: float) -> float:
        """Distance modulus mu(z) = 5 log10(D_L / Mpc) + 25."""
        return float(5.0 * np.log10(self.d_l(z)) + 25.0)

    def mu_array(self, z_arr: np.ndarray, n_grid: int = 1024) -> np.ndarray:
        """Vectorized distance modulus mu(z) via cumulative trapezoid on a fine grid."""
        from scipy.integrate import cumulative_trapezoid

        z_arr = np.asarray(z_arr, dtype=np.float64)
        z_max = float(np.max(z_arr))
        z_grid = np.linspace(0.0, z_max, n_grid)
        zp1 = 1.0 + z_grid
        omega_de = 1.0 - self.omega_m
        if not self.use_p_vacuum or self.alpha == 0.0:
            de_factor = np.ones_like(z_grid)
        else:
            ae = self.alpha * np.log(zp1)
            with np.errstate(divide="ignore", invalid="ignore"):
                de_factor = np.where(ae != 0.0, (np.tanh(ae) / ae) ** 2, 1.0)
        inv_e = 1.0 / np.sqrt(self.omega_m * zp1**3 + omega_de * de_factor)
        chi_grid = cumulative_trapezoid(inv_e, z_grid, initial=0.0)
        dm = (C_KM_S / self.h0) * np.interp(z_arr, z_grid, chi_grid)
        dl = (1.0 + z_arr) * dm
        return 5.0 * np.log10(dl) + 25.0

    def theta_bao_deg(self, z: float) -> float:
        """Predicted angular BAO scale theta_BAO(z) = r_d / D_M(z) in degrees."""
        return float(np.degrees(self.r_d / self.d_m(z)))

    def dz_bao(self, z: float) -> float:
        """Predicted radial BAO scale Delta z_BAO(z) = r_d / D_H(z)."""
        return float(self.r_d / self.d_h(z))


PLANCK_LCDM = CosmologyParams(
    h0=67.36,
    omega_m=0.3153,
    r_d=147.09,
    alpha=0.0,
    name="Planck-LCDM",
    use_p_vacuum=False,
)

VACUUM_P_DEFAULT = CosmologyParams(
    h0=73.0,
    omega_m=0.294,
    r_d=142.50,
    alpha=0.94,
    name="Vacuum-P",
)
