"""
Level 2: Cosmology-free 2D BAO correlation xi(theta, Delta z) from raw FITS catalogs.

Computes Landy-Szalay 2D pair counts DD, DR, RR directly in (theta, Delta z)
without converting (RA, Dec, z) into Mpc using a fiducial LCDM cosmology.
Supports:
  - Raw DESI EDR / DR1 and BOSS DR12 FITS catalogs (via astropy.io.fits)
  - Fast pair counting via `treecorr` when installed, or SciPy `cKDTree` fallback
  - BAO peak fitting in (theta_BAO, Delta z_BAO) vs Vacuum P-addition predictions
  - Non-associativity sensitivity check using exact P-addition (oplus_K)

Usage:
    python src/level2_raw_bao_2d.py --synthetic --z-min 0.4 --z-max 0.6
    python src/level2_raw_bao_2d.py --data data/LRG_clustering.dat.fits --randoms data/LRG_0_clustering.ran.fits
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

from p_arithmetic import PLANCK_LCDM, VACUUM_P_DEFAULT, p_sum

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


@dataclass
class RawCatalog:
    """Raw galaxy/random catalog in observable coordinates (no Mpc conversion)."""

    ra_deg: np.ndarray
    dec_deg: np.ndarray
    z: np.ndarray
    weight: np.ndarray

    def slice_redshift(self, z_min: float, z_max: float) -> "RawCatalog":
        mask = (self.z >= z_min) & (self.z <= z_max)
        return RawCatalog(
            ra_deg=self.ra_deg[mask],
            dec_deg=self.dec_deg[mask],
            z=self.z[mask],
            weight=self.weight[mask],
        )

    def unit_vectors(self) -> np.ndarray:
        ra = np.radians(self.ra_deg)
        dec = np.radians(self.dec_deg)
        cos_dec = np.cos(dec)
        return np.column_stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)))


def load_fits_catalog(
    path: Path,
    ra_col: str = "RA",
    dec_col: str = "DEC",
    z_col: str = "Z",
    weight_col: str = "WEIGHT",
) -> RawCatalog:
    """Load (RA, Dec, z, WEIGHT) from a DESI or BOSS FITS catalog."""
    try:
        from astropy.io import fits
    except ImportError as exc:
        raise ImportError(
            "astropy is required to read FITS catalogs. Install with: pip install astropy"
        ) from exc

    with fits.open(path, memmap=True) as hdul:
        tbl = hdul[1].data
        ra = np.asarray(tbl[ra_col], dtype=np.float64)
        dec = np.asarray(tbl[dec_col], dtype=np.float64)
        z = np.asarray(tbl[z_col], dtype=np.float64)
        if weight_col in tbl.names:
            w = np.asarray(tbl[weight_col], dtype=np.float64)
        else:
            w = np.ones_like(z)
    return RawCatalog(ra_deg=ra, dec_deg=dec, z=z, weight=w)


def generate_synthetic_catalog(
    n_data: int = 4000,
    n_rand: int = 8000,
    z_min: float = 0.4,
    z_max: float = 0.6,
    theta_bao_deg: float = 4.2,
    dz_bao: float = 0.044,
    seed: int = 42,
) -> tuple[RawCatalog, RawCatalog]:
    """
    Generate a small synthetic sky patch with an injected 2D BAO ring at
    (theta_bao_deg, dz_bao) for local pipeline verification without FITS files.
    """
    rng = np.random.default_rng(seed)

    def _uniform_patch(n: int) -> RawCatalog:
        ra = rng.uniform(140.0, 180.0, size=n)
        sin_dec = rng.uniform(np.sin(np.radians(5.0)), np.sin(np.radians(35.0)), size=n)
        dec = np.degrees(np.arcsin(sin_dec))
        z = rng.uniform(z_min, z_max, size=n)
        w = rng.uniform(0.8, 1.2, size=n)
        return RawCatalog(ra_deg=ra, dec_deg=dec, z=z, weight=w)

    rand_cat = _uniform_patch(n_rand)
    data_cat = _uniform_patch(n_data)

    # Inject a subtle BAO ring around ~25% of galaxies to mimic clustering peak
    n_ring = n_data // 4
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_ring)
    r_theta = rng.normal(theta_bao_deg, 0.35, size=n_ring)
    r_dz = rng.normal(dz_bao, 0.005, size=n_ring) * rng.choice([-1.0, 1.0], size=n_ring)

    src_idx = rng.integers(0, n_data - n_ring, size=n_ring)
    tgt_idx = np.arange(n_data - n_ring, n_data)
    data_cat.ra_deg[tgt_idx] = data_cat.ra_deg[src_idx] + r_theta * np.cos(phi) / np.cos(
        np.radians(data_cat.dec_deg[src_idx])
    )
    data_cat.dec_deg[tgt_idx] = np.clip(data_cat.dec_deg[src_idx] + r_theta * np.sin(phi), -89.0, 89.0)
    data_cat.z[tgt_idx] = np.clip(data_cat.z[src_idx] + r_dz, z_min, z_max)

    return data_cat, rand_cat


def _pair_counts_torch(
    cat1: RawCatalog,
    cat2: RawCatalog,
    theta_edges: np.ndarray,
    dz_edges: np.ndarray,
    auto: bool = False,
    batch_size: int = 1024,
    device: str = "auto",
) -> np.ndarray:
    """
    Memory-bounded tiled 2D pair counter using PyTorch (runs on CUDA GPU if available).
    Processes `batch_size` x `batch_size` tiles so RAM/VRAM stays under ~50 MB.
    """
    import torch

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    u1 = torch.tensor(cat1.unit_vectors(), dtype=torch.float32, device=dev)
    z1 = torch.tensor(cat1.z, dtype=torch.float32, device=dev)
    w1 = torch.tensor(cat1.weight, dtype=torch.float32, device=dev)

    if auto:
        u2, z2, w2 = u1, z1, w1
    else:
        u2 = torch.tensor(cat2.unit_vectors(), dtype=torch.float32, device=dev)
        z2 = torch.tensor(cat2.z, dtype=torch.float32, device=dev)
        w2 = torch.tensor(cat2.weight, dtype=torch.float32, device=dev)

    n1, n2 = len(z1), len(z2)
    n_th = len(theta_edges) - 1
    n_dz = len(dz_edges) - 1
    counts = torch.zeros(n_th * n_dz, dtype=torch.float64, device=dev)

    # Precompute cos(theta) edges (monotonically decreasing) -> sort ascending for searchsorted
    cos_edges = torch.tensor(np.cos(np.radians(theta_edges[::-1])), dtype=torch.float32, device=dev)
    dz_edges_t = torch.tensor(dz_edges, dtype=torch.float32, device=dev)
    cos_min = float(cos_edges[0].item())
    cos_max = float(cos_edges[-1].item())
    dz_max = float(dz_edges[-1])

    for i0 in range(0, n1, batch_size):
        i1 = min(i0 + batch_size, n1)
        j_start = i0 if auto else 0
        for j0 in range(j_start, n2, batch_size):
            j1 = min(j0 + batch_size, n2)
            dz = torch.abs(z1[i0:i1, None] - z2[None, j0:j1])
            mask = dz < dz_max
            if auto and i0 == j0:
                tri = torch.triu(torch.ones((i1 - i0, j1 - j0), dtype=torch.bool, device=dev), diagonal=1)
                mask = mask & tri
            if not torch.any(mask):
                continue

            dots = torch.clamp(u1[i0:i1] @ u2[j0:j1].T, -1.0, 1.0)
            mask = mask & (dots > cos_min) & (dots <= cos_max)
            if not torch.any(mask):
                continue

            idx_i, idx_j = torch.nonzero(mask, as_tuple=True)
            sel_dots = dots[idx_i, idx_j]
            sel_dz = dz[idx_i, idx_j]
            sel_w = (w1[i0 + idx_i] * w2[j0 + idx_j]).to(torch.float64)

            # cos_edges is ascending (largest theta -> smallest theta), so flip bin index
            it_rev = torch.bucketize(sel_dots, cos_edges, right=False) - 1
            it = (n_th - 1) - it_rev
            iz = torch.bucketize(sel_dz, dz_edges_t, right=True) - 1

            valid = (it >= 0) & (it < n_th) & (iz >= 0) & (iz < n_dz)
            if torch.any(valid):
                flat_idx = it[valid] * n_dz + iz[valid]
                counts.scatter_add_(0, flat_idx, sel_w[valid])

    return counts.reshape(n_th, n_dz).cpu().numpy()


def _pair_counts_kdtree(
    cat1: RawCatalog,
    cat2: RawCatalog,
    theta_edges: np.ndarray,
    dz_edges: np.ndarray,
    auto: bool = False,
) -> np.ndarray:
    """
    Count weighted pairs in (theta_deg, |Delta z|) bins using unit-sphere cKDTree.
    """
    u1 = cat1.unit_vectors()
    u2 = u1 if auto else cat2.unit_vectors()
    tree1 = cKDTree(u1)
    tree2 = tree1 if auto else cKDTree(u2)

    max_chord = 2.0 * np.sin(np.radians(theta_edges[-1]) / 2.0)
    pairs = tree1.query_ball_tree(tree2, r=max_chord)

    counts = np.zeros((len(theta_edges) - 1, len(dz_edges) - 1), dtype=np.float64)
    dz_min, dz_max = dz_edges[0], dz_edges[-1]
    th_min, th_max = theta_edges[0], theta_edges[-1]
    n_th = len(theta_edges) - 1
    n_dz = len(dz_edges) - 1

    for i, nbrs in enumerate(pairs):
        if not nbrs:
            continue
        j_arr = np.asarray(nbrs, dtype=np.int64)
        if auto:
            j_arr = j_arr[j_arr > i]
            if len(j_arr) == 0:
                continue

        dz = np.abs(cat1.z[i] - cat2.z[j_arr])
        dz_mask = (dz >= dz_min) & (dz < dz_max)
        if not np.any(dz_mask):
            continue
        j_arr = j_arr[dz_mask]
        dz = dz[dz_mask]

        dots = np.clip(u1[i] @ u2[j_arr].T, -1.0, 1.0)
        theta = np.degrees(np.arccos(dots))
        th_mask = (theta >= th_min) & (theta < th_max)
        if not np.any(th_mask):
            continue

        it = np.searchsorted(theta_edges, theta[th_mask], side="right") - 1
        iz = np.searchsorted(dz_edges, dz[th_mask], side="right") - 1
        valid = (it >= 0) & (it < n_th) & (iz >= 0) & (iz < n_dz)
        if np.any(valid):
            w_prod = cat1.weight[i] * cat2.weight[j_arr[th_mask]][valid]
            np.add.at(counts, (it[valid], iz[valid]), w_prod)

    return counts


def compute_landy_szalay_2d(
    data: RawCatalog,
    randoms: RawCatalog,
    theta_edges: np.ndarray,
    dz_edges: np.ndarray,
    backend: str = "auto",
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 2D Landy-Szalay correlation xi(theta, Delta z) = (DD - 2DR + RR) / RR.
    """
    use_torch = False
    if backend == "torch":
        use_torch = True
    elif backend == "auto":
        try:
            import torch  # noqa: F401
            use_torch = True
        except ImportError:
            use_torch = False

    if use_torch:
        dd = _pair_counts_torch(data, data, theta_edges, dz_edges, auto=True, batch_size=batch_size)
        dr = _pair_counts_torch(data, randoms, theta_edges, dz_edges, auto=False, batch_size=batch_size)
        rr = _pair_counts_torch(randoms, randoms, theta_edges, dz_edges, auto=True, batch_size=batch_size)
    else:
        dd = _pair_counts_kdtree(data, data, theta_edges, dz_edges, auto=True)
        dr = _pair_counts_kdtree(data, randoms, theta_edges, dz_edges, auto=False)
        rr = _pair_counts_kdtree(randoms, randoms, theta_edges, dz_edges, auto=True)

    sum_wd = float(np.sum(data.weight))
    sum_wr = float(np.sum(randoms.weight))
    norm_dd = 0.5 * (sum_wd**2 - float(np.sum(data.weight**2)))
    norm_rr = 0.5 * (sum_wr**2 - float(np.sum(randoms.weight**2)))
    norm_dr = sum_wd * sum_wr

    dd_n = dd / norm_dd
    dr_n = dr / norm_dr
    rr_n = rr / norm_rr

    with np.errstate(divide="ignore", invalid="ignore"):
        xi = np.where(rr_n > 0.0, (dd_n - 2.0 * dr_n + rr_n) / rr_n, 0.0)
    return xi, dd_n, dr_n, rr_n


def fit_bao_peak_2d(
    xi: np.ndarray,
    theta_edges: np.ndarray,
    dz_edges: np.ndarray,
) -> tuple[float, float]:
    """
    Fit a 1D Gaussian bump along the marginal theta and Delta z projections
    to estimate (theta_BAO, Delta z_BAO).
    """
    theta_centers = 0.5 * (theta_edges[:-1] + theta_edges[1:])
    dz_centers = 0.5 * (dz_edges[:-1] + dz_edges[1:])

    xi_theta = np.mean(xi, axis=1)
    xi_dz = np.mean(xi, axis=0)

    def _gauss_bg(x: np.ndarray, amp: float, mu: float, sig: float, c0: float) -> np.ndarray:
        return c0 + amp * np.exp(-0.5 * ((x - mu) / sig) ** 2)

    theta_init = float(theta_centers[np.argmax(xi_theta)])
    dz_init = float(dz_centers[np.argmax(xi_dz)])

    try:
        popt_t, _ = curve_fit(
            _gauss_bg,
            theta_centers,
            xi_theta,
            p0=[float(np.ptp(xi_theta)), theta_init, 0.5, float(np.min(xi_theta))],
            maxfev=5000,
        )
        theta_fit = float(popt_t[1])
    except RuntimeError:
        theta_fit = theta_init

    try:
        popt_z, _ = curve_fit(
            _gauss_bg,
            dz_centers,
            xi_dz,
            p0=[float(np.ptp(xi_dz)), dz_init, 0.008, float(np.min(xi_dz))],
            maxfev=5000,
        )
        dz_fit = float(popt_z[1])
    except RuntimeError:
        dz_fit = dz_init

    return theta_fit, dz_fit


def check_nonassociative_sensitivity(
    xi: np.ndarray,
    k_values: tuple[float, ...] = (1.0, 5.0, 20.0),
) -> dict[float, dict[str, float]]:
    """
    Test sensitivity of bin-summed 2D correlation vectors to non-associative
    P-addition (left, right, pairwise reductions of row vectors).
    """
    std_vec = np.sum(xi, axis=0)
    report: dict[float, dict[str, float]] = {}
    for k in k_values:
        l_vec = p_sum(xi, k=k, order="left")
        r_vec = p_sum(xi, k=k, order="right")
        p_vec = p_sum(xi, k=k, order="pairwise")
        report[k] = {
            "max_lr_diff": float(np.max(np.abs(l_vec - r_vec))),
            "max_lp_diff": float(np.max(np.abs(l_vec - p_vec))),
            "l2_vs_std": float(np.linalg.norm(l_vec - std_vec)),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Level 2: Cosmology-free 2D BAO xi(theta, Delta z)")
    parser.add_argument("--data", type=Path, help="Path to data FITS catalog")
    parser.add_argument("--randoms", type=Path, help="Path to randoms FITS catalog")
    parser.add_argument("--synthetic", action="store_true", help="Run on synthetic sky patch")
    parser.add_argument("--z-min", type=float, default=0.4, help="Minimum redshift")
    parser.add_argument("--z-max", type=float, default=0.6, help="Maximum redshift")
    parser.add_argument("--theta-max", type=float, default=8.0, help="Max angular separation (deg)")
    parser.add_argument("--n-theta", type=int, default=20, help="Number of theta bins")
    parser.add_argument("--dz-max", type=float, default=0.08, help="Max Delta z")
    parser.add_argument("--n-dz", type=int, default=20, help="Number of Delta z bins")
    parser.add_argument("--max-randoms", type=int, default=None, help="Optional random subsample size")
    parser.add_argument("--backend", choices=["auto", "torch", "kdtree"], default="auto", help="Pair counter backend")
    parser.add_argument("--batch-size", type=int, default=1024, help="Tile size for torch backend")
    args = parser.parse_args()

    if args.synthetic:
        z_eff = 0.5 * (args.z_min + args.z_max)
        data_cat, rand_cat = generate_synthetic_catalog(
            z_min=args.z_min,
            z_max=args.z_max,
            theta_bao_deg=VACUUM_P_DEFAULT.theta_bao_deg(z_eff),
            dz_bao=VACUUM_P_DEFAULT.dz_bao(z_eff),
        )
    elif args.data and args.randoms:
        data_cat = load_fits_catalog(args.data).slice_redshift(args.z_min, args.z_max)
        rand_cat = load_fits_catalog(args.randoms).slice_redshift(args.z_min, args.z_max)
        if args.max_randoms and len(rand_cat.z) > args.max_randoms:
            idx = np.random.default_rng(42).choice(len(rand_cat.z), size=args.max_randoms, replace=False)
            rand_cat = RawCatalog(
                ra_deg=rand_cat.ra_deg[idx],
                dec_deg=rand_cat.dec_deg[idx],
                z=rand_cat.z[idx],
                weight=rand_cat.weight[idx],
            )
    else:
        parser.error("Provide either --synthetic or both --data and --randoms.")
        return

    z_eff = float(np.average(data_cat.z, weights=data_cat.weight))
    theta_edges = np.linspace(0.5, args.theta_max, args.n_theta + 1)
    dz_edges = np.linspace(0.0, args.dz_max, args.n_dz + 1)

    print(f"Catalogs ready: N_data={len(data_cat.z)}, N_rand={len(rand_cat.z)}, z_eff={z_eff:.4f}")
    xi, _, _, _ = compute_landy_szalay_2d(
        data_cat, rand_cat, theta_edges, dz_edges, backend=args.backend, batch_size=args.batch_size
    )
    theta_fit, dz_fit = fit_bao_peak_2d(xi, theta_edges, dz_edges)

    print(f"\nFitted 2D BAO peak: theta_BAO = {theta_fit:.3f} deg, Delta z_BAO = {dz_fit:.5f}")
    for model in (VACUUM_P_DEFAULT, PLANCK_LCDM):
        print(
            f"  [{model.name}] predicted theta_BAO = {model.theta_bao_deg(z_eff):.3f} deg, "
            f"Delta z_BAO = {model.dz_bao(z_eff):.5f}"
        )

    sens = check_nonassociative_sensitivity(xi)
    print("\nNon-associative P-addition sensitivity on xi(theta, Delta z) row sums:")
    for k, metrics in sens.items():
        print(
            f"  K={k:4.1f}: max|left-right|={metrics['max_lr_diff']:.3e}, "
            f"max|left-pairwise|={metrics['max_lp_diff']:.3e}, "
            f"L2(P-sum - std)={metrics['l2_vs_std']:.3e}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"xi_2d_z_{args.z_min:.2f}_{args.z_max:.2f}.npz"
    np.savez(out_path, xi=xi, theta_edges=theta_edges, dz_edges=dz_edges, z_eff=z_eff)
    print(f"\nSaved 2D correlation grid to {out_path}")


if __name__ == "__main__":
    main()
