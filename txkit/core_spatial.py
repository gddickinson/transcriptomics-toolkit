"""Spatial transcriptomics statistics on spots (or cells) with x, y coordinates.

- `spatial_weights`: row-standardised k-nearest-neighbour weight matrix W (each spot's weights sum to 1).
- `morans_i`: Moran's I for every gene at once, I = (n / S0) * sum_ij w_ij z_i z_j / sum_i z_i^2 (z = centred values),
  with a permutation test (shuffle spot positions) and the analytic z-score under the normality assumption.
- `smooth_features` + `spatial_domains`: domain detection by clustering expression PCs after averaging each spot with
  its neighbours (a simple neighbourhood-smoothing scheme in the spirit of BayesSpace / SpaGCN, not a reimplementation).
- `raster`: put spot values onto an image grid for display.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.stats import norm

from .core_stats import bh


def spatial_weights(xy: np.ndarray, k: int = 6) -> sparse.csr_matrix:
    from sklearn.neighbors import NearestNeighbors
    xy = np.asarray(xy, float)
    n = len(xy)
    if n < 3:
        raise ValueError("need at least 3 spots")
    k = max(1, min(k, n - 1))
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy)
    rows = np.repeat(np.arange(n), k)
    w = sparse.csr_matrix((np.full(n * k, 1.0 / k), (rows, idx[:, 1:].ravel())), shape=(n, n))
    return w


def _moran(z: np.ndarray, w: sparse.csr_matrix) -> np.ndarray:
    n = z.shape[0]
    s0 = w.sum()
    num = (z * (w @ z)).sum(0)
    den = (z ** 2).sum(0)
    return n / s0 * num / np.where(den > 0, den, np.nan)


def morans_i(x: np.ndarray, w: sparse.csr_matrix, n_perm: int = 199, seed: int = 0) -> dict:
    """Moran's I per column of x (spots x genes) with one-sided permutation p-values (positive autocorrelation)."""
    x = np.asarray(x, float)
    n = x.shape[0]
    z = x - x.mean(0)
    obs = _moran(z, w)
    rng = np.random.default_rng(seed)
    ge = np.zeros(x.shape[1])
    for _ in range(n_perm):
        ge += _moran(z[rng.permutation(n)], w) >= obs - 1e-12
    p_perm = (ge + 1) / (n_perm + 1)
    # analytic moments under normality (Cliff & Ord 1981)
    ws = w + w.T
    s0 = w.sum()
    s1 = 0.5 * ws.multiply(ws).sum()
    s2 = ((np.asarray(w.sum(1)).ravel() + np.asarray(w.sum(0)).ravel()) ** 2).sum()
    ei = -1 / (n - 1)
    var = (n ** 2 * s1 - n * s2 + 3 * s0 ** 2) / ((n ** 2 - 1) * s0 ** 2) - ei ** 2
    zs = (obs - ei) / np.sqrt(var)
    p_perm = np.where(np.isfinite(obs), p_perm, np.nan)
    return {"I": obs, "z": zs, "p_norm": norm.sf(zs), "p_perm": p_perm, "padj": bh(p_perm), "expected": ei}


def smooth_features(f: np.ndarray, w: sparse.csr_matrix, alpha: float = 0.5, n_iter: int = 2) -> np.ndarray:
    """Repeatedly replace each spot's features by (1 - alpha) * own + alpha * mean of its neighbours."""
    h = np.asarray(f, float)
    for _ in range(n_iter):
        h = (1 - alpha) * h + alpha * (w @ h)
    return h


def spatial_domains(pcs: np.ndarray, w: sparse.csr_matrix, n_domains: int, alpha: float = 0.5, n_iter: int = 2,
                    seed: int = 0) -> np.ndarray:
    from sklearn.cluster import KMeans
    h = smooth_features(pcs, w, alpha, n_iter) if alpha > 0 and n_iter > 0 else pcs
    return KMeans(n_domains, n_init=10, random_state=seed).fit_predict(h)


def raster(xy: np.ndarray, values: np.ndarray, max_side: int = 64, fill=np.nan) -> np.ndarray:
    """Spot values on an image grid: exact grid if coordinates are already on a lattice, else binned."""
    xy = np.asarray(xy, float)
    ux, uy = np.unique(xy[:, 0]), np.unique(xy[:, 1])
    if len(ux) <= max_side and len(uy) <= max_side:
        ix, iy = np.searchsorted(ux, xy[:, 0]), np.searchsorted(uy, xy[:, 1])
        shape = (len(uy), len(ux))
    else:
        span = np.ptp(xy, 0)
        span[span == 0] = 1
        s = (max_side - 1) / span.max()
        ix = ((xy[:, 0] - xy[:, 0].min()) * s).round().astype(int)
        iy = ((xy[:, 1] - xy[:, 1].min()) * s).round().astype(int)
        shape = (iy.max() + 1, ix.max() + 1)
    img = np.full(shape, fill, float)
    img[iy, ix] = values
    return img


def upscale(img: np.ndarray, side: int = 320) -> np.ndarray:
    f = max(1, side // max(img.shape))
    return np.kron(img, np.ones((f, f)))
