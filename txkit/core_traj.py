"""Diffusion maps and diffusion pseudotime (DPT), plus a test for genes that change along pseudotime.

Diffusion map (Coifman & Lafon 2006; Haghverdi, Buettner & Theis 2015): a Gaussian kernel on the kNN graph with a
per-cell width sigma_i (distance to its k-th neighbour), density-normalised, turned into a Markov transition matrix T.
Its leading eigenvectors psi_1, psi_2, ... (diffusion components, DCs) are smooth coordinates along the data manifold.

DPT (Haghverdi et al. 2016): the distance between cells summed over all random-walk lengths,
    dpt(x, y)^2 = sum_i (lambda_i / (1 - lambda_i))^2 (psi_i(x) - psi_i(y))^2,
measured from a root cell; rescaled to [0, 1] it is the pseudotime.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.stats import f as f_dist

from .core_sc import knn
from .core_stats import bh


def diffusion_map(x: np.ndarray, k: int = 30, n_comps: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Returns (eigenvalues, right eigenvectors cells x n_comps) excluding the trivial first component."""
    n = len(x)
    if n < 10:
        raise ValueError("need at least 10 cells for a diffusion map")
    k = min(k, n - 1)
    idx, dist = knn(x, k)
    sig = dist[:, -1] + 1e-12
    rows = np.repeat(np.arange(n), k)
    cols = idx.ravel()
    s2 = sig[rows] ** 2 + sig[cols] ** 2
    w = np.sqrt(2 * sig[rows] * sig[cols] / s2) * np.exp(-dist.ravel() ** 2 / s2)
    kmat = sparse.csr_matrix((w, (rows, cols)), shape=(n, n))
    kmat = kmat.maximum(kmat.T)
    z = np.asarray(kmat.sum(1)).ravel()
    kt = sparse.diags(1 / z) @ kmat @ sparse.diags(1 / z)  # density normalisation (alpha = 1)
    d = np.asarray(kt.sum(1)).ravel()
    m = sparse.diags(d ** -0.5) @ kt @ sparse.diags(d ** -0.5)  # symmetric conjugate of T
    nc = min(n_comps + 1, n - 2)
    vals, vecs = eigsh(m, k=nc, which="LA", v0=np.ones(n))
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    psi = vecs * (d ** -0.5)[:, None]  # right eigenvectors of T
    psi = psi / np.linalg.norm(psi, axis=0)
    return vals[1:], psi[:, 1:]


def dpt(evals: np.ndarray, psi: np.ndarray, root: int) -> np.ndarray:
    """Diffusion pseudotime from `root`, rescaled to [0, 1]."""
    lam = np.clip(evals, 0, 0.9999)
    coords = psi * (lam / (1 - lam))[None, :]
    d = np.sqrt(((coords - coords[root]) ** 2).sum(1))
    return (d - d.min()) / (np.ptp(d) or 1)


def pick_root(psi: np.ndarray, how: str = "dc1-min", marked: np.ndarray | None = None) -> int:
    if how == "auto":
        how = "marked" if marked is not None and np.any(marked) else "dc1-min"
    if how == "marked":
        if marked is None or not np.any(marked):
            raise ValueError("root 'marked' needs a metadata column `root` with 1 on the starting cell")
        return int(np.flatnonzero(marked)[0])
    if how == "dc1-min":
        return int(np.argmin(psi[:, 0]))
    if how == "dc1-max":
        return int(np.argmax(psi[:, 0]))
    raise ValueError("root must be auto, marked, dc1-min or dc1-max")


def dynamic_genes(expr: np.ndarray, t: np.ndarray, n_bins: int = 10) -> dict:
    """Which genes change along pseudotime: one-way ANOVA of expression across equal-count pseudotime bins
    (catches rising, falling and transient genes). Returns F, p, BH q, R^2 and the binned means."""
    order = np.argsort(t)
    bins = np.empty(len(t), int)
    bins[order] = np.arange(len(t)) * n_bins // len(t)
    x = np.asarray(expr, float)
    grand = x.mean(0)
    means = np.stack([x[bins == b].mean(0) for b in range(n_bins)])
    counts = np.bincount(bins, minlength=n_bins)
    ssb = (counts[:, None] * (means - grand) ** 2).sum(0)
    sst = ((x - grand) ** 2).sum(0)
    ssw = sst - ssb
    df1, df2 = n_bins - 1, len(t) - n_bins
    f = (ssb / df1) / np.maximum(ssw / df2, 1e-12)
    p = f_dist.sf(f, df1, df2)
    p[sst == 0] = np.nan
    bin_t = np.array([t[bins == b].mean() for b in range(n_bins)])
    return {"F": f, "pvalue": p, "padj": bh(p), "r2": ssb / np.where(sst > 0, sst, 1), "bin_means": means,
            "bin_t": bin_t}
