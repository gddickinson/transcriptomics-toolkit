"""Doublet scores from simulated artificial doublets (the Scrublet idea, Wolock, Lopez & Klein 2019).

1. Simulate doublets by adding the raw counts of random pairs of observed cells.
2. Normalise + log1p both sets, pick HVGs on the observed cells, fit PCA on the observed cells and project the
   simulated doublets into the same space.
3. For every cell, count how many of its k nearest neighbours (in the combined set) are simulated doublets: q.
4. Convert to a doublet score that accounts for the simulated:observed ratio r and the expected doublet rate rho:
       score = q rho / r / (1 - rho - q (1 - rho - rho / r))
   Real doublets sit among simulated doublets, so they score high.
"""
from __future__ import annotations

import numpy as np

from .core_norm import sc_lognorm
from .core_sc import hvg, knn


def doublet_scores(counts: np.ndarray, sim_ratio: float = 2.0, expected_rate: float = 0.06, k: int | None = None,
                   n_pcs: int = 10, n_hvg: int = 1000, seed: int = 0) -> dict:
    x = np.asarray(counts, float)
    n = x.shape[0]
    if n < 20:
        raise ValueError("need at least 20 cells to score doublets")
    rng = np.random.default_rng(seed)
    n_sim = int(round(sim_ratio * n))
    pairs = rng.integers(0, n, (n_sim, 2))
    sim = x[pairs[:, 0]] + x[pairs[:, 1]]
    sel = hvg(x, min(n_hvg, x.shape[1]))["selected"]
    lo, ls = sc_lognorm(x)[:, sel], sc_lognorm(sim)[:, sel]
    mu, sd = lo.mean(0), lo.std(0)
    sd[sd == 0] = 1
    zo, zs = (lo - mu) / sd, (ls - mu) / sd
    _, s, vt = np.linalg.svd(zo, full_matrices=False)
    n_pcs = min(n_pcs, vt.shape[0])
    po, ps = zo @ vt[:n_pcs].T, zs @ vt[:n_pcs].T
    allp = np.vstack([po, ps])
    k = k or max(5, int(round(0.5 * np.sqrt(n))))
    idx, _ = knn(allp, k)
    is_sim = np.r_[np.zeros(n, bool), np.ones(n_sim, bool)]
    q = is_sim[idx].mean(1)
    r = n_sim / n
    rho = expected_rate
    score = q * rho / r / np.maximum(1 - rho - q * (1 - rho - rho / r), 1e-9)
    return {"score": score[:n], "sim_score": score[n:], "pcs_obs": po, "pcs_sim": ps, "k": k}


def auto_threshold(sim_scores: np.ndarray) -> float:
    """Threshold between the two modes of the simulated-doublet score distribution (Otsu's method).

    Simulated doublets of two similar cells look like singlets (low mode); those of two different types form the
    high mode. Observed cells above the threshold are called doublets."""
    from skimage.filters import threshold_otsu
    s = np.asarray(sim_scores, float)
    if np.ptp(s) == 0:
        return float(s[0])
    return float(threshold_otsu(s, nbins=64))
