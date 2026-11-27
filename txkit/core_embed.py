"""2-D embeddings for visualising cells: t-SNE (scikit-learn) and a compact UMAP re-implementation.

`umap_lite` follows the UMAP recipe (McInnes, Healy & Melville 2018): a fuzzy kNN graph (per-cell bandwidth so each
cell's neighbour weights sum to log2 k), symmetrised by fuzzy union, then a 2-D layout optimised by stochastic
gradient descent with attractive moves along graph edges and repulsive moves from randomly sampled cells, using the
curve 1 / (1 + a d^(2b)) fitted to `min_dist`. It is a teaching implementation: same idea, fewer optimisations than
the `umap-learn` package (no approximate-NN search, a fixed number of negative samples, PCA initialisation instead of
spectral). If `umap-learn` is installed, `method="umap-learn"` uses it instead.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from .core_sc import knn


def tsne(x: np.ndarray, perplexity: float = 30.0, seed: int = 0, max_iter: int = 500) -> np.ndarray:
    from sklearn.manifold import TSNE
    perplexity = min(perplexity, max(2.0, (len(x) - 1) / 3))
    return TSNE(2, perplexity=perplexity, init="pca", random_state=seed, max_iter=max_iter).fit_transform(x)


def _ab(min_dist: float, spread: float = 1.0) -> tuple[float, float]:
    d = np.linspace(0, 3 * spread, 300)
    target = np.where(d < min_dist, 1.0, np.exp(-(d - min_dist) / spread))
    (a, b), _ = curve_fit(lambda x, a, b: 1 / (1 + a * x ** (2 * b)), d, target, p0=(1.6, 0.9), maxfev=5000)
    return float(a), float(b)


def fuzzy_graph(x: np.ndarray, k: int = 15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Edges (i, j, weight) of the symmetrised fuzzy simplicial set."""
    from scipy import sparse
    idx, dist = knn(x, k)
    n, kk = idx.shape
    rho = dist[:, 0]
    target = np.log2(kk)
    lo, hi = np.zeros(n), np.full(n, np.inf)
    sigma = np.ones(n)
    for _ in range(64):  # binary search for each cell's bandwidth
        s = np.exp(-np.maximum(dist - rho[:, None], 0) / sigma[:, None]).sum(1)
        big = s > target
        hi = np.where(big, sigma, hi)
        lo = np.where(big, lo, sigma)
        sigma = np.where(np.isinf(hi), sigma * 2, (lo + hi) / 2)
    w = np.exp(-np.maximum(dist - rho[:, None], 0) / sigma[:, None])
    p = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(n), kk), idx.ravel())), shape=(n, n))
    sym = (p + p.T - p.multiply(p.T)).tocoo()
    return sym.row, sym.col, sym.data


def umap_lite(x: np.ndarray, k: int = 15, min_dist: float = 0.3, n_epochs: int = 200, seed: int = 0,
              init: np.ndarray | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(x)
    if n < 4:
        raise ValueError("need at least 4 cells for an embedding")
    a, b = _ab(min_dist)
    i, j, w = fuzzy_graph(x, min(k, n - 1))
    if init is None:
        xc = x - x.mean(0)
        u, s, _ = np.linalg.svd(xc, full_matrices=False)
        init = u[:, :2] * s[:2]
    y = 10 * (init - init.mean(0)) / (np.abs(init).max() + 1e-12)
    keep = w >= w.max() / n_epochs
    i, j, w = i[keep], j[keep], w[keep]
    neg = 5
    for ep in range(n_epochs):
        lr = 1.0 * (1 - ep / n_epochs)
        use = rng.random(len(w)) < w / w.max()  # edges sampled in proportion to their weight
        ii, jj = i[use], j[use]
        diff = y[ii] - y[jj]
        d2 = (diff ** 2).sum(1)
        coef = (-2 * a * b * d2 ** (b - 1)) / (1 + a * d2 ** b)
        coef[d2 == 0] = 0
        grad = np.clip(coef[:, None] * diff, -4, 4)
        np.add.at(y, ii, lr * grad)
        np.add.at(y, jj, -lr * grad)
        kk = rng.integers(0, n, (len(ii), neg))
        diffn = y[ii][:, None, :] - y[kk]
        d2n = (diffn ** 2).sum(2)
        coefn = (2 * b) / ((0.001 + d2n) * (1 + a * d2n ** b))
        gradn = np.clip(coefn[..., None] * diffn, -4, 4).sum(1)
        np.add.at(y, ii, lr * gradn)
    return y


def umap_learn(x, k=15, min_dist=0.3, seed=0):
    """Optional: the reference `umap-learn` implementation when it is installed."""
    try:
        import umap  # type: ignore
    except ImportError as e:
        raise ValueError("umap-learn is not installed; use method 'umap-lite' or 't-SNE'") from e
    return umap.UMAP(n_neighbors=k, min_dist=min_dist, random_state=seed).fit_transform(x)


def knn_preservation(high: np.ndarray, low: np.ndarray, k: int = 15) -> float:
    """Mean fraction of each cell's k nearest neighbours in the high-dimensional space that remain among its k nearest
    neighbours in the embedding (1 = local structure fully kept)."""
    a, _ = knn(high, k)
    b, _ = knn(low, k)
    return float(np.mean([len(set(r) & set(s)) / k for r, s in zip(a, b)]))
