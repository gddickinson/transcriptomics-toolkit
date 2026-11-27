"""Single-cell building blocks (matrices are cells x genes): QC metrics, highly variable genes, PCA, kNN graph,
Louvain graph clustering, Wilcoxon / AUC marker statistics and marker-set (module) scores.

The default chain used by several tools is `preprocess` = library-size normalisation + log1p -> HVGs -> scaled PCA.
"""
from __future__ import annotations

import numpy as np

from .core_norm import sc_lognorm
from .core_stats import bh, pca


def qc_metrics(x: np.ndarray, genes, mito_prefix: str = "MT-") -> dict:
    """Total counts, detected genes and mitochondrial fraction per cell."""
    x = np.asarray(x, float)
    mito = np.array([str(g).upper().startswith(mito_prefix.upper()) for g in genes])
    tot = x.sum(1)
    return {"total": tot, "n_genes": (x > 0).sum(1), "pct_mito": 100 * x[:, mito].sum(1) / np.where(tot > 0, tot, 1),
            "mito_genes": mito}


def mad_outlier(v: np.ndarray, nmads: float, side: str = "both", log: bool = False) -> np.ndarray:
    """True where v is more than `nmads` median absolute deviations from the median (on log scale if `log`)."""
    v = np.log1p(np.asarray(v, float)) if log else np.asarray(v, float)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826 or 1e-9
    lo, hi = v < med - nmads * mad, v > med + nmads * mad
    return lo if side == "low" else hi if side == "high" else (lo | hi)


def _local_fit(x: np.ndarray, y: np.ndarray, span: float = 0.3, n_eval: int = 120) -> np.ndarray:
    """LOESS-like local linear fit (tricube weights over the nearest `span` fraction), evaluated on a grid then
    interpolated, so it stays fast for tens of thousands of genes."""
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    grid = np.quantile(xs, np.linspace(0, 1, n_eval))
    k = max(10, int(span * len(xs)))
    fit = np.empty(n_eval)
    for i, g in enumerate(grid):
        d = np.abs(xs - g)
        idx = np.argpartition(d, min(k, len(d) - 1))[:k]
        h = d[idx].max() or 1e-9
        w = (1 - (d[idx] / h) ** 3) ** 3
        a = np.column_stack([np.ones(k), xs[idx] - g])
        coef = np.linalg.lstsq(a * np.sqrt(w)[:, None], ys[idx] * np.sqrt(w), rcond=None)[0]
        fit[i] = coef[0]
    return np.interp(x, grid, fit)


def hvg(counts: np.ndarray, n_top: int = 1000, flavor: str = "vst") -> dict:
    """Highly variable genes.

    vst (Seurat v3): fit log10 variance vs log10 mean of raw counts with a local regression; standardise each gene by
    the fitted SD (values clipped at sqrt(n_cells)); rank genes by the variance of the standardised values.
    dispersion (Seurat v1 / scanpy default): variance/mean of normalised data, z-scored within 20 mean bins.
    """
    x = np.asarray(counts, float)
    n = x.shape[0]
    mean, var = x.mean(0), x.var(0, ddof=1)
    ok = (mean > 0) & (var > 0)
    score = np.full(x.shape[1], -np.inf)
    trend = np.full(x.shape[1], np.nan)
    if ok.sum() < 3:
        raise ValueError("too few expressed genes for highly-variable-gene selection")
    if flavor == "vst":
        lm, lv = np.log10(mean[ok]), np.log10(var[ok])
        fitted = 10 ** _local_fit(lm, lv)
        sd = np.sqrt(fitted)
        z = np.clip((x[:, ok] - mean[ok]) / sd, -np.sqrt(n), np.sqrt(n))
        score[ok] = z.var(0, ddof=1)
        trend[ok] = fitted
    elif flavor == "dispersion":
        ln = np.expm1(sc_lognorm(x))
        m, v = ln.mean(0), ln.var(0, ddof=1)
        ok = (m > 0) & (v > 0)
        disp = np.log(v[ok] / m[ok])
        bins = np.digitize(np.log1p(m[ok]), np.quantile(np.log1p(m[ok]), np.linspace(0, 1, 21)[1:-1]))
        zs = np.zeros_like(disp)
        for b in np.unique(bins):
            s = bins == b
            sdv = disp[s].std() or 1.0
            zs[s] = (disp[s] - disp[s].mean()) / sdv
        score[ok] = zs
    else:
        raise ValueError("flavor must be 'vst' or 'dispersion'")
    top = np.argsort(score)[::-1][: min(n_top, int(np.isfinite(score).sum()))]
    sel = np.zeros(x.shape[1], bool)
    sel[top] = True
    return {"mean": mean, "var": var, "score": score, "trend": trend, "selected": sel, "order": top}


def scale(x: np.ndarray, clip: float = 10.0) -> np.ndarray:
    sd = x.std(0)
    return np.clip((x - x.mean(0)) / np.where(sd > 0, sd, 1), -clip, clip)


def preprocess(counts: np.ndarray, n_hvg: int = 1000, n_pcs: int = 20, target: float = 1e4) -> dict:
    """Normalise + log1p, pick HVGs (vst), scale them and run PCA. Returns a dict of intermediate results."""
    x = np.asarray(counts, float)
    if x.shape[0] < 5:
        raise ValueError("need at least 5 cells")
    logn = sc_lognorm(x, target)
    h = hvg(x, n_hvg)
    pcs, load, ratio = pca(scale(logn[:, h["selected"]]), n_pcs)
    return {"lognorm": logn, "hvg": h, "pcs": pcs, "loadings": load, "var_ratio": ratio}


def knn(emb: np.ndarray, k: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Indices and distances of each cell's k nearest neighbours (excluding itself)."""
    from sklearn.neighbors import NearestNeighbors
    k = max(1, min(k, len(emb) - 1))
    d, i = NearestNeighbors(n_neighbors=k + 1).fit(emb).kneighbors(emb)
    return i[:, 1:], d[:, 1:]


def knn_graph(emb: np.ndarray, k: int = 15, snn: bool = True):
    """networkx graph of the kNN relation. With `snn`, edges are weighted by shared-neighbour Jaccard overlap
    |N(i) & N(j)| / |N(i) | N(j)| (neighbourhoods include the cell itself), which down-weights noisy links."""
    import networkx as nx
    from scipy import sparse
    idx, _ = knn(emb, k)
    n, kk = idx.shape
    rows = np.repeat(np.arange(n), kk)
    cols = idx.ravel()
    if snn:
        a = sparse.csr_matrix((np.ones(n * (kk + 1)), (np.repeat(np.arange(n), kk + 1),
                               np.column_stack([np.arange(n), idx]).ravel())), shape=(n, n))
        shared = np.asarray((a[rows].multiply(a[cols])).sum(1)).ravel()
        w = shared / (2 * (kk + 1) - shared)
    else:
        w = np.ones(len(rows))
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_weighted_edges_from((int(i), int(j), float(x)) for i, j, x in zip(rows, cols, w) if x > 0)
    return g


def cluster_graph(g, resolution: float = 1.0, seed: int = 0) -> np.ndarray:
    """Community labels (0 = largest community) by Louvain modularity optimisation (networkx)."""
    import networkx as nx
    comms = nx.community.louvain_communities(g, weight="weight", resolution=resolution, seed=seed)
    labels = np.zeros(g.number_of_nodes(), int)
    for c, members in enumerate(sorted(comms, key=len, reverse=True)):
        labels[list(members)] = c
    return labels


def rank_genes(lognorm: np.ndarray, groups, genes) -> list[dict]:
    """One-vs-rest Wilcoxon rank-sum test per group and gene (normal approximation with tie correction).

    Returns one dict per group with arrays: auc (= U / n1 n0), z, pvalue, padj, logfc (mean log1p difference, as a
    natural-log fold change of normalised expression), pct_in, pct_out.
    """
    from scipy.stats import norm, rankdata
    x = np.asarray(lognorm, float)
    groups = np.asarray(groups).astype(str)
    n = x.shape[0]
    r = rankdata(x, axis=0)
    # tie correction term per gene: sum(t^3 - t) over tie groups
    xs = np.sort(x, axis=0)
    tie = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        _, cnt = np.unique(xs[:, j], return_counts=True)
        tie[j] = (cnt ** 3 - cnt).sum()
    out = []
    for gname in sorted(set(groups)):
        m = groups == gname
        n1, n0 = m.sum(), n - m.sum()
        if n1 == 0 or n0 == 0:
            continue
        u = r[m].sum(0) - n1 * (n1 + 1) / 2
        sd = np.sqrt(n1 * n0 / 12 * ((n + 1) - tie / (n * (n - 1))))
        z = (u - n1 * n0 / 2) / np.where(sd > 0, sd, np.inf)
        p = 2 * norm.sf(np.abs(z))
        out.append({"group": gname, "n": int(n1), "auc": u / (n1 * n0), "z": z, "pvalue": p, "padj": bh(p),
                    "logfc": x[m].mean(0) - x[~m].mean(0), "pct_in": (x[m] > 0).mean(0),
                    "pct_out": (x[~m] > 0).mean(0), "genes": np.asarray(genes)})
    return out


def module_score(lognorm: np.ndarray, genes, gene_set, n_bins: int = 24, n_ctrl: int = 50, seed: int = 0):
    """Seurat AddModuleScore: mean expression of the set minus the mean of expression-matched control genes."""
    rng = np.random.default_rng(seed)
    genes = np.asarray(genes)
    idx = np.flatnonzero(np.isin(genes, list(gene_set)))
    if len(idx) == 0:
        return np.full(lognorm.shape[0], np.nan), 0
    avg = lognorm.mean(0)
    ranks = np.argsort(np.argsort(avg + rng.normal(0, 1e-9, len(avg))))
    bins = (ranks * n_bins // len(avg)).astype(int)
    ctrl = []
    for gi in idx:
        pool = np.flatnonzero((bins == bins[gi]) & ~np.isin(np.arange(len(avg)), idx))
        if len(pool):
            ctrl.extend(rng.choice(pool, min(n_ctrl, len(pool)), replace=False))
    ctrl = np.unique(ctrl)
    base = lognorm[:, ctrl].mean(1) if len(ctrl) else 0
    return lognorm[:, idx].mean(1) - base, len(idx)
