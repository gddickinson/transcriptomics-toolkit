"""Shared statistics helpers: multiple testing, scoring against ground truth, PCA and small matrix utilities.

Used by every area (bulk, single-cell, spatial), so the same FDR and precision/recall definitions apply everywhere.
"""
from __future__ import annotations

import numpy as np


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values). NaN p-values stay NaN and are not counted as tests."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.clip(q, 0, 1)
    out[ok] = res
    return out


def precision_recall(called: np.ndarray, truth: np.ndarray) -> dict:
    """Precision, recall, observed false discovery proportion and counts for boolean calls vs boolean truth."""
    called = np.asarray(called, bool)
    truth = np.asarray(truth, bool)
    tp = int((called & truth).sum())
    fp = int((called & ~truth).sum())
    fn = int((~called & truth).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "fdp": fp / (tp + fp) if tp + fp else 0.0}


def auc(score: np.ndarray, truth: np.ndarray) -> float:
    """Area under the ROC curve (probability a random positive scores above a random negative; ties count half)."""
    from scipy.stats import rankdata
    score = np.asarray(score, float)
    truth = np.asarray(truth, bool)
    n1, n0 = truth.sum(), (~truth).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[truth].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ari(a, b) -> float:
    """Adjusted Rand index between two labelings (1 = identical partitions, ~0 = chance)."""
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(np.asarray(a).astype(str), np.asarray(b).astype(str)))


def silhouette(x: np.ndarray, labels) -> float:
    """Mean silhouette width of `labels` in the space `x` (1 = tight separate groups, 0 = overlapping)."""
    from sklearn.metrics import silhouette_score
    labels = np.asarray(labels).astype(str)
    if len(set(labels)) < 2 or len(labels) < 3:
        return float("nan")
    return float(silhouette_score(x, labels))


def pca(x: np.ndarray, n: int = 10, scale: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA of rows of `x` (observations x features).

    Returns (scores, loadings features x n, explained variance ratio)."""
    x = np.asarray(x, float)
    xc = x - x.mean(0)
    if scale:
        sd = xc.std(0)
        xc = xc / np.where(sd > 0, sd, 1)
    n = max(1, min(n, min(xc.shape) - 1 if min(xc.shape) > 1 else 1))
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    var = s ** 2
    ratio = var / var.sum() if var.sum() > 0 else np.zeros_like(var)
    sign = np.sign(vt[:n, np.argmax(np.abs(vt[:n]), axis=1)].diagonal())  # deterministic signs
    sign[sign == 0] = 1
    return (u[:, :n] * s[:n]) * sign, vt[:n].T * sign, ratio[:n]


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    r = spearmanr(a, b).statistic
    return float(r)


def corr_matrix(x: np.ndarray) -> np.ndarray:
    """Pearson correlation between columns of `x`."""
    return np.corrcoef(np.asarray(x, float), rowvar=False)


def confusion(truth, pred) -> tuple[list, list, np.ndarray]:
    """Contingency table: rows = true labels, columns = predicted labels. Returns (row names, col names, counts)."""
    t = np.asarray(truth).astype(str)
    p = np.asarray(pred).astype(str)
    rows, cols = sorted(set(t)), sorted(set(p))
    m = np.zeros((len(rows), len(cols)), int)
    ri = {r: i for i, r in enumerate(rows)}
    ci = {c: i for i, c in enumerate(cols)}
    for a, b in zip(t, p):
        m[ri[a], ci[b]] += 1
    return rows, cols, m
