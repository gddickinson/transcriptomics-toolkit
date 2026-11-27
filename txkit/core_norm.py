"""Count normalisation for bulk RNA-seq (matrices are genes x samples) and single-cell data (cells x genes).

- `cpm`: counts per million (divide by library size).
- `tpm`: transcripts per million (divide by gene length first, then rescale each sample to 1e6).
- `size_factors_mor`: DESeq2 median-of-ratios size factors (robust to a few very highly expressed / DE genes).
- `size_factors_tmm_like`: upper-quartile factors (a simple alternative shown for comparison).
- `log_norm`: log2(normalised + pseudocount), the usual input to PCA and clustering of samples.
- `sc_lognorm`: single-cell total-count normalisation to `target` counts per cell, then natural log1p.
"""
from __future__ import annotations

import numpy as np


def library_sizes(counts: np.ndarray) -> np.ndarray:
    """Total counts per sample (column sums of a genes x samples matrix)."""
    return np.asarray(counts, float).sum(0)


def cpm(counts: np.ndarray) -> np.ndarray:
    lib = library_sizes(counts)
    return np.asarray(counts, float) / np.where(lib > 0, lib, 1) * 1e6


def tpm(counts: np.ndarray, length_bp: np.ndarray) -> np.ndarray:
    """TPM: reads per kilobase of gene, rescaled so each sample sums to one million."""
    length_bp = np.asarray(length_bp, float)
    if length_bp.shape[0] != np.asarray(counts).shape[0] or np.any(length_bp <= 0):
        raise ValueError("gene lengths must be positive and one per gene (row)")
    rpk = np.asarray(counts, float) / (length_bp[:, None] / 1e3)
    tot = rpk.sum(0)
    return rpk / np.where(tot > 0, tot, 1) * 1e6


def size_factors_mor(counts: np.ndarray) -> np.ndarray:
    """Median-of-ratios size factors (Anders & Huber 2010).

    For each gene the geometric mean across samples is a pseudo-reference; a sample's size factor is the median over
    genes (expressed in every sample) of its count / that reference. Factors are rescaled to geometric mean 1.
    """
    c = np.asarray(counts, float)
    ok = np.all(c > 0, axis=1)
    if ok.sum() < 5:
        raise ValueError("median-of-ratios needs genes with counts > 0 in every sample (found fewer than 5)")
    logc = np.log(c[ok])
    ref = logc.mean(1, keepdims=True)
    sf = np.exp(np.median(logc - ref, axis=0))
    return sf / np.exp(np.mean(np.log(sf)))


def size_factors_uq(counts: np.ndarray) -> np.ndarray:
    """Upper-quartile size factors: 75th percentile of each sample's non-zero counts, geometric mean 1."""
    c = np.asarray(counts, float)
    uq = np.array([np.percentile(col[col > 0], 75) if np.any(col > 0) else 1.0 for col in c.T])
    return uq / np.exp(np.mean(np.log(uq)))


def size_factors(counts: np.ndarray, method: str = "median-of-ratios") -> np.ndarray:
    if method == "median-of-ratios":
        return size_factors_mor(counts)
    if method == "upper-quartile":
        return size_factors_uq(counts)
    if method == "library-size":
        lib = library_sizes(counts)
        return lib / np.exp(np.mean(np.log(np.where(lib > 0, lib, 1))))
    raise ValueError(f"unknown size-factor method {method!r}")


def log_norm(counts: np.ndarray, sf: np.ndarray | None = None, pseudo: float = 1.0) -> np.ndarray:
    """log2(count / size factor + pseudo): genes x samples."""
    c = np.asarray(counts, float)
    if sf is None:
        enough = np.all(c > 0, axis=1).sum() >= 5
        sf = size_factors(c, "median-of-ratios" if enough else "library-size")
    return np.log2(c / sf[None, :] + pseudo)


def top_variable(x: np.ndarray, n: int) -> np.ndarray:
    """Indices of the `n` rows (genes) with the largest variance across columns."""
    v = np.asarray(x).var(1)
    return np.argsort(v)[::-1][: max(1, min(n, len(v)))]


def sc_lognorm(x: np.ndarray, target: float = 1e4) -> np.ndarray:
    """Single-cell: scale each cell (row) to `target` total counts, then natural log1p."""
    x = np.asarray(x, float)
    tot = x.sum(1, keepdims=True)
    return np.log1p(x / np.where(tot > 0, tot, 1) * target)
