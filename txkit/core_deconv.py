"""Deconvolution of bulk samples into cell-type proportions with non-negative least squares (NNLS).

Model: bulk_g = sum_k S_gk * p_k + noise, with S the signature matrix (genes x cell types; mean normalised
expression of each type, e.g. from single-cell data) and p >= 0. Each sample is solved by NNLS (Lawson & Hanson)
on CPM-scaled data restricted to informative genes, then p is rescaled to sum to 1.
Proportions are of RNA contributed by each type; cell types with more mRNA per cell are over-represented unless
the signature is scaled by cell size.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def marker_genes(sig: np.ndarray, n_per_type: int = 50) -> np.ndarray:
    """Indices of the genes most specific to each type (largest log ratio to the mean of the other types)."""
    s = np.asarray(sig, float) + 1e-9
    keep = set()
    for k in range(s.shape[1]):
        others = np.delete(s, k, axis=1).mean(1)
        keep |= set(np.argsort(-np.log(s[:, k] / others))[:n_per_type].tolist())
    return np.array(sorted(keep))


def deconvolve(bulk: np.ndarray, sig: np.ndarray, genes_idx: np.ndarray | None = None, log_weight: bool = True):
    """bulk: genes x samples counts; sig: genes x types (same gene order). Returns (proportions samples x types,
    residual norm per sample). `log_weight` divides each gene's row by its mean so highly expressed genes do not
    dominate the fit."""
    b = np.asarray(bulk, float)
    s = np.asarray(sig, float)
    if b.shape[0] != s.shape[0]:
        raise ValueError("bulk and signature must have the same genes (rows)")
    b = b / np.where(b.sum(0) > 0, b.sum(0), 1) * 1e6
    s = s / s.sum(0, keepdims=True) * 1e6
    if genes_idx is not None:
        b, s = b[genes_idx], s[genes_idx]
    if log_weight:
        scale = s.mean(1, keepdims=True) + 1e-9
        b, s = b / scale, s / scale
    props, res = [], []
    for j in range(b.shape[1]):
        p, r = nnls(s, b[:, j])
        props.append(p / p.sum() if p.sum() > 0 else p)
        res.append(r)
    return np.array(props), np.array(res)
