"""Gene-set enrichment: over-representation analysis (ORA) and pre-ranked GSEA.

ORA: is a gene set over-represented among the "hits" (e.g. significant DE genes)? With N universe genes, K of them in
the set, n hits and k hits in the set, p = P(X >= k) for X ~ Hypergeometric(N, K, n) (one-sided Fisher's exact test).

GSEA (Subramanian et al. 2005): walk down the ranked list; add |r_i|^p / (sum of |r|^p over set members) at each set
member and subtract 1 / (N - N_hits) at each non-member; the enrichment score ES is the maximum deviation from zero.
Significance by gene-set permutation (random sets of the same size; the "pre-ranked" null), NES = ES divided by the
mean |ES| of same-signed null scores. FDR here is Benjamini-Hochberg on the permutation p-values (simpler than the
GSEA software's NES-based FDR; usually similar ordering).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import hypergeom

from .core_stats import bh


def ora(hits, universe, gene_sets: dict, min_size: int = 5, max_size: int = 500) -> list[dict]:
    uni = set(map(str, universe))
    hit = set(map(str, hits)) & uni
    big_n, n = len(uni), len(hit)
    rows = []
    for name, genes in gene_sets.items():
        s = set(map(str, genes)) & uni
        if not (min_size <= len(s) <= max_size):
            continue
        k = len(s & hit)
        p = hypergeom.sf(k - 1, big_n, len(s), n) if n else 1.0
        exp = len(s) * n / big_n if big_n else 0
        rows.append({"set": name, "size": len(s), "overlap": k, "expected": exp,
                     "fold": k / exp if exp else np.nan, "pvalue": float(p),
                     "genes": ", ".join(sorted(s & hit)[:12])})
    q = bh(np.array([r["pvalue"] for r in rows])) if rows else []
    for r, qq in zip(rows, q):
        r["padj"] = float(qq)
    return sorted(rows, key=lambda r: r["pvalue"])


def _es_matrix(hits: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ES for each row of a boolean hit matrix (sets x N) against absolute weights w (N), plus running sums."""
    hw = hits * w[None, :]
    nh = hw.sum(1, keepdims=True)
    nh[nh == 0] = 1
    miss = (~hits).sum(1, keepdims=True)
    miss[miss == 0] = 1
    run = np.cumsum(hw / nh - (~hits) / miss, axis=1)
    imax, imin = run.max(1), run.min(1)
    es = np.where(np.abs(imax) >= np.abs(imin), imax, imin)
    return es, run


def gsea(genes, scores, gene_sets: dict, n_perm: int = 1000, weight: float = 1.0, min_size: int = 10,
         max_size: int = 500, seed: int = 0) -> tuple[list[dict], dict]:
    """Pre-ranked GSEA. Returns (one row per set sorted by p, running-sum curves for the sets)."""
    genes = np.asarray(genes).astype(str)
    scores = np.asarray(scores, float)
    ok = np.isfinite(scores)
    genes, scores = genes[ok], scores[ok]
    order = np.argsort(-scores)
    genes, scores = genes[order], scores[order]
    n = len(genes)
    if n < 10:
        raise ValueError("need at least 10 ranked genes")
    w = np.abs(scores) ** weight
    pos = {g: i for i, g in enumerate(genes)}
    rng = np.random.default_rng(seed)
    rows, curves, null_cache = [], {}, {}
    perm = None  # one random ordering per permutation; a size-s random set = its first s genes
    for name, members in gene_sets.items():
        idx = np.array(sorted({pos[g] for g in map(str, members) if g in pos}), int)
        if not (min_size <= len(idx) <= max_size):
            continue
        h = np.zeros((1, n), bool)
        h[0, idx] = True
        es, run = _es_matrix(h, w)
        es = float(es[0])
        size = len(idx)
        if size not in null_cache:
            if perm is None:
                perm = np.argsort(rng.random((n_perm, n)), axis=1)[:, :max_size]
            hn = np.zeros((n_perm, n), bool)
            np.put_along_axis(hn, perm[:, :size], True, axis=1)
            null_cache[size] = _es_matrix(hn, w)[0]
        null = null_cache[size]
        same = null[null >= 0] if es >= 0 else null[null < 0]
        p = (np.sum(np.abs(same) >= abs(es)) + 1) / (len(same) + 1)
        nes = es / (np.mean(np.abs(same)) if len(same) else 1)
        peak = int(np.argmax(run[0]) if es >= 0 else np.argmin(run[0]))
        lead = idx[idx <= peak] if es >= 0 else idx[idx >= peak]
        rows.append({"set": name, "size": size, "ES": es, "NES": float(nes), "pvalue": float(p),
                     "leading_edge": len(lead), "genes": ", ".join(genes[lead][:12])})
        curves[name] = {"run": run[0], "hits": idx}
    q = bh(np.array([r["pvalue"] for r in rows])) if rows else []
    for r, qq in zip(rows, q):
        r["padj"] = float(qq)
    return sorted(rows, key=lambda r: (r["pvalue"], -abs(r["NES"]))), curves


def parse_gmt(text: str) -> dict:
    """GMT: one set per line, tab separated: name, description, gene1, gene2, ..."""
    sets = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.rstrip("\n").split("\t")]
        if len(parts) >= 3 and parts[0] and not parts[0].startswith("#"):
            sets[parts[0]] = [g for g in parts[2:] if g]
    return sets
