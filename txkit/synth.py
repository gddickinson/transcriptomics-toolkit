"""Synthetic bulk RNA-seq data with known ground truth (seeded, so demos and tests are reproducible).

Counts are negative-binomial (gamma-Poisson) draws: K ~ NB(mean = s_j * q_gj, dispersion alpha_g), with a
DESeq2-like dispersion trend alpha = 0.04 + 1.5 / mean (times log-normal gene scatter). Known truth returned:
DE genes and their log2 fold changes, size factors, dispersions, enriched gene sets, batch effects, proportions.
Single-cell and spatial generators live in synth_sc.py and synth_spatial.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def nb(mu: np.ndarray, alpha, rng) -> np.ndarray:
    """Negative-binomial counts with mean `mu` and dispersion `alpha` (Var = mu + alpha mu^2), via gamma-Poisson."""
    mu = np.asarray(mu, float)
    alpha = np.broadcast_to(np.asarray(alpha, float), mu.shape)
    shape = 1.0 / np.maximum(alpha, 1e-8)
    lam = rng.gamma(shape, mu / shape)
    return rng.poisson(lam).astype(np.int64)


def gene_names(n: int, prefix: str = "Gene") -> list[str]:
    w = max(4, len(str(n)))
    return [f"{prefix}{i + 1:0{w}d}" for i in range(n)]


def _gene_sets(rng, genes, up, down, n_sets=30):
    """Pathway-like sets: 4 enriched for up genes, 3 for down genes, the rest random. Returns (sets, truth dict)."""
    g = np.asarray(genes)
    up_i, down_i = np.flatnonzero(up), np.flatnonzero(down)
    null_i = np.flatnonzero(~(up | down))
    sets, truth = {}, {}
    for k in range(n_sets):
        name = f"PATHWAY_{k + 1:02d}"
        size = int(rng.integers(25, 80))
        kind = "up" if k in (2, 7, 13, 21) else "down" if k in (4, 16, 26) else "none"
        if kind == "none":
            idx = rng.choice(len(g), size, replace=False)
        else:
            src = up_i if kind == "up" else down_i
            n_hit = min(int(size * 0.5), len(src))
            idx = np.concatenate([rng.choice(src, n_hit, replace=False),
                                  rng.choice(null_i, size - n_hit, replace=False)])
        sets[name] = sorted(g[idx].tolist())
        truth[name] = kind
    return sets, truth


def make_bulk(n_genes=2000, n_per_group=4, frac_de=0.1, seed=0, batch_effect=0.0, n_batches=1,
              lfc_min=0.8, depth=1.0):
    """Two-condition bulk experiment. batch_effect = SD of per-gene log2 batch shifts (0 = no batch effect).

    Returns a dict in the same shape as io's `bulk` loader output, plus a `truth` dict.
    """
    rng = np.random.default_rng(seed)
    genes = gene_names(n_genes)
    n = 2 * n_per_group
    cond = np.array(["control"] * n_per_group + ["treated"] * n_per_group)
    batch = np.array([f"batch{(i % n_per_group) % n_batches + 1}" for i in range(n)])
    samples = [f"{'ctrl' if c == 'control' else 'trt'}_{i % n_per_group + 1}" for i, c in enumerate(cond)]
    q = np.exp(rng.normal(np.log(60), 1.6, n_genes)) * depth
    q = np.clip(q, 0.3, 2e5)
    length = np.clip(np.exp(rng.normal(np.log(2200), 0.6, n_genes)), 300, 20000).round()
    alpha = (0.04 + 1.5 / q) * np.exp(rng.normal(0, 0.35, n_genes))
    de = rng.random(n_genes) < frac_de
    lfc = np.zeros(n_genes)
    lfc[de] = rng.choice([-1, 1], de.sum()) * (lfc_min + rng.exponential(0.7, de.sum()))
    sf = np.exp(rng.normal(0, 0.3, n))
    logmu = np.log(q)[:, None] + (cond == "treated")[None, :] * (lfc * np.log(2))[:, None]
    bshift = np.zeros((n_genes, n_batches))
    if batch_effect > 0 and n_batches > 1:
        bshift = rng.normal(0, batch_effect, (n_genes, n_batches)) * np.log(2)
        bshift[:, 0] = 0
        logmu = logmu + bshift[:, [int(b[-1]) - 1 for b in batch]]
    mu = np.exp(logmu) * sf[None, :]
    counts = nb(mu, alpha[:, None], rng)
    sets, set_truth = _gene_sets(rng, genes, de & (lfc > 0), de & (lfc < 0))
    meta = pd.DataFrame({"condition": cond, "batch": batch}, index=pd.Index(samples, name="sample"))
    return {"counts": counts, "genes": genes, "samples": samples, "meta": meta, "gene_length": length,
            "gene_sets": sets, "signature": None,
            "truth": {"de": de, "lfc": lfc, "size_factors": sf / np.exp(np.mean(np.log(sf))), "dispersion": alpha,
                      "mean": q, "set_kind": set_truth, "batch_shift": bshift / np.log(2)}}


def make_tpm_demo(seed=3, n_genes=600, n_samples=6, n_boost=20, boost=6.0):
    """Normalisation demo with two known effects.

    - Gene length: counts are drawn proportional to transcript abundance x gene length, so CPM ranks long genes too
      high; TPM divides by length. Truth `abundance` is proportional to transcripts per cell.
    - Composition: in group B, `n_boost` already-abundant genes are `boost` times higher. They soak up reads, so every
      other gene gets fewer: library-size scaling is then biased, median-of-ratios is not. Truth `size_factors` are
      the sequencing-depth factors that a correct method should recover.
    """
    rng = np.random.default_rng(seed)
    genes = gene_names(n_genes)
    abund = np.exp(rng.normal(np.log(40), 1.2, n_genes))
    length = np.clip(np.exp(rng.normal(np.log(2000), 0.8, n_genes)), 200, 30000).round()
    group = np.array(["A"] * (n_samples // 2) + ["B"] * (n_samples - n_samples // 2))
    depth = np.exp(rng.normal(0, 0.4, n_samples))
    frac = np.tile((abund * length)[:, None], (1, n_samples))
    top = np.argsort(abund * length)[::-1][:n_boost]
    frac[np.ix_(top, group == "B")] *= boost
    base_total = (abund * length).sum()
    mu = frac / frac.sum(0, keepdims=True) * 8e6 * depth[None, :]  # fixed reads per sample: composition effect
    counts = nb(mu, 0.02, rng)
    sf_true = depth * base_total / frac.sum(0)  # what non-boosted genes experience
    samples = [f"{g}_{i + 1}" for i, g in enumerate(group)]
    meta = pd.DataFrame({"condition": group}, index=pd.Index(samples, name="sample"))
    boosted = np.zeros(n_genes, bool)
    boosted[top] = True
    return {"counts": counts, "genes": genes, "samples": samples, "meta": meta, "gene_length": length,
            "gene_sets": {}, "signature": None,
            "truth": {"abundance": abund, "size_factors": sf_true / np.exp(np.mean(np.log(sf_true))),
                      "boosted": boosted}}


def make_mixtures(n_samples=12, n_genes=500, n_types=5, seed=4, noise_alpha=0.05, depth=4e6):
    """Bulk samples that are mixtures of cell types with known proportions, plus a signature matrix
    (genes x cell types, mean normalised expression per type as would be estimated from single-cell data)."""
    rng = np.random.default_rng(seed)
    genes = gene_names(n_genes)
    types = ["T cell", "B cell", "Monocyte", "NK cell", "Fibroblast"][:n_types]
    base = np.exp(rng.normal(0, 1.0, n_genes))
    prof = np.tile(base[:, None], (1, n_types))
    for k in range(n_types):
        mk = rng.choice(n_genes, 30, replace=False)
        prof[mk, k] *= np.exp(rng.uniform(1.5, 3.5, 30))
    prof = prof / prof.sum(0, keepdims=True)
    props = rng.dirichlet(np.full(n_types, 1.2), n_samples)
    mix = prof @ props.T  # genes x samples (fractions)
    counts = nb(mix * depth * np.exp(rng.normal(0, 0.2, n_samples))[None, :], noise_alpha, rng)
    # the signature is estimated from a finite single-cell reference, so it is itself noisy
    sig_est = prof * np.exp(rng.normal(0, 0.35, prof.shape))
    samples = [f"mix{i + 1}" for i in range(n_samples)]
    meta = pd.DataFrame({"condition": ["mix"] * n_samples}, index=pd.Index(samples, name="sample"))
    sig = pd.DataFrame(sig_est / sig_est.sum(0, keepdims=True) * 1e6, index=genes, columns=types)
    return {"counts": counts, "genes": genes, "samples": samples, "meta": meta, "gene_length": None,
            "gene_sets": {}, "signature": sig, "truth": {"proportions": props, "types": types}}
