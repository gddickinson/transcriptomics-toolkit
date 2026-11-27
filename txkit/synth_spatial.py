"""Synthetic spatial transcriptomics: spots on a square grid (Visium-like spacing) with known tissue domains,
domain marker genes and smooth gradient genes (the spatially variable genes, SVGs), plus genes with no spatial
pattern. Library size varies smoothly across the tissue (as it does in real sections), so un-normalised counts would
make almost every gene look spatial: the tools normalise first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .synth import gene_names, nb

DOMAINS = ["outer layer", "middle layer", "inner layer", "nodule"]


def domain_map(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    """Curved layers (like cortex) and a round nodule, on coordinates in [0, 1]."""
    layer = yy + 0.12 * np.sin(2 * np.pi * xx)
    lab = np.where(layer < 0.35, 0, np.where(layer < 0.65, 1, 2))
    nod = (xx - 0.72) ** 2 + (yy - 0.75) ** 2 < 0.16 ** 2
    return np.where(nod, 3, lab)


def make_spatial(side=32, n_genes=400, n_markers=8, n_gradient=10, seed=7, fc=(1.4, 2.2)):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:side, :side]
    xs, ys = xx.ravel() / (side - 1), yy.ravel() / (side - 1)
    dom = domain_map(xs, ys)
    n = len(dom)
    genes = gene_names(n_genes)
    base = np.exp(rng.normal(np.log(1.5), 1.0, n_genes))
    logp = np.tile(np.log(base), (n, 1))
    pool = rng.permutation(n_genes)
    svg_kind = np.array(["none"] * n_genes, dtype=object)
    for d in range(len(DOMAINS)):
        mk = pool[d * n_markers:(d + 1) * n_markers]
        logp[np.ix_(dom == d, mk)] += np.log(rng.uniform(*fc, n_markers))
        svg_kind[mk] = f"marker: {DOMAINS[d]}"
    gi = pool[len(DOMAINS) * n_markers: len(DOMAINS) * n_markers + n_gradient]
    for g in gi:
        direction = rng.uniform(0, 2 * np.pi)
        proj = np.cos(direction) * xs + np.sin(direction) * ys
        logp[:, g] += 1.2 * (proj - proj.mean()) / (np.ptp(proj) or 1) * 2
        svg_kind[g] = "gradient"
    p = np.exp(logp)
    p /= p.sum(1, keepdims=True)
    lib = np.exp(rng.normal(np.log(3000), 0.25, n)) * (0.7 + 0.6 * xs)  # depth gradient across the section
    x = nb(p * lib[:, None], 0.1, rng)
    spots = [f"spot{i + 1:04d}" for i in range(n)]
    obs = pd.DataFrame({"x": xx.ravel().astype(float), "y": yy.ravel().astype(float)},
                       index=pd.Index(spots, name="spot"))
    return {"X": x, "genes": genes, "cells": spots, "obs": obs, "gene_sets": {},
            "truth": {"domain": np.array(DOMAINS)[dom], "svg": svg_kind != "none", "svg_kind": svg_kind}}
