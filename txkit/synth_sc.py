"""Synthetic single-cell RNA-seq data (cells x genes UMI counts) with known ground truth.

- `make_cells`: several cell types with known marker genes, varied library sizes, damaged cells (high mitochondrial
  fraction, low counts) and doublets (two cells' counts summed), plus marker gene sets for annotation.
- `make_conditions`: replicate samples in two conditions with sample-to-sample variation and known condition DE
  genes in one cell type (the setting where pseudobulk analysis matters).
- `make_trajectory`: cells along a known differentiation time with rising, falling and transient genes.
All counts are negative-binomial (synth.nb). Returned dicts match io's `cells` loader output plus a `truth` dict.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .synth import gene_names, nb

TYPES = ["T cell", "B cell", "NK cell", "Monocyte", "Dendritic cell", "Erythroid"]
N_MITO = 13


def _genes(n_genes):
    return [f"MT-{i + 1:02d}" for i in range(N_MITO)] + gene_names(n_genes - N_MITO)


def _profiles(rng, n_genes, n_types, n_markers, fc=(1.6, 5.0), shared=True):
    """Relative expression profiles (genes x types) and marker indices per type."""
    base = np.exp(rng.normal(np.log(0.15), 1.4, n_genes))
    base[:N_MITO] = np.exp(rng.normal(np.log(1.2), 0.5, N_MITO))  # mito genes: abundant in every cell
    prof = np.tile(base[:, None], (1, n_types))
    pool = rng.permutation(np.arange(N_MITO, n_genes))
    markers = []
    for k in range(n_types):
        mk = pool[k * n_markers:(k + 1) * n_markers]
        prof[mk, k] *= rng.uniform(*fc, n_markers)
        prof[mk, k] = np.maximum(prof[mk, k], 0.3)  # markers are detectably expressed
        markers.append(mk)
    if shared and n_types > 2:  # T and NK cells share a few cytotoxic markers, as in real blood
        sh = markers[0][:3]
        prof[sh, 2] = prof[sh, 0]
    return prof / prof.sum(0, keepdims=True), markers


@lru_cache(maxsize=8)
def _make_cells_cached(n_cells, n_genes, n_types, seed, doublet_rate, damaged_rate, n_markers):
    rng = np.random.default_rng(seed)
    genes = _genes(n_genes)
    types = TYPES[:n_types]
    prof, markers = _profiles(rng, n_genes, n_types, n_markers)
    w = rng.dirichlet(np.full(n_types, 4.0))
    lab = rng.choice(n_types, n_cells, p=w)
    lib = np.exp(rng.normal(np.log(1500), 0.5, n_cells))
    damaged = rng.random(n_cells) < damaged_rate
    p = prof[:, lab].T.copy()  # cells x genes
    mito = np.zeros(n_genes, bool)
    mito[:N_MITO] = True
    # damaged cells: cytoplasmic RNA lost -> mitochondrial fraction 20-45 %, fewer counts
    for i in np.flatnonzero(damaged):
        target = rng.uniform(0.2, 0.45)
        p[i, mito] *= target / p[i, mito].sum()
        p[i, ~mito] *= (1 - target) / p[i, ~mito].sum()
    lib[damaged] *= rng.uniform(0.15, 0.45, damaged.sum())
    x = nb(p * lib[:, None], 0.15, rng)
    doublet = np.zeros(n_cells, bool)
    nd = int(round(doublet_rate * n_cells))
    cand = np.flatnonzero(~damaged)
    di = rng.choice(cand, nd, replace=False)
    for i in di:  # merge with a random cell of another type
        j = rng.choice(np.flatnonzero((lab != lab[i]) & ~damaged))
        x[i] = x[i] + nb(p[j] * lib[j], 0.15, rng)
        doublet[i] = True
    cells = [f"cell{i + 1:05d}" for i in range(n_cells)]
    obs = pd.DataFrame({"sample": "s1"}, index=pd.Index(cells, name="cell"))
    sets = {types[k]: [genes[i] for i in markers[k][:10]] for k in range(n_types)}
    truth = {"cell_type": np.array(types)[lab], "damaged": damaged, "doublet": doublet,
             "markers": {types[k]: [genes[i] for i in markers[k]] for k in range(n_types)},
             "marker_mask": np.isin(np.arange(n_genes), np.concatenate(markers))}
    return x, genes, cells, obs, sets, truth


def make_cells(n_cells=1200, n_genes=1000, n_types=6, seed=0, doublet_rate=0.06, damaged_rate=0.06, n_markers=20):
    """Cell-type mixture. Returns {'X', 'genes', 'cells', 'obs', 'gene_sets', 'truth'} (arrays are copies)."""
    x, genes, cells, obs, sets, truth = _make_cells_cached(n_cells, n_genes, n_types, seed, doublet_rate,
                                                           damaged_rate, n_markers)
    return {"X": x.copy(), "genes": list(genes), "cells": list(cells), "obs": obs.copy(), "gene_sets": dict(sets),
            "truth": {k: (v.copy() if hasattr(v, "copy") else v) for k, v in truth.items()}}


def clean_cells(**kw):
    """make_cells with no damaged cells or doublets (for clustering, markers, annotation demos)."""
    d = make_cells(**{"doublet_rate": 0.0, "damaged_rate": 0.0, **kw})
    return d


def make_conditions(n_samples_per_cond=4, cells_per_sample=250, n_genes=600, seed=5, sample_sd=0.25,
                    n_de=40, lfc=1.2, de_type="Monocyte"):
    """Replicate samples (donors) in control vs stimulated, three cell types, sample-level random effects.

    Truth: `de` (bool per gene) for genes that respond to the condition in `de_type` cells only.
    """
    rng = np.random.default_rng(seed)
    types = ["T cell", "B cell", "Monocyte"]
    genes = _genes(n_genes)
    prof, _ = _profiles(rng, n_genes, len(types), 15, shared=False)
    de_idx = rng.choice(np.arange(N_MITO, n_genes), n_de, replace=False)
    effect = np.zeros(n_genes)
    effect[de_idx] = rng.choice([-1, 1], n_de) * lfc * np.log(2)
    rows, obs = [], []
    for c, cond in enumerate(["control", "stim"]):
        for s in range(n_samples_per_cond):
            sname = f"{cond}_{s + 1}"
            # donors differ in a random 30 % of genes (genotype, age, sex...); the same for all their cell types
            donor = rng.normal(0, sample_sd, n_genes) * (rng.random(n_genes) < 0.3)
            lab = rng.choice(len(types), cells_per_sample, p=[0.45, 0.25, 0.30])
            lib = np.exp(rng.normal(np.log(2000), 0.4, cells_per_sample))
            p = prof[:, lab].T * np.exp(donor)[None, :]
            if c == 1:
                k = types.index(de_type)
                p[lab == k] *= np.exp(effect)[None, :]
            p = p / p.sum(1, keepdims=True)
            rows.append(nb(p * lib[:, None], 0.15, rng))
            obs += [(sname, cond, types[t]) for t in lab]
    x = np.vstack(rows)
    cells = [f"cell{i + 1:05d}" for i in range(len(x))]
    obs = pd.DataFrame(obs, columns=["sample", "condition", "cell_type"], index=pd.Index(cells, name="cell"))
    de = np.zeros(n_genes, bool)
    de[de_idx] = True
    return {"X": x, "genes": genes, "cells": cells, "obs": obs, "gene_sets": {},
            "truth": {"de": de, "lfc": effect / np.log(2), "de_type": de_type}}


def make_trajectory(n_cells=700, n_genes=500, seed=6):
    """Cells sampled along a linear differentiation (true time in [0, 1]); 25 % of genes follow the trajectory."""
    rng = np.random.default_rng(seed)
    genes = _genes(n_genes)
    t = np.sort(rng.beta(1.1, 1.1, n_cells))
    base = np.exp(rng.normal(np.log(0.15), 1.2, n_genes))
    base[:N_MITO] = np.exp(rng.normal(np.log(1.2), 0.5, N_MITO))
    logp = np.tile(np.log(base), (n_cells, 1))
    dyn = rng.permutation(np.arange(N_MITO, n_genes))[: n_genes // 4]
    kinds = np.array(["rising", "falling", "transient"])[np.arange(len(dyn)) % 3]
    for gi, kind in zip(dyn, kinds):
        amp = rng.uniform(2.0, 4.0)
        if kind == "transient":
            c = rng.uniform(0.3, 0.7)
            shape = np.exp(-((t - c) ** 2) / (2 * 0.12 ** 2))
        else:
            c = rng.uniform(0.2, 0.8)
            shape = 1 / (1 + np.exp(-(t - c) / 0.08))
            shape = shape if kind == "rising" else 1 - shape
        logp[:, gi] = np.log(max(base[gi], 0.3)) + amp * (shape - 0.5)
    p = np.exp(logp)
    p /= p.sum(1, keepdims=True)
    lib = np.exp(rng.normal(np.log(2500), 0.35, n_cells))
    x = nb(p * lib[:, None], 0.15, rng)
    cells = [f"cell{i + 1:05d}" for i in range(n_cells)]
    obs = pd.DataFrame({"root": (np.arange(n_cells) == 0).astype(int)}, index=pd.Index(cells, name="cell"))
    dynamic = np.zeros(n_genes, bool)
    dynamic[dyn] = True
    gk = np.array(["static"] * n_genes, dtype=object)
    gk[dyn] = kinds
    return {"X": x, "genes": genes, "cells": cells, "obs": obs, "gene_sets": {},
            "truth": {"time": t, "dynamic": dynamic, "gene_kind": gk}}
