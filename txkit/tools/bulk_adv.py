"""Batch correction (ComBat) and deconvolution of bulk samples into cell-type proportions (NNLS)."""
from __future__ import annotations

import numpy as np

from .. import core_norm as cn
from .. import synth, viz
from ..core_batch import combat
from ..core_deconv import deconvolve, marker_genes
from ..core_stats import pca, silhouette
from ..registry import Param, Tool, register
from ..results import Result
from . import _common as cm
from .bulk import BULK_HELP

AREA = "Batch effects & deconvolution"


def _combat_demo():
    return synth.make_bulk(seed=2, n_per_group=6, n_batches=2, batch_effect=1.0)


def _combat_run(data, batch, protect, mean_only, min_count):
    d = cm.bulk(data)
    meta = d["meta"]
    b = cm.meta_col(meta, batch, "batch column")
    c = np.asarray(d["counts"], float)
    keep = c.mean(1) >= min_count
    if keep.sum() < 10:
        raise ValueError("fewer than 10 genes pass the minimum mean count")
    y = cn.log_norm(c[keep])
    cov = None
    if protect:
        lab = cm.meta_col(meta, protect, "condition column")
        lev = sorted(set(lab))
        cov = np.column_stack([(lab == v).astype(float) for v in lev[1:]])
    adj, info = combat(y, b, cov, mean_only)
    n_top = min(500, y.shape[0])
    res = Result(title="ComBat batch correction")
    pcs = {}
    for name, m in (("before", y), ("after", adj)):
        idx = cn.top_variable(m, n_top)
        pcs[name] = pca(m[idx].T, 2)[0]
        res.metric(f"Silhouette by batch, {name}", silhouette(pcs[name], b),
                   help="How strongly samples group by batch on PC1-PC2. Should drop to about 0 after correction.")
        if protect:
            res.metric(f"Silhouette by {protect}, {name}", silhouette(pcs[name], meta[protect].astype(str)),
                       help="Biological grouping: should stay (or become) clear after correction.")
    t = cm.truth(d)
    if "batch_shift" in t and t["batch_shift"].shape[1] == len(info["levels"]):
        true_shift = t["batch_shift"][keep][:, 1] - t["batch_shift"][keep][:, 0]
        est = (info["gamma_star"][1] - info["gamma_star"][0]) * info["sd_pooled"]
        res.metric("Batch shift recovered", float(np.corrcoef(true_shift, est)[0, 1]), "r",
                   help="Correlation between the planted per-gene batch shifts and ComBat's estimates.")
    lab_c = meta[protect].astype(str).to_numpy() if protect else np.array(["all"] * len(b))
    for name in ("before", "after"):
        series = viz.groups(pcs[name][:, 0], pcs[name][:, 1], [f"{x} | {z}" for x, z in zip(b, lab_c)])
        res.plot(f"PCA {name} correction", series, "PC1", "PC2",
                 caption="Legend: batch | condition. Before: points split by batch. After: by condition.")
    gh, gs = info["gamma_hat"], info["gamma_star"]
    k = viz.sub(gh.shape[1], 1500)
    res.plot("Empirical-Bayes shrinkage of batch means", [
        {"name": f"{info['levels'][i]}", "x": gh[i][k], "y": gs[i][k], "kind": "scatter"} for i in range(len(gh))],
        "per-gene batch effect (raw estimate)", "after EB shrinkage",
        caption="Each gene's batch effect is pulled toward the batch-wide mean: noisy estimates move most.")
    res.table("Corrected log2 values (first 100 genes)", ["gene"] + list(d["samples"]),
              [[np.asarray(d["genes"])[keep][i]] + [round(float(v), 3) for v in adj[i]] for i in range(min(100,
                                                                                                        len(adj)))])
    res.note("Use corrected values for visualisation, clustering and machine learning. For differential expression, "
             "keep raw counts and add batch as a covariate in the model instead (see **de_nb**).")
    return res


register(Tool(
    id="combat", title="ComBat batch correction", area=AREA, level="advanced",
    summary="Remove batch effects from log-expression with empirical-Bayes location/scale adjustment.",
    help="""**What it does.** Removes systematic differences between batches (processing days, sequencing runs, sites)
while keeping the biological differences you name.

**When to use it.** Samples group by batch in PCA, and you need corrected values for plots, clustering, or
combining datasets. Batches must contain a mix of the biological groups.

**How it works.** Model: `Y = grand mean + condition effect + gamma_batch + delta_batch * error` per gene.
After standardising each gene, the batch mean shift gamma and variance factor delta^2 are estimated per gene, then
shrunk toward their batch-wide distributions (normal prior for gamma, inverse-gamma for delta^2) by empirical Bayes,
which stabilises estimates for small batches. Corrected = (standardised - gamma*) / delta*, rescaled back.

**Pitfalls.** If a condition is (nearly) confined to one batch, ComBat removes biology too; name the condition in
`protect`, and if batch and condition are fully confounded nothing can separate them. Corrected values are not
counts: do not feed them to count-based DE (ComBat-seq exists for counts).

**On the demo data.** 12 samples, 6 control + 6 treated, split evenly over 2 batches with a strong per-gene batch
shift (SD 1 log2 unit).""",
    input_kind="bulk", run=_combat_run, demo=_combat_demo, input_help=BULK_HELP + " Needs a batch column.",
    params=[Param("batch", "Batch column", "str", "batch", "Sample-metadata column naming each sample's batch."),
            Param("protect", "Protect column", "str", "condition", "Biological variable kept in the model so its "
                  "effect is not removed. Empty = none (risky if groups are unbalanced across batches)."),
            Param("mean_only", "Mean only", "bool", False, "Adjust only batch means, not variances (safer for small "
                  "batches or when variances genuinely differ)."),
            Param("min_count", "Min mean count", "float", 5.0, "Genes with a lower mean raw count are dropped (their "
                  "log values are mostly noise).", 0, 1000, 1)],
    references=["Johnson W.E., Li C. & Rabinovic A. (2007) Adjusting batch effects in microarray expression data "
                "using empirical Bayes methods. Biostatistics 8:118-127.",
                "Leek J.T. et al. (2010) Tackling the widespread and critical impact of batch effects in "
                "high-throughput data. Nature Reviews Genetics 11:733-739."],
    tags=["batch effect", "sva", "harmonisation", "empirical Bayes"],
))


def _deconv_demo():
    return synth.make_mixtures()


def _deconv_run(data, n_markers, weighting):
    d = cm.bulk(data)
    sig = d.get("signature")
    if sig is None:
        raise ValueError("deconvolution needs signature.csv (genes x cell types) inside the .zip")
    genes = list(d["genes"])
    common = [g for g in sig.index if g in set(genes)]
    if len(common) < sig.shape[1] * 3:
        raise ValueError("too few genes shared between bulk counts and signature")
    pos = {g: i for i, g in enumerate(genes)}
    bulk = np.asarray(d["counts"], float)[[pos[g] for g in common]]
    s = sig.loc[common].to_numpy(float)
    idx = marker_genes(s, n_markers) if n_markers > 0 else None
    props, resid = deconvolve(bulk, s, idx, weighting)
    types = list(sig.columns)
    res = Result(title="Deconvolution (NNLS)")
    res.metric("Cell types", len(types))
    res.metric("Genes used", len(idx) if idx is not None else len(common),
               help="Marker genes most specific to each type (or all shared genes).")
    t = cm.truth(d)
    if "proportions" in t:
        tp = t["proportions"]
        res.metric("RMSE vs truth", float(np.sqrt(np.mean((props - tp) ** 2))), help="Root mean squared error of the "
                                                                                       "estimated proportions.")
        res.metric("Pearson r vs truth", float(np.corrcoef(props.ravel(), tp.ravel())[0, 1]))
        res.plot("Estimated vs true proportion", viz.groups(tp.ravel(), props.ravel(),
                                                            np.tile(types, len(props)), order=types)
                 + [{"name": "y = x", "x": [0, 1], "y": [0, 1], "kind": "line", "color": "#ffffff", "dash": True}],
                 "true proportion", "estimated proportion")
    x = list(range(1, len(props) + 1))
    res.plot("Proportions per sample", [{"name": ty, "x": x, "y": props[:, k], "kind": "bar",
                                         "color": viz.PALETTE[k % len(viz.PALETTE)]} for k, ty in enumerate(types)],
             "sample number", "proportion")
    res.table("Estimated proportions", ["sample"] + types + ["residual"],
              [[d["samples"][j]] + [round(float(v), 4) for v in props[j]] + [round(float(resid[j]), 2)]
               for j in range(len(props))])
    res.note("Proportions are of RNA contributed by each type. Cell types missing from the signature are absorbed "
             "by the most similar ones; a large residual hints at that.")
    return res


register(Tool(
    id="deconv", title="Bulk deconvolution (NNLS)", area=AREA, level="advanced",
    summary="Estimate cell-type proportions in bulk samples from a single-cell-derived signature matrix.",
    help="""**What it does.** Estimates what fraction of each bulk sample's RNA comes from each cell type.

**When to use it.** Bulk tissue samples (biopsies, blood) where differences in cell composition could explain or
confound expression changes; a single-cell reference of the same tissue is available.

**How it works.** `bulk = S x p + noise`, where S (genes x types) holds each type's mean expression (from single-cell
data) and p >= 0 are the proportions. Each sample is solved by non-negative least squares on CPM-scaled data,
restricted to the most type-specific marker genes, with each gene scaled by its mean so abundant genes do not
dominate. p is rescaled to sum to 1.

**Pitfalls.** The signature must come from the same tissue and platform; missing cell types bias everything. Types
with more mRNA per cell look more abundant. Highly similar types (T vs NK cells) trade off against each other. More
refined methods (CIBERSORTx, MuSiC, BayesPrism) model cross-subject variability and platform effects.

**On the demo data.** 12 synthetic mixtures of 5 cell types with Dirichlet-random proportions; the signature is a
noisy estimate of the true type profiles (as from a finite single-cell reference).""",
    input_kind="bulk", run=_deconv_run, demo=_deconv_demo,
    input_help="A .zip with counts.csv (genes x samples raw counts) and signature.csv (first column gene ID, one "
               "column per cell type: mean normalised expression, e.g. average CPM of each type from single-cell "
               "data).",
    params=[Param("n_markers", "Marker genes per type", "int", 50, "Use the most type-specific genes per type (0 = all "
                  "shared genes).", 0, 1000, 10),
            Param("weighting", "Scale genes", "bool", True, "Divide each gene by its mean signature level so highly "
                  "expressed genes do not dominate the fit.")],
    references=["Lawson C.L. & Hanson R.J. (1974) Solving Least Squares Problems. Prentice-Hall (NNLS algorithm).",
                "Newman A.M. et al. (2015) Robust enumeration of cell subsets from tissue expression profiles. "
                "Nature Methods 12:453-457.",
                "Avila Cobos F. et al. (2020) Benchmarking of cell type deconvolution pipelines for transcriptomics "
                "data. Nature Communications 11:5650."],
    tags=["deconvolution", "cell composition", "CIBERSORT", "signature matrix"],
))
