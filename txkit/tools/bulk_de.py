"""Bulk differential expression: negative-binomial GLM (DESeq2-style) and log fold-change shrinkage."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .. import synth, viz
from ..core_nb import design_matrix, nb_de
from ..core_shrink import ash, normal_prior
from ..core_stats import precision_recall
from ..registry import Param, Tool, register
from ..results import Result
from . import _common as cm
from .bulk import AREA, BULK_HELP


def run_de(d: dict, condition="condition", reference="", covariate="", test="wald", shrink_disp=True):
    """Design from metadata + nb_de on raw counts. Returns (results DataFrame indexed by gene, design column names)."""
    cm.bulk(d)
    counts = cm.integer_counts(d["counts"])
    covs = [c.strip() for c in covariate.split(",") if c.strip()]
    x, names, coef = design_matrix(d["meta"], condition, reference or None, covs)
    res = nb_de(counts, x, coef, test, shrink_disp=shrink_disp)
    res.index = list(d["genes"])
    return res, names


@lru_cache(maxsize=2)
def _demo_cached(n_per_group):
    return synth.make_bulk(seed=0, n_per_group=n_per_group)


def _de_demo():
    d = _demo_cached(4)
    return {**d, "counts": d["counts"].copy()}


def _de_run(data, condition, reference, covariate, test, fdr, shrink_disp):
    r, names = run_de(data, condition, reference, covariate, test, shrink_disp)
    called = (r["padj"] < fdr).to_numpy()
    lfc = r["log2FC"].to_numpy()
    res = Result(title=f"Differential expression ({test.upper()} test, {names[1]})")
    res.metric("Genes tested", int(np.isfinite(r["pvalue"]).sum()), help="Genes with at least one count.")
    res.metric("Significant", int(called.sum()), help=f"Adjusted p (Benjamini-Hochberg) below {fdr}.")
    res.metric("Up / down", f"{int((called & (lfc > 0)).sum())} / {int((called & (lfc < 0)).sum())}")
    t = cm.truth(data)
    if "de" in t:
        pr = precision_recall(called, t["de"])
        res.metric("Precision", pr["precision"], help="Fraction of called genes that are truly DE (1 - observed FDR).")
        res.metric("Recall", pr["recall"], help="Fraction of the truly DE genes that were called (power).")
        res.metric("Observed FDR", pr["fdp"], help=f"False discoveries / discoveries. The target was {fdr}; it is an "
                                                    "expected value, so single runs scatter around it.")
    truth = t.get("de")
    lfc_plot = np.clip(lfc, -8, 8)  # all-zero groups give unbounded estimates; draw them at the edge
    res.plot("Volcano plot", viz.volcano(lfc_plot, r["padj"], called, truth), "log2 fold change",
             "-log10 adjusted p",
             caption="Each point is a gene. Far up = strong evidence; far left/right = big change. Genes with zero "
                     "counts in one group have unbounded fold changes and are drawn at +/-8.")
    bm = np.log10(r["baseMean"].to_numpy() + 0.1)
    k = viz.sub(len(bm), 4000)
    res.plot("MA plot", [{"name": "not significant", "x": bm[k][~called[k]], "y": lfc_plot[k][~called[k]],
                          "kind": "scatter", "color": "#9aa5b8"},
                         {"name": "significant", "x": bm[k][called[k]], "y": lfc_plot[k][called[k]], "kind": "scatter",
                          "color": "#ff7ad9"}],
             "log10 mean normalised count", "log2 fold change",
             caption="Low-count genes (left) have noisy fold changes; that is why the test, not the size of the "
                     "fold change alone, decides significance.")
    ok = np.isfinite(r["disp_genewise"].to_numpy())
    mm = r["baseMean"].to_numpy()[ok]
    o = np.argsort(mm)
    ks = viz.sub(ok.sum(), 3000)
    res.plot("Dispersion estimates", [
        {"name": "gene-wise", "x": mm[ks], "y": np.maximum(r["disp_genewise"].to_numpy()[ok][ks], 1e-4),
         "kind": "scatter", "color": "#9aa5b8"},
        {"name": "final (shrunk)", "x": mm[ks], "y": r["disp_final"].to_numpy()[ok][ks], "kind": "scatter",
         "color": "#3dffd2"},
        {"name": "trend", "x": mm[o], "y": r["disp_trend"].to_numpy()[ok][o], "kind": "line", "color": "#ff7ad9"}],
        "mean normalised count", "dispersion alpha", logx=True, logy=True,
        caption="Gene-wise estimates from few replicates are noisy (grey); they are pulled toward the fitted trend "
                "(pink) to give the final values (teal). Gene-wise values at the floor are shown at 1e-4.")
    p = r["pvalue"].dropna().to_numpy()
    h, e = np.histogram(p, np.linspace(0, 1, 21))
    res.plot("p-value histogram", [{"name": "genes", "x": (e[:-1] + e[1:]) / 2, "y": h, "kind": "bar"}],
             "p-value", "genes", caption="Flat = null genes behaving well; the spike near 0 is the DE signal. A hump "
                                         "or slope elsewhere suggests a mis-specified model.")
    rows = cm.top_table(r, ["baseMean", "log2FC", "lfcSE", "stat", "pvalue", "padj", "disp_final"])
    res.table("Top genes", ["gene", "baseMean", "log2FC", "lfcSE", "stat", "pvalue", "padj", "dispersion"],
              [[g] + [float(f"{v:.4g}") if np.isfinite(v) else None for v in row] for g, *row in rows])
    tr = r.attrs["trend"]
    res.note(f"Dispersion trend: alpha = {tr[0]:.3g} + {tr[1]:.3g} / mean. Size factors: "
             + ", ".join(f"{v:.2f}" for v in r.attrs["size_factors"]) + ".")
    return res


register(Tool(
    id="de_nb", title="Differential expression (negative-binomial GLM)", area=AREA, level="routine",
    summary="DESeq2-style test per gene: size factors, shrunken dispersions, Wald or LRT, BH false discovery rate.",
    help="""**What it does.** Tests every gene for a change between two conditions, using a model built for count data
with few replicates, and controls the false discovery rate (FDR).

**When to use it.** Bulk RNA-seq with at least 2 (better 3+) biological replicates per group. Also pseudobulk
single-cell data (see the pseudobulk tool).

**How it works.**
1. Size factors by median-of-ratios.
2. Model: count ~ NB(mean mu, dispersion alpha), Var = mu + alpha mu^2, log(mu) = log(size factor) + design x beta,
   fitted per gene by iteratively reweighted least squares.
3. **Dispersion** (extra-Poisson biological variability): a gene-wise estimate (Cox-Reid adjusted likelihood), a trend
   alpha = a0 + a1/mean across genes, then **empirical-Bayes shrinkage**: each gene's value is pulled toward the trend,
   strongly when replicates are few. Genes far above the trend keep their own value.
4. **Wald test**: z = log fold change / standard error; or **LRT**: compares the likelihood with and without the
   condition term (useful for several coefficients at once).
5. **Benjamini-Hochberg** adjusted p-values: calling genes with padj < 0.05 keeps the expected share of false
   discoveries at 5 %.

**Pitfalls.** Needs raw integer counts (not TPM/CPM). Confounded designs (all treated samples in one batch) cannot
be rescued. Add known nuisance factors as a covariate (e.g. `batch`). No outlier replacement or independent filtering
here (DESeq2 does both), so recall on low-count genes is a little lower.

**On the demo data.** 2000 genes, 4 vs 4 samples, 10 % truly DE with |log2FC| >= 0.8. The metrics compare the calls
with the planted truth; recall is limited by low-count genes, as in real experiments. Measured: precision 0.93,
recall 0.66, observed FDR 0.07 at target 0.05. With dispersion shrinkage switched off, observed FDR rises to 0.28:
gene-wise dispersions from 4 replicates are often underestimated, which makes p-values too small.""",
    input_kind="bulk", run=_de_run, demo=_de_demo, input_help=BULK_HELP,
    params=[Param("condition", "Condition column", "str", "condition", "Sample-metadata column with the two groups "
                  "to compare."),
            Param("reference", "Reference level", "str", "", "Baseline group (fold change = other / reference). "
                  "Empty = alphabetically first."),
            Param("covariate", "Covariates", "str", "", "Comma-separated metadata columns to adjust for, e.g. "
                  "batch. They enter the model but are not tested."),
            Param("test", "Test", "choice", "wald", "Wald: coefficient / standard error. LRT: likelihood ratio of "
                  "the full model vs the model without the condition.", choices=["wald", "lrt"]),
            Param("fdr", "FDR threshold", "float", 0.05, "Genes with BH-adjusted p below this are called "
                  "significant.", 0.001, 0.5, 0.01),
            Param("shrink_disp", "Shrink dispersions", "bool", True, "Empirical-Bayes shrinkage of gene-wise "
                  "dispersions toward the trend (turn off to see why it matters with few replicates).")],
    references=["Love M.I., Huber W. & Anders S. (2014) Moderated estimation of fold change and dispersion for "
                "RNA-seq data with DESeq2. Genome Biology 15:550.",
                "Robinson M.D., McCarthy D.J. & Smyth G.K. (2010) edgeR: a Bioconductor package for differential "
                "expression analysis of digital gene expression data. Bioinformatics 26:139-140.",
                "Benjamini Y. & Hochberg Y. (1995) Controlling the false discovery rate. J. R. Stat. Soc. B "
                "57:289-300."],
    tags=["DESeq2", "edgeR", "negative binomial", "dispersion", "FDR", "volcano"],
))


# ---------------------------------------------------------------- lfc_shrink
def _shrink_demo():
    d = _demo_cached(3)
    return {**d, "counts": d["counts"].copy()}


def _shrink_run(data, condition, method, lfsr):
    r, names = run_de(data, condition)
    b, se = r["log2FC"].to_numpy(), r["lfcSE"].to_numpy()
    s = ash(b, se) if method == "ash" else normal_prior(b, se)
    res = Result(title=f"Log fold-change shrinkage ({method})")
    called = s["lfsr"] < lfsr
    res.metric("Genes with lfsr below threshold", int(np.nansum(called)),
               help="Local false sign rate: probability that the sign of the change is wrong.")
    t = cm.truth(data)
    ok = np.isfinite(b)
    if "lfc" in t:
        tl = t["lfc"]
        rm = lambda e, m: float(np.sqrt(np.mean((e[m] - tl[m]) ** 2)))  # noqa: E731
        low = ok & (r["baseMean"].to_numpy() < 20)
        res.metric("RMSE, unshrunk", rm(b, ok), "log2", help="Error of the maximum-likelihood fold changes vs truth.")
        res.metric("RMSE, shrunk", rm(s["mean"], ok), "log2", help="Error after shrinkage (lower is better).")
        res.metric("RMSE low-count genes: before / after", f"{rm(b, low):.2f} / {rm(s['mean'], low):.2f}",
                   help="Genes with mean normalised count < 20, where shrinkage helps most.")
        pr = precision_recall(called & ok, t["de"])
        res.metric("Precision (lfsr calls)", pr["precision"], help="Called genes that are truly DE.")
    bm = np.log10(r["baseMean"].to_numpy() + 0.1)
    k = viz.sub(int(ok.sum()), 3000)
    idx = np.flatnonzero(ok)[k]
    res.plot("MA plot: before and after shrinkage", [
        {"name": "unshrunk (MLE)", "x": bm[idx], "y": np.clip(b[idx], -8, 8), "kind": "scatter", "color": "#9aa5b8"},
        {"name": "shrunk", "x": bm[idx], "y": s["mean"][idx], "kind": "scatter", "color": "#ff7ad9"}],
        "log10 mean normalised count", "log2 fold change",
        caption="The wide fan of noisy fold changes at low counts collapses toward 0; well-measured genes keep their "
                "values. Unshrunk values beyond +/-8 (zero counts in one group) are drawn at +/-8.")
    if "lfc" in t:
        res.plot("Estimate vs true fold change", [
            {"name": "unshrunk", "x": t["lfc"][idx], "y": np.clip(b[idx], -8, 8), "kind": "scatter",
             "color": "#9aa5b8"},
            {"name": "shrunk", "x": t["lfc"][idx], "y": s["mean"][idx], "kind": "scatter", "color": "#3dffd2"},
            {"name": "y = x", "x": [-5, 5], "y": [-5, 5], "kind": "line", "color": "#ffb03d", "dash": True}],
            "true log2 fold change", "estimated log2 fold change")
    if method == "ash":
        res.plot("Learned prior", [{"name": "weight", "x": np.round(s["prior_sd"], 3), "y": s["prior_weights"],
                                    "kind": "bar"}], "prior component SD (log2FC; 0 = exactly no change)", "weight",
                 caption="The prior is a mixture of zero-centred normals learned from all genes.")
    order = np.argsort(np.where(np.isfinite(s["lfsr"]), s["lfsr"], 2))[:200]
    res.table("Top genes by lfsr", ["gene", "baseMean", "log2FC (MLE)", "log2FC (shrunk)", "posterior SD", "lfsr",
                                    "padj"],
              [[r.index[i], round(float(r["baseMean"].iloc[i]), 2), round(float(b[i]), 3),
                round(float(s["mean"][i]), 3),
                round(float(s["sd"][i]), 3), float(f"{s['lfsr'][i]:.3g}"), float(f"{r['padj'].iloc[i]:.3g}")]
               for i in order])
    res.note("Use shrunken fold changes for ranking genes, plots and GSEA; use the test's p-values for significance.")
    return res


register(Tool(
    id="lfc_shrink", title="Log fold-change shrinkage", area=AREA, level="advanced",
    summary="Empirical-Bayes shrinkage of noisy fold changes (adaptive shrinkage) with local false sign rates.",
    help="""**What it does.** Replaces each gene's fold change with a better estimate that accounts for how noisy it is.

**When to use it.** Ranking genes by effect size, volcano/MA plots, choosing genes to validate, input for GSEA.
A low-count gene can show a 16-fold change from 2 vs 0 reads; shrinkage pulls it toward 0.

**How it works.** Adaptive shrinkage (ash): the prior on true fold changes is a mixture of normals centred on 0
(including a point mass at exactly 0), with weights learned from all genes by EM. Each gene's posterior combines its
estimate and standard error with that prior:
`posterior mean = sum_k w_k * beta_hat * sigma_k^2 / (sigma_k^2 + se^2)`.
The **lfsr** (local false sign rate) is the posterior probability that the sign is wrong, a stricter cousin of the
local FDR. The `normal` option is DESeq2's original single zero-centred normal prior.

**Pitfalls.** Shrinkage assumes most genes change little; with very large global shifts the prior is too narrow.
Shrunken values are biased toward 0 by design: do not use them as raw effect sizes for power calculations.

**On the demo data.** 3 vs 3 samples (noisier than the DE demo). RMSE against the true fold changes drops sharply,
most for low-count genes.""",
    input_kind="bulk", run=_shrink_run, demo=_shrink_demo, input_help=BULK_HELP,
    params=[Param("condition", "Condition column", "str", "condition", "Sample-metadata column with the two groups."),
            Param("method", "Prior", "choice", "ash", "ash: mixture of zero-centred normals learned from the data. "
                  "normal: one normal prior (DESeq2 2014).", choices=["ash", "normal"]),
            Param("lfsr", "lfsr threshold", "float", 0.05, "Genes whose local false sign rate is below this are "
                  "counted as confidently changed.", 0.001, 0.5, 0.01)],
    references=["Stephens M. (2017) False discovery rates: a new deal. Biostatistics 18:275-294.",
                "Zhu A., Ibrahim J.G. & Love M.I. (2019) Heavy-tailed prior distributions for sequence count data: "
                "removing the noise and preserving large differences. Bioinformatics 35:2084-2092.",
                "Love M.I., Huber W. & Anders S. (2014) Genome Biology 15:550."],
    tags=["ashr", "apeglm", "lfcShrink", "empirical Bayes"],
))
