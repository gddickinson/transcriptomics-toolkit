"""Bulk RNA-seq basics: sample QC, normalisation (CPM / TPM / median-of-ratios) and sample PCA + correlation."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .. import core_norm as cn
from .. import synth, viz
from ..core_stats import corr_matrix, pca, silhouette
from ..registry import Param, Tool, register
from ..results import Result
from . import _common as cm

AREA = "Bulk RNA-seq"
BULK_HELP = ("Genes x samples raw counts: .csv/.tsv (first column gene ID, one column per sample), or a .zip with "
             "counts.csv + samples.csv (sample, condition, batch ...). Without samples.csv the condition is guessed "
             "from sample names (ctrl_1, ctrl_2 -> ctrl).")


# ---------------------------------------------------------------- bulk_qc
def sample_qc(counts: np.ndarray, nmads: float = 3.0, min_depth: float = 0.4) -> dict:
    """Per-sample library size, detected genes, top-gene share and median correlation to the other samples.

    Flags: low depth = MAD outlier on log library size AND below `min_depth` x the median library size (depth
    differences of 2x are normal and handled by normalisation); low correlation = MAD outlier on median r."""
    c = np.asarray(counts, float)
    lib = c.sum(0)
    det = (c >= 1).sum(0)
    srt = np.sort(c, axis=0)[::-1]
    top = srt[:20].sum(0) / np.where(lib > 0, lib, 1)
    keep = (c >= 10).sum(1) >= max(2, c.shape[1] // 2)
    lc = np.log2(cn.cpm(c)[keep] + 1)
    r = corr_matrix(lc)
    np.fill_diagonal(r, np.nan)
    medr = np.nanmedian(r, axis=1)

    def low(v):
        med = np.median(v)
        mad = np.median(np.abs(v - med)) * 1.4826 or 1e-9
        return v < med - nmads * mad
    flag_lib = low(np.log2(lib + 1)) & (lib < min_depth * np.median(lib))
    flag_cor = low(medr)
    return {"library_size": lib, "detected": det, "top20_share": top, "median_r": medr, "flag_lib": flag_lib,
            "flag_cor": flag_cor, "corr": corr_matrix(lc)}


@lru_cache(maxsize=1)
def _qc_demo_cached():
    d = synth.make_bulk(seed=11, n_per_group=5)
    rng = np.random.default_rng(1)
    c = d["counts"].copy()
    # sample 4 is shallow (failed library); sample 8 is contaminated with another tissue's RNA
    c[:, 3] = rng.binomial(c[:, 3], 0.12)
    other = rng.permutation(c[:, 7])
    c[:, 7] = (0.45 * c[:, 7] + 0.55 * other).round().astype(int)
    d["counts"] = c
    bad = np.zeros(c.shape[1], bool)
    bad[[3, 7]] = True
    d["truth"] = {"bad_sample": bad}
    return d


def _qc_demo():
    d = _qc_demo_cached()
    return {**d, "counts": d["counts"].copy()}


def _qc_run(data, nmads, min_depth):
    d = cm.bulk(data)
    q = sample_qc(d["counts"], nmads, min_depth)
    s = d["samples"]
    flag = q["flag_lib"] | q["flag_cor"]
    res = Result(title="Bulk sample QC")
    res.metric("Samples", len(s))
    res.metric("Genes", len(d["genes"]))
    res.metric("Median library size", float(np.median(q["library_size"])), "reads",
               help="Total counts per sample (sequencing depth).")
    res.metric("Flagged samples", int(flag.sum()), help="Low library size or low correlation to the other samples.")
    t = cm.truth(d)
    if "bad_sample" in t:
        res.metric("Problem samples caught", f"{int((flag & t['bad_sample']).sum())}/{int(t['bad_sample'].sum())}",
                   help="Planted problems in the demo: one shallow library, one contaminated sample.")
    x = list(range(1, len(s) + 1))
    res.plot("Library size per sample", [{"name": "library size", "x": x, "y": q["library_size"], "kind": "bar"}],
             "sample number", "total counts", caption="Order as in the table. A very small library is a failed or "
             "under-sequenced sample.")
    res.plot("Median correlation with the other samples", [{"name": "median r", "x": x, "y": q["median_r"],
                                                            "kind": "bar", "color": "#3dffd2"}],
             "sample number", "Pearson r (log2 CPM)", caption="Replicates of good quality correlate highly; a sample "
             "well below the rest is contaminated, degraded or mislabelled.")
    lc = np.log2(np.asarray(d["counts"], float) + 1)
    bins = np.linspace(0, max(1, lc.max()), 40)
    series = []
    for j in range(min(len(s), 12)):
        h, _ = np.histogram(lc[:, j], bins)
        series.append({"name": s[j], "x": (bins[:-1] + bins[1:]) / 2, "y": h, "kind": "line", "width": 1.2})
    res.plot("Count distribution per sample", series, "log2(count + 1)", "genes",
             caption="Curves should overlap after accounting for depth; a shifted curve is a shallow library.")
    res.table("Per-sample QC", ["sample", "library size", "genes detected", "top-20 gene share", "median r", "flag"],
              [[s[j], int(q["library_size"][j]), int(q["detected"][j]), round(float(q["top20_share"][j]), 4),
                round(float(q["median_r"][j]), 4),
                ("low depth " if q["flag_lib"][j] else "") + ("low correlation" if q["flag_cor"][j] else "")]
               for j in range(len(s))])
    res.note("Flagged samples are candidates for removal or re-sequencing: look at why before dropping them. Depth "
             "alone is corrected by normalisation; a low correlation usually is not.")
    return res


register(Tool(
    id="bulk_qc", title="Bulk sample QC", area=AREA, level="routine",
    summary="Library sizes, detected genes and sample-to-sample correlation, with outlier flags.",
    help="""**What it does.** Summarises each sample: total counts (library size), number of genes detected, the share
of reads taken by the 20 most abundant genes, and how well the sample correlates with the others. Samples that are
outliers on correlation (more than `nmads` median absolute deviations below the median) are flagged, and so are
samples whose library size is both a MAD outlier and below `min_depth` x the median.

**When to use it.** First, on every new count matrix, before normalisation and differential expression.

**How it works.** Correlations use log2(CPM + 1) of genes with at least 10 counts in half the samples. Outliers:
`value < median - nmads x 1.4826 x MAD`.

**Pitfalls.** With two groups that differ strongly, correlation is lower between groups than within them; that is
biology, not a QC failure. With very few samples the MAD is unstable: read the numbers, not just the flags.

**On the demo data.** Ten samples; sample 4 was sub-sampled to 12 % depth (a failed library) and sample 8 had 55 %
of its reads replaced by an unrelated profile (contamination). Both should be flagged.""",
    input_kind="bulk", run=_qc_run, demo=_qc_demo, input_help=BULK_HELP,
    params=[Param("nmads", "Outlier threshold", "float", 3.0,
                  "How many median absolute deviations below the median makes a sample an outlier. 3 is a common, "
                  "fairly lenient choice; lower flags more samples.", 1.5, 10, 0.5, unit="MADs"),
            Param("min_depth", "Min relative depth", "float", 0.4, "A low-depth flag also needs the library to be "
                  "below this fraction of the median (2-fold depth differences are normal).", 0.05, 1, 0.05)],
    references=["Conesa A. et al. (2016) A survey of best practices for RNA-seq data analysis. Genome Biology 17:13."],
    tags=["quality control", "library size", "outlier"],
))


# ---------------------------------------------------------------- bulk_norm
def _norm_demo():
    return synth.make_tpm_demo()


def _norm_run(data, method, show_genes):
    d = cm.bulk(data)
    c = np.asarray(d["counts"], float)
    res = Result(title="Normalisation")
    t = cm.truth(d)
    sfs = {}
    for m in ("median-of-ratios", "upper-quartile", "library-size"):
        try:
            sfs[m] = cn.size_factors(c, m)
        except ValueError:
            pass
    if method == "TPM":
        if d.get("gene_length") is None:
            raise ValueError("TPM needs gene lengths: add a `length` column (bp) to the count table")
        norm, label = cn.tpm(c, d["gene_length"]), "TPM"
    elif method == "CPM":
        norm, label = cn.cpm(c), "CPM"
    else:
        if method not in sfs:
            raise ValueError("median-of-ratios needs at least 5 genes expressed in every sample")
        norm, label = c / sfs[method][None, :], f"counts / size factor ({method})"
    res.metric("Samples", c.shape[1])
    if "size_factors" in t:
        for m, sf in sfs.items():
            err = np.max(np.abs(np.log2(sf / t["size_factors"])))
            res.metric(f"{m}: worst size-factor error", float(2 ** err), "x",
                       help="Largest ratio between estimated and true size factor over samples (1 = perfect).")
    if "abundance" in t and d.get("gene_length") is not None:
        from ..core_stats import spearman
        res.metric("CPM vs true abundance (Spearman)", spearman(cn.cpm(c).mean(1), t["abundance"]),
                   help="CPM does not correct for gene length, so long genes look more abundant.")
        res.metric("TPM vs true abundance (Spearman)", spearman(cn.tpm(c, d["gene_length"]).mean(1), t["abundance"]),
                   help="TPM divides by gene length first, so it ranks genes by transcript abundance.")
    x = list(range(1, c.shape[1] + 1))
    lib = c.sum(0)
    series = [{"name": m, "x": x, "y": sf, "kind": "bar"} for m, sf in sfs.items()]
    if "size_factors" in t:
        series.append({"name": "true", "x": x, "y": t["size_factors"], "kind": "line", "color": "#ffffff"})
    res.plot("Size factors by method", series, "sample number", "size factor (geometric mean 1)",
             caption="Library-size scaling is pulled up in samples where a few genes take a large share of the reads "
                     "(composition bias); median-of-ratios is robust to that.")
    rel = lib / np.exp(np.mean(np.log(lib)))
    res.plot("Library size (relative)", [{"name": "library size / geometric mean", "x": x, "y": rel, "kind": "bar"}],
             "sample number", "relative depth")
    if d.get("gene_length") is not None and "abundance" in t:
        ln = np.log10(np.asarray(d["gene_length"], float))
        k = viz.sub(len(ln), 800)
        res.plot("Bias with gene length", [
            {"name": "CPM / true abundance", "x": ln[k], "y": np.log2(cn.cpm(c).mean(1)[k] / t["abundance"][k]),
             "kind": "scatter"},
            {"name": "TPM / true abundance", "x": ln[k], "y": np.log2(cn.tpm(c, d["gene_length"]).mean(1)[k]
                                                                       / t["abundance"][k]), "kind": "scatter"}],
            "log10 gene length (bp)", "log2 ratio to truth (offset arbitrary)",
            caption="CPM rises with gene length (longer genes give more fragments); TPM is flat.")
    top = np.argsort(-norm.mean(1))[:show_genes]
    res.table(f"Normalised values ({label})", ["gene"] + list(d["samples"]),
              [[d["genes"][i]] + [round(float(v), 3) for v in norm[i]] for i in top],
              caption="Most abundant genes first. Use size-factor-normalised counts for comparing a gene between "
                      "samples, TPM for comparing genes within a sample.")
    res.note("**Which to use?** Differential-expression models take raw counts plus size factors (median-of-ratios); "
             "CPM and TPM are for display and for comparing expression levels, not as DE input.")
    return res


register(Tool(
    id="bulk_norm", title="Normalisation: CPM, TPM, median-of-ratios", area=AREA, level="routine",
    summary="Make samples comparable: library-size scaling, TPM with gene lengths, DESeq2 size factors.",
    help="""**What it does.** Computes the three common normalisations and compares their size factors.

**When to use it.** Before comparing expression between samples (any plot, clustering or table of values).

**How it works.**
- **CPM** = count / library size x 1e6. Corrects for sequencing depth only.
- **TPM** = (count / length in kb), then rescaled so each sample sums to 1e6. Also corrects for gene length, so
  values compare genes within a sample.
- **Median-of-ratios** (DESeq2): for each gene, the geometric mean over samples is a reference; a sample's size
  factor is the median over genes of count / reference. Medians ignore the few genes that change a lot, so a handful
  of very highly expressed genes cannot distort it (composition bias).
- Upper-quartile: the 75th percentile of each sample's non-zero counts (shown for comparison).

**Pitfalls.** Library-size scaling (CPM) is biased when a few genes soak up many reads in some samples. Median-of-
ratios needs genes expressed in every sample. TPM needs the effective transcript length; gene length is an
approximation.

**On the demo data.** Six samples with known depth factors; in group B, 20 abundant genes are 6x higher, which
takes reads from all other genes. Library-size factors are off for group B; median-of-ratios recovers the truth.
Genes have varied lengths with known abundance, so CPM correlates less well with abundance than TPM.""",
    input_kind="bulk", run=_norm_run, demo=_norm_demo,
    input_help=BULK_HELP + " For TPM, add a `length` column (gene length in bp).",
    params=[Param("method", "Table shows", "choice", "median-of-ratios",
                  "Which normalised values to list in the table (all size factors are always compared).",
                  choices=["median-of-ratios", "upper-quartile", "library-size", "CPM", "TPM"]),
            Param("show_genes", "Genes in table", "int", 100, "How many of the most abundant genes to list.",
                  10, 2000, 10)],
    references=["Anders S. & Huber W. (2010) Differential expression analysis for sequence count data. Genome "
                "Biology 11:R106.",
                "Wagner G.P., Kin K. & Lynch V.J. (2012) Measurement of mRNA abundance using RNA-seq data: RPKM "
                "measure is inconsistent among samples. Theory in Biosciences 131:281-285."],
    tags=["CPM", "TPM", "size factors", "DESeq2"],
))


# ---------------------------------------------------------------- sample_pca
def _pca_demo():
    return synth.make_bulk(seed=21, n_per_group=4, n_batches=2, batch_effect=0.35)


def _pca_run(data, n_top, color_by):
    d = cm.bulk(data)
    c = np.asarray(d["counts"], float)
    keep = c.sum(1) > 0
    ln = cn.log_norm(c[keep])
    idx = cn.top_variable(ln, n_top)
    scores, _, ratio = pca(ln[idx].T, min(5, c.shape[1] - 1))
    meta = d["meta"]
    labels = cm.meta_col(meta, color_by, "colour column") if color_by in meta.columns else np.array(["all"] * len(meta))
    res = Result(title="Sample PCA")
    res.metric("PC1 variance", float(ratio[0] * 100), "%", help="Share of the variance among the top genes on PC1.")
    if len(ratio) > 1:
        res.metric("PC2 variance", float(ratio[1] * 100), "%")
    for col in ("condition", "batch"):
        if col in meta.columns and meta[col].nunique() > 1:
            res.metric(f"Silhouette by {col}", silhouette(scores[:, :2], meta[col].astype(str)),
                       help="How cleanly samples group by this column on PC1-PC2 (1 = tight separate groups, "
                            "0 = mixed).")
    y2 = scores[:, 1] if scores.shape[1] > 1 else np.zeros(len(scores))
    res.plot("PC1 vs PC2", viz.groups(scores[:, 0], y2, labels), "PC1", "PC2",
             caption=f"Coloured by `{color_by}`. Replicates should sit together; groups apart if the condition has a "
                     "strong effect.")
    res.plot("Variance explained", [{"name": "PC", "x": list(range(1, len(ratio) + 1)), "y": ratio * 100,
                                     "kind": "bar"}], "principal component", "% variance")
    r = corr_matrix(ln[idx])
    order = np.argsort(labels, kind="stable")
    res.image("Sample correlation", viz.heat(r[np.ix_(order, order)]), "Pearson r of log2 normalised counts (top "
              f"genes), samples sorted by `{color_by}`: " + ", ".join(np.asarray(d["samples"])[order]) +
              ". Bright = high correlation.", cmap="magma")
    res.table("PC scores", ["sample", color_by] + [f"PC{i + 1}" for i in range(scores.shape[1])],
              [[d["samples"][j], labels[j]] + [round(float(v), 3) for v in scores[j]] for j in range(len(scores))])
    res.note("If samples separate by batch (processing day, lane) rather than condition, include batch in the DE "
             "design or see **ComBat batch correction**.")
    return res


register(Tool(
    id="sample_pca", title="Sample PCA and correlation heatmap", area=AREA, level="routine",
    summary="Do replicates agree and do groups separate? PCA of log-normalised counts plus a correlation heatmap.",
    help="""**What it does.** Projects samples onto principal components of the most variable genes and draws the
sample-sample correlation matrix.

**When to use it.** After normalisation, before differential expression: to spot outliers, swapped labels and batch
effects.

**How it works.** log2(count / size factor + 1) with median-of-ratios size factors; the `n_top` genes with the
largest variance; PCA by singular value decomposition of the centred matrix (samples x genes). The silhouette width
says how well a metadata column explains the PC1-PC2 layout.

**Pitfalls.** log(x + 1) inflates the variance of low counts; DESeq2's VST or rlog are better variance stabilisers
for many samples. PCA shows the largest sources of variation, which are not always biological.

**On the demo data.** Eight samples (4 control, 4 treated) processed in two batches with a mild batch effect: PC1
separates the conditions, and batch shows up in the later components.""",
    input_kind="bulk", run=_pca_run, demo=_pca_demo, input_help=BULK_HELP,
    params=[Param("n_top", "Top variable genes", "int", 500, "Number of most variable genes used for PCA (DESeq2's "
                  "plotPCA default is 500).", 50, 5000, 50),
            Param("color_by", "Colour by", "str", "condition", "Sample-metadata column used to colour points and "
                  "sort the heatmap, e.g. condition or batch.")],
    references=["Love M.I., Huber W. & Anders S. (2014) Moderated estimation of fold change and dispersion for "
                "RNA-seq data with DESeq2. Genome Biology 15:550.",
                "Rousseeuw P.J. (1987) Silhouettes: a graphical aid to the interpretation and validation of cluster "
                "analysis. J. Comput. Appl. Math. 20:53-65."],
    tags=["PCA", "clustering", "batch", "outlier"],
))
