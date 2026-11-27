"""Single-cell preprocessing: cell QC, doublet scores, normalisation + highly variable genes."""
from __future__ import annotations

import numpy as np

from .. import synth_sc, viz
from ..core_doublet import auto_threshold, doublet_scores
from ..core_sc import hvg, mad_outlier, qc_metrics
from ..core_stats import auc, precision_recall
from ..registry import Param, Tool, register
from ..results import Result
from . import _common as cm

AREA = "Single-cell"
CELLS_HELP = ("Cells x genes raw UMI counts: .csv/.tsv with the cell ID in the first column and one column per gene "
              "(non-numeric columns become metadata), or a .zip with counts.csv + cells.csv (cell ID, then e.g. "
              "sample, condition, cell_type) + optional markers.gmt. A genes x cells file must be transposed first "
              "(pandas: df.T).")


def _qc_demo():
    return synth_sc.make_cells()


def _qc_run(data, nmads, max_mito, mito_prefix):
    d = cm.cells(data)
    q = qc_metrics(d["X"], d["genes"], mito_prefix)
    low_tot = mad_outlier(q["total"], nmads, "low", log=True)
    low_gen = mad_outlier(q["n_genes"], nmads, "low", log=True)
    hi_mito = mad_outlier(q["pct_mito"], nmads, "high") | ((q["pct_mito"] > max_mito) if max_mito > 0 else False)
    flag = low_tot | low_gen | hi_mito
    res = Result(title="Cell quality control")
    res.metric("Cells", len(flag))
    res.metric("Flagged", int(flag.sum()), help="Low total counts, few detected genes or high mitochondrial "
                                                "fraction.")
    res.metric("Mito genes found", int(q["mito_genes"].sum()), help=f"Genes whose name starts with {mito_prefix!r}. "
               "0 means the prefix does not match your gene names (mouse: 'mt-').")
    res.metric("Median genes per cell", float(np.median(q["n_genes"])))
    t = cm.truth(d)
    if "damaged" in t:
        pr = precision_recall(flag, t["damaged"])
        res.metric("Damaged cells caught", pr["recall"], help="Recall of the planted damaged cells.")
        res.metric("Precision", pr["precision"], help="Flagged cells that really were damaged.")
    status = np.where(flag, "flagged", "kept")
    res.plot("Counts vs detected genes", viz.groups(q["total"], q["n_genes"], status, order=["kept", "flagged"]),
             "total counts (UMI)", "genes detected", logx=True, logy=True,
             caption="Healthy cells lie on a band; damaged or empty droplets sit at the low end.")
    res.plot("Mitochondrial fraction", viz.groups(q["total"], q["pct_mito"], status, order=["kept", "flagged"]),
             "total counts (UMI)", "% counts from mitochondrial genes", logx=True,
             caption="Broken cells lose cytoplasmic mRNA but keep mitochondrial transcripts: high % mito, low counts.")
    h, e = np.histogram(q["pct_mito"], 40)
    res.plot("Distribution of % mito", [{"name": "cells", "x": (e[:-1] + e[1:]) / 2, "y": h, "kind": "bar"}],
             "% mitochondrial", "cells")
    idx = np.flatnonzero(flag)
    res.table("Flagged cells", ["cell", "total", "genes", "% mito", "reason"],
              [[d["cells"][i], int(q["total"][i]), int(q["n_genes"][i]), round(float(q["pct_mito"][i]), 2),
                " ".join(r for r, f in (("low counts", low_tot[i]), ("few genes", low_gen[i]),
                                        ("high mito", hi_mito[i])) if f)] for i in idx])
    res.note("Thresholds are data-driven (MADs) because sensible cut-offs differ between tissues and protocols. "
             "Cells with high mito can be biologically real (e.g. cardiomyocytes): check before removing.")
    return res


register(Tool(
    id="sc_qc", title="Cell QC (counts, genes, mitochondrial fraction)", area=AREA, level="routine",
    summary="Flag damaged cells and empty droplets with MAD-based thresholds on counts, genes and % mito.",
    help="""**What it does.** Computes the three standard per-cell quality metrics and flags outliers.

**When to use it.** First step on any droplet (10x) or plate single-cell dataset, before normalisation.

**How it works.** For each cell: total UMI counts (library size), number of genes with >= 1 count, and the % of counts
from mitochondrial genes (names starting with `MT-`). A cell is flagged if log counts or log genes are more than
`nmads` median absolute deviations below the median, or % mito is more than `nmads` MADs above the median (or above
`max_mito`).

**Pitfalls.** Fixed cut-offs copied from tutorials (e.g. 200 genes, 5 % mito) are often wrong for your tissue. QC
per sample when samples differ in depth. Doublets have HIGH counts and are not caught here: see the doublet tool.

**On the demo data.** 1200 cells of 6 types; 6 % are damaged (20-45 % mito, fewer counts) and 6 % are doublets.""",
    input_kind="cells", run=_qc_run, demo=_qc_demo, input_help=CELLS_HELP,
    params=[Param("nmads", "Outlier threshold", "float", 3.0, "Median absolute deviations from the median that make a "
                  "cell an outlier. 3 is common; 5 is more lenient.", 1, 10, 0.5, unit="MADs"),
            Param("max_mito", "Max % mito", "float", 20.0, "Also flag cells above this mitochondrial percentage "
                  "(0 = use the MAD rule only).", 0, 100, 1, unit="%"),
            Param("mito_prefix", "Mito gene prefix", "str", "MT-", "Gene-name prefix of mitochondrial genes: MT- "
                  "(human), mt- (mouse).")],
    references=["Luecken M.D. & Theis F.J. (2019) Current best practices in single-cell RNA-seq analysis: a "
                "tutorial. Molecular Systems Biology 15:e8746.",
                "McCarthy D.J., Campbell K.R., Lun A.T.L. & Wills Q.F. (2017) Scater: pre-processing, quality "
                "control, normalization and visualization of single-cell RNA-seq data in R. Bioinformatics "
                "33:1179-1186."],
    tags=["quality control", "mitochondrial", "empty droplets", "MAD"],
))


def _dbl_demo():
    return synth_sc.make_cells(damaged_rate=0.0)


def _dbl_run(data, sim_ratio, expected_rate, k, threshold):
    d = cm.cells(data, 20)
    r = doublet_scores(d["X"], sim_ratio, expected_rate, k or None)
    th = threshold if threshold > 0 else auto_threshold(r["sim_score"])
    called = r["score"] > th
    res = Result(title="Doublet detection (simulated doublets)")
    res.metric("Called doublets", int(called.sum()), help="Cells scoring above the threshold.")
    res.metric("Rate", float(called.mean() * 100), "%", help="10x loading usually gives ~0.8 % doublets per 1000 "
                                                              "cells recovered.")
    res.metric("Threshold", th, help="Automatic: Otsu split of the simulated-doublet score distribution.")
    res.metric("Neighbours k", r["k"])
    t = cm.truth(d)
    if "doublet" in t:
        res.metric("AUC vs truth", auc(r["score"], t["doublet"]), help="Probability a true doublet scores higher "
                                                                       "than a singlet (1 = perfect, 0.5 = random).")
        pr = precision_recall(called, t["doublet"])
        res.metric("Recall", pr["recall"])
        res.metric("Precision", pr["precision"])
    bins = np.linspace(0, max(r["score"].max(), r["sim_score"].max(), th) * 1.02, 40)
    ho, _ = np.histogram(r["score"], bins, density=True)
    hs, _ = np.histogram(r["sim_score"], bins, density=True)
    mid = (bins[:-1] + bins[1:]) / 2
    res.plot("Doublet score distributions", [
        {"name": "observed cells", "x": mid, "y": ho, "kind": "line"},
        {"name": "simulated doublets", "x": mid, "y": hs, "kind": "line"},
        {"name": "threshold", "x": [th, th], "y": [0, max(ho.max(), hs.max())], "kind": "line", "color": "#ffffff",
         "dash": True}], "doublet score", "density",
        caption="Simulated doublets of two different cell types form the high mode; real doublets fall there too.")
    po, ps = r["pcs_obs"], r["pcs_sim"]
    lab = np.where(called, "called doublet", "singlet")
    if "doublet" in t:
        lab = np.where(t["doublet"], np.where(called, "true doublet, caught", "true doublet, missed"), lab)
    k_s = viz.sub(len(ps), 800)
    series = [{"name": "simulated doublets", "x": ps[k_s, 0], "y": ps[k_s, 1], "kind": "scatter", "color": "#555c70"}]
    series += viz.groups(po[:, 0], po[:, 1], lab)
    res.plot("PCA: observed cells among simulated doublets", series, "PC1", "PC2",
             caption="Simulated doublets fill the space between clusters, where real doublets also sit.")
    order = np.argsort(-r["score"])[:200]
    res.table("Highest scores", ["cell", "doublet score", "called"],
              [[d["cells"][i], round(float(r["score"][i]), 4), bool(called[i])] for i in order])
    res.note("Doublets of two cells of the SAME type cannot be detected from expression; this method finds "
             "heterotypic doublets. Run per sample (doublets form within one droplet run).")
    return res


register(Tool(
    id="doublets", title="Doublet detection (artificial doublets)", area=AREA, level="advanced",
    summary="Score each cell by how many simulated doublets surround it (Scrublet-style kNN classifier).",
    help="""**What it does.** Finds droplets that captured two cells, which otherwise appear as fake intermediate cell
types or false 'transitional' states.

**When to use it.** Droplet-based data, per sample, after basic QC and before clustering.

**How it works.** 1. Simulate doublets by adding the raw counts of random pairs of observed cells. 2. Normalise,
pick HVGs, fit PCA on the observed cells and project the simulated ones. 3. For each cell, q = fraction of its k
nearest neighbours that are simulated doublets. 4. Score = q rho / r / (1 - rho - q (1 - rho - rho/r)), with r the
simulated:observed ratio and rho the expected doublet rate. The automatic threshold splits the bimodal simulated
score distribution (Otsu).

**Pitfalls.** Homotypic doublets (two cells of one type) are invisible to this method. The expected rate depends on
how many cells were loaded. Very rare real cell types between two common ones can be flagged.

**On the demo data.** 1200 cells after QC (no damaged cells), 72 planted heterotypic doublets (each the sum of two
cells of different types). The score ranks doublets well (high AUC) but the automatic threshold misses about half of
them: doublets of two similar types (T + NK) look like singlets.""",
    input_kind="cells", run=_dbl_run, demo=_dbl_demo, input_help=CELLS_HELP,
    params=[Param("sim_ratio", "Simulated : observed", "float", 2.0, "How many artificial doublets to simulate per "
                  "observed cell (Scrublet default 2).", 0.5, 5, 0.5),
            Param("expected_rate", "Expected doublet rate", "float", 0.06, "Prior fraction of doublets (0.06 suits "
                  "~7000 cells loaded on 10x).", 0.005, 0.3, 0.005),
            Param("k", "Neighbours k", "int", 0, "Neighbours per cell (0 = automatic, 0.5 x sqrt(cells)).", 0, 200, 1),
            Param("threshold", "Score threshold", "float", 0.0, "Cells above this are called doublets (0 = automatic "
                  "Otsu threshold).", 0, 1, 0.01)],
    references=["Wolock S.L., Lopez R. & Klein A.M. (2019) Scrublet: computational identification of cell doublets "
                "in single-cell transcriptomic data. Cell Systems 8:281-291.",
                "McGinnis C.S., Murrow L.M. & Gartner Z.J. (2019) DoubletFinder: doublet detection in single-cell "
                "RNA sequencing data using artificial nearest neighbors. Cell Systems 8:329-337."],
    tags=["doublets", "Scrublet", "DoubletFinder", "quality control"],
))


def _hvg_demo():
    return synth_sc.clean_cells()


def _hvg_run(data, n_top, flavor):
    d = cm.cells(data)
    h = hvg(d["X"], n_top, flavor)
    sel = h["selected"]
    res = Result(title=f"Highly variable genes ({flavor})")
    res.metric("HVGs selected", int(sel.sum()))
    res.metric("Genes", len(sel))
    t = cm.truth(d)
    if "marker_mask" in t:
        pr = precision_recall(sel, t["marker_mask"])
        res.metric("Marker genes recovered", pr["recall"], help="Fraction of the planted cell-type marker genes "
                                                                "among the HVGs (they carry the biology).")
        top = np.zeros_like(sel)
        top[h["order"][:int(t["marker_mask"].sum())]] = True
        res.metric("Precision of top-ranked", precision_recall(top, t["marker_mask"])["precision"],
                   help="Among the N top-ranked genes (N = number of planted markers), the fraction that are markers.")
    lm = np.log10(h["mean"] + 1e-6)
    lv = np.log10(h["var"] + 1e-6)
    ok = h["mean"] > 0
    lab = np.where(sel, "HVG", "other")
    if "marker_mask" in t:
        lab = np.where(t["marker_mask"], np.where(sel, "marker, selected", "marker, missed"), lab)
    series = viz.groups(lm[ok], lv[ok], lab[ok])
    if flavor == "vst":
        o = np.argsort(lm[ok])
        series.append({"name": "mean-variance trend", "x": lm[ok][o], "y": np.log10(h["trend"][ok][o]),
                       "kind": "line", "color": "#ffffff"})
    res.plot("Mean-variance relationship", series, "log10 mean count", "log10 variance",
             caption="Variance grows with the mean for every gene (counting noise). HVGs lie ABOVE the trend: more "
                     "variable than their mean predicts, usually because they differ between cell types.")
    o = h["order"][:200]
    res.table("Top variable genes", ["gene", "mean", "variance", "score"],
              [[d["genes"][i], round(float(h["mean"][i]), 4), round(float(h["var"][i]), 4),
                round(float(h["score"][i]), 4)] for i in o])
    res.note("Downstream PCA, clustering and embeddings use only these genes: keeping 1000-3000 of ~20 000 removes "
             "noise from genes that only show counting variation.")
    return res


register(Tool(
    id="hvg", title="Normalisation and highly variable genes", area=AREA, level="routine",
    summary="Find genes more variable than their expression level predicts: the informative genes for clustering.",
    help="""**What it does.** Ranks genes by biological variability beyond counting noise and keeps the top ones.

**When to use it.** After QC, before PCA/clustering of single-cell data.

**How it works.** Each cell is scaled to 10 000 counts and log1p-transformed for downstream use. HVGs:
- **vst** (Seurat v3): fit log10 variance vs log10 mean of raw counts with a local regression (LOESS-like); standardise
  each gene's counts by the fitted SD (clipped at sqrt(cells)); the variance of the standardised values is the score
  (1 = only as variable as expected).
- **dispersion** (Seurat v1 / scanpy default): variance/mean of normalised counts, z-scored within 20 bins of mean
  expression.

**Pitfalls.** Strongly expressed housekeeping and mitochondrial/ribosomal genes can dominate dispersion methods.
Batch effects create 'variable' genes: select HVGs per batch and combine. Too few HVGs lose rare cell types.

**On the demo data.** 1000 genes, 6 cell types each with 20 marker genes (120 informative genes in total).""",
    input_kind="cells", run=_hvg_run, demo=_hvg_demo, input_help=CELLS_HELP,
    params=[Param("n_top", "Number of HVGs", "int", 300, "How many top-ranked genes to keep (1000-3000 for a whole "
                  "transcriptome; the demo has only 1000 genes).", 10, 10000, 10),
            Param("flavor", "Method", "choice", "vst", "vst: standardised variance against a mean-variance trend "
                  "(Seurat v3). dispersion: binned normalised dispersion (Seurat v1).", choices=["vst", "dispersion"])],
    references=["Stuart T. et al. (2019) Comprehensive integration of single-cell data. Cell 177:1888-1902.",
                "Satija R., Farrell J.A., Gennert D., Schier A.F. & Regev A. (2015) Spatial reconstruction of "
                "single-cell gene expression data. Nature Biotechnology 33:495-502."],
    tags=["HVG", "feature selection", "normalisation", "log1p"],
))
