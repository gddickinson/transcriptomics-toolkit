"""Single-cell trajectories (diffusion pseudotime) and condition comparisons by pseudobulk."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import synth_sc, viz
from ..core_nb import design_matrix, nb_de
from ..core_sc import preprocess, rank_genes
from ..core_stats import precision_recall, spearman
from ..core_traj import diffusion_map, dpt, dynamic_genes, pick_root
from ..registry import Param, Tool, register
from ..results import Result
from . import _common as cm
from .sc_prep import CELLS_HELP

AREA = "Trajectories & conditions"


def _traj_demo():
    return synth_sc.make_trajectory()


def _traj_run(data, n_hvg, n_pcs, k, root, fdr):
    d = cm.cells(data)
    pp = preprocess(d["X"], n_hvg, n_pcs)
    evals, psi = diffusion_map(pp["pcs"], k, 10)
    marked = d["obs"]["root"].to_numpy(float) > 0 if "root" in d["obs"].columns else None
    r = pick_root(psi, root, marked)
    pt = dpt(evals, psi, r)
    dg = dynamic_genes(pp["lognorm"], pt)
    called = np.nan_to_num(dg["padj"], nan=1) < fdr
    res = Result(title="Diffusion pseudotime")
    res.metric("Root cell", d["cells"][r])
    res.metric("Dynamic genes", int(called.sum()),
               help=f"Genes whose expression changes along pseudotime (BH q < {fdr}).")
    t = cm.truth(d)
    if "time" in t:
        res.metric("Spearman vs true time", spearman(pt, t["time"]),
                   help="Rank agreement between pseudotime and the known differentiation time (1 = same order).")
    if "dynamic" in t:
        pr = precision_recall(called, t["dynamic"])
        res.metric("Dynamic genes: precision", pr["precision"])
        res.metric("Dynamic genes: recall", pr["recall"])
    dec = np.minimum((pt * 5).astype(int), 4)
    lab = np.array([f"pseudotime {q / 5:.1f}-{(q + 1) / 5:.1f}" for q in dec])
    res.plot("Diffusion components", viz.groups(psi[:, 0], psi[:, 1], lab), "DC1", "DC2",
             caption="Cells coloured by pseudotime bin. Diffusion components follow the continuous process.")
    if "time" in t:
        res.plot("Pseudotime vs true time", [{"name": "cells", "x": t["time"], "y": pt, "kind": "scatter"}],
                 "true time", "diffusion pseudotime", caption="The order is right (monotone) but the scale is not "
                 "linear: pseudotime measures change in expression, not elapsed time.")
    o = np.argsort(-np.nan_to_num(dg["F"]))
    picks, seen = [], set()
    kinds = t.get("gene_kind")
    for i in o:  # show one rising, one falling, one transient if truth is known, else the top 3
        key = kinds[i] if kinds is not None else len(picks)
        if key not in seen and key != "static":
            picks.append(i)
            seen.add(key)
        if len(picks) == 3:
            break
    res.plot("Gene trends along pseudotime", [
        {"name": d["genes"][i] + (f" ({kinds[i]})" if kinds is not None else ""), "x": dg["bin_t"],
         "y": dg["bin_means"][:, i], "kind": "line"} for i in picks],
        "pseudotime (bin means)", "mean log-normalised expression")
    res.plot("Eigenvalues", [{"name": "lambda", "x": list(range(1, len(evals) + 1)), "y": evals, "kind": "bar"}],
             "diffusion component", "eigenvalue", caption="Values near 1 = slow, large-scale structure.")
    res.table("Genes changing along pseudotime", ["gene", "F", "R^2", "padj"] + (["true kind"] if kinds is not None
                                                                                else []),
              [[d["genes"][i], round(float(dg["F"][i]), 2), round(float(dg["r2"][i]), 3),
                float(f"{dg['padj'][i]:.3g}")] + ([kinds[i]] if kinds is not None else []) for i in o[:200]])
    res.note("Pseudotime orders cells along a process; it is not clock time. The root must be chosen with biology "
             "(a stem-cell marker, the earliest sample). Branching trajectories need methods such as PAGA or "
             "Slingshot; this tool assumes one path.")
    return res


register(Tool(
    id="pseudotime", title="Diffusion pseudotime (trajectory)", area=AREA, level="advanced",
    summary="Order cells along a differentiation path with diffusion maps and DPT; find genes that change.",
    help="""**What it does.** Gives every cell a pseudotime: its position along a continuous process (differentiation,
activation) measured from a chosen start cell, then finds genes that rise, fall or peak along it.

**When to use it.** Cells form a continuum rather than discrete clusters (development, haematopoiesis, response
time courses).

**How it works.** 1. PCA as for clustering. 2. **Diffusion map**: a Gaussian kernel between kNN neighbours with a
per-cell width (distance to the k-th neighbour), density-normalised and turned into a Markov transition matrix T;
its leading eigenvectors (diffusion components) are smooth coordinates along the data. 3. **DPT**: distance from the
root summed over random walks of all lengths, `dpt^2 = sum_i (lambda_i/(1-lambda_i))^2 (psi_i(x) - psi_i(root))^2`,
rescaled to [0, 1]. 4. Genes: one-way ANOVA of expression across 10 equal-size pseudotime bins (catches transient
genes that correlation misses), BH-corrected.

**Pitfalls.** The root decides the direction: use a marked root cell (metadata column `root` = 1) or an extreme of
DC1 that biology supports. Pseudotime is meaningless if there is no continuum. Testing genes on the pseudotime
computed from the same genes is circular: treat p-values as a ranking.

**On the demo data.** 700 cells sampled along a known time; a quarter of genes rise, fall or peak transiently.""",
    input_kind="cells", run=_traj_run, demo=_traj_demo,
    input_help=CELLS_HELP + " Optional metadata column `root` (1 on the start cell).",
    params=[Param("n_hvg", "HVGs", "int", 300, "Highly variable genes used for PCA.", 50, 10000, 50),
            Param("n_pcs", "PCs", "int", 15, "Principal components for the kNN graph.", 2, 100, 1),
            Param("k", "Neighbours k", "int", 30, "Neighbours in the diffusion kernel (also sets each cell's kernel "
                  "width).", 5, 200, 1),
            Param("root", "Root cell", "choice", "auto", "auto: metadata `root` column if present, else the minimum "
                  "of DC1. dc1-min / dc1-max: an end of the first diffusion component.",
                  choices=["auto", "marked", "dc1-min", "dc1-max"]),
            Param("fdr", "FDR", "float", 0.05, "Genes with BH-adjusted p below this are called dynamic.", 0.001, 0.5,
                  0.01)],
    references=["Haghverdi L., Buettner F. & Theis F.J. (2015) Diffusion maps for high-dimensional single-cell "
                "analysis of differentiation data. Bioinformatics 31:2989-2998.",
                "Haghverdi L., Buttner M., Wolf F.A., Buettner F. & Theis F.J. (2016) Diffusion pseudotime robustly "
                "reconstructs lineage branching. Nature Methods 13:845-848.",
                "Coifman R.R. & Lafon S. (2006) Diffusion maps. Applied and Computational Harmonic Analysis 21:5-30."],
    tags=["trajectory", "pseudotime", "diffusion map", "DPT", "differentiation"],
))


def aggregate(x, sample, celltype, which: str, min_cells: int = 10):
    """Sum counts of `which` cells per sample -> (genes x samples counts, sample names, cells per sample)."""
    m = celltype == which
    names, counts, ncell = [], [], []
    for s in sorted(set(sample[m])):
        sel = m & (sample == s)
        if sel.sum() >= min_cells:
            names.append(s)
            counts.append(np.asarray(x[sel], float).sum(0))
            ncell.append(int(sel.sum()))
    return (np.column_stack(counts) if counts else np.zeros((x.shape[1], 0))), names, ncell


def _pb_demo():
    return synth_sc.make_conditions()


def _pb_run(data, celltype_col, sample_col, condition_col, min_cells, fdr):
    d = cm.cells(data)
    obs = d["obs"]
    ct = cm.meta_col(obs, celltype_col, "cell-type column")
    smp = cm.meta_col(obs, sample_col, "sample column")
    cond = cm.meta_col(obs, condition_col, "condition column")
    s2c = {}
    for s, c in zip(smp, cond):
        if s2c.setdefault(s, c) != c:
            raise ValueError(f"sample {s} has cells from more than one condition")
    t = cm.truth(d)
    res = Result(title="Pseudobulk differential expression")
    lognorm = preprocess(d["X"], min(300, d["X"].shape[1]), 2)["lognorm"]
    summary, tables, volc, fps = [], [], None, [0, 0]
    for which in sorted(set(ct)):
        counts, names, ncell = aggregate(d["X"], smp, ct, which, min_cells)
        meta = pd.DataFrame({"condition": [s2c[s] for s in names]}, index=names)
        if meta["condition"].nunique() < 2 or meta["condition"].value_counts().min() < 2:
            summary.append([which, len(names), None, None, "skipped: needs >= 2 samples per condition"])
            continue
        x, cols, coef = design_matrix(meta, "condition")
        r = nb_de(cm.integer_counts(counts), x, coef)
        pb_call = np.nan_to_num(r["padj"].to_numpy(), nan=1) < fdr
        m = ct == which
        rg = rank_genes(lognorm[m], cond[m], d["genes"])
        cl_call = np.nan_to_num(rg[0]["padj"], nan=1) < fdr
        truth = (t["de"] if which == t.get("de_type") else np.zeros(len(d["genes"]), bool)) if "de" in t else None
        note = ""
        if truth is not None:
            pp_, pc_ = precision_recall(pb_call, truth), precision_recall(cl_call, truth)
            note = f"false positives: pseudobulk {pp_['fp']}, cell-level {pc_['fp']}"
            fps[0] += pp_["fp"]
            fps[1] += pc_["fp"]
            if which == t.get("de_type"):
                res.metric(f"{which}: pseudobulk precision", pp_["precision"], help="Called genes that truly respond.")
                res.metric(f"{which}: pseudobulk recall", pp_["recall"])
                res.metric(f"{which}: cell-level precision", pc_["precision"], help="Wilcoxon test treating every "
                           "cell as a replicate: sample-to-sample variation becomes false positives.")
        summary.append([which, len(names), int(pb_call.sum()), int(cl_call.sum()), note])
        tables += [[which, g, round(float(r["log2FC"].iloc[i]), 3), float(f"{r['pvalue'].iloc[i]:.3g}"),
                    float(f"{r['padj'].iloc[i]:.3g}")] for i, g in enumerate(d["genes"]) if pb_call[i]]
        if volc is None or which == t.get("de_type"):
            volc = (which, r, pb_call, truth)
    if "de" in t:
        res.metric("False positives, all types: pseudobulk / cell-level", f"{fps[0]} / {fps[1]}",
                   help="Genes called in a cell type where they do not truly respond.")
    xs = list(range(1, len(summary) + 1))
    res.plot("Genes called per cell type", [
        {"name": "pseudobulk (NB GLM)", "x": xs, "y": [s[2] or 0 for s in summary], "kind": "bar"},
        {"name": "cell-level Wilcoxon", "x": xs, "y": [s[3] or 0 for s in summary], "kind": "bar"}],
        "cell type (order as in the table)", "genes at FDR " + str(fdr),
        caption="Only one cell type truly responds in the demo; calls elsewhere are false positives.")
    if volc:
        which, r, call, truth = volc
        res.plot(f"Volcano: {which} (pseudobulk)", viz.volcano(r["log2FC"], r["padj"], call, truth),
                 "log2 fold change", "-log10 adjusted p")
    res.table("Per cell type", ["cell type", "samples used", "pseudobulk calls", "cell-level calls", "vs truth"],
              summary)
    res.table("Pseudobulk DE genes", ["cell type", "gene", "log2FC", "pvalue", "padj"], tables)
    res.note("The replicate is the sample (donor, animal), not the cell. Summing counts per sample and cell type and "
             "using a bulk count model respects that; cell-level tests mistake donor differences for treatment "
             "effects.")
    return res


register(Tool(
    id="pseudobulk", title="Pseudobulk differential expression", area=AREA, level="advanced",
    summary="Compare conditions within each cell type with samples as replicates (sum counts, then NB GLM).",
    help="""**What it does.** Finds genes that respond to a condition (treatment, disease) within each cell type, using
biological samples as the replicates.

**When to use it.** Any multi-sample single-cell study comparing conditions. This is current best practice; cell-level
tests (Wilcoxon, t-test on cells) give many false positives because cells from one donor are not independent.

**How it works.** For each cell type, counts of all its cells from one sample are summed into one pseudobulk
profile (samples with fewer than `min_cells` cells are dropped). The pseudobulk matrix (genes x samples) goes through
the same negative-binomial GLM as bulk RNA-seq (median-of-ratios size factors, shrunken dispersions, Wald test, BH).
For comparison, a cell-level Wilcoxon test is run on the same cells.

**Pitfalls.** Needs at least 2 (better 3+) samples per condition. Cell-type labels must be consistent across samples.
Composition changes (a type becoming more abundant) are a different question (differential abundance).

**On the demo data.** 8 donors (4 control, 4 stimulated), 3 cell types, donor-to-donor variation in 30 % of genes; 40
genes respond to stimulation (|log2FC| = 1.2) in monocytes only.""",
    input_kind="cells", run=_pb_run, demo=_pb_demo,
    input_help=CELLS_HELP + " Needs cell metadata columns for cell type, sample and condition.",
    params=[Param("celltype_col", "Cell-type column", "str", "cell_type", "Cell-metadata column with cell-type labels "
                  "(e.g. from the annotation tool)."),
            Param("sample_col", "Sample column", "str", "sample", "Cell-metadata column naming the biological sample "
                  "(donor, animal) each cell came from."),
            Param("condition_col", "Condition column", "str", "condition", "Cell-metadata column with the two "
                  "conditions (each sample belongs to one)."),
            Param("min_cells", "Min cells per sample", "int", 10, "Samples with fewer cells of a type are left out "
                  "for that type.", 1, 1000, 1),
            Param("fdr", "FDR", "float", 0.05, "BH-adjusted p threshold for calls.", 0.001, 0.5, 0.01)],
    references=["Squair J.W. et al. (2021) Confronting false discoveries in single-cell differential expression. "
                "Nature Communications 12:5692.",
                "Crowell H.L. et al. (2020) muscat detects subpopulation-specific state transitions from "
                "multi-sample multi-condition single-cell transcriptomics data. Nature Communications 11:6077.",
                "Love M.I., Huber W. & Anders S. (2014) Genome Biology 15:550."],
    tags=["pseudobulk", "differential expression", "replicates", "muscat", "DESeq2"],
))
