"""Gene-set enrichment: over-representation (hypergeometric) and pre-ranked GSEA, scored against planted sets."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .. import synth
from ..core_enrich import gsea, ora
from ..registry import Param, Tool, register
from ..results import Result
from . import _common as cm

AREA = "Gene-set enrichment"
RANKED_HELP = ("A .zip containing (1) a gene table .csv with a `gene` column (or genes in the first column), a "
               "score column named stat, score, t, log2FC or logFC, and optionally `padj`; and (2) a .gmt gene-set "
               "file (name, description, genes; tab separated). E.g. the table exported by the DE tool. Gene "
               "databases (MSigDB, GO) are not bundled: download a GMT yourself.")


@lru_cache(maxsize=1)
def _ranked_demo_cached():
    from .bulk_de import run_de
    d = synth.make_bulk(seed=0, n_per_group=4)
    r, _ = run_de(d)
    return {"genes": list(r.index), "scores": r["stat"].to_numpy(), "padj": r["padj"].to_numpy(),
            "lfc": r["log2FC"].to_numpy(), "score_name": "stat", "gene_sets": d["gene_sets"],
            "truth": {"set_kind": d["truth"]["set_kind"]}}


def _demo():
    d = _ranked_demo_cached()
    return {**d, "scores": d["scores"].copy()}


def _check(data):
    if not isinstance(data, dict) or "genes" not in data or not data.get("gene_sets"):
        raise ValueError("expected a ranked gene table plus gene sets (see the input help)")
    return data


def _truth_metrics(res, rows, data, fdr, wanted, correct):
    """Score significant sets against planted ones. wanted: planted kinds that count; correct(row, kind): call right."""
    kinds = cm.truth(data).get("set_kind")
    if not kinds:
        return
    called = [r for r in rows if r["padj"] < fdr]
    tp = sum(1 for r in called if kinds.get(r["set"]) in wanted and correct(r, kinds[r["set"]]))
    n_true = sum(1 for r in rows if kinds.get(r["set"]) in wanted)
    res.metric("Planted sets found", f"{tp}/{n_true}", help="Sets built from DE genes in the demo data.")
    res.metric("False positive sets", len(called) - tp, help="Significant sets that were not planted (or have the "
                                                             "wrong direction).")


def _ora_run(data, direction, fdr_genes, top_n, fdr, min_size, max_size):
    d = _check(data)
    genes = np.asarray(d["genes"]).astype(str)
    score = np.asarray(d["scores"], float)
    padj = d.get("padj")
    sign = np.sign(score)
    if padj is not None:
        sig = np.nan_to_num(np.asarray(padj, float), nan=1.0) < fdr_genes
    else:
        sig = np.zeros(len(genes), bool)
        sig[np.argsort(-np.abs(np.nan_to_num(score)))[:top_n]] = True
    if direction == "up":
        sig &= sign > 0
    elif direction == "down":
        sig &= sign < 0
    universe = genes[np.isfinite(score)]
    rows = ora(genes[sig], universe, d["gene_sets"], min_size, max_size)
    res = Result(title=f"Over-representation ({direction} genes)")
    res.metric("Hit genes", int(sig.sum()), help="Genes in the 'interesting' list (significant, chosen direction).")
    res.metric("Universe", len(universe), help="All genes that could have been hits: the tested genes. Using the whole "
                                               "genome instead inflates significance.")
    res.metric("Sets tested", len(rows))
    res.metric("Significant sets", sum(r["padj"] < fdr for r in rows), help=f"BH-adjusted p < {fdr}.")
    _truth_metrics(res, rows, d, fdr, {"up", "down"} if direction == "both" else {direction},
                   lambda r, k: True)
    top = rows[:15]
    res.plot("Top sets", [{"name": "-log10 adjusted p", "x": list(range(1, len(top) + 1)),
                           "y": [-np.log10(max(r["padj"], 1e-300)) for r in top], "kind": "bar"},
                          {"name": f"FDR {fdr}", "x": [0.5, len(top) + 0.5], "y": [-np.log10(fdr)] * 2,
                           "kind": "line", "color": "#ffb03d", "dash": True}],
             "rank (see table)", "-log10 adjusted p")
    res.table("Gene sets", ["set", "size", "overlap", "expected", "fold enrichment", "pvalue", "padj", "hit genes"],
              [[r["set"], r["size"], r["overlap"], round(r["expected"], 2), round(r["fold"], 2) if np.isfinite(
                  r["fold"]) else None, float(f"{r['pvalue']:.3g}"), float(f"{r['padj']:.3g}"), r["genes"]]
               for r in rows])
    res.note("ORA ignores how strongly each gene changed and depends on the cut-off; GSEA uses the whole ranking.")
    return res


register(Tool(
    id="ora", title="Over-representation analysis (hypergeometric)", area=AREA, level="routine",
    summary="Are pathway genes over-represented among your significant genes? Fisher/hypergeometric test + BH.",
    help="""**What it does.** For each gene set, compares how many of its genes are in your hit list (e.g. significant
up-regulated genes) with how many you would expect by chance.

**When to use it.** You have a clear list of DE genes and want to know which pathways they belong to.

**How it works.** With N universe genes, K in the set, n hits and k hits in the set:
`p = P(X >= k)`, X ~ Hypergeometric(N, K, n) (one-sided Fisher's exact test). Expected overlap = K n / N;
fold enrichment = k / expected. Benjamini-Hochberg across sets.

**Pitfalls.** The universe must be the genes that were tested (expressed genes), not the whole genome. Results
depend on the cut-off. Large, overlapping sets (GO) produce many redundant hits. Test up and down genes separately.

**On the demo data.** DE results from the bulk demo and 30 synthetic pathways: 4 built from up genes, 3 from down
genes, 23 random.""",
    input_kind="ranked", run=_ora_run, demo=_demo, input_help=RANKED_HELP,
    params=[Param("direction", "Genes", "choice", "up", "Which hits: up-regulated, down-regulated or both "
                  "(sign of the score).", choices=["up", "down", "both"]),
            Param("fdr_genes", "Gene FDR cut-off", "float", 0.05, "A gene is a hit if its padj is below this.",
                  0.001, 0.5, 0.01),
            Param("top_n", "Top N (no padj)", "int", 200, "Used only when the table has no padj column: the N genes "
                  "with the largest |score| are hits.", 10, 5000, 10),
            Param("fdr", "Set FDR", "float", 0.05, "Gene sets with BH-adjusted p below this are significant.",
                  0.001, 0.5, 0.01),
            Param("min_size", "Min set size", "int", 5, "Ignore sets with fewer genes in the universe.", 1, 500, 1),
            Param("max_size", "Max set size", "int", 500, "Ignore very large, unspecific sets.", 10, 5000, 10)],
    references=["Rivals I., Personnaz L., Taing L. & Potier M.-C. (2007) Enrichment or depletion of a GO category "
                "within a class of genes: which test? Bioinformatics 23:401-407.",
                "Huang D.W., Sherman B.T. & Lempicki R.A. (2009) Bioinformatics enrichment tools: paths toward the "
                "comprehensive functional analysis of large gene lists. Nucleic Acids Res. 37:1-13."],
    tags=["pathway", "GO", "Fisher", "hypergeometric", "GMT"],
))


def _gsea_run(data, n_perm, weight, fdr, min_size, max_size):
    d = _check(data)
    rows, curves = gsea(d["genes"], d["scores"], d["gene_sets"], n_perm, weight, min_size, max_size)
    res = Result(title="Pre-ranked GSEA")
    res.metric("Sets tested", len(rows))
    res.metric("Significant up", sum(r["padj"] < fdr and r["NES"] > 0 for r in rows),
               help=f"Positive NES (genes at the top of the ranking), BH-adjusted p < {fdr}.")
    res.metric("Significant down", sum(r["padj"] < fdr and r["NES"] < 0 for r in rows))
    res.metric("Smallest possible p", 1 / (n_perm + 1), help="With n permutations a p-value cannot be below "
                                                             "1/(n+1): use more permutations for many sets.")
    _truth_metrics(res, rows, d, fdr, {"up", "down"}, lambda r, k: (r["NES"] > 0) == (k == "up"))
    n = int(np.isfinite(np.asarray(d["scores"], float)).sum())
    series = []
    for sgn, col in ((1, "#ff7ad9"), (-1, "#3dffd2")):
        best = next((r for r in rows if np.sign(r["NES"]) == sgn), None)
        if best:
            c = curves[best["set"]]
            step = max(1, n // 600)
            x = np.arange(0, n, step)
            series.append({"name": f"{best['set']} (NES {best['NES']:.2f})", "x": x + 1, "y": c["run"][x],
                           "kind": "line", "color": col})
            series.append({"name": f"{best['set']} members", "x": c["hits"] + 1,
                           "y": np.full(len(c["hits"]), -0.05 if sgn > 0 else -0.1), "kind": "scatter",
                           "color": col})
    res.plot("Running enrichment score", series, "gene rank (1 = highest score)", "running sum",
             caption="The curve rises at each set member and falls slowly otherwise; ES is its largest deviation. "
                     "Dots: where the members sit in the ranking.")
    top = rows[:20]
    res.plot("NES of top sets", [{"name": "NES", "x": list(range(1, len(top) + 1)), "y": [r["NES"] for r in top],
                                  "kind": "bar"}], "rank (see table)", "normalised enrichment score")
    res.table("Gene sets", ["set", "size", "ES", "NES", "pvalue", "padj", "leading edge", "leading-edge genes"],
              [[r["set"], r["size"], round(r["ES"], 3), round(r["NES"], 3), float(f"{r['pvalue']:.3g}"),
                float(f"{r['padj']:.3g}"), r["leading_edge"], r["genes"]] for r in rows])
    kinds = cm.truth(d).get("set_kind", {})
    extra = [r["set"] for r in rows if r["padj"] < fdr and kinds and kinds.get(r["set"]) == "none"]
    if extra:
        res.note(f"Not planted but significant: {', '.join(extra)}. Random sets of 25-80 genes drawn from a list "
                 "with 10 % DE genes sometimes hold more DE genes than average; GSEA reports that honestly.")
    res.note("Rank by the Wald statistic or a shrunken fold change, not by raw fold change (noisy at low counts).")
    return res


register(Tool(
    id="gsea", title="Gene-set enrichment analysis (pre-ranked GSEA)", area=AREA, level="routine",
    summary="Running-sum enrichment of gene sets along a ranked gene list, with permutation p-values.",
    help="""**What it does.** Asks whether the genes of a set tend to sit at the top (or bottom) of your ranked list,
without choosing a significance cut-off.

**When to use it.** After DE, with a score for every gene (Wald statistic, signed -log10 p, shrunken fold change).
It finds coordinated modest shifts that ORA misses.

**How it works.** Walk down the list: at a set member add |score|^p / (sum of |score|^p over members); at a
non-member subtract 1/(N - members). The enrichment score ES is the maximum deviation from 0. Significance:
compare with ES of random gene sets of the same size (`n_perm`); NES = ES / mean |null ES| of the same sign;
FDR by Benjamini-Hochberg on the permutation p-values. The **leading edge** is the set's genes before the peak.

**Pitfalls.** Gene-set permutation ignores gene-gene correlation, so p-values are optimistic for sets of co-regulated
genes (sample permutation needs >= 7 samples per group). Duplicate gene IDs and missing scores should be removed.
This tool reports BH on permutation p, not the GSEA program's NES-based FDR.

**On the demo data.** The bulk demo's Wald statistics; 4 sets planted from up genes, 3 from down genes.""",
    input_kind="ranked", run=_gsea_run, demo=_demo, input_help=RANKED_HELP,
    params=[Param("n_perm", "Permutations", "int", 1000, "Random gene sets per set size for the null distribution. "
                  "More = smaller attainable p-values, slower.", 100, 10000, 100),
            Param("weight", "Weight p", "float", 1.0, "Exponent on |score| for set members (0 = classic "
                  "Kolmogorov-Smirnov, 1 = GSEA default).", 0, 2, 0.5),
            Param("fdr", "FDR", "float", 0.05, "Sets with BH-adjusted p below this are significant.", 0.001, 0.5,
                  0.01),
            Param("min_size", "Min set size", "int", 10, "Ignore smaller sets (after matching to ranked genes).",
                  2, 500, 1),
            Param("max_size", "Max set size", "int", 500, "Ignore larger sets.", 10, 5000, 10)],
    references=["Subramanian A. et al. (2005) Gene set enrichment analysis: a knowledge-based approach for "
                "interpreting genome-wide expression profiles. PNAS 102:15545-15550.",
                "Mootha V.K. et al. (2003) PGC-1alpha-responsive genes involved in oxidative phosphorylation are "
                "coordinately downregulated in human diabetes. Nature Genetics 34:267-273."],
    tags=["GSEA", "pathway", "ranked list", "NES", "leading edge"],
))
