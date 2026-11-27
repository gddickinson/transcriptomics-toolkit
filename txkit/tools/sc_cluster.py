"""Single-cell clustering, 2-D embeddings, marker genes and cell-type annotation."""
from __future__ import annotations

import hashlib

import numpy as np

from .. import synth_sc, viz
from ..core_embed import knn_preservation, tsne, umap_learn, umap_lite
from ..core_sc import cluster_graph, knn_graph, module_score, preprocess, rank_genes
from ..core_stats import ari, confusion, silhouette
from ..registry import Param, Tool, register
from ..results import Result
from . import _common as cm
from .sc_prep import AREA, CELLS_HELP

_CACHE: dict = {}


def pipeline(d: dict, n_hvg=500, n_pcs=15, k=15, resolution=0.6, snn=True) -> dict:
    """preprocess -> kNN graph -> Louvain, cached on the data and parameters (several tools share it)."""
    key = (hashlib.sha1(np.ascontiguousarray(d["X"]).tobytes()).hexdigest(), n_hvg, n_pcs, k, resolution, snn)
    if key not in _CACHE:
        pp = preprocess(d["X"], n_hvg, n_pcs)
        g = knn_graph(pp["pcs"], k, snn)
        pp["clusters"] = cluster_graph(g, resolution)
        if len(_CACHE) > 6:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = pp
    return _CACHE[key]


def _demo():
    return synth_sc.clean_cells()


def _cluster_params():
    return [Param("n_hvg", "HVGs", "int", 500, "Highly variable genes used for PCA.", 50, 10000, 50),
            Param("n_pcs", "PCs", "int", 15, "Principal components kept (look for the elbow in the variance plot).",
                  2, 100, 1),
            Param("k", "Neighbours k", "int", 15, "Neighbours per cell in the kNN graph. Larger = smoother, fewer "
                  "small clusters.", 3, 100, 1),
            Param("resolution", "Resolution", "float", 0.6, "Louvain resolution: higher gives more, smaller "
                  "clusters.", 0.05, 5, 0.05)]


def _cluster_run(data, n_hvg, n_pcs, k, resolution, snn):
    d = cm.cells(data)
    pp = pipeline(d, n_hvg, n_pcs, k, resolution, snn)
    lab = pp["clusters"].astype(str)
    res = Result(title="Graph clustering (Louvain)")
    res.metric("Clusters", len(set(lab)))
    res.metric("Cells", len(lab))
    t = cm.truth(d)
    if "cell_type" in t:
        res.metric("ARI vs true types", ari(lab, t["cell_type"]), help="Adjusted Rand index: 1 = clusters match the "
                                                                       "true cell types exactly, 0 = chance.")
    res.metric("Silhouette (PCs)", silhouette(pp["pcs"], lab), help="Separation of the clusters in PC space.")
    res.plot("Cells on PC1 / PC2, coloured by cluster", viz.groups(pp["pcs"][:, 0], pp["pcs"][:, 1], lab), "PC1",
             "PC2", caption="Clustering uses all PCs, so clusters that overlap here can be separate in later PCs.")
    vr = pp["var_ratio"] * 100
    res.plot("Variance explained (elbow plot)", [{"name": "PC", "x": list(range(1, len(vr) + 1)), "y": vr,
                                                  "kind": "bar"}], "principal component", "% variance",
             caption="Keep PCs up to where the curve flattens.")
    if "cell_type" in t:
        rows, cols, m = confusion(t["cell_type"], lab)
        cols_sorted = sorted(cols, key=int)
        m = m[:, [cols.index(c) for c in cols_sorted]]
        res.table("True type x cluster", ["true type"] + [f"cluster {c}" for c in cols_sorted],
                  [[r] + list(map(int, m[i])) for i, r in enumerate(rows)],
                  caption="A good clustering puts each type mostly in one cluster.")
    sizes = np.bincount(pp["clusters"])
    res.table("Cluster sizes", ["cluster", "cells"], [[i, int(s)] for i, s in enumerate(sizes)])
    res.note("Resolution has no 'right' value: compare a few and check that each cluster has distinct markers.")
    return res


register(Tool(
    id="cluster", title="PCA, kNN graph and Louvain clustering", area=AREA, level="routine",
    summary="Group cells by expression: PCA on HVGs, a shared-nearest-neighbour graph, Louvain communities.",
    help="""**What it does.** Assigns every cell to a cluster of transcriptionally similar cells (candidate cell types
or states).

**When to use it.** After QC and HVG selection; clusters are the basis for markers and annotation.

**How it works.** 1. Library-size normalisation + log1p, top HVGs, each gene scaled to mean 0 / SD 1, PCA.
2. **kNN graph**: each cell is linked to its k nearest cells in PC space; with **SNN** weighting each link is weighted
by the Jaccard overlap of the two cells' neighbourhoods, which down-weights chance links. 3. **Louvain**
community detection maximises modularity (more edges inside communities than expected at random); the resolution
parameter scales the expected-edge term. Leiden (Traag et al. 2019) refines Louvain to guarantee connected
communities; it is not included here (use `leidenalg` with scanpy).

**Pitfalls.** Results depend on HVGs, PCs, k and resolution; the clustering is a model, not ground truth.
Over-clustering splits types by cell cycle or depth. Remove doublets first.

**On the demo data.** 1200 clean cells of 6 types (T and NK cells share some markers). ARI compares clusters with the
true types.""",
    input_kind="cells", run=_cluster_run, demo=_demo, input_help=CELLS_HELP,
    params=_cluster_params() + [Param("snn", "SNN weights", "bool", True, "Weight edges by shared-neighbour "
                                      "overlap (Seurat style). Off = plain kNN graph.")],
    references=["Blondel V.D., Guillaume J.-L., Lambiotte R. & Lefebvre E. (2008) Fast unfolding of communities in "
                "large networks. J. Stat. Mech. P10008.",
                "Levine J.H. et al. (2015) Data-driven phenotypic dissection of AML reveals progenitor-like cells "
                "that correlate with prognosis. Cell 162:184-197.",
                "Traag V.A., Waltman L. & van Eck N.J. (2019) From Louvain to Leiden: guaranteeing well-connected "
                "communities. Scientific Reports 9:5233."],
    tags=["clustering", "Louvain", "Leiden", "kNN", "SNN", "PCA"],
))


def _embed_run(data, method, k, min_dist, perplexity, color_by, n_pcs):
    d = cm.cells(data)
    pp = pipeline(d, 500, n_pcs)
    x = pp["pcs"]
    if method == "UMAP (lite)":
        y = umap_lite(x, k, min_dist)
    elif method == "umap-learn":
        y = umap_learn(x, k, min_dist)
    elif method == "t-SNE":
        y = tsne(x, perplexity)
    else:
        y = x[:, :2]
    t = cm.truth(d)
    obs = d["obs"]
    if color_by in obs.columns:
        lab, src = obs[color_by].astype(str).to_numpy(), color_by
    elif color_by == "cell_type" and "cell_type" in t:
        lab, src = np.asarray(t["cell_type"]), "true cell type"
    else:
        lab, src = pp["clusters"].astype(str), "Louvain cluster"
    res = Result(title=f"Embedding: {method}")
    res.metric("kNN preserved", knn_preservation(x, y, 15), help="Average fraction of each cell's 15 nearest "
               "neighbours in PC space that are still among its 15 nearest in 2-D (1 = local structure kept).")
    res.metric(f"Silhouette by {src} (2-D)", silhouette(y, lab), help="How separated the groups look in the plot.")
    if "cell_type" in t:
        res.metric("Silhouette by true type (PCs)", silhouette(x, t["cell_type"]), help="The same in the full PC "
                   "space: embeddings exaggerate separation, which is why they look cleaner.")
    res.plot(f"{method} coloured by {src}", viz.groups(y[:, 0], y[:, 1], lab), f"{method} 1", f"{method} 2",
             caption="Distances between far-apart clusters and cluster sizes are not meaningful in t-SNE/UMAP.")
    res.table("Coordinates (first 300 cells)", ["cell", "dim1", "dim2", src],
              [[d["cells"][i], round(float(y[i, 0]), 3), round(float(y[i, 1]), 3), lab[i]] for i in range(min(300,
                                                                                                         len(y)))])
    return res


register(Tool(
    id="embed", title="2-D embedding: UMAP and t-SNE", area=AREA, level="routine",
    summary="Draw cells in 2-D so similar cells sit together (UMAP re-implementation, t-SNE, or PCA).",
    help="""**What it does.** Places every cell on a 2-D map that keeps neighbouring cells close, for looking at
clusters, markers and metadata.

**When to use it.** Visualisation only: compute clusters, pseudotime and statistics on the PCs, not on the 2-D map.

**How it works.**
- **t-SNE** (scikit-learn): matches neighbour probabilities (Gaussian, set by perplexity ~ effective neighbours) in the
  data with Student-t similarities in 2-D.
- **UMAP (lite)**: a compact re-implementation of UMAP for teaching: a fuzzy kNN graph (each cell's bandwidth set so
  its neighbour weights sum to log2 k), symmetrised, then a 2-D layout by stochastic gradient descent with attraction
  along edges and repulsion from random cells; `min_dist` sets how tightly points pack. Simplified versus `umap-learn`
  (exact kNN, PCA initialisation, fixed negative sampling). `umap-learn` is used if you choose it and it is installed.

**Pitfalls.** Cluster sizes, gaps between clusters and global positions are not interpretable. Different seeds or
parameters give different-looking maps. Never call clusters from the embedding alone.

**On the demo data.** The clean 6-type dataset; the kNN-preservation score measures how much local structure the
map keeps.""",
    input_kind="cells", run=_embed_run, demo=_demo, input_help=CELLS_HELP,
    params=[Param("method", "Method", "choice", "UMAP (lite)", "UMAP (lite): built-in re-implementation. t-SNE: "
                  "scikit-learn. umap-learn: needs the optional package. PCA: first two PCs.",
                  choices=["UMAP (lite)", "t-SNE", "umap-learn", "PCA"]),
            Param("k", "Neighbours (UMAP)", "int", 15, "UMAP n_neighbors: larger keeps more global structure.",
                  3, 200, 1),
            Param("min_dist", "min_dist (UMAP)", "float", 0.3, "How tightly UMAP packs points (0 = clumpy, 1 = "
                  "spread).", 0.0, 1.0, 0.05),
            Param("perplexity", "Perplexity (t-SNE)", "float", 30.0, "Roughly the number of neighbours each point "
                  "attends to.", 2, 200, 1),
            Param("color_by", "Colour by", "str", "cell_type", "Cell-metadata column for colours (falls back to "
                  "Louvain clusters)."),
            Param("n_pcs", "PCs", "int", 15, "Principal components used as input.", 2, 100, 1)],
    references=["McInnes L., Healy J. & Melville J. (2018) UMAP: Uniform Manifold Approximation and Projection for "
                "dimension reduction. arXiv:1802.03426.",
                "van der Maaten L. & Hinton G. (2008) Visualizing data using t-SNE. JMLR 9:2579-2605.",
                "Kobak D. & Berens P. (2019) The art of using t-SNE for single-cell transcriptomics. Nature "
                "Communications 10:5416."],
    tags=["UMAP", "t-SNE", "visualisation", "embedding"],
))


def _markers_run(data, groupby, n_top, min_auc):
    d = cm.cells(data)
    pp = pipeline(d)
    if groupby and groupby in d["obs"].columns:
        groups, src = d["obs"][groupby].astype(str).to_numpy(), groupby
    else:
        groups, src = pp["clusters"].astype(str), "Louvain cluster"
    rg = rank_genes(pp["lognorm"], groups, d["genes"])
    res = Result(title=f"Marker genes per {src} (Wilcoxon / AUC)")
    res.metric("Groups", len(rg))
    t = cm.truth(d)
    rows, top_idx = [], []
    for r in rg:
        o = np.argsort(-r["auc"])
        o = [i for i in o if r["auc"][i] >= min_auc][:n_top]
        top_idx.append(o)
        rows += [[r["group"], d["genes"][i], round(float(r["auc"][i]), 3), round(float(r["logfc"][i]), 3),
                  round(float(r["pct_in"][i]), 3), round(float(r["pct_out"][i]), 3), float(f"{r['padj'][i]:.3g}")]
                 for i in o]
    if "markers" in t and "cell_type" in t:
        hits, tot = 0, 0
        for r, o in zip(rg, top_idx):
            m = groups == r["group"]
            vals, cnt = np.unique(np.asarray(t["cell_type"])[m], return_counts=True)
            true_mk = set(t["markers"][vals[np.argmax(cnt)]])
            hits += sum(d["genes"][i] in true_mk for i in o)
            tot += len(o)
        res.metric("Top markers that are true markers", hits / max(tot, 1), help="Each group is matched to its "
                   "majority true type; fraction of listed markers that were planted for that type.")
    show = [i for o in top_idx for i in o[:4]]
    uniq = list(dict.fromkeys(show))
    names = [r["group"] for r in rg]
    mat = np.array([[pp["lognorm"][groups == gname][:, i].mean() for i in uniq] for gname in names])
    z = (mat - mat.mean(0)) / np.where(mat.std(0) > 0, mat.std(0), 1)
    res.image("Mean expression of top markers", viz.heat(z, cell=(max(8, 240 // len(z)), max(6, 480 // z.shape[1]))),
              f"Rows: {src} ({', '.join(names)}); columns: top 4 "
              "markers of each group in the same order (z-scored across groups). A clean diagonal = specific "
              "markers.", cmap="viridis")
    best = [rg[i]["auc"][top_idx[i][0]] if top_idx[i] else np.nan for i in range(len(rg))]
    res.plot("Best marker AUC per group", [{"name": "AUC", "x": list(range(1, len(rg) + 1)), "y": best,
                                            "kind": "bar"}], f"{src} (order as in the heatmap)", "AUC",
             caption="AUC = probability a cell of the group expresses the gene more than a cell outside it.")
    res.table("Markers", ["group", "gene", "AUC", "log fold change", "frac in group", "frac outside", "padj"], rows)
    res.note("p-values from cell-level tests are tiny for almost any gene because cells are not independent "
             "replicates; rank by AUC or effect size. For condition comparisons use pseudobulk.")
    return res


register(Tool(
    id="markers", title="Marker genes (Wilcoxon rank-sum, AUC)", area=AREA, level="routine",
    summary="Genes that distinguish each cluster from all other cells, ranked by AUC with Wilcoxon tests.",
    help="""**What it does.** For every cluster, finds genes expressed more highly in it than in the rest of the cells.

**When to use it.** After clustering, to interpret clusters (which cell type?) and choose genes for validation.

**How it works.** For each gene and group: Wilcoxon rank-sum (Mann-Whitney U) test of log-normalised expression,
group vs rest, normal approximation with tie correction; **AUC = U / (n_in x n_out)** is the probability that a
random cell in the group expresses the gene more than a random cell outside (0.5 = no difference, 1 = perfect
marker). Also reported: log fold change (difference of mean log1p values) and the fraction of cells expressing.

**Pitfalls.** Clusters were defined from the same data, so the p-values are circular and over-confident ('double
dipping'): use them only for ranking. Markers vs 'rest' depend on what else is in the dataset.

**On the demo data.** Louvain clusters of the clean 6-type data; each type has 20 planted marker genes.""",
    input_kind="cells", run=_markers_run, demo=_demo, input_help=CELLS_HELP,
    params=[Param("groupby", "Group by", "str", "", "Cell-metadata column with groups. Empty = Louvain clusters "
                  "computed with default settings."),
            Param("n_top", "Markers per group", "int", 10, "How many top genes to list per group.", 1, 200, 1),
            Param("min_auc", "Min AUC", "float", 0.6, "Only list genes with at least this AUC.", 0.5, 1.0, 0.05)],
    references=["Mann H.B. & Whitney D.R. (1947) On a test of whether one of two random variables is stochastically "
                "larger than the other. Ann. Math. Stat. 18:50-60.",
                "Soneson C. & Robinson M.D. (2018) Bias, robustness and scalability in single-cell differential "
                "expression analysis. Nature Methods 15:255-261."],
    tags=["marker genes", "Wilcoxon", "AUC", "FindMarkers", "rank_genes_groups"],
))


def _annot_run(data, level, min_score):
    d = cm.cells(data)
    sets = d.get("gene_sets") or {}
    if not sets:
        raise ValueError("annotation needs marker gene sets: add a .gmt (one line per cell type) to the .zip")
    pp = pipeline(d)
    names = list(sets)
    scores = np.column_stack([module_score(pp["lognorm"], d["genes"], sets[n])[0] for n in names])
    if level == "cluster":
        cl = pp["clusters"]
        cmean = np.stack([np.nanmean(scores[cl == c], 0) for c in range(cl.max() + 1)])
        best = np.nanargmax(cmean, 1)
        assigned = np.array([names[best[c]] if cmean[c, best[c]] >= min_score else "unassigned" for c in cl])
        mat, rlab = cmean, [f"cluster {c}" for c in range(len(cmean))]
    else:
        best = np.nanargmax(scores, 1)
        top = scores[np.arange(len(scores)), best]
        assigned = np.where(top >= min_score, np.array(names)[best], "unassigned")
        mat, rlab = None, None
    res = Result(title=f"Cell-type annotation (marker-set scores, per {level})")
    res.metric("Cell types scored", len(names))
    res.metric("Unassigned", int((assigned == "unassigned").sum()), help=f"Best score below {min_score}.")
    t = cm.truth(d)
    if "cell_type" in t:
        res.metric("Accuracy vs truth", float(np.mean(assigned == np.asarray(t["cell_type"]))),
                   help="Fraction of cells given their true type.")
        rows, cols, m = confusion(t["cell_type"], assigned)
        res.table("True type x assigned type", ["true type"] + cols, [[r] + list(map(int, m[i]))
                                                                      for i, r in enumerate(rows)])
    if mat is not None:
        res.image("Mean marker-set score per cluster", viz.heat(mat, 360), f"Rows: {', '.join(rlab)}. Columns: "
                  f"{', '.join(names)}. Bright = high score.", cmap="magma")
    res.plot("Cells on PC1 / PC2 by assigned type", viz.groups(pp["pcs"][:, 0], pp["pcs"][:, 1], assigned),
             "PC1", "PC2")
    res.table("Assignments (first 300 cells)", ["cell", "assigned"] + names,
              [[d["cells"][i], assigned[i]] + [round(float(v), 3) for v in scores[i]] for i in range(min(300,
                                                                                                    len(assigned)))])
    res.note("Always check annotations against known biology and the marker table; a cell type absent from your "
             "marker list will be forced onto the closest type unless its score is low.")
    return res


register(Tool(
    id="annotate", title="Cell-type annotation by marker-set scoring", area=AREA, level="routine",
    summary="Score each cell (or cluster) for lists of known marker genes and assign the best-matching type.",
    help="""**What it does.** Names clusters or cells using marker gene lists you supply (one list per cell type).

**When to use it.** After clustering, when known markers exist (blood, brain, tumour microenvironment...). Faster and
more transparent than reference mapping; less precise for closely related subtypes.

**How it works.** Module score (Seurat AddModuleScore): for each cell, the mean log-normalised expression of the set's
genes minus the mean of control genes drawn from the same expression bins (so highly expressed sets do not win by
default). At cluster level, scores are averaged per cluster and each cluster gets the best-scoring type; at cell
level each cell does. Scores below `min_score` give 'unassigned'.

**Pitfalls.** Marker lists from the literature are partial and tissue-specific. Cluster-level annotation hides mixed
clusters; cell-level annotation is noisier. Related types (T vs NK) share markers.

**On the demo data.** Clean 6-type data; the marker GMT holds 10 of each type's 20 true markers.""",
    input_kind="cells", run=_annot_run, demo=_demo,
    input_help="A .zip with counts.csv (cells x genes) and a .gmt file: one line per cell type, tab separated "
               "(type name, description, marker genes...).",
    params=[Param("level", "Assign per", "choice", "cluster", "cluster: label whole Louvain clusters (robust). cell: "
                  "label each cell (finer, noisier).", choices=["cluster", "cell"]),
            Param("min_score", "Min score", "float", 0.1, "Cells or clusters whose best module score is below this "
                  "stay unassigned.", -1, 5, 0.05)],
    references=["Tirosh I. et al. (2016) Dissecting the multicellular ecosystem of metastatic melanoma by single-cell "
                "RNA-seq. Science 352:189-196.",
                "Pasquini G., Rojo Arias J.E., Schaefer P. & Busskamp V. (2021) Automated methods for cell type "
                "annotation on scRNA-seq data. Computational and Structural Biotechnology J. 19:961-969."],
    tags=["annotation", "module score", "AddModuleScore", "marker genes", "GMT"],
))
