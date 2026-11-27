"""Spatial transcriptomics: spatially variable genes (Moran's I) and spatial domains (smoothed clustering)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .. import synth_spatial, viz
from ..core_norm import sc_lognorm
from ..core_sc import preprocess
from ..core_spatial import morans_i, raster, spatial_domains, spatial_weights
from ..core_stats import ari, confusion, precision_recall
from ..registry import Param, Tool, register
from ..results import Result
from . import _common as cm

AREA = "Spatial"
SPATIAL_HELP = ("Spots (or cells) x genes raw counts with coordinates: a .csv with the spot ID first, numeric gene "
                "columns and columns named x and y; or a .zip with counts.csv + spots.csv (spot ID, x, y). "
                "Visium/Xenium exports must be converted to this table first.")


def _xy(d):
    obs = d["obs"]
    if not {"x", "y"} <= set(obs.columns):
        raise ValueError("spatial tools need x and y coordinate columns in the metadata")
    return obs[["x", "y"]].to_numpy(float)


def _demo():
    return synth_spatial.make_spatial()


def _svg_run(data, k, n_perm, normalise, fdr):
    d = cm.cells(data)
    xy = _xy(d)
    w = spatial_weights(xy, k)
    x = sc_lognorm(d["X"]) if normalise else np.asarray(d["X"], float)
    r = morans_i(x, w, n_perm)
    called = np.nan_to_num(r["padj"], nan=1) < fdr
    res = Result(title="Spatially variable genes (Moran's I)")
    res.metric("SVGs", int(called.sum()), help=f"Genes with permutation BH q < {fdr}.")
    res.metric("Genes tested", len(called))
    res.metric("Expected I (no pattern)", r["expected"], digits=2, help="E[I] = -1/(n-1), about 0.")
    t = cm.truth(d)
    if "svg" in t:
        pr = precision_recall(called, t["svg"])
        res.metric("Precision", pr["precision"], help="Called genes that truly have a spatial pattern.")
        res.metric("Recall", pr["recall"], help="Planted spatial genes (domain markers, gradients) that were found.")
        from ..core_stats import bh
        pn = precision_recall(np.nan_to_num(bh(r["p_norm"]), nan=1) < fdr, t["svg"])
        res.metric("Precision with normal-approx. p", pn["precision"], help="Same FDR but p-values from the normal "
                   "approximation: low-count genes are not normal, so it calls more false positives.")
    order = np.argsort(-np.nan_to_num(r["I"], nan=-9))
    for i in order[:3]:
        res.image(f"{d['genes'][i]} (I = {r['I'][i]:.2f})", viz.spot_map(raster(xy, x[:, i])),
                  "Expression across the tissue (log-normalised)." if normalise else "Raw counts.", cmap="viridis")
    null = order[len(order) // 2]
    res.image(f"{d['genes'][null]} (I = {r['I'][null]:.2f}, median gene)", viz.spot_map(raster(xy, x[:, null])),
              "A gene from the middle of the ranking, for contrast.", cmap="viridis")
    mean = np.log10(np.asarray(d["X"], float).mean(0) + 1e-3)
    lab = np.where(called, "SVG", "not significant")
    if "svg" in t:
        lab = np.where(t["svg"], np.where(called, "true SVG, found", "true SVG, missed"),
                       np.where(called, "false positive", "no pattern"))
    res.plot("Moran's I vs expression", viz.groups(mean, r["I"], lab), "log10 mean count", "Moran's I",
             caption="Low-count genes have noisy I; strongly patterned genes stand out at any level.")
    res.table("Genes ranked by Moran's I", ["gene", "I", "z (normal approx.)", "p (permutation)", "padj"] +
              (["true pattern"] if "svg_kind" in t else []),
              [[d["genes"][i], round(float(r["I"][i]), 4), round(float(r["z"][i]), 2), float(f"{r['p_perm'][i]:.3g}"),
                float(f"{r['padj'][i]:.3g}")] + ([t["svg_kind"][i]] if "svg_kind" in t else []) for i in order[:300]])
    res.note(f"The smallest attainable permutation p is 1/({n_perm}+1); with many genes, too few permutations means "
             "nothing passes FDR. Normalise first: tissue regions differ in sequencing depth.")
    return res


register(Tool(
    id="svg_moran", title="Spatially variable genes (Moran's I)", area=AREA, level="advanced",
    summary="Which genes have spatial patterns? Moran's I on a kNN spot graph with a permutation test.",
    help="""**What it does.** Scores each gene for spatial autocorrelation: do neighbouring spots have similar
expression?

**When to use it.** Spatial transcriptomics (Visium, Slide-seq, Xenium, MERFISH) to find genes that mark tissue
regions or gradients, before or alongside domain detection.

**How it works.** A weight matrix W links each spot to its k nearest spots (row-normalised). For gene values z
(centred), `I = (n / sum(W)) * sum_ij w_ij z_i z_j / sum_i z_i^2`. I ~ 0 for no pattern, positive when neighbours
are alike (up to ~1). Significance: shuffle the values over spots `n_perm` times (permutation test, one-sided);
the normal-approximation z-score is also shown. BH across genes.

**Pitfalls.** Without normalisation, depth differences across the tissue make almost every gene 'spatial'. Moran's I
finds broad patterns; tiny hotspots need local statistics (Getis-Ord, LISA). Highly expressed genes get more power.

**On the demo data.** 1024 spots on a 32 x 32 grid with 4 domains (curved layers and a nodule); 32 domain markers
and 10 gradient genes are spatially variable, 358 genes are not. Sequencing depth rises from left to right; turn off
normalisation to see the false positives that causes.""",
    input_kind="cells", run=_svg_run, demo=_demo, input_help=SPATIAL_HELP,
    params=[Param("k", "Neighbours k", "int", 6, "Spatial neighbours per spot (6 = the hexagonal Visium ring).",
                  2, 50, 1),
            Param("n_perm", "Permutations", "int", 499, "Random shuffles for the p-value; the minimum p is "
                  "1/(n_perm+1).", 49, 9999, 50),
            Param("normalise", "Normalise", "bool", True, "Library-size normalise + log1p before testing (strongly "
                  "recommended)."),
            Param("fdr", "FDR", "float", 0.05, "BH-adjusted p threshold.", 0.001, 0.5, 0.01)],
    references=["Moran P.A.P. (1950) Notes on continuous stochastic phenomena. Biometrika 37:17-23.",
                "Cliff A.D. & Ord J.K. (1981) Spatial Processes: Models and Applications. Pion, London.",
                "Svensson V., Teichmann S.A. & Stegle O. (2018) SpatialDE: identification of spatially variable "
                "genes. Nature Methods 15:343-346."],
    tags=["spatial", "Moran's I", "SVG", "autocorrelation", "Visium"],
))


def _align(pred, truth):
    """Relabel predicted domains to the best-matching true domain names (Hungarian matching on the overlap)."""
    rows, cols, m = confusion(truth, pred)
    r, c = linear_sum_assignment(-m)
    mp = {cols[j]: rows[i] for i, j in zip(r, c)}
    return np.array([mp.get(str(p), f"extra {p}") for p in pred])


def _dom_run(data, n_domains, alpha, n_iter, k, n_pcs):
    d = cm.cells(data)
    xy = _xy(d)
    w = spatial_weights(xy, k)
    pp = preprocess(d["X"], min(300, d["X"].shape[1]), n_pcs)
    raw = spatial_domains(pp["pcs"], w, n_domains, 0, 0)
    smooth = spatial_domains(pp["pcs"], w, n_domains, alpha, n_iter)
    t = cm.truth(d)
    res = Result(title="Spatial domains")
    res.metric("Domains", n_domains)
    if "domain" in t:
        res.metric("ARI, expression only", ari(raw, t["domain"]), help="Agreement with the true domains when spots are "
                   "clustered independently.")
        res.metric("ARI, with neighbourhood smoothing", ari(smooth, t["domain"]), help="After mixing each spot's "
                   "PCs with its neighbours'.")
        names = sorted(set(t["domain"]))
        raw_l, sm_l = _align(raw, t["domain"]), _align(smooth, t["domain"])
        extra = sorted({v for v in np.r_[raw_l, sm_l] if v not in names})
        order = names + extra
        res.image("True domains", viz.categorical_rgb(raster(xy, viz.label_codes(t["domain"], order)[0], fill=0)),
                  viz.legend_note(order))
    else:
        raw_l, sm_l = raw.astype(str), smooth.astype(str)
        order = sorted(set(raw_l) | set(sm_l))
    res.image("Clusters: expression only", viz.categorical_rgb(raster(xy, viz.label_codes(raw_l, order)[0], fill=0)),
              "K-means on each spot's own PCs: noisy, speckled boundaries.")
    res.image(f"Clusters: smoothed (alpha {alpha}, {n_iter} rounds)",
              viz.categorical_rgb(raster(xy, viz.label_codes(sm_l, order)[0], fill=0)),
              "K-means after neighbourhood smoothing: contiguous domains. " + viz.legend_note(order))
    if "domain" in t:
        rows, cols, m = confusion(t["domain"], sm_l)
        res.table("True domain x found domain (smoothed)", ["true"] + cols, [[r] + list(map(int, m[i]))
                                                                             for i, r in enumerate(rows)])
    res.table("Spot assignments (first 300)", ["spot", "x", "y", "domain (smoothed)", "domain (expression only)"],
              [[d["cells"][i], xy[i, 0], xy[i, 1], sm_l[i], raw_l[i]] for i in range(min(300, len(xy)))])
    res.note("Too much smoothing erases thin layers and small structures; compare a few alpha values.")
    return res


register(Tool(
    id="spatial_domains", title="Spatial domain detection", area=AREA, level="advanced",
    summary="Cluster spots into tissue domains using expression plus neighbourhood smoothing.",
    help="""**What it does.** Divides a tissue section into domains (layers, regions, tumour vs stroma) from spot
expression, encouraging neighbouring spots to share a domain.

**When to use it.** Spot-based spatial data where regions matter more than single cells; to annotate anatomy or
compare regions between samples.

**How it works.** 1. Normalise, HVGs, PCA (as for single cells). 2. Smooth: repeat `n_iter` times
`h = (1 - alpha) * h + alpha * mean(h of the k nearest spots)`. 3. K-means into `n_domains` clusters. The idea
(spatial smoothing of features before clustering) is shared by BayesSpace, SpaGCN and GraphST, which use richer
models; this is a transparent baseline. Both versions (alpha = 0 and the chosen alpha) are shown.

**Pitfalls.** The number of domains must be chosen. Heavy smoothing blurs boundaries and loses small structures.
Spots mix several cells, so domains reflect composition.

**On the demo data.** The 32 x 32 grid with 3 curved layers and a nodule; marker effects are weak (1.4-2.2 fold),
so expression-only clustering is speckled.""",
    input_kind="cells", run=_dom_run, demo=_demo, input_help=SPATIAL_HELP,
    params=[Param("n_domains", "Domains", "int", 4, "Number of domains (k-means clusters).", 2, 30, 1),
            Param("alpha", "Smoothing weight", "float", 0.5, "Share of each spot's features replaced by its "
                  "neighbours' mean in each round (0 = no smoothing).", 0, 1, 0.05),
            Param("n_iter", "Smoothing rounds", "int", 3, "Repeat the smoothing step; more rounds = wider "
                  "influence.", 0, 20, 1),
            Param("k", "Neighbours k", "int", 6, "Spatial neighbours per spot.", 2, 50, 1),
            Param("n_pcs", "PCs", "int", 15, "Principal components used as features.", 2, 100, 1)],
    references=["Zhao E. et al. (2021) Spatial transcriptomics at subspot resolution with BayesSpace. Nature "
                "Biotechnology 39:1375-1384.",
                "Hu J. et al. (2021) SpaGCN: integrating gene expression, spatial location and histology to identify "
                "spatial domains and spatially variable genes by graph convolutional network. Nature Methods "
                "18:1342-1351.",
                "MacQueen J. (1967) Some methods for classification and analysis of multivariate observations. "
                "Proc. 5th Berkeley Symposium 1:281-297."],
    tags=["spatial", "domains", "tissue regions", "clustering", "Visium"],
))
