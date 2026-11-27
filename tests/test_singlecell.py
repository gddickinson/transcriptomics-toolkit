"""Single-cell methods against synthetic ground truth: QC, doublets, HVGs, clustering, embeddings, markers,
annotation, diffusion pseudotime and pseudobulk."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from txkit import registry, synth_sc
from txkit.core_doublet import doublet_scores
from txkit.core_embed import knn_preservation, umap_lite
from txkit.core_sc import hvg, preprocess, rank_genes
from txkit.core_stats import auc, silhouette, spearman
from txkit.core_traj import diffusion_map, dpt, pick_root


def metrics(tool, data=None, params=None):
    return {m["label"]: m["value"] for m in registry.get(tool).execute(data, params).to_dict()["metrics"]}


def test_qc_finds_damaged_cells():
    m = metrics("sc_qc")
    assert m["Damaged cells caught"] >= 0.9 and m["Precision"] >= 0.9


def test_qc_wrong_prefix_finds_no_mito():
    assert metrics("sc_qc", None, {"mito_prefix": "mt-x"})["Mito genes found"] == 0


def test_doublet_scores_rank_doublets():
    d = synth_sc.make_cells(damaged_rate=0.0)
    r = doublet_scores(d["X"])
    assert auc(r["score"], d["truth"]["doublet"]) > 0.85
    with pytest.raises(ValueError):
        doublet_scores(d["X"][:10])


def test_hvg_recovers_markers():
    d = synth_sc.clean_cells()
    for flavor in ("vst", "dispersion"):
        sel = hvg(d["X"], 300, flavor)["selected"]
        mask = d["truth"]["marker_mask"]
        assert (sel & mask).sum() / mask.sum() > 0.8, flavor
    with pytest.raises(ValueError):
        hvg(d["X"], 10, "nope")


def test_clustering_ari():
    assert metrics("cluster")["ARI vs true types"] > 0.9


def test_umap_lite_preserves_structure():
    d = synth_sc.clean_cells()
    pcs = preprocess(d["X"], 500, 15)["pcs"]
    y = umap_lite(pcs)
    assert knn_preservation(pcs, y) > 0.2
    assert silhouette(y, d["truth"]["cell_type"]) > silhouette(pcs, d["truth"]["cell_type"])


def test_rank_genes_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    x = np.log1p(rng.poisson(2, (60, 5)).astype(float))
    groups = np.array(["a"] * 20 + ["b"] * 40)
    x[:20, 0] += 1
    r = rank_genes(x, groups, list("vwxyz"))[0]
    for j in range(5):
        assert r["auc"][j] == pytest.approx(roc_auc_score(groups == "a", x[:, j]), abs=1e-9)
    assert r["padj"][0] < 0.01


def test_markers_and_annotation():
    assert metrics("markers")["Top markers that are true markers"] >= 0.9
    assert metrics("annotate")["Accuracy vs truth"] >= 0.95
    assert metrics("annotate", None, {"level": "cell"})["Accuracy vs truth"] >= 0.8


def test_annotation_needs_sets():
    d = synth_sc.clean_cells()
    d["gene_sets"] = {}
    with pytest.raises(ValueError):
        registry.get("annotate").execute(d)


def test_pseudotime_order():
    d = synth_sc.make_trajectory()
    pcs = preprocess(d["X"], 300, 15)["pcs"]
    ev, psi = diffusion_map(pcs, 30)
    root = pick_root(psi, "auto", d["obs"]["root"].to_numpy() > 0)
    assert spearman(dpt(ev, psi, root), d["truth"]["time"]) > 0.95
    assert ev[0] <= 1 + 1e-9 and np.all(np.diff(ev) <= 1e-9)
    with pytest.raises(ValueError):
        pick_root(psi, "marked", None)
    m = metrics("pseudotime")
    assert m["Dynamic genes: recall"] > 0.9 and m["Dynamic genes: precision"] > 0.75


def test_pseudobulk_beats_cell_level():
    m = metrics("pseudobulk")
    assert m["Monocyte: pseudobulk precision"] > 0.85 and m["Monocyte: pseudobulk recall"] > 0.7
    assert m["Monocyte: cell-level precision"] < 0.5
    pb, cl = map(int, m["False positives, all types: pseudobulk / cell-level"].split(" / "))
    assert cl > 20 * max(pb, 1)


def test_pseudobulk_errors():
    d = synth_sc.make_conditions()
    with pytest.raises(ValueError):
        registry.get("pseudobulk").execute(d, {"sample_col": "nope"})
    d["obs"]["condition"] = ["control"] * len(d["obs"])
    res = registry.get("pseudobulk").execute(d).to_dict()  # one condition: every type is skipped, no crash
    assert any("skipped" in str(r) for b in res["blocks"] if b["type"] == "table" for r in b["rows"])


def test_too_few_cells():
    d = synth_sc.clean_cells()
    d["X"] = d["X"][:5]
    with pytest.raises(ValueError):
        registry.get("cluster").execute(d)
