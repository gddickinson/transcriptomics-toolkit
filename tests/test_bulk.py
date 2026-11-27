"""Bulk RNA-seq methods against synthetic ground truth: normalisation, NB GLM DE, shrinkage, ComBat, deconvolution."""
import numpy as np
import pytest

from txkit import core_norm as cn
from txkit import registry, synth
from txkit.core_batch import combat
from txkit.core_deconv import deconvolve, marker_genes
from txkit.core_nb import design_matrix, nb_de
from txkit.core_shrink import ash, normal_prior
from txkit.core_stats import bh, pca, precision_recall, silhouette


@pytest.fixture(scope="module")
def bulk():
    d = synth.make_bulk(seed=0)
    x, _, coef = design_matrix(d["meta"], "condition")
    return d, nb_de(d["counts"], x, coef)


def test_bh_matches_definition():
    p = np.array([0.01, 0.04, 0.03, 0.2, np.nan])
    q = bh(p)
    assert np.isnan(q[4])
    # sorted p 0.01, 0.03, 0.04, 0.2 with m = 4 -> 0.04, 0.0533, 0.0533, 0.2
    assert np.allclose(q[:4], [0.04, 0.05333333, 0.05333333, 0.2])


def test_size_factors_composition():
    d = synth.make_tpm_demo()
    truth = d["truth"]["size_factors"]
    mor = cn.size_factors(d["counts"], "median-of-ratios")
    lib = cn.size_factors(d["counts"], "library-size")
    assert np.max(np.abs(np.log(mor / truth))) < np.log(1.05)  # within 5 %
    assert np.max(np.abs(np.log(lib / truth))) > np.log(1.2)  # library size is biased by composition


def test_tpm_and_cpm():
    d = synth.make_tpm_demo()
    t = cn.tpm(d["counts"], d["gene_length"])
    assert np.allclose(t.sum(0), 1e6)
    assert np.allclose(cn.cpm(d["counts"]).sum(0), 1e6)
    from txkit.core_stats import spearman
    ab = d["truth"]["abundance"]
    assert spearman(t.mean(1), ab) > 0.95 > spearman(cn.cpm(d["counts"]).mean(1), ab)
    with pytest.raises(ValueError):
        cn.tpm(d["counts"], np.zeros(len(d["genes"])))


def test_de_accuracy(bulk):
    d, r = bulk
    pr = precision_recall((r["padj"] < 0.05).to_numpy(), d["truth"]["de"])
    assert pr["precision"] > 0.85 and pr["recall"] > 0.55
    # well-calibrated null: about 5 % of non-DE genes have p < 0.05
    null_p = r["pvalue"].to_numpy()[~d["truth"]["de"]]
    assert 0.03 < np.nanmean(null_p < 0.05) < 0.08
    # fold changes of strongly expressed DE genes are close to the truth
    m = d["truth"]["de"] & (r["baseMean"].to_numpy() > 100)
    assert np.median(np.abs(r["log2FC"].to_numpy()[m] - d["truth"]["lfc"][m])) < 0.2


def test_dispersion_shrinkage_helps(bulk):
    d, r = bulk
    tr = d["truth"]["dispersion"]
    gw = np.nanmedian(np.abs(np.log(r["disp_genewise"] / tr)))
    fin = np.nanmedian(np.abs(np.log(r["disp_final"] / tr)))
    assert fin < 0.6 * gw
    a0, a1 = r.attrs["trend"]
    assert 0.02 < a0 < 0.08 and 1.0 < a1 < 3.0  # truth: 0.04 + 1.5 / mean


def test_lrt_agrees_with_wald(bulk):
    d, r = bulk
    x, _, coef = design_matrix(d["meta"], "condition")
    lrt = nb_de(d["counts"], x, coef, test="lrt")
    a, b = r["padj"] < 0.05, lrt["padj"] < 0.05
    assert (a & b).sum() / (a | b).sum() > 0.9


def test_design_errors():
    d = synth.make_bulk(seed=1, n_per_group=2, n_genes=200)
    with pytest.raises(ValueError):
        design_matrix(d["meta"], "nope")
    meta = d["meta"].copy()
    meta["batch"] = meta["condition"]  # fully confounded
    with pytest.raises(ValueError):
        design_matrix(meta, "condition", covariates=["batch"])
    x, _, _ = design_matrix(d["meta"].iloc[[0, -1]], "condition")
    with pytest.raises(ValueError):  # no replicates: 2 samples, 2 coefficients
        nb_de(d["counts"][:, [0, -1]], x)


def test_tool_rejects_normalised_values():
    d = synth.make_bulk(seed=1, n_genes=200)
    d["counts"] = cn.cpm(d["counts"])
    with pytest.raises(ValueError):
        registry.get("de_nb").execute(d)


def test_lfc_shrinkage(bulk):
    d, r = bulk
    b, se, tl = r["log2FC"].to_numpy(), r["lfcSE"].to_numpy(), d["truth"]["lfc"]
    ok = np.isfinite(b)
    rm = lambda e: np.sqrt(np.mean((e[ok] - tl[ok]) ** 2))  # noqa: E731
    assert rm(ash(b, se)["mean"]) < 0.4 * rm(b)
    assert rm(normal_prior(b, se)["mean"]) < rm(b)
    # pure noise: almost everything shrinks to ~0 and nothing is confidently signed
    rng = np.random.default_rng(0)
    s = ash(rng.normal(0, 1, 500), np.ones(500))
    assert np.median(np.abs(s["mean"])) < 0.05 and np.min(s["lfsr"]) > 0.05


def test_combat_removes_batch():
    d = synth.make_bulk(seed=2, n_per_group=6, n_batches=2, batch_effect=1.0)
    keep = d["counts"].mean(1) >= 5
    y = cn.log_norm(d["counts"][keep])
    cond = (d["meta"]["condition"] == "treated").to_numpy(float)[:, None]
    adj, info = combat(y, d["meta"]["batch"], cond)

    def sil(m, lab):
        return silhouette(pca(m[cn.top_variable(m, 500)].T, 2)[0], lab)
    assert sil(y, d["meta"]["batch"]) > 0.5 and sil(adj, d["meta"]["batch"]) < 0.1
    assert sil(adj, d["meta"]["condition"]) > sil(y, d["meta"]["condition"]) + 0.2
    shift = d["truth"]["batch_shift"][keep, 1]
    est = (info["gamma_star"][1] - info["gamma_star"][0]) * info["sd_pooled"]
    assert np.corrcoef(shift, est)[0, 1] > 0.9
    adj_m, _ = combat(y, d["meta"]["batch"], cond, mean_only=True)
    assert np.all(np.isfinite(adj_m))
    with pytest.raises(ValueError):
        combat(y, ["b1"] * y.shape[1])
    with pytest.raises(ValueError):  # batch confounded with condition
        combat(y, d["meta"]["condition"], cond)


def test_deconvolution():
    d = synth.make_mixtures()
    s = d["signature"].to_numpy()
    p, _ = deconvolve(d["counts"], s, marker_genes(s, 50))
    assert np.sqrt(np.mean((p - d["truth"]["proportions"]) ** 2)) < 0.05
    assert np.allclose(p.sum(1), 1)
    with pytest.raises(ValueError):
        deconvolve(d["counts"][:10], s)


def test_bulk_qc_catches_planted_problems():
    res = registry.get("bulk_qc").execute().to_dict()
    m = {x["label"]: x["value"] for x in res["metrics"]}
    assert m["Problem samples caught"] == "2/2" and m["Flagged samples"] == 2
