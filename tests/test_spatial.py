"""Spatial statistics against synthetic tissue with known domains and spatially variable genes."""
import numpy as np

from txkit import registry, synth_spatial
from txkit.core_spatial import morans_i, raster, spatial_weights


def test_weights_row_normalised():
    yy, xx = np.mgrid[:10, :10]
    w = spatial_weights(np.column_stack([xx.ravel(), yy.ravel()]), 4)
    assert np.allclose(np.asarray(w.sum(1)).ravel(), 1)


def test_morans_i_gradient_vs_noise():
    yy, xx = np.mgrid[:20, :20]
    xy = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    w = spatial_weights(xy, 6)
    rng = np.random.default_rng(0)
    vals = np.column_stack([xx.ravel() + 0.1 * rng.normal(size=400), rng.normal(size=(400, 50))])
    r = morans_i(vals, w, 199)
    assert r["I"][0] > 0.8 and r["p_perm"][0] < 0.01
    assert abs(np.mean(r["I"][1:])) < 0.03
    assert np.mean(r["p_perm"][1:] < 0.05) < 0.15


def test_svg_demo_accuracy_and_normalisation_matters():
    m = {x["label"]: x["value"] for x in registry.get("svg_moran").execute().to_dict()["metrics"]}
    assert m["Precision"] > 0.85 and m["Recall"] > 0.75
    raw = {x["label"]: x["value"] for x in registry.get("svg_moran").execute(None, {"normalise": False}).to_dict()[
        "metrics"]}
    assert raw["Precision"] < 0.5  # depth gradient makes most genes look spatial


def test_domains_smoothing_helps():
    m = {x["label"]: x["value"] for x in registry.get("spatial_domains").execute().to_dict()["metrics"]}
    assert m["ARI, with neighbourhood smoothing"] > 0.75
    assert m["ARI, with neighbourhood smoothing"] > m["ARI, expression only"] + 0.05


def test_raster_grid_and_binned():
    d = synth_spatial.make_spatial(side=8, n_genes=60, n_markers=3, n_gradient=2)
    xy = d["obs"][["x", "y"]].to_numpy()
    assert raster(xy, np.arange(64.0)).shape == (8, 8)
    rng = np.random.default_rng(1)
    img = raster(rng.uniform(0, 1000, (300, 2)), rng.normal(size=300), max_side=32)
    assert max(img.shape) <= 32


def test_missing_coordinates():
    d = synth_spatial.make_spatial(side=8, n_genes=60, n_markers=3, n_gradient=2)
    d["obs"] = d["obs"].drop(columns=["x"])
    import pytest
    with pytest.raises(ValueError):
        registry.get("svg_moran").execute(d)
