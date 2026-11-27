"""Enrichment: hypergeometric ORA and pre-ranked GSEA against planted gene sets."""
import numpy as np
import pytest
from scipy.stats import fisher_exact

from txkit import registry
from txkit.core_enrich import gsea, ora, parse_gmt


def test_ora_matches_fisher():
    universe = [f"g{i}" for i in range(100)]
    sets = {"S": universe[:10]}
    hits = universe[:5] + universe[50:55]
    row = ora(hits, universe, sets, min_size=1)[0]
    table = [[5, 5], [5, 85]]
    assert row["overlap"] == 5 and abs(row["expected"] - 1.0) < 1e-9
    assert abs(row["pvalue"] - fisher_exact(table, alternative="greater")[1]) < 1e-12


def test_ora_demo_finds_planted_sets():
    m = {x["label"]: x["value"] for x in registry.get("ora").execute().to_dict()["metrics"]}
    assert m["Planted sets found"] == "4/4" and m["False positive sets"] == 0
    m = {x["label"]: x["value"] for x in registry.get("ora").execute(None, {"direction": "down"}).to_dict()["metrics"]}
    assert m["Planted sets found"] == "3/3"


def test_gsea_demo_and_null():
    m = {x["label"]: x["value"] for x in registry.get("gsea").execute().to_dict()["metrics"]}
    assert m["Planted sets found"] == "7/7" and m["False positive sets"] <= 2
    rng = np.random.default_rng(3)
    genes = [f"g{i}" for i in range(1000)]
    sets = {f"S{k}": list(rng.choice(genes, 40, replace=False)) for k in range(20)}
    rows, _ = gsea(genes, rng.normal(size=1000), sets, n_perm=500)
    assert sum(r["padj"] < 0.05 for r in rows) <= 1


def test_gsea_running_sum_peak():
    genes = [f"g{i}" for i in range(200)]
    scores = np.linspace(3, -3, 200)
    rows, curves = gsea(genes, scores, {"top": genes[:20], "bottom": genes[-20:]}, n_perm=200, min_size=5)
    by = {r["set"]: r for r in rows}
    assert by["top"]["ES"] > 0.8 and by["bottom"]["ES"] < -0.8
    assert curves["top"]["run"][-1] == pytest.approx(0, abs=1e-9)  # running sum returns to 0


def test_parse_gmt():
    sets = parse_gmt("A\tdesc\tg1\tg2\n# comment\nB\t\tg3\n\n")
    assert sets == {"A": ["g1", "g2"], "B": ["g3"]}


def test_needs_gene_sets():
    with pytest.raises(ValueError):
        registry.get("ora").execute({"genes": ["a"], "scores": np.ones(1), "gene_sets": {}})
