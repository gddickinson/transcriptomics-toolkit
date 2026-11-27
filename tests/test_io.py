"""Input loaders for bulk, single-cell/spatial and ranked-list files (generated on the fly)."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from txkit import io as tio
from txkit.cli import main


def _zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, s in files.items():
            z.writestr(n, s)
    return buf.getvalue()


def _bulk_csv(n_genes=50, length=True):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.poisson(50, (n_genes, 4)), columns=["ctrl_1", "ctrl_2", "trt_1", "trt_2"])
    df.insert(0, "gene", [f"G{i}" for i in range(n_genes)])
    if length:
        df["length"] = 1000
    return df.to_csv(index=False)


def test_bulk_csv_guesses_condition_and_length():
    d = tio.load("bulk", _bulk_csv().encode(), "counts.csv")
    assert d["counts"].shape == (50, 4) and d["samples"][0] == "ctrl_1"
    assert list(d["meta"]["condition"]) == ["ctrl", "ctrl", "trt", "trt"]
    assert np.all(d["gene_length"] == 1000)


def test_bulk_zip_with_metadata_gmt_signature():
    meta = "sample,condition,batch\nctrl_1,A,b1\nctrl_2,A,b2\ntrt_1,B,b1\ntrt_2,B,b2\n"
    sig = "gene,T cell,B cell\nG0,1,2\nG1,3,4\n"
    raw = _zip({"counts.csv": _bulk_csv(length=False), "samples.csv": meta, "sets.gmt": "S1\tx\tG0\tG1\n",
                "signature.csv": sig})
    d = tio.load("bulk", raw, "data.zip")
    assert list(d["meta"]["batch"]) == ["b1", "b2", "b1", "b2"]
    assert d["gene_sets"] == {"S1": ["G0", "G1"]} and list(d["signature"].columns) == ["T cell", "B cell"]
    bad = _zip({"counts.csv": _bulk_csv(), "samples.csv": "sample,condition\nctrl_1,A\n"})
    with pytest.raises(ValueError):
        tio.load("bulk", bad, "x.zip")


def test_bulk_rejects_negative():
    with pytest.raises(ValueError):
        tio.load("bulk", b"gene,a,b\nG1,-1,2\nG2,3,4\n", "c.csv")


def test_cells_csv_metadata_columns():
    txt = "cell,G1,G2,G3,x,y,obs_sample,cell_type\nc1,1,0,3,0,0,s1,T\nc2,0,2,1,1,0,s1,B\n"
    d = tio.load("cells", txt.encode(), "cells.csv")
    assert d["X"].shape == (2, 3) and d["genes"] == ["G1", "G2", "G3"]
    assert set(d["obs"].columns) == {"x", "y", "sample", "cell_type"}


def test_cells_zip():
    counts = "cell,G1,G2\nc1,1,2\nc2,3,4\n"
    raw = _zip({"counts.csv": counts, "cells.csv": "cell,condition\nc1,ctrl\nc2,stim\n",
                "markers.gmt": "T\t\tG1\n"})
    d = tio.load("cells", raw, "sc.zip")
    assert list(d["obs"]["condition"]) == ["ctrl", "stim"] and d["gene_sets"] == {"T": ["G1"]}


def test_ranked_zip_and_errors():
    table = "gene,stat,padj\nA,3,0.01\nB,-2,0.04\nC,0.1,0.9\n"
    d = tio.load("ranked", _zip({"de.csv": table, "s.gmt": "S\t\tA\tB\n"}), "r.zip")
    assert d["genes"] == ["A", "B", "C"] and d["score_name"] == "stat" and d["padj"][0] == 0.01
    with pytest.raises(ValueError):
        tio.load("ranked", table.encode(), "de.csv")  # no gene sets
    with pytest.raises(ValueError):
        tio.load("ranked", _zip({"de.csv": "gene,x\nA,1\n", "s.gmt": "S\t\tA\n"}), "r.zip")


def test_cli_runs_tool_on_file(tmp_path):
    from txkit import synth
    d = synth.make_bulk(n_genes=300, seed=4)
    df = pd.DataFrame(d["counts"], columns=d["samples"], index=pd.Index(d["genes"], name="gene"))
    meta = d["meta"].reset_index()
    f = tmp_path / "study.zip"
    f.write_bytes(_zip({"counts.csv": df.to_csv(), "samples.csv": meta.to_csv(index=False)}))
    assert main(["run", "de_nb", str(f), "-o", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "result.json").exists()
