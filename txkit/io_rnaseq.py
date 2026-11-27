"""Loaders for RNA-seq inputs (registered as input kinds in io.py).

bulk   genes x samples count matrix. A .csv/.tsv whose first column is the gene ID and whose other numeric columns
       are samples (an optional `length` / `gene_length` column gives gene lengths in bp for TPM), or a .zip holding
       that file (name containing "count") plus optional `samples.csv` (first column = sample name, then columns such
       as `condition`, `batch`), any `.gmt` gene-set file and `signature.csv` (genes x cell types, for deconvolution).
       Without sample metadata, `condition` is guessed from sample names by dropping a trailing _1 / -2 / rep3.
cells  cells x genes count matrix (single-cell or spatial spots). A .csv/.tsv whose first column is the cell ID and
       whose numeric columns are genes; non-numeric columns, columns named x / y, and columns starting with `obs_`
       become cell metadata. Or a .zip with that file plus `cells.csv` (first column = cell ID; e.g. `sample`,
       `condition`, `cell_type`, `x`, `y`, `root`) and an optional `.gmt` of marker gene sets.
ranked a gene table for enrichment: .zip with a .csv (column `gene` or the first column, a score column named
       `stat`, `score`, `t`, `log2FC` or `logFC`, optional `padj`) and a `.gmt` gene-set file.
GMT format: one set per line, tab separated: set name, description, gene, gene, ...
"""
from __future__ import annotations

import io as _io
import re
import zipfile

import numpy as np
import pandas as pd

from .core_enrich import parse_gmt

SCORE_COLS = ["stat", "score", "t", "log2FC", "logFC", "log2FoldChange"]


def _read_table(raw: bytes, name: str) -> pd.DataFrame:
    sep = "\t" if name.lower().endswith((".tsv", ".txt")) else ","
    return pd.read_csv(_io.BytesIO(raw), sep=sep)


def _files(data: bytes, name: str) -> dict:
    """{lower-case file name: bytes}; a single file is returned as one entry."""
    if name.lower().endswith(".zip"):
        with zipfile.ZipFile(_io.BytesIO(data)) as z:
            return {n.split("/")[-1].lower(): z.read(n) for n in z.namelist()
                    if not n.endswith("/") and not n.split("/")[-1].startswith(".")}
    return {name.lower() or "counts.csv": data}


def _pick(files: dict, keys, exts=(".csv", ".tsv", ".txt")):
    for n in files:
        if n.endswith(exts) and any(k in n for k in keys):
            return n
    return None


def _gene_sets(files: dict) -> dict:
    sets = {}
    for n, raw in files.items():
        if n.endswith(".gmt"):
            sets.update(parse_gmt(raw.decode("utf-8", errors="replace")))
    return sets


def guess_condition(samples) -> list[str]:
    return [re.sub(r"([_\-.]?(rep)?\d+)$", "", str(s), flags=re.I) or str(s) for s in samples]


def _numeric_split(df: pd.DataFrame, meta_names=()):
    num, meta = [], []
    for c in df.columns:
        lc = str(c).lower()
        if lc in meta_names or lc.startswith("obs_") or not pd.api.types.is_numeric_dtype(df[c]):
            meta.append(c)
        else:
            num.append(c)
    return num, meta


def load_bulk(data: bytes, name: str = "") -> dict:
    files = _files(data, name)
    cname = _pick(files, ["count"]) or _pick(files, [""])
    if cname is None:
        raise ValueError("no count table (.csv/.tsv) found")
    df = _read_table(files[cname], cname)
    df = df.set_index(df.columns[0])
    df.index = df.index.astype(str)
    length = None
    for lc in ("length", "gene_length"):
        hit = [c for c in df.columns if str(c).lower() == lc]
        if hit:
            length = df.pop(hit[0]).to_numpy(float)
    num, _ = _numeric_split(df)
    counts = df[num].to_numpy(float)
    if counts.size == 0 or counts.shape[1] < 2:
        raise ValueError("need a genes x samples table with at least two numeric sample columns")
    if np.any(counts < 0) or not np.all(np.isfinite(counts)):
        raise ValueError("counts must be finite and non-negative")
    samples = [str(c) for c in num]
    mname = _pick(files, ["sample", "meta", "coldata"])
    if mname and mname != cname:
        meta = _read_table(files[mname], mname)
        meta = meta.set_index(meta.columns[0])
        meta.index = meta.index.astype(str)
        missing = [s for s in samples if s not in meta.index]
        if missing:
            raise ValueError(f"samples missing from the metadata file: {missing[:5]}")
        meta = meta.loc[samples]
    else:
        meta = pd.DataFrame({"condition": guess_condition(samples)}, index=pd.Index(samples, name="sample"))
    sig = None
    sname = _pick(files, ["signature"])
    if sname:
        sig = _read_table(files[sname], sname)
        sig = sig.set_index(sig.columns[0])
        sig.index = sig.index.astype(str)
    return {"counts": counts, "genes": [str(g) for g in df.index], "samples": samples, "meta": meta,
            "gene_length": length, "gene_sets": _gene_sets(files), "signature": sig}


def load_cells(data: bytes, name: str = "") -> dict:
    files = _files(data, name)
    cname = _pick(files, ["count", "matrix", "expr"]) or _pick(files, [""])
    if cname is None:
        raise ValueError("no count table (.csv/.tsv) found")
    df = _read_table(files[cname], cname)
    df = df.set_index(df.columns[0])
    df.index = df.index.astype(str)
    num, meta_cols = _numeric_split(df, meta_names=("x", "y", "root"))
    if len(num) < 2:
        raise ValueError("need a cells x genes table with numeric gene columns")
    x = df[num].to_numpy(float)
    if np.any(x < 0) or not np.all(np.isfinite(x)):
        raise ValueError("counts must be finite and non-negative")
    obs = df[meta_cols].copy()
    obs.columns = [str(c)[4:] if str(c).lower().startswith("obs_") else str(c).lower() if str(c).lower() in
                   ("x", "y", "root") else str(c) for c in obs.columns]
    oname = _pick(files, ["cell", "obs", "meta", "spot"])
    if oname and oname != cname:
        extra = _read_table(files[oname], oname)
        extra = extra.set_index(extra.columns[0])
        extra.index = extra.index.astype(str)
        missing = [c for c in df.index if c not in extra.index]
        if missing:
            raise ValueError(f"cells missing from the metadata file: {missing[:5]}")
        obs = pd.concat([obs, extra.loc[df.index]], axis=1)
    return {"X": x, "genes": [str(g) for g in num], "cells": list(df.index), "obs": obs,
            "gene_sets": _gene_sets(files)}


def load_ranked(data: bytes, name: str = "") -> dict:
    files = _files(data, name)
    tname = _pick(files, [""])
    if tname is None:
        raise ValueError("no gene table (.csv/.tsv) found")
    df = _read_table(files[tname], tname)
    gcol = "gene" if "gene" in df.columns else df.columns[0]
    scol = next((c for c in SCORE_COLS if c in df.columns), None)
    if scol is None:
        raise ValueError(f"the gene table needs a score column, one of {SCORE_COLS}")
    sets = _gene_sets(files)
    if not sets:
        raise ValueError("no gene sets: upload a .zip containing your gene table and a .gmt file")
    return {"genes": df[gcol].astype(str).tolist(), "scores": df[scol].to_numpy(float),
            "padj": df["padj"].to_numpy(float) if "padj" in df.columns else None, "table": df,
            "score_name": scol, "gene_sets": sets}


KINDS_RNASEQ = {"bulk": load_bulk, "cells": load_cells, "ranked": load_ranked}
