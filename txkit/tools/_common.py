"""Input checks shared by the tool modules (clear errors for uploaded files)."""
from __future__ import annotations

import numpy as np


def bulk(data) -> dict:
    if not isinstance(data, dict) or "counts" not in data:
        raise ValueError("expected a bulk count matrix (genes x samples); see the input help")
    c = np.asarray(data["counts"], float)
    if c.shape[1] < 2:
        raise ValueError("need at least two samples")
    return data


def integer_counts(c: np.ndarray):
    c = np.asarray(c, float)
    if np.any(np.abs(c - np.round(c)) > 1e-6):
        raise ValueError("these look like normalised values (non-integers); count-based models need raw counts")
    return np.round(c)


def cells(data, min_cells: int = 10) -> dict:
    if not isinstance(data, dict) or "X" not in data:
        raise ValueError("expected a cells x genes count matrix; see the input help")
    if data["X"].shape[0] < min_cells:
        raise ValueError(f"need at least {min_cells} cells")
    return data


def meta_col(meta, name: str, what: str = "column"):
    if not name or name not in meta.columns:
        raise ValueError(f"metadata has no {what} {name!r}; columns are {list(meta.columns)}")
    return meta[name].astype(str).to_numpy()


def truth(data) -> dict:
    return data.get("truth") or {}


def top_table(df, cols, n=200, sort="padj"):
    d = df.sort_values(sort, na_position="last").head(n)
    return [[i] + [d.loc[i, c] for c in cols] for i in d.index]
