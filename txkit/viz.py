"""Small helpers that turn analysis output into Result blocks: grouped scatter series, heatmap images, volcano/MA
series and spot maps. Keeps the tool modules short and the plots consistent."""
from __future__ import annotations

import numpy as np

PALETTE = ["#ff7ad9", "#3dffd2", "#ffb03d", "#7aa8ff", "#c6ff5e", "#ff6b6b", "#b48cff", "#5ee0ff", "#ffd86b",
           "#9aa5b8", "#ff9f40", "#4dd68c"]
COLOUR_NAMES = ["pink", "teal", "orange", "blue", "lime", "red", "purple", "cyan", "yellow", "grey", "amber", "green"]


def sub(n: int, max_n: int = 2500, seed: int = 0) -> np.ndarray:
    """Indices of at most max_n of n points (keeps plots and JSON small)."""
    if n <= max_n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, max_n, replace=False))


def groups(x, y, labels, max_n: int = 2500, order=None) -> list[dict]:
    """One scatter series per label value, coloured from PALETTE."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    labels = np.asarray(labels).astype(str)
    keep = sub(len(x), max_n)
    names = order or sorted(set(labels), key=lambda s: (len(s), s))
    out = []
    for i, g in enumerate(names):
        m = labels[keep] == g
        if m.any():
            out.append({"name": g, "x": np.round(x[keep][m], 4), "y": np.round(y[keep][m], 4), "kind": "scatter",
                        "color": PALETTE[i % len(PALETTE)]})
    return out


def heat(mat: np.ndarray, side: int = 300, cell: tuple | None = None) -> np.ndarray:
    """Nearest-neighbour upscale of a small matrix so it displays as crisp blocks: square cells sized so the longer
    side is about `side` pixels, or explicit (height, width) pixels per cell."""
    m = np.asarray(mat, float)
    if cell is None:
        f = max(1, side // max(m.shape))
        cell = (f, f)
    return np.kron(m, np.ones(cell))


def volcano(lfc, padj, called, truth=None, max_n: int = 4000) -> list[dict]:
    """Volcano series: -log10 adjusted p vs log2 fold change, split by call (and truth if known)."""
    lfc = np.asarray(lfc, float)
    y = -np.log10(np.clip(np.asarray(padj, float), 1e-300, 1))
    ok = np.isfinite(lfc) & np.isfinite(y)
    keep = sub(len(lfc), max_n)
    keep = keep[ok[keep]]
    c = np.asarray(called, bool)[keep]
    if truth is None:
        parts = [("not significant", ~c, "#9aa5b8"), ("significant", c, "#ff7ad9")]
    else:
        t = np.asarray(truth, bool)[keep]
        parts = [("not called", ~c & ~t, "#9aa5b8"), ("missed true DE", ~c & t, "#ffb03d"),
                 ("true positive", c & t, "#3dffd2"), ("false positive", c & ~t, "#ff6b6b")]
    return [{"name": n, "x": np.round(lfc[keep][m], 3), "y": np.round(y[keep][m], 3), "kind": "scatter", "color": col}
            for n, m, col in parts if m.any()]


def spot_map(spatial_raster: np.ndarray, side: int = 320) -> np.ndarray:
    return heat(np.nan_to_num(spatial_raster, nan=np.nanmin(spatial_raster) if np.isfinite(spatial_raster).any()
                              else 0), side)


def label_codes(labels, order=None) -> tuple[np.ndarray, list[str]]:
    """Integer codes 1..K for categorical labels (0 reserved for background), with the label order."""
    labels = np.asarray(labels).astype(str)
    names = order or sorted(set(labels))
    lut = {n: i + 1 for i, n in enumerate(names)}
    return np.array([lut.get(v, 0) for v in labels]), names


def categorical_rgb(codes_img: np.ndarray, side: int = 320) -> np.ndarray:
    """RGB image of integer codes using PALETTE (code k -> PALETTE[k-1], 0 -> dark)."""
    cols = np.array([[0x0b, 0x0e, 0x1a]] + [[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in PALETTE], np.uint8)
    img = heat(codes_img, side).astype(int)
    return cols[np.clip(img, 0, len(cols) - 1) % len(cols)]


def legend_note(names) -> str:
    return "Colours: " + ", ".join(f"{COLOUR_NAMES[i % len(PALETTE)]} = {n}" for i, n in enumerate(names))
