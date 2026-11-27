"""Negative-binomial GLM differential expression (DESeq2-style), vectorised over genes with numpy.

Model for gene g, sample j:  K_gj ~ NB(mean mu_gj, dispersion alpha_g),  Var = mu + alpha mu^2,
                              log(mu_gj) = log(s_j) + x_j . beta_g            (s_j = size factor)
Steps (`nb_de`):
1. size factors by median-of-ratios (core_norm);
2. GLM fit by IRLS for every gene at once (`fit_glm`);
3. gene-wise dispersion: maximise the Cox-Reid adjusted profile likelihood over a log grid (`dispersion_gw`);
4. trend alpha(mu) = a0 + a1 / mu fitted by a gamma GLM over genes (`dispersion_trend`);
5. empirical-Bayes shrinkage: log alpha has a normal prior centred on the trend, with width estimated from the
   scatter of gene-wise values around it minus their expected sampling variance (`dispersion_map`);
6. refit with the final dispersions; Wald test of one coefficient, or a likelihood-ratio test (LRT) against the
   model without it; Benjamini-Hochberg FDR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln, polygamma
from scipy.stats import chi2, norm

from .core_norm import size_factors
from .core_stats import bh

MIN_DISP = 1e-8


def design_matrix(meta: pd.DataFrame, condition: str, reference: str | None = None,
                  covariates: list[str] | None = None) -> tuple[np.ndarray, list[str], int]:
    """Intercept + treatment-coded condition (+ categorical covariates). Returns (X, column names, tested column).

    The tested column is the first non-reference level of `condition` (two-group comparison).
    """
    if condition not in meta.columns:
        raise ValueError(f"metadata has no column {condition!r} (columns: {list(meta.columns)})")
    lev = sorted(meta[condition].astype(str).unique())
    if len(lev) < 2:
        raise ValueError(f"column {condition!r} needs at least two groups")
    ref = reference if reference in lev else lev[0]
    other = [x for x in lev if x != ref]
    cols, names = [np.ones(len(meta))], ["intercept"]
    for lv in other:
        cols.append((meta[condition].astype(str) == lv).to_numpy(float))
        names.append(f"{condition}_{lv}_vs_{ref}")
    for cov in covariates or []:
        if cov not in meta.columns:
            continue
        cl = sorted(meta[cov].astype(str).unique())
        for lv in cl[1:]:
            cols.append((meta[cov].astype(str) == lv).to_numpy(float))
            names.append(f"{cov}_{lv}")
    x = np.column_stack(cols)
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("design matrix is not full rank (a covariate is confounded with the condition)")
    return x, names, 1


def nb_loglik(y: np.ndarray, mu: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Per-gene NB log-likelihood summed over samples; alpha broadcast against mu's leading axes."""
    r = 1.0 / alpha
    return (gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu) + 1e-300)
            ).sum(-1)


def fit_glm(y: np.ndarray, x: np.ndarray, sf: np.ndarray, alpha: np.ndarray, iters: int = 60, ridge: float = 1e-6):
    """IRLS fit of the NB GLM for every gene. Returns (beta G x p, mu G x n, covariance G x p x p)."""
    y = np.asarray(y, float)
    g, p = y.shape[0], x.shape[1]
    beta = np.linalg.lstsq(x, np.log(y / sf + 0.5).T, rcond=None)[0].T
    lam = np.full(p, ridge)
    lam[0] = 1e-12
    dev_old = np.full(g, np.inf)
    for _ in range(iters):
        mu = np.clip(sf * np.exp(np.clip(beta @ x.T, -30, 30)), 1e-10, 1e12)
        w = mu / (1 + alpha[:, None] * mu)
        z = np.log(mu / sf) + (y - mu) / mu
        xtwx = np.einsum("gn,np,nq->gpq", w, x, x) + np.diag(lam)
        xtwz = np.einsum("gn,np,gn->gp", w, x, z)
        beta = np.clip(np.linalg.solve(xtwx, xtwz[..., None])[..., 0], -30, 30)
        dev = -2 * nb_loglik(y, np.clip(sf * np.exp(beta @ x.T), 1e-10, None), alpha[:, None])
        if np.all(np.abs(dev - dev_old) / (np.abs(dev) + 0.1) < 1e-8):
            break
        dev_old = dev
    mu = np.clip(sf * np.exp(beta @ x.T), 1e-10, 1e12)
    w = mu / (1 + alpha[:, None] * mu)
    cov = np.linalg.inv(np.einsum("gn,np,nq->gpq", w, x, x) + np.diag(lam))
    return beta, mu, cov


def _objective(y, mu, x, grid, prior_mean=None, prior_var=None):
    """Cox-Reid adjusted profile log-likelihood (+ optional normal prior on log alpha) on a per-gene grid (G x K)."""
    a = np.exp(grid)[:, :, None]
    w = mu[:, None, :] / (1 + a * mu[:, None, :])
    ll = nb_loglik(y[:, None, :], mu[:, None, :], a)
    ll = ll - 0.5 * np.linalg.slogdet(np.einsum("gkn,np,nq->gkpq", w, x, x))[1]
    if prior_mean is not None:
        ll = ll - (grid - prior_mean[:, None]) ** 2 / (2 * prior_var)
    return ll


def _grid_max(y, mu, x, prior_mean=None, prior_var=None, lo=np.log(MIN_DISP), hi=np.log(10.0), block=2000):
    """Maximise the objective over log alpha with a coarse grid then a fine grid around the best point."""
    coarse = np.linspace(lo, hi, 50)
    step = coarse[1] - coarse[0]
    offs = np.linspace(-step, step, 21)
    out = np.empty(y.shape[0])
    for i0 in range(0, y.shape[0], block):  # gene blocks keep memory bounded
        sl = slice(i0, i0 + block)
        pm = None if prior_mean is None else prior_mean[sl]
        g = np.broadcast_to(coarse, (y[sl].shape[0], len(coarse)))
        best = coarse[np.argmax(_objective(y[sl], mu[sl], x, g, pm, prior_var), axis=1)]
        fine = best[:, None] + offs[None, :]
        out[sl] = fine[np.arange(len(best)), np.argmax(_objective(y[sl], mu[sl], x, fine, pm, prior_var), axis=1)]
    return np.clip(out, lo, hi)


def dispersion_moments(y: np.ndarray, sf: np.ndarray) -> np.ndarray:
    nc = y / sf
    m = nc.mean(1)
    v = nc.var(1, ddof=1)
    return np.clip((v - m * np.mean(1 / sf)) / np.maximum(m, 1e-8) ** 2, 1e-4, 10)


def dispersion_gw(y, x, sf, alpha0):
    """Gene-wise dispersion (maximum of the Cox-Reid adjusted profile likelihood)."""
    _, mu, _ = fit_glm(y, x, sf, alpha0)
    return np.exp(_grid_max(y, mu, x)), mu


def dispersion_trend(mean: np.ndarray, disp: np.ndarray, iters: int = 15) -> tuple[float, float]:
    """Fit alpha = a0 + a1/mean with a gamma-family GLM (identity link), dropping outliers as DESeq2 does."""
    use = (disp > 100 * MIN_DISP) & (mean > 0)
    a0, a1 = 0.1, 1.0
    for _ in range(iters):
        fit = a0 + a1 / mean
        ratio = disp / fit
        keep = use & (ratio < 15) & (ratio > 1e-4)
        if keep.sum() < 3:
            break
        xm = np.column_stack([np.ones(keep.sum()), 1 / mean[keep]])
        wt = 1 / fit[keep] ** 2  # gamma variance ~ mean^2
        coef = np.linalg.lstsq(xm * np.sqrt(wt)[:, None], disp[keep] * np.sqrt(wt), rcond=None)[0]
        new0, new1 = max(coef[0], 1e-6), max(coef[1], 1e-6)
        if abs(np.log(new0 / a0)) + abs(np.log(new1 / a1)) < 1e-6:
            a0, a1 = new0, new1
            break
        a0, a1 = new0, new1
    return float(a0), float(a1)


def prior_variance(disp_gw, trend, n_samples, n_coef) -> float:
    """Width of the log-dispersion prior: robust variance of log residuals minus expected sampling variance."""
    use = disp_gw > 100 * MIN_DISP
    resid = np.log(disp_gw[use]) - np.log(trend[use])
    mad = np.median(np.abs(resid - np.median(resid))) * 1.4826
    df = max(n_samples - n_coef, 1)
    expected = float(polygamma(1, df / 2))
    return max(mad ** 2 - expected, 0.25)


def dispersion_map(y, x, mu, disp_gw, trend, s2):
    """MAP dispersion with a log-normal prior on the trend; gene-wise kept for high outliers (as DESeq2)."""
    lm = np.log(trend)
    d_map = np.exp(_grid_max(y, mu, x, prior_mean=lm, prior_var=s2))
    outlier = np.log(disp_gw) > lm + 2 * np.sqrt(s2)
    return np.where(outlier, disp_gw, d_map), outlier


def nb_de(counts: np.ndarray, x: np.ndarray, coef: int = 1, test: str = "wald",
          sf: np.ndarray | None = None, shrink_disp: bool = True) -> pd.DataFrame:
    """Full DESeq2-style pipeline. Returns one row per gene (natural-scale estimates converted to log2)."""
    y = np.asarray(counts, float)
    if y.ndim != 2 or y.shape[1] != x.shape[0]:
        raise ValueError("counts must be genes x samples matching the design rows")
    if y.shape[1] <= x.shape[1]:
        raise ValueError("need more samples than model coefficients (no replicates?)")
    sf = size_factors(y) if sf is None else np.asarray(sf, float)
    nz = y.sum(1) > 0
    yy = y[nz]
    base_mean = (yy / sf).mean(1)
    d_gw, mu = dispersion_gw(yy, x, sf, dispersion_moments(yy, sf))
    a0, a1 = dispersion_trend(base_mean, d_gw)
    trend = a0 + a1 / base_mean
    if shrink_disp:
        s2 = prior_variance(d_gw, trend, y.shape[1], x.shape[1])
        d_fin, outlier = dispersion_map(yy, x, mu, d_gw, trend, s2)
    else:
        s2, d_fin, outlier = float("nan"), d_gw, np.zeros(len(d_gw), bool)
    beta, mu, cov = fit_glm(yy, x, sf, d_fin)
    se = np.sqrt(np.maximum(cov[:, coef, coef], 1e-300))
    if test == "wald":
        stat = beta[:, coef] / se
        p = 2 * norm.sf(np.abs(stat))
    elif test == "lrt":
        xr = np.delete(x, coef, axis=1)
        _, mur, _ = fit_glm(yy, xr, sf, d_fin)
        stat = np.maximum(2 * (nb_loglik(yy, mu, d_fin[:, None]) - nb_loglik(yy, mur, d_fin[:, None])), 0)
        p = chi2.sf(stat, 1)
    else:
        raise ValueError("test must be 'wald' or 'lrt'")
    g = y.shape[0]
    cols = {"baseMean": base_mean, "log2FC": beta[:, coef] / np.log(2), "lfcSE": se / np.log(2), "stat": stat,
            "pvalue": p, "disp_genewise": d_gw, "disp_trend": trend, "disp_final": d_fin,
            "disp_outlier": outlier.astype(float)}
    out = pd.DataFrame({k: np.full(g, np.nan) for k in cols})
    for k, v in cols.items():
        out.loc[nz, k] = v
    out["padj"] = bh(out["pvalue"].to_numpy())
    out.attrs.update({"size_factors": sf, "trend": (a0, a1), "prior_var": s2})
    return out
