"""ComBat batch correction (Johnson, Li & Rabinovic 2007), parametric empirical Bayes, for log-scale expression.

Model per gene g, sample j in batch b:  Y_gj = alpha_g + X_j beta_g + gamma_bg + delta_bg * eps_gj
1. Fit batch and biological covariates by least squares; standardise each gene (remove the grand mean and covariate
   effects, divide by the pooled SD).
2. In each batch, estimate per-gene location gamma_hat and scale delta_hat^2 of the standardised data.
3. Empirical Bayes: across genes, gamma ~ Normal(gamma_bar, tau^2) and delta^2 ~ InverseGamma(a, b) (hyper-
   parameters by method of moments); iterate the posterior means gamma*, delta*^2 (borrowing strength across genes
   matters most for small batches).
4. Adjusted = pooled_SD * (Z - gamma*) / delta* + grand mean + covariate effects.
The biological covariate (e.g. condition) must be in the model or ComBat will remove real differences that are
unbalanced across batches.
"""
from __future__ import annotations

import numpy as np


def combat(y: np.ndarray, batch, covariates: np.ndarray | None = None, mean_only: bool = False,
           max_iter: int = 100, tol: float = 1e-4) -> tuple[np.ndarray, dict]:
    """y: genes x samples (log scale). covariates: samples x q design columns WITHOUT intercept (or None)."""
    y = np.asarray(y, float)
    batch = np.asarray(batch).astype(str)
    levels = sorted(set(batch))
    if len(levels) < 2:
        raise ValueError("ComBat needs at least two batches")
    n = y.shape[1]
    bmat = np.column_stack([(batch == b).astype(float) for b in levels])
    nb_ = bmat.sum(0)
    if np.any(nb_ < 2):
        raise ValueError("every batch needs at least two samples")
    cov = np.zeros((n, 0)) if covariates is None else np.asarray(covariates, float).reshape(n, -1)
    design = np.column_stack([bmat, cov])
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("batch is confounded with the biological covariate: ComBat cannot separate them")
    coef = np.linalg.lstsq(design, y.T, rcond=None)[0]  # (B + q) x G
    grand = (nb_ / n) @ coef[: len(levels)]
    var_pooled = ((y - (design @ coef).T) ** 2).mean(1)
    var_pooled[var_pooled == 0] = np.median(var_pooled[var_pooled > 0]) if np.any(var_pooled > 0) else 1
    stand_mean = grand[:, None] + (cov @ coef[len(levels):]).T
    z = (y - stand_mean) / np.sqrt(var_pooled)[:, None]
    gam_hat = np.linalg.lstsq(bmat, z.T, rcond=None)[0]  # B x G
    del_hat = np.stack([z[:, batch == b].var(1, ddof=1) for b in levels])
    gam_bar, t2 = gam_hat.mean(1), gam_hat.var(1, ddof=1)
    m, s2 = del_hat.mean(1), del_hat.var(1, ddof=1)
    a_pr = (2 * s2 + m ** 2) / s2
    b_pr = (m * s2 + m ** 3) / s2
    gam_star, del_star = np.empty_like(gam_hat), np.empty_like(del_hat)
    for i, b in enumerate(levels):
        zb = z[:, batch == b]
        nbi = zb.shape[1]
        g_new, d_new = gam_hat[i].copy(), del_hat[i].copy()
        for _ in range(max_iter):
            g_old, d_old = g_new, d_new
            g_new = (t2[i] * nbi * gam_hat[i] + d_old * gam_bar[i]) / (t2[i] * nbi + d_old)
            if mean_only:
                d_new = np.ones_like(d_old)
                break
            ss = ((zb - g_new[:, None]) ** 2).sum(1)
            d_new = (b_pr[i] + 0.5 * ss) / (nbi / 2 + a_pr[i] - 1)
            if max(np.max(np.abs(g_new - g_old) / (np.abs(g_old) + 1e-9)),
                   np.max(np.abs(d_new - d_old) / d_old)) < tol:
                break
        gam_star[i], del_star[i] = g_new, d_new
    adj = z.copy()
    for i, b in enumerate(levels):
        s = batch == b
        adj[:, s] = (z[:, s] - gam_star[i][:, None]) / np.sqrt(del_star[i])[:, None]
    out = adj * np.sqrt(var_pooled)[:, None] + stand_mean
    return out, {"levels": levels, "gamma_hat": gam_hat, "gamma_star": gam_star, "delta_hat": del_hat,
                 "delta_star": del_star, "sd_pooled": np.sqrt(var_pooled)}
