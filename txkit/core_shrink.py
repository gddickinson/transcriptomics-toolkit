"""Log fold-change shrinkage by adaptive shrinkage (ash; Stephens 2017) with a normal-mixture prior.

Noisy genes (few counts, high dispersion) get large, unreliable fold-change estimates. Shrinkage combines each gene's
estimate beta_hat (standard error s) with a prior g learned from ALL genes:
    g(beta) = pi_0 delta_0 + sum_k pi_k Normal(0, sigma_k^2)     (fixed grid of sigma_k, weights pi by EM)
    posterior for one gene: mixture of Normal(m_k, v_k) with v_k = 1/(1/s^2 + 1/sigma_k^2), m_k = v_k beta_hat / s^2
Reported: posterior mean (the shrunken LFC), posterior SD and the local false sign rate (lfsr: probability the sign
is wrong). Genes with precise estimates barely move; noisy ones move toward 0. DESeq2's `lfcShrink(type="ashr")` uses
the same idea; `type="apeglm"` (Zhu, Ibrahim & Love 2019) uses a heavy-tailed Cauchy prior instead.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _grid(beta, se):
    smin = max(np.min(se) / 10, 1e-3)
    smax = 2 * np.sqrt(max(np.max(beta ** 2 - se ** 2), smin ** 2 * 4))
    k = int(np.ceil(np.log2(smax / smin) * 2)) + 1
    return np.r_[0.0, smin * np.sqrt(2) ** np.arange(max(k, 2))]


def ash(beta: np.ndarray, se: np.ndarray, null_weight: float = 10.0, iters: int = 500) -> dict:
    beta, se = np.asarray(beta, float), np.asarray(se, float)
    ok = np.isfinite(beta) & np.isfinite(se) & (se > 0)
    b, s = beta[ok], se[ok]
    sig = _grid(b, s)
    tot = np.sqrt(s[:, None] ** 2 + sig[None, :] ** 2)
    lik = norm.pdf(b[:, None], 0, tot)
    pi = np.full(len(sig), 1 / len(sig))
    prior_count = np.ones(len(sig))
    prior_count[0] = null_weight  # ash's default "nullbiased" penalty: favour the null component
    for _ in range(iters):
        r = pi * lik
        r /= np.maximum(r.sum(1, keepdims=True), 1e-300)
        new = r.sum(0) + prior_count - 1
        new /= new.sum()
        if np.max(np.abs(new - pi)) < 1e-8:
            pi = new
            break
        pi = new
    r = pi * lik
    r /= np.maximum(r.sum(1, keepdims=True), 1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(sig[None, :] > 0, 1 / (1 / s[:, None] ** 2 + 1 / np.where(sig > 0, sig, 1)[None, :] ** 2), 0)
    m = v * b[:, None] / s[:, None] ** 2
    pm = (r * m).sum(1)
    psd = np.sqrt(np.maximum((r * (v + m ** 2)).sum(1) - pm ** 2, 0))
    sd_k = np.sqrt(np.where(v > 0, v, 1))
    p_neg = np.where(v > 0, norm.cdf(0, m, sd_k), 0)
    p_pos = np.where(v > 0, norm.sf(0, m, sd_k), 0)
    p_zero = r[:, 0]
    neg = (r * p_neg).sum(1) + p_zero
    pos = (r * p_pos).sum(1) + p_zero
    lfsr = np.minimum(neg, pos)
    out = {k: np.full(len(beta), np.nan) for k in ("mean", "sd", "lfsr")}
    out["mean"][ok], out["sd"][ok], out["lfsr"][ok] = pm, psd, np.clip(lfsr, 0, 1)
    out["prior_sd"], out["prior_weights"] = sig, pi
    return out


def normal_prior(beta: np.ndarray, se: np.ndarray, quantile: float = 0.95) -> dict:
    """DESeq2 (2014) style: zero-centred normal prior whose width matches the upper quantile of |MLE LFCs|."""
    beta, se = np.asarray(beta, float), np.asarray(se, float)
    ok = np.isfinite(beta) & np.isfinite(se)
    sp = np.quantile(np.abs(beta[ok]), quantile) / norm.ppf(1 - (1 - quantile) / 2)
    v = 1 / (1 / se ** 2 + 1 / sp ** 2)
    m = v * beta / se ** 2
    return {"mean": m, "sd": np.sqrt(v), "lfsr": norm.cdf(-np.abs(m) / np.sqrt(v)), "prior_sd": np.array([sp]),
            "prior_weights": np.array([1.0])}
