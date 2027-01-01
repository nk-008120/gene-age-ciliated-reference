"""Cluster-robust inference for the laboratory-clustered designs.

Where observations share a laboratory, the paper clusters on laboratory and
not on sample. With few clusters the usual sandwich estimator is biased
downward, so CR2 (bias-reduced linearisation) is used with Satterthwaite
degrees of freedom, following Bell and McCaffrey (2002), and intervals are
also obtained by inverting a wild cluster bootstrap with Webb six-point
weights, following MacKinnon, Nielsen and Webb (2023).

With G clusters there are 6**G weight vectors. Below `MAX_ENUMERATE` they are
all enumerated, which removes simulation error from the interval entirely;
above it they are sampled.
"""
from __future__ import annotations

import itertools

import numpy as np

try:  # pandas keeps first-appearance order, which the published run used
    import pandas as pd
    _HAVE_PANDAS = True
except ImportError:  # pragma: no cover
    _HAVE_PANDAS = False

WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5),
                 np.sqrt(0.5), 1.0, np.sqrt(1.5)])
MAX_ENUMERATE = 6 ** 9


def cr2(X: np.ndarray, y: np.ndarray, clusters: np.ndarray):
    """CR2 cluster-robust covariance with Bell-McCaffrey Satterthwaite df.

    Returns (beta, vcov, df) where df is the Satterthwaite degrees of freedom
    for the final coefficient.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] != len(y):
        X = X.T
    y = np.asarray(y, dtype=float)
    clusters = np.asarray(clusters)
    n, k = X.shape

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    H = X @ XtX_inv @ X.T

    meat = np.zeros((k, k))
    groups = [np.where(clusters == g)[0] for g in np.unique(clusters)]
    adjusted = []
    for idx in groups:
        Hgg = H[np.ix_(idx, idx)]
        A = _inv_sqrt(np.eye(len(idx)) - Hgg)
        u = A @ resid[idx]
        adjusted.append((idx, u))
        s = X[idx].T @ u
        meat += np.outer(s, s)
    vcov = XtX_inv @ meat @ XtX_inv

    e = np.zeros(k); e[-1] = 1.0
    g_vecs = []
    for idx, _ in adjusted:
        Hgg = H[np.ix_(idx, idx)]
        A = _inv_sqrt(np.eye(len(idx)) - Hgg)
        P = np.zeros((len(idx), n)); P[:, idx] = np.eye(len(idx))
        g_vecs.append(((P - X[idx] @ XtX_inv @ X.T).T @ A.T @ X[idx] @ XtX_inv @ e))
    G = np.column_stack(g_vecs)
    lam = np.linalg.eigvalsh(G.T @ G)
    lam = lam[lam > 1e-12]
    df = float(lam.sum() ** 2 / (lam ** 2).sum()) if len(lam) else float(len(groups) - 1)
    return beta, vcov, df


def _inv_sqrt(M: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(M)
    w = np.clip(w, 1e-12, None)
    return V @ np.diag(w ** -0.5) @ V.T


def wild_cluster_interval(X: np.ndarray, y: np.ndarray, clusters: np.ndarray,
                          level: float = 0.95, grid: np.ndarray | None = None,
                          seed: int = 0, n_boot: int = 9999):
    """Confidence interval for the last coefficient by test inversion.

    The restricted wild cluster bootstrap is run at each null value on `grid`
    and the interval is the set of values not rejected. With few enough
    clusters every Webb weight vector is enumerated.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] != len(y):
        X = X.T
    y = np.asarray(y, dtype=float)
    clusters = np.asarray(clusters)
    groups = [np.where(clusters == g)[0] for g in np.unique(clusters)]
    G = len(groups)

    beta, vcov, _ = cr2(X, y, clusters)
    se = np.sqrt(vcov[-1, -1])
    if grid is None:
        grid = np.linspace(beta[-1] - 6 * se, beta[-1] + 6 * se, 241)

    if 6 ** G <= MAX_ENUMERATE:
        draws = np.array(list(itertools.product(WEBB, repeat=G)))
    else:
        rng = np.random.default_rng(seed)
        draws = rng.choice(WEBB, size=(n_boot, G))

    keep = []
    for b0 in grid:
        t_obs, t_star = _wild_t(X, y, clusters, groups, b0, draws)
        p = (np.abs(t_star) >= abs(t_obs)).mean()
        if p > 1 - level:
            keep.append(b0)
    if not keep:
        return float("nan"), float("nan")
    return float(min(keep)), float(max(keep))


def _wild_t(X, y, clusters, groups, b0, draws):
    k = X.shape[1]
    R = np.zeros(k); R[-1] = 1.0
    Xr = X[:, :-1] if k > 1 else np.zeros((len(y), 0))
    yr = y - b0 * X[:, -1]
    if Xr.shape[1]:
        br = np.linalg.pinv(Xr.T @ Xr) @ Xr.T @ yr
        ur = yr - Xr @ br
        fitted = Xr @ br
    else:
        ur = yr - yr.mean()
        fitted = np.full(len(y), yr.mean())

    beta, vcov, _ = cr2(X, y, clusters)
    t_obs = (beta[-1] - b0) / np.sqrt(vcov[-1, -1])

    t_star = np.empty(len(draws))
    for i, w in enumerate(draws):
        ystar = fitted.copy() + b0 * X[:, -1]
        for g, idx in enumerate(groups):
            ystar[idx] += w[g] * ur[idx]
        bs, vs, _ = cr2(X, ystar, clusters)
        t_star[i] = (bs[-1] - b0) / np.sqrt(vs[-1, -1])
    return t_obs, t_star


def wild_cluster_mean_pvalue(y: np.ndarray, clusters: np.ndarray,
                             null: float = 0.0):
    """Two-sided p for the mean, by a restricted wild cluster bootstrap.

    The culture arm is a cluster-mean problem: one shift per laboratory,
    clustered by cell lineage, with no covariates. For that case the design
    collapses to an intercept, the CR2 adjustment for cluster c becomes
    1 / (1 - n_c / n), and every one of the 6**G Webb weight vectors can be
    enumerated, so the p-value carries no simulation error at all.

    Returns (t_observed, p, n_vectors). The p-value is (1 + exceedances) /
    (1 + 6**G), the convention that keeps the test exact.
    """
    y = np.asarray(y, dtype=float)
    clusters = np.asarray(clusters)
    n = len(y)
    names = pd.unique(clusters) if _HAVE_PANDAS else np.unique(clusters)
    G = len(names)
    M = np.zeros((n, G))
    for j, c in enumerate(names):
        M[clusters == c, j] = 1.0
    adj = np.array([1.0 / (1 - (clusters == c).sum() / n) for c in names])

    # The observed t uses the unrestricted residual, y minus its own mean.
    u_obs = y - y.mean()
    cluster_sums = np.array([u_obs[clusters == c].sum() for c in names])
    se_obs = np.sqrt(((cluster_sums ** 2) * adj).sum()) / n
    t_obs = (y.mean() - null) / se_obs

    # The bootstrap uses the RESTRICTED residual, y minus the null. For an
    # intercept-only model fitted under H0 the restricted fit is the null
    # itself, so the residual is y - null and not y - mean(y). Substituting
    # the unrestricted residual here is a silent error: on the culture arm it
    # moves p from 0.017 to 0.31, because it shrinks every resampled series
    # toward the observed mean.
    draws = np.array(list(itertools.product(WEBB, repeat=G)))
    signs = draws @ M.T
    Y = signs * (y - null) + null
    m = Y.mean(1)
    U = Y - m[:, None]
    S = U @ M
    se = np.sqrt((S ** 2 * adj).sum(1)) / n
    t_star = (m - null) / se

    exceed = int((np.abs(t_star) >= abs(t_obs)).sum())
    return float(t_obs), (1 + exceed) / (1 + len(draws)), len(draws)
