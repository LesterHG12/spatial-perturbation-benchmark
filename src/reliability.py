"""Statistical helpers for blocked split-half reliability and normal-mixture ASH."""
import itertools
import numpy as np
from scipy import stats
from scipy.special import logsumexp
from scipy.optimize import minimize


def weighted_correlation(x, y, weights=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(x) if weights is None else np.asarray(weights, float)
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    if good.sum() < 3:
        return np.nan
    x, y, w = x[good], y[good], w[good]
    w = w / w.sum()
    x, y = x - w @ x, y - w @ y
    denominator = np.sqrt((w @ (x*x)) * (w @ (y*y)))
    return float(np.clip((w @ (x*y)) / denominator, -1, 1)) if denominator > 0 else np.nan


def spearman(x, y, weights=None):
    return weighted_correlation(stats.rankdata(x), stats.rankdata(y), weights)


def spearman_brown(r):
    positive = np.clip(np.asarray(r, float), 0, 1)
    return np.sqrt(positive), np.sqrt(2 * positive / (1 + positive))


def unequal_full_reliability(r, n_a, n_b):
    """User-specified count adjustment on the reliability (not sqrt ceiling) scale.

    Negative empirical correlations imply zero physical reliability, as in the
    original ceiling convention; their signed split correlations remain reported.
    This is a requested calibration, not a proof of the parallel-error assumptions.
    """
    r, a, b = np.broadcast_arrays(np.asarray(r, float), np.asarray(n_a, float), np.asarray(n_b, float))
    valid = np.isfinite(r) & np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    p = np.divide(a, a+b, out=np.full(r.shape, np.nan), where=valid)
    scale = np.sqrt(p*(1-p))
    positive = np.clip(r, 0, 1)
    return np.divide(positive, scale+(1-scale)*positive, out=np.full(r.shape, np.nan), where=valid)


def calibrated_high(rho_split, rho_full):
    return (np.asarray(rho_split) > 0.08) & (np.asarray(rho_full) >= 0.25)


def feasible_partitions(mouse, locus, n_loci):
    mice = sorted(np.unique(mouse))
    result, seen = [], set()
    for half in itertools.combinations(mice, len(mice) // 2):
        other = sorted(set(mice) - set(half))
        key = frozenset([frozenset(half), frozenset(other)])
        if key not in seen and all((np.bincount(locus[np.isin(mouse, group)], minlength=n_loci) > 0).all() for group in [half, other]):
            result.append((list(half), other))
            seen.add(key)
    return result


def ash_normal_mixture(effect, standard_error, max_iter=10000):
    """ASH normal-mixture submodel, zero-centered prior; marginal-likelihood EM.

    Effects are Fisher-transformed split-half correlations; SEs are block-bootstrap
    SDs, never divided by sqrt(number of Monte Carlo draws). This implements the
    normal-mixture model, not a claim to reproduce every default of R ashr.
    """
    x, se = np.asarray(effect, float), np.maximum(np.asarray(standard_error, float), 1e-6)
    assert np.isfinite(x).all() and np.isfinite(se).all()
    lower = max(float(se.min()) / 10, 1e-4)
    upper = max(float(np.max(np.abs(x))), float(se.max()), lower * 10) * 2
    scales = np.r_[0.0, np.geomspace(lower, upper, 40)]
    variance = se[:, None]**2 + scales[None, :]**2
    log_density = -0.5 * (np.log(2 * np.pi * variance) + x[:, None]**2 / variance)
    weights = np.ones(len(scales)) / len(scales)
    likelihoods = []
    for iteration in range(max_iter):
        log_joint = log_density + np.log(np.maximum(weights, 1e-300))[None, :]
        log_marginal = logsumexp(log_joint, axis=1)
        responsibilities = np.exp(log_joint - log_marginal[:, None])
        updated = responsibilities.mean(axis=0)
        likelihoods.append(float(log_marginal.sum()))
        change = np.abs(updated - weights).sum()
        weights = updated
        if change < 1e-9:
            break
    optimizer = {"used": False, "success": bool(change < 1e-9)}
    if change >= 1e-9:
        # Dense scale grids make EM's component weights converge slowly. Polish
        # the same concave marginal likelihood on the probability simplex.
        density = np.exp(log_density - log_density.max(axis=1, keepdims=True))
        def objective(p):
            probability = np.maximum(density @ p, 1e-300)
            return -np.log(probability).sum()
        def gradient(p):
            probability = np.maximum(density @ p, 1e-300)
            return -(density / probability[:, None]).sum(axis=0)
        fit = minimize(objective, weights, jac=gradient, method="SLSQP",
                       bounds=[(0, 1)]*len(weights),
                       constraints=[{"type":"eq", "fun":lambda p:p.sum()-1, "jac":lambda p:np.ones_like(p)}],
                       options={"maxiter":5000,"ftol":1e-12})
        assert fit.success and fit.fun <= objective(weights)+1e-8, "ASH marginal-likelihood fit did not converge"
        weights = np.maximum(fit.x, 0)
        weights /= weights.sum()
        optimizer = {"used":True,"success":bool(fit.success),"message":str(fit.message),"iterations":int(fit.nit)}
    log_joint = log_density + np.log(np.maximum(weights, 1e-300))[None, :]
    posterior_weights = np.exp(log_joint - logsumexp(log_joint, axis=1)[:, None])
    component_mean = x[:, None] * scales[None, :]**2 / variance
    posterior_mean = (posterior_weights * component_mean).sum(axis=1)
    return posterior_mean, {"prior_scales": scales.tolist(), "mixture_weights": weights.tolist(),
                            "iterations": iteration + 1, "last_weight_change": float(change),
                            "simplex_polish": optimizer,
                            "loglik_start": likelihoods[0], "em_loglik_final": likelihoods[-1],
                            "loglik_final": float(logsumexp(log_joint, axis=1).sum()),
                            "minimum_loglik_increment": float(np.diff(likelihoods).min()) if len(likelihoods) > 1 else 0.0,
                            "model": "zero-centered normal scale mixture plus point mass; MLE; marginal/composite likelihood across 17 loci",
                            "source": "https://pmc.ncbi.nlm.nih.gov/articles/PMC5379932/"}
