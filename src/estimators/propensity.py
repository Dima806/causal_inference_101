"""Propensity scores and inverse-probability weighting, from scratch.

Model the probability of treatment ``e(X) = P(T=1 | X)`` with a logistic
regression, then weight each unit by the inverse of the probability it received
the treatment it actually got. In the reweighted pseudo-population treatment no
longer depends on the confounder, so a simple weighted difference in means is
unbiased. We use *stabilized* weights and clip the propensity for positivity.

The IPW machinery (weights, pseudo-population, the weighted contrast) is built
here by hand; only the logistic fit of ``e(X)`` leans on statsmodels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .base import EstimateResult, normal_ci


def estimate_propensity(
    df: pd.DataFrame,
    treatment: str,
    covariates: list[str],
) -> np.ndarray:
    """Fit ``e(X) = P(T=1 | X)`` by logistic regression; return fitted scores."""
    t = df[treatment].to_numpy(dtype=int)
    if not covariates:  # no covariates -> propensity is the marginal treatment rate
        return np.full(len(df), float(t.mean()))
    x = sm.add_constant(df[covariates].to_numpy(dtype=float), has_constant="add")
    model = sm.Logit(t, x).fit(disp=0)
    return np.asarray(model.predict(x), dtype=float)


def ipw_ate(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    covariates: list[str],
    stabilized: bool = True,
    clip: float = 0.01,
    ps: np.ndarray | None = None,
) -> EstimateResult:
    """Inverse-probability-weighted ATE (Hajek), via weighted least squares."""
    t = df[treatment].to_numpy(dtype=int)
    y = df[outcome].to_numpy(dtype=float)
    if ps is None:
        ps = estimate_propensity(df, treatment, covariates)
    ps = np.clip(ps, clip, 1.0 - clip)

    p_treat = float(t.mean())
    if stabilized:
        w = t * (p_treat / ps) + (1 - t) * ((1.0 - p_treat) / (1.0 - ps))
    else:
        w = t / ps + (1 - t) / (1.0 - ps)

    # WLS of y on [1, t] with weights w: the slope is the weighted mean contrast.
    x = sm.add_constant(t.astype(float))
    res = sm.WLS(y, x, weights=w).fit(cov_type="HC1")
    ate = float(res.params[1])
    se = float(res.bse[1])
    lo, hi = normal_ci(ate, se)

    ess = float(w.sum() ** 2 / np.square(w).sum())  # Kish effective sample size
    return EstimateResult(
        estimator="ipw",
        ate=ate,
        se=se,
        ci_low=lo,
        ci_high=hi,
        n=len(y),
        extra={
            "effective_n": ess,
            "max_weight": float(w.max()),
            "stabilized": float(stabilized),
            "ps_min": float(ps.min()),
            "ps_max": float(ps.max()),
        },
    )
