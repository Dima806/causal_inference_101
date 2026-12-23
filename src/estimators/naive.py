"""The naive estimator: what everyone does by reflex.

A difference in group means (equivalently, the slope of a regression of the
outcome on the treatment). There is nothing wrong with the arithmetic — only
with the question. On confounded data this is biased and can report the
opposite sign.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .base import EstimateResult, normal_ci


def naive_ate(df: pd.DataFrame, treatment: str, outcome: str) -> EstimateResult:
    """Difference in means ``E[Y | T=1] - E[Y | T=0]`` with a two-sample SE."""
    t = df[treatment].to_numpy()
    y = df[outcome].to_numpy(dtype=float)
    y1 = y[t == 1]
    y0 = y[t == 0]
    if len(y1) == 0 or len(y0) == 0:
        raise ValueError("naive_ate needs both treated and control units")
    m1 = float(y1.mean())
    m0 = float(y0.mean())
    ate = m1 - m0
    se = float(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)))
    lo, hi = normal_ci(ate, se)
    return EstimateResult(
        estimator="naive",
        ate=ate,
        se=se,
        ci_low=lo,
        ci_high=hi,
        n=len(y),
        extra={
            "mean_treated": m1,
            "mean_control": m0,
            "n_treated": float(len(y1)),
            "n_control": float(len(y0)),
        },
    )


def naive_regression(df: pd.DataFrame, treatment: str, outcome: str) -> EstimateResult:
    """OLS regression of outcome on treatment; the slope is the naive ATE."""
    y = df[outcome].to_numpy(dtype=float)
    x = sm.add_constant(df[treatment].to_numpy(dtype=float))
    res = sm.OLS(y, x).fit()
    ate = float(res.params[1])
    se = float(res.bse[1])
    lo, hi = normal_ci(ate, se)
    return EstimateResult(
        estimator="naive_regression",
        ate=ate,
        se=se,
        ci_low=lo,
        ci_high=hi,
        n=len(y),
        extra={"pvalue": float(res.pvalues[1])},
    )
