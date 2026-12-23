"""Outcome regression / the g-formula (standardization).

Fit an outcome model ``E[Y | T, X]``, then predict every unit's outcome twice —
once as if treated, once as if untreated — and average the difference:

    ATE = mean_i ( E[Y | T=1, X_i] - E[Y | T=0, X_i] ).

With a correctly specified model this recovers the planted effect. The point
estimate is closed-form; its interval comes from a nonparametric bootstrap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .base import EstimateResult


def _fit_predict(
    df: pd.DataFrame, treatment: str, outcome: str, covariates: list[str], binary: bool
) -> float:
    cols = [treatment, *covariates]
    x = sm.add_constant(df[cols].to_numpy(dtype=float), has_constant="add")
    y = df[outcome].to_numpy(dtype=float)
    model = sm.Logit(y.astype(int), x).fit(disp=0) if binary else sm.OLS(y, x).fit()

    d1 = df.copy()
    d1[treatment] = 1
    d0 = df.copy()
    d0[treatment] = 0
    x1 = sm.add_constant(d1[cols].to_numpy(dtype=float), has_constant="add")
    x0 = sm.add_constant(d0[cols].to_numpy(dtype=float), has_constant="add")
    return float(np.asarray(model.predict(x1)).mean() - np.asarray(model.predict(x0)).mean())


def g_formula_ate(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    covariates: list[str],
    n_boot: int = 200,
    seed: int = 0,
) -> EstimateResult:
    """Standardized ATE via an outcome model, with a bootstrap interval."""
    y = df[outcome].to_numpy(dtype=float)
    binary = bool(set(np.unique(y)).issubset({0.0, 1.0}))
    ate = _fit_predict(df, treatment, outcome, covariates, binary)

    se = float("nan")
    lo = hi = float("nan")
    if n_boot and n_boot > 0:
        rng = np.random.default_rng(seed)
        n = len(df)
        boot = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            boot[b] = _fit_predict(df.iloc[idx], treatment, outcome, covariates, binary)
        se = float(boot.std(ddof=1))
        lo, hi = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))

    return EstimateResult(
        estimator="g_formula",
        ate=ate,
        se=se,
        ci_low=lo,
        ci_high=hi,
        n=len(df),
        extra={"n_boot": float(n_boot)},
    )
