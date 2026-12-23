"""Backdoor adjustment by stratification, by hand.

Split on the adjustment set, estimate the effect *within* each stratum, then
recombine weighting by stratum size (standardization):

    ATE = sum_z  P(Z = z) * ( E[Y | T=1, Z=z] - E[Y | T=0, Z=z] ).

When the adjustment set is the confounder, the paradox dissolves and the
planted effect reappears. When it is a collider, this same machinery
*manufactures* bias — the method is agnostic; the graph decides.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import EstimateResult, normal_ci


def _stratum_keys(df: pd.DataFrame, adjust: list[str], n_bins: int) -> pd.DataFrame:
    """Discretize the adjustment columns into stratum keys (quantile-bin floats)."""
    keys = {}
    for col in adjust:
        s = df[col]
        if pd.api.types.is_float_dtype(s):
            codes = pd.qcut(s, q=n_bins, labels=False, duplicates="drop")
            keys[col] = codes.astype(int)
        else:
            keys[col] = s.astype(int)
    return pd.DataFrame(keys, index=df.index)


def stratify_ate(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    adjust: list[str],
    n_bins: int = 5,
) -> EstimateResult:
    """Standardized ATE adjusting for ``adjust`` (binned if continuous)."""
    if not adjust:  # nothing to adjust for -> identical to a plain difference in means
        t = df[treatment].to_numpy()
        y = df[outcome].to_numpy(dtype=float)
        m1, m0 = float(y[t == 1].mean()), float(y[t == 0].mean())
        ate = m1 - m0
        se = float(
            np.sqrt(
                y[t == 1].var(ddof=1) / (t == 1).sum() + y[t == 0].var(ddof=1) / (t == 0).sum()
            )
        )
        lo, hi = normal_ci(ate, se)
        return EstimateResult("stratification", ate, se, lo, hi, len(y), {"n_strata": 1.0})

    keys = _stratum_keys(df, adjust, n_bins)
    work = pd.DataFrame(
        {"_t": df[treatment].to_numpy(), "_y": df[outcome].to_numpy(dtype=float)},
        index=df.index,
    )
    for col in keys.columns:
        work[col] = keys[col].to_numpy()

    total = len(work)
    used_mass = 0
    diffs: list[float] = []
    weights: list[float] = []
    variances: list[float] = []
    n_strata = 0

    for _, sub in work.groupby(list(keys.columns), sort=True):
        n_strata += 1
        t = sub["_t"].to_numpy()
        y = sub["_y"].to_numpy()
        n1 = int((t == 1).sum())
        n0 = int((t == 0).sum())
        if n1 == 0 or n0 == 0:  # positivity violated in this stratum -> drop it
            continue
        y1, y0 = y[t == 1], y[t == 0]
        diffs.append(float(y1.mean() - y0.mean()))
        variances.append(float(y1.var(ddof=1) / n1 + y0.var(ddof=1) / n0))
        weights.append(float(len(sub)))
        used_mass += len(sub)

    if not diffs:
        raise ValueError("No stratum had both treated and control units (positivity failure)")

    w = np.array(weights) / used_mass
    d = np.array(diffs)
    v = np.array(variances)
    ate = float((w * d).sum())
    se = float(np.sqrt((w**2 * v).sum()))
    lo, hi = normal_ci(ate, se)
    return EstimateResult(
        estimator="stratification",
        ate=ate,
        se=se,
        ci_low=lo,
        ci_high=hi,
        n=total,
        extra={
            "n_strata": float(n_strata),
            "n_strata_used": float(len(diffs)),
            "dropped_fraction": float(1.0 - used_mass / total),
        },
    )
