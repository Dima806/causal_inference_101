"""A harness that runs several estimators on one dataset and scores each."""

from __future__ import annotations

import pandas as pd

from ..config import Settings
from ..estimators.base import EstimateResult
from ..estimators.naive import naive_ate
from ..estimators.propensity import ipw_ate
from ..estimators.regression_adjust import g_formula_ate
from ..estimators.stratification import stratify_ate
from ..scm.simulate import Dataset, build
from .bias import summarize

DEFAULT_ESTIMATORS = ("naive", "stratification", "ipw", "g_formula")


def run_estimators(
    ds: Dataset,
    adjust: list[str] | None = None,
    include: tuple[str, ...] = DEFAULT_ESTIMATORS,
    n_boot: int = 200,
    n_bins: int = 5,
) -> list[EstimateResult]:
    """Run the requested estimators and return their raw results."""
    df = ds.observed()
    t, y = ds.treatment, ds.outcome
    cols = list(ds.confounders) if adjust is None else list(adjust)
    results: list[EstimateResult] = []
    if "naive" in include:
        results.append(naive_ate(df, t, y))
    if "stratification" in include:
        results.append(stratify_ate(df, t, y, cols, n_bins=n_bins))
    if "ipw" in include:
        results.append(ipw_ate(df, t, y, cols))
    if "g_formula" in include:
        results.append(g_formula_ate(df, t, y, cols, n_boot=n_boot))
    return results


def compare_estimators(
    ds: Dataset,
    adjust: list[str] | None = None,
    include: tuple[str, ...] = DEFAULT_ESTIMATORS,
    n_boot: int = 200,
    n_bins: int = 5,
) -> pd.DataFrame:
    """Tidy table of every estimator scored against the dataset's planted truth."""
    results = run_estimators(ds, adjust=adjust, include=include, n_boot=n_boot, n_bins=n_bins)
    table = pd.DataFrame([summarize(r, ds.true_ate) for r in results])
    table.attrs["true_ate"] = ds.true_ate
    table.attrs["scenario"] = ds.name
    return table


def confounding_sweep(
    name: str,
    settings: Settings,
    grid: list[float] | None = None,
    n_bins: int = 5,
) -> pd.DataFrame:
    """Naive vs backdoor-adjusted estimate as the confounding strength grows.

    The planted truth is unchanged by confounding (it lives in the outcome
    equation), so the truth line is flat while the naive estimate slides down,
    crosses zero, and flips sign — the picture behind Simpson's paradox.
    """
    sweep_grid = settings.sweep.confounding_grid if grid is None else grid
    rows = []
    for c in sweep_grid:
        ds = build(name, settings=settings, confounding=c)
        df = ds.observed()
        naive = naive_ate(df, ds.treatment, ds.outcome).ate
        adjusted = stratify_ate(df, ds.treatment, ds.outcome, ds.confounders, n_bins=n_bins).ate
        rows.append(
            {"confounding": float(c), "naive": naive, "adjusted": adjusted, "truth": ds.true_ate}
        )
    return pd.DataFrame(rows)
