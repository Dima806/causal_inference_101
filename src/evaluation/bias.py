"""Bias: the estimate versus the planted truth.

Because the data come from a known SCM, every estimate can be scored against
the truth it was built to recover — which is the whole point of the project.
"""

from __future__ import annotations

from ..estimators.base import EstimateResult


def bias(result: EstimateResult | float, truth: float) -> float:
    """Signed bias ``estimate - truth``."""
    estimate = result.ate if isinstance(result, EstimateResult) else float(result)
    return estimate - truth


def relative_bias(result: EstimateResult | float, truth: float) -> float:
    """Bias as a fraction of the truth (NaN if the truth is zero)."""
    if truth == 0:
        return float("nan")
    return bias(result, truth) / abs(truth)


def covers(result: EstimateResult, truth: float) -> bool:
    """Whether the 95% interval contains the truth."""
    return result.covers(truth)


def summarize(result: EstimateResult, truth: float) -> dict[str, object]:
    """A tidy per-estimator record scored against the truth."""
    return {
        "estimator": result.estimator,
        "ate": result.ate,
        "ci_low": result.ci_low,
        "ci_high": result.ci_high,
        "truth": truth,
        "bias": bias(result, truth),
        "covers_truth": covers(result, truth),
    }
