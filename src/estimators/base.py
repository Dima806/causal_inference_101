"""Shared result type for every estimator.

All estimators return the ATE as a **risk difference** (difference in mean
outcome), so they are directly comparable to the planted truth
``E[Y(1) - Y(0)]`` and to one another.
"""

from __future__ import annotations

from dataclasses import dataclass, field

Z95 = 1.959963984540054  # standard-normal 97.5% quantile


@dataclass
class EstimateResult:
    """One estimator's answer: a point estimate with a 95% interval."""

    estimator: str
    ate: float
    se: float
    ci_low: float
    ci_high: float
    n: int
    extra: dict[str, float] = field(default_factory=dict)

    @property
    def ci(self) -> tuple[float, float]:
        return (self.ci_low, self.ci_high)

    def covers(self, truth: float) -> bool:
        """Does the 95% interval contain ``truth``?"""
        return self.ci_low <= truth <= self.ci_high

    def as_dict(self) -> dict[str, object]:
        return {
            "estimator": self.estimator,
            "ate": self.ate,
            "se": self.se,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n": self.n,
            **self.extra,
        }


def normal_ci(ate: float, se: float, z: float = Z95) -> tuple[float, float]:
    """A symmetric normal-approximation confidence interval."""
    if se <= 0 or se != se:  # non-positive or NaN
        return (float("nan"), float("nan"))
    return (ate - z * se, ate + z * se)
