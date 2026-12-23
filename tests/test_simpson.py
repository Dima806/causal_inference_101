"""Simpson's paradox: the naive estimate flips sign under planted confounding."""

from __future__ import annotations

from src.estimators.naive import naive_ate, naive_regression
from src.scm.simulate import Dataset


def test_naive_estimate_is_negative(medical: Dataset) -> None:
    naive = naive_ate(medical.observed(), medical.treatment, medical.outcome)
    assert naive.ate < -0.03  # confidently the wrong sign


def test_sign_is_flipped_relative_to_truth(medical: Dataset) -> None:
    naive = naive_ate(medical.observed(), medical.treatment, medical.outcome)
    assert medical.true_ate > 0.0
    assert naive.ate * medical.true_ate < 0.0  # opposite signs


def test_naive_ci_excludes_the_truth(medical: Dataset) -> None:
    # not merely "no effect" — the interval is tight and on the wrong side.
    naive = naive_ate(medical.observed(), medical.treatment, medical.outcome)
    assert not naive.covers(medical.true_ate)
    assert naive.ci_high < 0.0


def test_treatment_helps_within_every_stratum(medical: Dataset) -> None:
    df = medical.observed()
    for sev in (0, 1):
        sub = df[df["severity"] == sev]
        treated = sub.loc[sub["treatment"] == 1, "recovery"].mean()
        control = sub.loc[sub["treatment"] == 0, "recovery"].mean()
        assert treated > control  # helps in each subgroup, yet hurts overall


def test_naive_regression_agrees_with_difference_in_means(medical: Dataset) -> None:
    dm = naive_ate(medical.observed(), medical.treatment, medical.outcome)
    reg = naive_regression(medical.observed(), medical.treatment, medical.outcome)
    assert abs(dm.ate - reg.ate) < 1e-9  # OLS slope == difference in means
