"""Backdoor adjustment by stratification recovers the planted effect."""

from __future__ import annotations

from src.estimators.regression_adjust import g_formula_ate
from src.estimators.stratification import stratify_ate
from src.scm.simulate import Dataset


def test_stratification_recovers_truth(medical: Dataset) -> None:
    est = stratify_ate(medical.observed(), medical.treatment, medical.outcome, medical.confounders)
    assert est.ate > 0.0  # sign restored
    assert abs(est.ate - medical.true_ate) < 0.03
    assert est.covers(medical.true_ate)  # 95% CI contains the truth


def test_g_formula_recovers_truth(medical: Dataset) -> None:
    est = g_formula_ate(
        medical.observed(), medical.treatment, medical.outcome, medical.confounders, n_boot=120
    )
    assert est.ate > 0.0
    assert abs(est.ate - medical.true_ate) < 0.03


def test_stratification_uses_every_stratum(medical: Dataset) -> None:
    est = stratify_ate(medical.observed(), medical.treatment, medical.outcome, medical.confounders)
    assert est.extra["n_strata_used"] == 2.0  # mild + severe
    assert est.extra["dropped_fraction"] == 0.0  # good overlap, nothing dropped
