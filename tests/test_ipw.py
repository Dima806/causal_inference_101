"""Inverse-probability weighting recovers the planted effect."""

from __future__ import annotations

from src.estimators.propensity import estimate_propensity, ipw_ate
from src.scm.simulate import Dataset


def test_ipw_recovers_truth(medical: Dataset) -> None:
    est = ipw_ate(medical.observed(), medical.treatment, medical.outcome, medical.confounders)
    assert est.ate > 0.0
    assert abs(est.ate - medical.true_ate) < 0.03
    assert est.covers(medical.true_ate)


def test_stabilized_and_unstabilized_agree(medical: Dataset) -> None:
    stab = ipw_ate(
        medical.observed(),
        medical.treatment,
        medical.outcome,
        medical.confounders,
        stabilized=True,
    )
    raw = ipw_ate(
        medical.observed(),
        medical.treatment,
        medical.outcome,
        medical.confounders,
        stabilized=False,
    )
    assert abs(stab.ate - raw.ate) < 0.02  # same target, different weighting


def test_propensity_tracks_confounder(medical: Dataset) -> None:
    df = medical.observed()
    ps = estimate_propensity(df, medical.treatment, medical.confounders)
    # severe patients are likelier to be treated by construction
    assert ps[df["severity"].to_numpy() == 1].mean() > ps[df["severity"].to_numpy() == 0].mean()
