"""Adjusting for a collider INTRODUCES a spurious effect where none exists."""

from __future__ import annotations

from src.estimators.naive import naive_ate
from src.estimators.regression_adjust import g_formula_ate
from src.estimators.stratification import stratify_ate
from src.graphs.backdoor import satisfies_backdoor
from src.scm.simulate import Dataset


def test_unadjusted_is_unbiased(collider: Dataset) -> None:
    # treatment is randomized and there is no true effect -> naive is ~0.
    naive = naive_ate(collider.observed(), collider.treatment, collider.outcome)
    assert abs(naive.ate) < 0.05
    assert naive.covers(collider.true_ate)


def test_adjusting_for_collider_creates_bias(collider: Dataset) -> None:
    spurious = stratify_ate(
        collider.observed(), collider.treatment, collider.outcome, ["collider"]
    )
    assert abs(spurious.ate) > 0.08  # an effect conjured from nothing
    assert not spurious.covers(collider.true_ate)


def test_collider_bias_shows_up_in_regression_too(collider: Dataset) -> None:
    spurious = g_formula_ate(
        collider.observed(), collider.treatment, collider.outcome, ["collider"], n_boot=0
    )
    assert abs(spurious.ate) > 0.08


def test_backdoor_criterion_rejects_the_collider(collider: Dataset) -> None:
    assert satisfies_backdoor(collider.graph, [])  # correct set is empty
    assert not satisfies_backdoor(collider.graph, ["collider"])  # collider is a descendant of T
