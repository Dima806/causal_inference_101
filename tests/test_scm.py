"""The SCM ground truth: simulated data matches the planted effect under do()."""

from __future__ import annotations

from src.config import Settings
from src.graphs.backdoor import find_backdoor_set
from src.scm.interventions import do_ate, interventional_means
from src.scm.simulate import Dataset


def test_graphs_are_dags(medical: Dataset, marketing: Dataset, collider: Dataset) -> None:
    for ds in (medical, marketing, collider):
        assert ds.graph.is_dag()


def test_observed_hides_potential_outcomes(medical: Dataset) -> None:
    cols = set(medical.observed().columns)
    assert {"y0", "y1", "ps_true"}.isdisjoint(cols)
    assert {"severity", "treatment", "recovery"} <= cols


def test_medical_do_matches_planted_truth(medical: Dataset, settings: Settings) -> None:
    ate = do_ate("medical", settings=settings)
    assert abs(ate - medical.true_ate) < 0.01
    # the do() average also matches the in-sample potential-outcome contrast
    assert abs(ate - medical.true_ate_sample) < 0.02


def test_treatment_helps_every_unit(medical: Dataset) -> None:
    # shared-noise potential outcomes with a positive effect => Y(1) >= Y(0) always
    assert (medical.data["y1"] >= medical.data["y0"]).all()
    assert medical.true_ate > 0.1


def test_interventional_means_ordered(medical: Dataset, settings: Settings) -> None:
    means = interventional_means("medical", settings=settings)
    assert means["do_1"] > means["do_0"]
    assert abs(means["ate"] - (means["do_1"] - means["do_0"])) < 1e-9


def test_collider_has_no_true_effect(collider: Dataset, settings: Settings) -> None:
    assert collider.true_ate == 0.0
    assert abs(do_ate("collider", settings=settings)) < 0.01


def test_marketing_do_matches_truth(marketing: Dataset, settings: Settings) -> None:
    assert abs(do_ate("marketing", settings=settings) - marketing.true_ate) < 0.01


def test_backdoor_set_is_the_confounder(medical: Dataset) -> None:
    assert find_backdoor_set(medical.graph) == {"severity"}
