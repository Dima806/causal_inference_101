"""Structural causal models: generate data with a KNOWN treatment effect.

Each scenario draws **potential outcomes** ``Y(0)`` and ``Y(1)`` with *shared*
noise, so the per-unit effect ``Y(1) - Y(0)`` is fixed by construction and the
ATE ``E[Y(1) - Y(0)]`` is known exactly. The observed outcome is ``Y(T)`` where
``T`` comes from the (possibly confounded) assignment mechanism. Nothing here
depends on an estimator: this is the planted ground truth everything is
measured against.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit  # numerically stable logistic sigmoid

from ..config import (
    ColliderScenario,
    MarketingScenario,
    MedicalScenario,
    Settings,
    load_settings,
)
from .graph import CausalGraph, collider_graph, marketing_graph, medical_graph

_TRUTH_MC = 400_000  # sample size for the Monte-Carlo population ATE of continuous scenarios


@dataclass
class Dataset:
    """A simulated dataset plus its planted truth and causal graph."""

    name: str
    data: pd.DataFrame
    treatment: str
    outcome: str
    confounders: list[str]
    graph: CausalGraph
    true_ate: float
    true_ate_sample: float
    collider: str | None = None
    propensity_col: str | None = None
    meta: dict[str, float] = field(default_factory=dict)

    def covariates(self) -> list[str]:
        """The true confounders — the correct backdoor adjustment set."""
        return list(self.confounders)

    def observed(self) -> pd.DataFrame:
        """Only the columns an analyst would actually see (no potential outcomes)."""
        hidden = {"y0", "y1", "ps_true"}
        return self.data[[c for c in self.data.columns if c not in hidden]].copy()


def _simulate_medical(
    cfg: MedicalScenario,
    rng: np.random.Generator,
    n: int,
    force_treatment: int | None,
    compute_truth: bool,
) -> Dataset:
    severity = rng.binomial(1, cfg.p_severe, n).astype(int)
    noise = rng.random(n)

    def p_recover(t: float | np.ndarray, s: float | np.ndarray) -> np.ndarray:
        return expit(cfg.y_intercept + cfg.effect * t + cfg.severity_penalty * s)

    p0 = p_recover(0.0, severity)
    p1 = p_recover(1.0, severity)
    y0 = (noise < p0).astype(int)
    y1 = (noise < p1).astype(int)

    ps_true = expit(cfg.t_intercept + cfg.confounding * severity)
    if force_treatment is None:
        treatment = rng.binomial(1, ps_true).astype(int)
    else:
        treatment = np.full(n, int(force_treatment), dtype=int)
    recovery = np.where(treatment == 1, y1, y0)

    data = pd.DataFrame(
        {
            "severity": severity,
            "treatment": treatment,
            "recovery": recovery,
            "y0": y0,
            "y1": y1,
            "ps_true": ps_true,
        }
    )
    if compute_truth:
        q = cfg.p_severe
        pop = (1.0 - q) * float(p_recover(1.0, 0.0) - p_recover(0.0, 0.0)) + q * float(
            p_recover(1.0, 1.0) - p_recover(0.0, 1.0)
        )
    else:
        pop = float("nan")
    return Dataset(
        name="medical",
        data=data,
        treatment="treatment",
        outcome="recovery",
        confounders=["severity"],
        graph=medical_graph(),
        true_ate=pop,
        true_ate_sample=float((y1 - y0).mean()),
        propensity_col="ps_true",
    )


def _simulate_marketing(
    cfg: MarketingScenario,
    rng: np.random.Generator,
    n: int,
    force_treatment: int | None,
    compute_truth: bool,
) -> Dataset:
    engagement = rng.normal(0.0, 1.0, n)
    noise = rng.random(n)

    def p_buy(t: float | np.ndarray, e: float | np.ndarray) -> np.ndarray:
        return expit(cfg.y_intercept + cfg.effect * t + cfg.engagement_on_outcome * e)

    p0 = p_buy(0.0, engagement)
    p1 = p_buy(1.0, engagement)
    y0 = (noise < p0).astype(int)
    y1 = (noise < p1).astype(int)

    ps_true = expit(cfg.t_intercept + cfg.confounding * engagement)
    if force_treatment is None:
        promo = rng.binomial(1, ps_true).astype(int)
    else:
        promo = np.full(n, int(force_treatment), dtype=int)
    purchase = np.where(promo == 1, y1, y0)

    data = pd.DataFrame(
        {
            "engagement": engagement,
            "promo": promo,
            "purchase": purchase,
            "y0": y0,
            "y1": y1,
            "ps_true": ps_true,
        }
    )
    if compute_truth:
        e_big = rng.normal(0.0, 1.0, _TRUTH_MC)
        pop = float((p_buy(1.0, e_big) - p_buy(0.0, e_big)).mean())
    else:
        pop = float("nan")
    return Dataset(
        name="marketing",
        data=data,
        treatment="promo",
        outcome="purchase",
        confounders=["engagement"],
        graph=marketing_graph(),
        true_ate=pop,
        true_ate_sample=float((y1 - y0).mean()),
        propensity_col="ps_true",
    )


def _simulate_collider(
    cfg: ColliderScenario,
    rng: np.random.Generator,
    n: int,
    force_treatment: int | None,
    compute_truth: bool,
) -> Dataset:
    noise = rng.random(n)
    p0 = float(expit(cfg.y_intercept))
    p1 = float(expit(cfg.y_intercept + cfg.effect))
    y0 = (noise < p0).astype(int)
    y1 = (noise < p1).astype(int)

    if force_treatment is None:
        treatment = rng.binomial(1, cfg.p_treat, n).astype(int)
    else:
        treatment = np.full(n, int(force_treatment), dtype=int)
    outcome = np.where(treatment == 1, y1, y0)

    p_k = expit(cfg.k_intercept + cfg.k_treat * treatment + cfg.k_outcome * outcome)
    collider = rng.binomial(1, p_k).astype(int)

    data = pd.DataFrame(
        {"treatment": treatment, "outcome": outcome, "collider": collider, "y0": y0, "y1": y1}
    )
    pop = (p1 - p0) if compute_truth else float("nan")
    return Dataset(
        name="collider",
        data=data,
        treatment="treatment",
        outcome="outcome",
        confounders=[],  # no confounding; the correct adjustment set is EMPTY
        graph=collider_graph(),
        true_ate=pop,
        true_ate_sample=float((y1 - y0).mean()),
        collider="collider",
    )


_SAMPLERS = {
    "medical": _simulate_medical,
    "marketing": _simulate_marketing,
    "collider": _simulate_collider,
}
_SEED_OFFSET = {"medical": 1, "marketing": 2, "collider": 3}


def build(
    name: str,
    settings: Settings | None = None,
    rng: np.random.Generator | None = None,
    n: int | None = None,
    force_treatment: int | None = None,
    **overrides: float,
) -> Dataset:
    """Build a :class:`Dataset` for ``name`` in ``{medical, marketing, collider}``.

    ``overrides`` patch the scenario config (e.g. ``confounding=0.0``) for the
    sweeps and the app. ``force_treatment`` fixes T for everyone (used by the
    ``do()`` operator); it disables the population-truth computation.
    """
    if settings is None:
        settings = load_settings()
    if name not in _SAMPLERS:
        raise KeyError(f"Unknown scenario {name!r}; choose from {sorted(_SAMPLERS)}")
    cfg = getattr(settings.scenarios, name)
    if overrides:
        cfg = cfg.model_copy(update=overrides)
    if rng is None:
        rng = np.random.default_rng(settings.seed + _SEED_OFFSET[name])
    size = n if n is not None else cfg.n
    return _SAMPLERS[name](cfg, rng, size, force_treatment, force_treatment is None)
