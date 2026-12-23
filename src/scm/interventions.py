"""The ``do(T = t)`` operator: the interventional distribution = ground truth.

Where :mod:`src.scm.simulate` draws data from the *observational* world (with a
confounded assignment mechanism), the ``do`` operator reaches in and *sets* the
treatment for the whole population, then averages the outcome over the natural
covariate distribution. That average is ``E[Y | do(T = t)]``, and the gap

    ATE = E[Y | do(T = 1)] - E[Y | do(T = 0)]

is the causal effect — a quantity about a world we never observe, which is
exactly why no amount of fitting the observational data can recover it without
the right adjustment.
"""

from __future__ import annotations

import numpy as np

from ..config import Settings
from .simulate import build

_DO_N = 200_000  # large sample so the Monte-Carlo interventional means are tight


def do_mean(
    name: str,
    treatment_value: int,
    settings: Settings | None = None,
    n: int = _DO_N,
    seed: int | None = None,
    **overrides: float,
) -> float:
    """``E[Y | do(T = treatment_value)]`` by forcing T and averaging the outcome."""
    rng = np.random.default_rng(seed) if seed is not None else None
    ds = build(name, settings=settings, rng=rng, n=n, force_treatment=treatment_value, **overrides)
    return float(ds.data[ds.outcome].mean())


def do_ate(
    name: str,
    settings: Settings | None = None,
    n: int = _DO_N,
    seed: int | None = None,
    **overrides: float,
) -> float:
    """The interventional ATE, ``E[Y | do(1)] - E[Y | do(0)]``.

    Both arms are drawn from the same seed, so the covariates and noise match
    across arms and the estimate is the paired (low-variance) ground truth.
    """
    base = settings.seed if settings is not None else 20240501
    arm_seed = seed if seed is not None else base
    m1 = do_mean(name, 1, settings=settings, n=n, seed=arm_seed, **overrides)
    m0 = do_mean(name, 0, settings=settings, n=n, seed=arm_seed, **overrides)
    return m1 - m0


def interventional_means(
    name: str,
    settings: Settings | None = None,
    n: int = _DO_N,
    seed: int | None = None,
    **overrides: float,
) -> dict[str, float]:
    """Both interventional means and their difference, as a small dict."""
    base = settings.seed if settings is not None else 20240501
    arm_seed = seed if seed is not None else base
    m1 = do_mean(name, 1, settings=settings, n=n, seed=arm_seed, **overrides)
    m0 = do_mean(name, 0, settings=settings, n=n, seed=arm_seed, **overrides)
    return {"do_1": m1, "do_0": m0, "ate": m1 - m0}
