"""Reading the graph: which variables to adjust for.

The whole discipline turns on telling three roles apart relative to the
treatment ``T`` and outcome ``Y``:

* **confounder** — a common cause of ``T`` and ``Y`` (adjust for it),
* **collider**   — a common effect of ``T`` and ``Y`` (never adjust for it),
* **mediator**   — a variable on the causal path ``T -> ... -> Y`` (leave it
  alone for the total effect).

A set ``Z`` satisfies the **backdoor criterion** for ``(T, Y)`` when it
contains no descendant of ``T`` and blocks every backdoor path — equivalently,
``T`` and ``Y`` are d-separated given ``Z`` once the arrows *out of* ``T`` are
removed. Adjusting for such a ``Z`` identifies the causal effect.
"""

from __future__ import annotations

from collections.abc import Iterable

import networkx as nx

from ..scm.graph import CausalGraph


def classify(graph: CausalGraph, node: str) -> str:
    """Label ``node`` as 'confounder', 'collider', 'mediator', or 'other'."""
    t, y = graph.treatment, graph.outcome
    if node in (t, y):
        return "treatment" if node == t else "outcome"
    anc_t, anc_y = graph.ancestors(t), graph.ancestors(y)
    desc_t, desc_y = graph.descendants(t), graph.descendants(y)
    if node in desc_t and node in anc_y:
        return "mediator"  # on a directed path T -> ... -> Y
    if node in anc_t and node in anc_y:
        return "confounder"  # common cause
    if node in desc_t and node in desc_y:
        return "collider"  # common effect
    return "other"


def satisfies_backdoor(graph: CausalGraph, adjust: Iterable[str]) -> bool:
    """Does ``adjust`` satisfy the backdoor criterion for (treatment, outcome)?"""
    t, y = graph.treatment, graph.outcome
    z = set(adjust)
    if z & graph.descendants(t):  # may not condition on a descendant of T
        return False
    mutilated = graph.without_outgoing(t)
    return bool(nx.is_d_separator(mutilated, {t}, {y}, z))


def find_backdoor_set(graph: CausalGraph) -> set[str]:
    """Return a valid backdoor adjustment set (empty set preferred if it works)."""
    confounders = {n for n in graph.covariates() if classify(graph, n) == "confounder"}
    for candidate in (set(), confounders):
        if satisfies_backdoor(graph, candidate):
            return candidate
    # Fallback: the non-descendants of the treatment, if they block the paths.
    non_desc = set(graph.covariates()) - graph.descendants(graph.treatment)
    if satisfies_backdoor(graph, non_desc):
        return non_desc
    raise ValueError("No backdoor set found; the effect may not be identifiable from this graph")


def describe(graph: CausalGraph) -> dict[str, object]:
    """A JSON-friendly summary: each covariate's role and the adjustment set."""
    roles = {n: classify(graph, n) for n in graph.covariates()}
    backdoor = sorted(find_backdoor_set(graph))
    colliders = sorted(n for n, r in roles.items() if r == "collider")
    return {
        "treatment": graph.treatment,
        "outcome": graph.outcome,
        "covariate_roles": roles,
        "backdoor_set": backdoor,
        "do_not_adjust": colliders,
        "adjusting_for_collider_valid": {
            c: satisfies_backdoor(graph, backdoor + [c]) for c in colliders
        },
    }
