"""The causal DAG, from scratch on top of ``networkx``.

A :class:`CausalGraph` is a directed acyclic graph plus the names of the
treatment and outcome nodes and a role label / position for each node (used by
the backdoor logic in :mod:`src.graphs.backdoor` and by the plots). The three
scenario graphs mirror exactly the structural equations in
:mod:`src.scm.simulate`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

Position = tuple[float, float]


@dataclass
class CausalGraph:
    """A DAG annotated with treatment/outcome roles and plot positions."""

    g: nx.DiGraph
    treatment: str
    outcome: str
    roles: dict[str, str] = field(default_factory=dict)
    positions: dict[str, Position] = field(default_factory=dict)

    # --- structure -------------------------------------------------------
    @property
    def nodes(self) -> list[str]:
        return list(self.g.nodes)

    @property
    def edges(self) -> list[tuple[str, str]]:
        return [(str(u), str(v)) for u, v in self.g.edges]

    def parents(self, node: str) -> list[str]:
        return [str(p) for p in self.g.predecessors(node)]

    def children(self, node: str) -> list[str]:
        return [str(c) for c in self.g.successors(node)]

    def ancestors(self, node: str) -> set[str]:
        return {str(a) for a in nx.ancestors(self.g, node)}

    def descendants(self, node: str) -> set[str]:
        return {str(d) for d in nx.descendants(self.g, node)}

    def is_dag(self) -> bool:
        return bool(nx.is_directed_acyclic_graph(self.g))

    def without_outgoing(self, node: str) -> nx.DiGraph:
        """Copy of the graph with the edges *out of* ``node`` removed.

        This is the "mutilated" graph used to test the backdoor criterion:
        deleting the arrows leaving the treatment leaves exactly the backdoor
        paths, so d-separation of treatment and outcome in it means every
        backdoor path is blocked.
        """
        h: nx.DiGraph = self.g.copy()
        h.remove_edges_from(list(self.g.out_edges(node)))
        return h

    def covariates(self) -> list[str]:
        """Every node that is neither the treatment nor the outcome."""
        return [n for n in self.nodes if n not in (self.treatment, self.outcome)]


def _build(
    edges: list[tuple[str, str]],
    treatment: str,
    outcome: str,
    roles: dict[str, str],
    positions: dict[str, Position],
) -> CausalGraph:
    g = nx.DiGraph()
    g.add_edges_from(edges)
    cg = CausalGraph(g=g, treatment=treatment, outcome=outcome, roles=roles, positions=positions)
    if not cg.is_dag():
        raise ValueError("Structural graph is not acyclic")
    return cg


def medical_graph() -> CausalGraph:
    """severity -> treatment, severity -> recovery, treatment -> recovery."""
    return _build(
        edges=[
            ("severity", "treatment"),
            ("severity", "recovery"),
            ("treatment", "recovery"),
        ],
        treatment="treatment",
        outcome="recovery",
        roles={"severity": "confounder", "treatment": "treatment", "recovery": "outcome"},
        positions={"severity": (0.5, 1.0), "treatment": (0.0, 0.0), "recovery": (1.0, 0.0)},
    )


def marketing_graph() -> CausalGraph:
    """engagement -> promo, engagement -> purchase, promo -> purchase."""
    return _build(
        edges=[
            ("engagement", "promo"),
            ("engagement", "purchase"),
            ("promo", "purchase"),
        ],
        treatment="promo",
        outcome="purchase",
        roles={"engagement": "confounder", "promo": "treatment", "purchase": "outcome"},
        positions={"engagement": (0.5, 1.0), "promo": (0.0, 0.0), "purchase": (1.0, 0.0)},
    )


def collider_graph() -> CausalGraph:
    """treatment -> collider <- outcome (treatment and outcome not otherwise linked)."""
    return _build(
        edges=[
            ("treatment", "collider"),
            ("outcome", "collider"),
        ],
        treatment="treatment",
        outcome="outcome",
        roles={"treatment": "treatment", "outcome": "outcome", "collider": "collider"},
        positions={"treatment": (0.0, 1.0), "outcome": (1.0, 1.0), "collider": (0.5, 0.0)},
    )


_GRAPHS = {
    "medical": medical_graph,
    "marketing": marketing_graph,
    "collider": collider_graph,
}


def get_graph(name: str) -> CausalGraph:
    if name not in _GRAPHS:
        raise KeyError(f"Unknown scenario graph {name!r}; choose from {sorted(_GRAPHS)}")
    return _GRAPHS[name]()
