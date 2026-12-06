"""Chapters 3–4 & Annex A: Chinese Postman Problem (Route Inspection) Solver.

Recreates the graph algorithms written in Annex A of the report:
- Undirected weighted graph representation ``G = [S, A]``
- ``Dijkstra``, ``poid``, ``voisin``, ``min_distance``
- ``sommet_impaire``, ``distance_liaison_impaire`` (greedy odd-vertex pairing heuristic)
- ``somme_arete``, ``distance_a_parcourir``
Also provides an exact minimum-weight perfect matching solver for small graphs (such as
the Chapter 3.4 benchmark graph) and extrapolates the Compiègne forest sub-sector tour
to the full forest area (Chapter 4.4–4.5).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Graph = list[list[Any]]  # [S, A] where S = list[str], A = list[[u, v, weight]]

DEFAULT_SUBGRAPH_JSON = (
    Path(__file__).resolve().parent.parent / "data" / "graph" / "forest_subgraph.json"
)

# Benchmark non-Eulerian graph from Chapter 3.4 & Section 4.1 (expected tour = 25)
EXAMPLE_GRAPH: Graph = [
    ["A", "B", "C", "D", "E", "F"],
    [
        ["A", "B", 1],
        ["A", "C", 2],
        ["A", "D", 2],
        ["D", "E", 2],
        ["E", "C", 7],
        ["E", "F", 3],
        ["F", "C", 2],
    ],
]

# Scaling & uncertainty constants from Chapter 4.5
SUBSECTOR_TRAIL_PIXELS = 66_699
FULL_FOREST_TRAIL_PIXELS = 1_156_498
SCALE_FACTOR_SUBSECTOR_TO_FULL = round(FULL_FOREST_TRAIL_PIXELS / SUBSECTOR_TRAIL_PIXELS)  # 17
PER_EDGE_MEASUREMENT_UNCERTAINTY_M = 2.0


@dataclass(frozen=True)
class ChinesePostmanReportEstimate:
    """Full-forest extrapolation and weighted tour estimate (Chapter 4.5)."""

    num_vertices: int
    num_edges: int
    num_odd_vertices: int
    edge_weight_sum_m: float
    odd_matching_sum_m: float
    subgraph_tour_m: float
    subgraph_uncertainty_m: float
    extrapolated_tour_km: float
    extrapolated_uncertainty_km: float
    final_weighted_tour_km: float
    final_weighted_uncertainty_km: float


# ---------------------------------------------------------------------------
# Original Annex A functions (recreated & hardened against edge cases)
# ---------------------------------------------------------------------------


def poid(G: Graph, sommet1: str, sommet2: str) -> float:
    """Return the shortest direct edge weight between ``sommet1`` and ``sommet2``, or -1."""
    best: float | None = None
    for arrete in G[1]:
        if (arrete[0] == sommet1 and arrete[1] == sommet2) or (
            arrete[1] == sommet1 and arrete[0] == sommet2
        ):
            w = float(arrete[2])
            if best is None or w < best:
                best = w
    return best if best is not None else -1.0


def voisin(G: Graph, sommet: str) -> list[str]:
    """Return the list of neighboring vertices adjacent to ``sommet``."""
    voisins: list[str] = []
    for arrete in G[1]:
        if arrete[0] == sommet and arrete[1] not in voisins:
            voisins.append(arrete[1])
        elif arrete[1] == sommet and arrete[0] not in voisins:
            voisins.append(arrete[0])
    return voisins


def min_distance(liste_sommet: list[str], distance: dict[str, float]) -> str:
    """Return the vertex in ``liste_sommet`` with the minimum tentative ``distance``."""
    sommet_min = liste_sommet[0]
    min_val = distance[sommet_min]
    for sommet in liste_sommet[1:]:
        if distance[sommet] < min_val:
            min_val = distance[sommet]
            sommet_min = sommet
    return sommet_min


def Dijkstra(G: Graph, sommet_debut: str, sommet_fin: str) -> float:
    """Compute shortest-path distance between ``sommet_debut`` and ``sommet_fin`` (Annex A)."""
    S = G[0].copy()
    distance: dict[str, float] = {sommet: 1_000_000_000.0 for sommet in S}
    distance[sommet_debut] = 0.0
    liste_sommet_a_parcourir = S

    while liste_sommet_a_parcourir:
        sommet1 = min_distance(liste_sommet_a_parcourir, distance)
        liste_sommet_a_parcourir.remove(sommet1)
        if sommet1 == sommet_fin:
            break
        for sommet2 in voisin(G, sommet1):
            w = poid(G, sommet1, sommet2)
            if w >= 0 and distance[sommet2] > distance[sommet1] + w:
                distance[sommet2] = distance[sommet1] + w
    return distance[sommet_fin]


def _dijkstra_single_source(G: Graph, source: str) -> dict[str, float]:
    """Compute shortest-path distances from ``source`` to all vertices in one pass."""
    adj: dict[str, list[tuple[str, float]]] = {s: [] for s in G[0]}
    for u, v, w in G[1]:
        adj.setdefault(u, []).append((v, float(w)))
        adj.setdefault(v, []).append((u, float(w)))

    distance: dict[str, float] = {s: float("inf") for s in adj}
    distance[source] = 0.0
    unvisited = list(adj.keys())

    while unvisited:
        u = min_distance(unvisited, distance)
        unvisited.remove(u)
        if distance[u] == float("inf"):
            break
        for v, w in adj[u]:
            if distance[v] > distance[u] + w:
                distance[v] = distance[u] + w
    return distance


def sommet_impaire(G: Graph) -> list[str]:
    """Return vertices of odd degree in the order they appear in ``G[0]``."""
    liste_iteration: dict[str, int] = {sommet: 0 for sommet in G[0]}
    for arete in G[1]:
        liste_iteration[arete[0]] = liste_iteration.get(arete[0], 0) + 1
        liste_iteration[arete[1]] = liste_iteration.get(arete[1], 0) + 1

    return [sommet for sommet in G[0] if liste_iteration[sommet] % 2 != 0]


def distance_liaison_impaire(G: Graph) -> float:
    """Greedy odd-degree vertex pairing heuristic using shortest paths (Annex A)."""
    sommet_imp = sommet_impaire(G)
    distance = 0.0

    while len(sommet_imp) >= 2:
        dists = _dijkstra_single_source(G, sommet_imp[0])
        minimum = dists[sommet_imp[1]]
        indice = 1
        for i in range(1, len(sommet_imp)):
            distance2 = dists[sommet_imp[i]]
            if distance2 < minimum:
                minimum = distance2
                indice = i
        distance += minimum
        sommet_imp.pop(indice)
        sommet_imp.pop(0)

    return distance


def somme_arete(G: Graph) -> float:
    """Return the sum of all edge weights in ``G``."""
    return float(sum(arete[2] for arete in G[1]))


def distance_a_parcourir(G: Graph) -> float:
    """Return total traversal distance passing through every edge at least once (greedy)."""
    return distance_liaison_impaire(G) + somme_arete(G)


# ---------------------------------------------------------------------------
# Exact Minimum-Weight Odd Matching (for small benchmark graphs, Chapter 3.4)
# ---------------------------------------------------------------------------


def exact_odd_matching_distance(G: Graph) -> float:
    """Exact minimum-weight perfect matching over odd-degree vertices (bitmask DP)."""
    odds = sommet_impaire(G)
    k = len(odds)
    if k == 0:
        return 0.0
    if k > 22:
        raise ValueError(f"Exact bitmask matching is exponential for {k} odd vertices; use greedy heuristic.")

    pair_dist = [[0.0] * k for _ in range(k)]
    for i, u in enumerate(odds):
        d = _dijkstra_single_source(G, u)
        for j in range(i + 1, k):
            pair_dist[i][j] = pair_dist[j][i] = d[odds[j]]

    full_mask = (1 << k) - 1
    memo: dict[int, float] = {0: 0.0}

    def solve(mask: int) -> float:
        if mask in memo:
            return memo[mask]
        # Pick lowest set bit i and try pairing it with every other set bit j
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        rem_without_i = mask ^ lsb
        best = float("inf")
        m = rem_without_i
        while m:
            lsb_j = m & -m
            j = lsb_j.bit_length() - 1
            cand = pair_dist[i][j] + solve(rem_without_i ^ lsb_j)
            if cand < best:
                best = cand
            m ^= lsb_j
        memo[mask] = best
        return best

    return solve(full_mask)


def exact_chinese_postman_distance(G: Graph) -> float:
    """Exact Chinese Postman shortest closed walk length for small graphs."""
    return somme_arete(G) + exact_odd_matching_distance(G)


# ---------------------------------------------------------------------------
# Forest Subgraph Loading & Full-Forest Extrapolation (Chapter 4.4–4.5)
# ---------------------------------------------------------------------------


def load_graph_json(json_path: Path | str = DEFAULT_SUBGRAPH_JSON) -> Graph:
    """Load ``{"nodes": [...], "edges": [[u, v, w], ...]}`` into ``G = [S, A]``."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    return [list(data["nodes"]), [list(edge) for edge in data["edges"]]]


def extrapolate_to_full_forest(
    G: Graph,
    cumulative_trail_distance_km: float = 1059.4,
    cumulative_trail_uncertainty_km: float = 110.6,
    scale_factor: int = SCALE_FACTOR_SUBSECTOR_TO_FULL,
) -> ChinesePostmanReportEstimate:
    """Run Chinese Postman on ``G`` and extrapolate to the full forest (Chapter 4.5)."""
    odds = sommet_impaire(G)
    edge_sum = somme_arete(G)
    odd_sum = distance_liaison_impaire(G)
    subgraph_tour_m = edge_sum + odd_sum

    num_edges = len(G[1])
    # Report eq. (Chapter 4.5): Delta_subgraph = num_edges * 2 * 2 m
    subgraph_unc_m = num_edges * 2.0 * PER_EDGE_MEASUREMENT_UNCERTAINTY_M

    extrapolated_km = (subgraph_tour_m * scale_factor) / 1000.0
    extrapolated_unc_km = (subgraph_unc_m * scale_factor) / 1000.0

    # Weighted estimate C = (2 * P + D) / 3 (Chapter 4.5)
    final_c_km = (2.0 * extrapolated_km + cumulative_trail_distance_km) / 3.0
    final_c_unc_km = (2.0 * extrapolated_unc_km + cumulative_trail_uncertainty_km) / 3.0

    return ChinesePostmanReportEstimate(
        num_vertices=len(G[0]),
        num_edges=num_edges,
        num_odd_vertices=len(odds),
        edge_weight_sum_m=edge_sum,
        odd_matching_sum_m=odd_sum,
        subgraph_tour_m=subgraph_tour_m,
        subgraph_uncertainty_m=subgraph_unc_m,
        extrapolated_tour_km=extrapolated_km,
        extrapolated_uncertainty_km=extrapolated_unc_km,
        final_weighted_tour_km=final_c_km,
        final_weighted_uncertainty_km=final_c_unc_km,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Chinese Postman (Route Inspection) solver on the Compiègne forest graph."
    )
    parser.add_argument(
        "--graph",
        type=Path,
        default=DEFAULT_SUBGRAPH_JSON,
        help="Path to the Compiègne forest subgraph JSON file.",
    )
    args = parser.parse_args()

    print("=== Chapter 3.4 Benchmark Toy Graph Verification ===")
    ex_odds = sommet_impaire(EXAMPLE_GRAPH)
    ex_greedy = distance_a_parcourir(EXAMPLE_GRAPH)
    ex_exact = exact_chinese_postman_distance(EXAMPLE_GRAPH)
    print(f"Odd-degree vertices : {ex_odds}")
    print(f"Sum of edge weights : {somme_arete(EXAMPLE_GRAPH):.0f}")
    print(f"Greedy tour length  : {ex_greedy:.0f} (Exact optimal: {ex_exact:.0f}; Report expected: 25)\n")

    if args.graph.exists():
        G = load_graph_json(args.graph)
        est = extrapolate_to_full_forest(G)
        print("=== Chapter 4: Compiègne Forest Sub-Sector & Full Extrapolation ===")
        print(f"Subgraph size                : {est.num_vertices} vertices, {est.num_edges} edges ({est.num_odd_vertices} odd-degree)")
        print(f"Subgraph cumulative edges    : {est.edge_weight_sum_m:,.0f} m")
        print(f"Greedy odd-vertex matching   : +{est.odd_matching_sum_m:,.0f} m")
        print(f"Subgraph Chinese Postman tour: {est.subgraph_tour_m:,.0f} ± {est.subgraph_uncertainty_m:,.0f} m")
        print(f"Full-forest upper bound (x17): {est.extrapolated_tour_km:,.3f} ± {est.extrapolated_uncertainty_km:.3f} km")
        print(f"Final weighted estimate (C)  : {est.final_weighted_tour_km:,.1f} ± {est.final_weighted_uncertainty_km:.3f} km")
    else:
        print(f"Subgraph file not found at {args.graph}")


if __name__ == "__main__":
    main()
