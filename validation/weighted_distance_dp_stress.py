"""Stress-test cactus weighted-distance dynamic programming vs Dijkstra.

Uses edge lengths in [1e-6, 1e6] and weights in [1e-9, 1e9].
Run: python validation/weighted_distance_dp_stress.py
"""
from __future__ import annotations

import math
import random
import networkx as nx
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from thesis01.core import _cactus_weighted_distance_sums


def make_random_cactus(rng: random.Random) -> nx.Graph:
    graph = nx.Graph()
    graph.add_node(0)
    existing = [0]
    next_node = 1

    for _ in range(rng.randint(1, 6)):
        attach = rng.choice(existing)
        size = rng.randint(3, 8)
        cycle = [attach]
        for _ in range(size - 1):
            cycle.append(next_node)
            next_node += 1
        for i in range(size):
            graph.add_edge(
                cycle[i], cycle[(i + 1) % size],
                length=10 ** rng.uniform(-6, 6),
            )
        existing.extend(cycle[1:])

    for _ in range(rng.randint(0, 5)):
        attach = rng.choice(existing)
        graph.add_edge(attach, next_node, length=10 ** rng.uniform(-6, 6))
        existing.append(next_node)
        next_node += 1
    return graph


def main() -> None:
    rng = random.Random(91011)
    max_scaled_error = 0.0
    max_absolute_error = 0.0
    cases = 500

    for case in range(cases):
        graph = make_random_cactus(rng)
        weights = {v: 10 ** rng.uniform(-9, 9) for v in graph}
        target = rng.choice(list(graph.nodes()))
        actual = _cactus_weighted_distance_sums(graph, weights, target)

        for source in graph:
            distances = nx.single_source_dijkstra_path_length(
                graph, source=source, weight="length"
            )
            reference = math.fsum(weights[v] * distances[v] for v in graph)
            absolute_error = abs(actual[source] - reference)
            scaled_error = absolute_error / max(1.0, abs(reference))
            max_absolute_error = max(max_absolute_error, absolute_error)
            max_scaled_error = max(max_scaled_error, scaled_error)
            if scaled_error > 1e-8:
                raise AssertionError(
                    f"case={case}, source={source}, scaled_error={scaled_error:.3e}"
                )

    print(f"Cases: {cases}")
    print(f"Maximum absolute error: {max_absolute_error:.6e}")
    print(f"Maximum scaled error: {max_scaled_error:.6e}")
    print("Result: PASS")


if __name__ == "__main__":
    main()
