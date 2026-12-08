"""Probe transformed-LP robustness and the explicitly enabled small direct fallback.

The default solver must return either a verified solution or a structured
failure. With fallback='direct_small', small cases use the original vertex LP
only when the transformed route fails recovery/verification/solver status.

Run: python validation/extreme_transform_fallback.py
"""
from __future__ import annotations

import random
import networkx as nx
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from thesis01 import solve_inverse_cactus


def main() -> None:
    rng = random.Random(10112026)
    cases = 200
    default_success = 0
    default_failure = 0
    default_exceptions = 0
    fallback_success = 0
    fallback_used = 0
    fallback_failure = 0

    for _ in range(cases):
        n = rng.randint(3, 16)
        graph = nx.cycle_graph(n)
        for u, v in graph.edges():
            graph[u][v]["length"] = 10 ** rng.uniform(-6, 6)
        weights = {v: 10 ** rng.uniform(-6, 6) for v in graph}
        lower = {v: 0.0 for v in graph}
        upper = {v: 2.0 * weights[v] + 1e-4 for v in graph}
        target = rng.randrange(n)

        try:
            default = solve_inverse_cactus(
                graph, target, weights, lower, upper, mode="sparse"
            )
        except Exception:
            default_exceptions += 1
            continue
        if default["success"]:
            default_success += 1
        else:
            default_failure += 1

        recovered = solve_inverse_cactus(
            graph, target, weights, lower, upper,
            mode="sparse", fallback="direct_small", fallback_max_nodes=50
        )
        if recovered["success"]:
            fallback_success += 1
            if recovered.get("fallback_used") == "direct_vertex_lp":
                fallback_used += 1
        else:
            fallback_failure += 1

    print(f"Cases: {cases}")
    print(f"Default transformed successes: {default_success}")
    print(f"Default structured failures: {default_failure}")
    print(f"Default uncaught exceptions: {default_exceptions}")
    print(f"Explicit direct-small successes: {fallback_success}")
    print(f"Direct LP fallback actually used: {fallback_used}")
    print(f"Explicit fallback failures: {fallback_failure}")

    if default_exceptions or fallback_failure or fallback_success != cases:
        raise SystemExit("Stress probe failed.")
    print("Result: PASS")


if __name__ == "__main__":
    main()
