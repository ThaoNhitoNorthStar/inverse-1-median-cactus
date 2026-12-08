"""Reproducible randomized comparison: transformed Sparse LP vs direct LP.

Run from the repository root:
    python validation/randomized_oracle_check.py
"""
import random
import sys
from pathlib import Path
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thesis01 import solve_inverse_cactus, solve_direct_lp

SEED = 20261109
CASES = 500
MAX_VERTICES = 35
TOL = 1e-7


def make_random_cactus(rng):
    graph = nx.Graph()
    graph.add_node("root")
    existing = ["root"]
    next_node = 0

    for _ in range(rng.randint(0, 5)):
        attach = rng.choice(existing)
        if rng.random() < 0.65:
            size = rng.randint(3, 9)
            cycle = [attach]
            for _ in range(size - 1):
                cycle.append(f"v{next_node}")
                next_node += 1
            for i in range(size):
                length = 10 ** rng.uniform(-2, 2)
                graph.add_edge(cycle[i], cycle[(i + 1) % size], length=length)
            existing.extend(cycle[1:])
        else:
            node = f"v{next_node}"
            next_node += 1
            graph.add_edge(attach, node, length=10 ** rng.uniform(-2, 2))
            existing.append(node)
    return graph


def main():
    rng = random.Random(SEED)
    tested = 0
    max_relative_gap = 0.0
    default_structured_failures = 0
    fallback_used = 0

    while tested < CASES:
        graph = make_random_cactus(rng)
        if len(graph) > MAX_VERTICES:
            continue

        target = rng.choice(list(graph.nodes()))
        weights = {v: 10 ** rng.uniform(-2, 2) for v in graph}
        lower = {v: 0.0 for v in graph}
        upper = {v: 2.0 * weights[v] + 1.0 for v in graph}

        transformed = solve_inverse_cactus(
            graph, target, weights, lower, upper, mode="sparse"
        )
        direct = solve_direct_lp(graph, target, weights, lower, upper)

        if not direct.success:
            if transformed["success"]:
                raise AssertionError(
                    f"Transformed route succeeded while direct LP failed in case {tested}: "
                    f"{direct.message}"
                )
            tested += 1
            continue

        if not transformed["success"]:
            default_structured_failures += 1
            if transformed["status_name"] not in {
                "recovery_failed", "verification_failed",
                "post_verification_failed", "solver_error",
                "infeasible", "transform_or_solver_exception",
            }:
                raise AssertionError(
                    f"Unexpected transformed failure in case {tested}: {transformed}"
                )
            transformed = solve_inverse_cactus(
                graph, target, weights, lower, upper, mode="sparse",
                fallback="direct_small", fallback_max_nodes=MAX_VERTICES,
            )
            if not transformed["success"]:
                raise AssertionError(
                    f"Explicit fallback failed in case {tested}: "
                    f"{transformed.get('fallback_error')}"
                )
            if transformed.get("fallback_used") == "direct_vertex_lp":
                fallback_used += 1

        gap = abs(transformed["objective"] - direct.fun) / max(
            1.0, abs(float(direct.fun))
        )
        max_relative_gap = max(max_relative_gap, gap)
        if gap > TOL:
            raise AssertionError(
                f"Objective gap {gap:.3e} exceeds {TOL:.1e} "
                f"in case {tested}"
            )
        if not all(transformed["verification"][key] for key in
                   ("bounds_ok", "median_ok", "cost_ok")):
            raise AssertionError(f"Post-verification failed in case {tested}")

        tested += 1

    print(f"Seed: {SEED}")
    print(f"Cases: {tested}")
    print(f"Maximum relative objective gap: {max_relative_gap:.6e}")
    print(f"Default transformed structured failures: {default_structured_failures}")
    print(f"Explicit direct fallback used: {fallback_used}")
    print("Final verified feasibility mismatches: 0")


if __name__ == "__main__":
    main()
