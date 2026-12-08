"""Reproducible end-to-end Sparse scaling probe on cycles and cacti.

Run: python validation/benchmark_sparse_scaling.py
Times are environment-dependent; tracemalloc does not include every native
allocation made by SciPy/HiGHS.
"""
from __future__ import annotations

import time
import tracemalloc
import networkx as nx
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from thesis01 import solve_inverse_cactus


def measure(graph: nx.Graph, label: str) -> None:
    weights = {v: 1.0 + (v % 7) * 0.1 for v in graph}
    lower = {v: 0.0 for v in graph}
    upper = {v: 3.0 for v in graph}
    tracemalloc.start()
    started = time.perf_counter()
    result = solve_inverse_cactus(graph, next(iter(graph)), weights, lower, upper, mode="sparse")
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if not result["success"]:
        raise RuntimeError(f"{label}: {result['status_name']} {result['message']}")
    print(
        f"{label}: n={graph.number_of_nodes()}, m={graph.number_of_edges()}, "
        f"time={elapsed:.3f}s, python_peak={peak / 1048576:.2f}MiB, "
        f"LP_vars={result['lp_nvars']}, LP_eq_nnz={result['lp_eq_nnz']}"
    )


def cycle_graph(n: int) -> nx.Graph:
    graph = nx.cycle_graph(n)
    for u, v in graph.edges():
        graph[u][v]["length"] = 1.0 + ((u * 17 + v * 11) % 19) / 10.0
    return graph


def chain_of_cycles(count: int) -> nx.Graph:
    graph = nx.Graph()
    graph.add_node(0)
    next_node = 1
    attachment = 0
    for _ in range(count):
        a, b, c = next_node, next_node + 1, next_node + 2
        next_node += 3
        graph.add_edges_from(((attachment, a), (a, b), (b, c), (c, attachment)))
        attachment = a
    nx.set_edge_attributes(graph, 1.0, "length")
    return graph


def main() -> None:
    for n in (100, 500, 1000):
        measure(cycle_graph(n), f"cycle-{n}")
    for count in (250, 500, 1000):
        measure(chain_of_cycles(count), f"cactus-{count}-cycles")


if __name__ == "__main__":
    main()
