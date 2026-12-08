"""Stress sparse LP with many root blocks incident to the target."""
from __future__ import annotations
import time
import tracemalloc
import networkx as nx
from thesis01.core import solve_inverse_cactus


def make_instance(k: int):
    G = nx.Graph()
    target = 0
    for i in range(k):
        a, b = 2 * i + 1, 2 * i + 2
        G.add_edge(target, a, length=1.0 + (i % 7) * 0.1)
        G.add_edge(a, b, length=1.2 + (i % 5) * 0.1)
        G.add_edge(b, target, length=1.4 + (i % 3) * 0.1)
    weights = {v: 1.0 for v in G}
    weights[2] = 10000.0  # Force the nonzero-cost LP path.
    weights[target] = 0.0
    lower = {v: 0.0 for v in G}
    upper = {v: 20000.0 for v in G}
    return G, target, weights, lower, upper


def main():
    print("root_cycles,n,m,success,status,lp_vars,eq_nnz,seconds,python_peak_mib")
    for k in (50, 100, 250, 500, 1000):
        args = make_instance(k)
        G = args[0]
        tracemalloc.start()
        start = time.perf_counter()
        result = solve_inverse_cactus(*args, mode="sparse")
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(
            f"{k},{G.number_of_nodes()},{G.number_of_edges()},"
            f"{result['success']},{result['status_name']},"
            f"{result.get('lp_nvars')},{result.get('lp_eq_nnz')},"
            f"{elapsed:.6f},{peak / 1048576:.3f}"
        )
        if not result["success"]:
            raise SystemExit(f"Stress case failed for {k} root cycles: {result}")


if __name__ == "__main__":
    main()
