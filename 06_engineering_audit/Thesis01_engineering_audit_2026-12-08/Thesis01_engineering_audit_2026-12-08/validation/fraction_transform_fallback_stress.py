"""Stress the exact Fraction fallback for extreme cycle coordinate orderings."""
import numpy as np
import networkx as nx
from thesis01.core import build_block_transform_DH_sparse_candidate, build_block_transforms


def main():
    rng = np.random.default_rng(20261112)
    cases = 300
    fast = exact_fallback = integrated = 0
    max_sparse_ratio = 0.0
    for _ in range(cases):
        n = int(rng.integers(5, 50))
        G = nx.cycle_graph(n)
        for u, v in G.edges:
            G[u][v]["length"] = float(10.0 ** rng.uniform(-12, 12))
        block = {"id": 0, "vertices": list(G.nodes), "edges": list(G.edges)}
        try:
            build_block_transform_DH_sparse_candidate(G, block, 0, sparse_only=True)
            fast += 1
        except (ValueError, OverflowError, FloatingPointError):
            pass
        transforms = build_block_transforms(G, [block], 0, mode="sparse")
        info = transforms[0]
        integrated += 1
        exact_fallback += int(bool(info.get("fraction_transform")))
        max_sparse_ratio = max(
            max_sparse_ratio, info["DH"].nnz / (8 * len(info["order"]))
        )
    print(f"Cases: {cases}")
    print(f"Fast path builds: {fast}")
    print(f"Fraction fallback builds: {exact_fallback}")
    print(f"Integrated builds: {integrated}")
    print(f"Maximum DH.nnz/(8k): {max_sparse_ratio:.6f}")


if __name__ == "__main__":
    main()
