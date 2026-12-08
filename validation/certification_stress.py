"""Small-cactus KKT, dual-row mapping, and exact Fraction primal-oracle stress."""
import random
import networkx as nx

from thesis01 import solve_inverse_cactus


def make_small_cactus(seed):
    rng = random.Random(seed)
    G = nx.Graph()
    G.add_node(0)
    next_node = 1
    existing = [0]
    for _ in range(rng.randint(1, 3)):
        attach = rng.choice(existing)
        size = rng.randint(3, 5)
        cycle = [attach]
        for _ in range(size - 1):
            cycle.append(next_node)
            next_node += 1
        for i in range(size):
            G.add_edge(cycle[i], cycle[(i + 1) % size],
                       length=10.0 ** rng.uniform(-3, 3))
        existing.extend(cycle[1:])
    for _ in range(rng.randint(0, 2)):
        attach = rng.choice(existing)
        G.add_edge(attach, next_node, length=10.0 ** rng.uniform(-3, 3))
        existing.append(next_node)
        next_node += 1
    return G


def main():
    rng = random.Random(20261112)
    n_cases = 100
    numerical_success = kkt_pass = dual_map = exact_primal = 0
    exact_primal_reject = postverify_fail = other_fail = 0
    for i in range(n_cases):
        G = make_small_cactus(20261112 + i)
        target = 0
        weights = {v: (0.0 if v == target else float(rng.randint(1, 20)))
                   for v in G.nodes}
        lower = {v: 0.0 for v in G.nodes}
        upper = {v: 100.0 for v in G.nodes}
        result = solve_inverse_cactus(
            G, target, weights, lower, upper, mode="sparse",
            fallback="none", exact_oracle_max_nodes=30
        )
        if result.get("success"):
            numerical_success += 1
            kd = result.get("kkt_diagnostics", {})
            kkt_pass += int(bool(kd.get("numerical_kkt_pass")))
            dual_map += int(bool(result.get("untransformed_block_duals", {}).get("available")))
            exact_primal += int(bool(result.get("exact_primal_feasible")))
            exact_primal_reject += int(not bool(result.get("exact_primal_feasible")))
        elif result.get("status_name") == "post_verification_failed":
            postverify_fail += 1
        else:
            other_fail += 1
    print(f"Cases: {n_cases}")
    print(f"Numerical API successes: {numerical_success}")
    print(f"KKT diagnostic passes among successes: {kkt_pass}")
    print(f"Mapped untransformed branch-aggregate duals: {dual_map}")
    print(f"Exact Fraction primal-feasible recovered solutions: {exact_primal}")
    print(f"Numerical solutions not exactly primal-feasible: {exact_primal_reject}")
    print(f"Post-verification failures: {postverify_fail}")
    print(f"Other failures: {other_fail}")


if __name__ == "__main__":
    main()
