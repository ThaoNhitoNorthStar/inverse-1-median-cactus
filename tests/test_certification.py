
import networkx as nx
import numpy as np

from thesis01 import solve_inverse_cactus
from thesis01.core import (
    fraction_cactus_oracle, _build_direct_lp_snapshot,
    diagnose_lp_solution, solve_direct_lp,
    build_block_transform_DH_sparse_candidate, get_root_blocks,
)


def _cycle_instance():
    G = nx.cycle_graph(6)
    for u, v in G.edges:
        G[u][v]["length"] = 1.0
    weights = {i: (0.0 if i == 0 else float(i)) for i in G.nodes}
    lower = {i: 0.0 for i in G.nodes}
    upper = {i: 100.0 for i in G.nodes}
    return G, weights, lower, upper


def test_lp_snapshot_kkt_and_untransformed_dual_mapping():
    G, w, lo, hi = _cycle_instance()
    result = solve_inverse_cactus(
        G, 0, w, lo, hi, mode="sparse", exact_oracle_max_nodes=20
    )
    assert result["success"]
    assert result["exact_primal_feasible"]
    assert not result["optimality_certified"]
    assert result["certification_status"] == "exact_primal_feasible_no_exact_dual_certificate"
    assert result["lp_snapshot"]["A_eq"].shape[0] == result["lp_eq_rows"]
    assert result["lp_snapshot"]["A_eq_unscaled"].shape == result["lp_snapshot"]["A_eq"].shape
    assert result["lp_scaling"]["row_scale_eq"].shape == (result["lp_eq_rows"],)
    assert result["lp_scaling"]["column_scale"] is not None
    assert result["exact_lp_certificate"]["checked"]
    scale = result["lp_scaling"]["column_scale"]
    snap = result["lp_snapshot"]
    assert snap["solver_A_eq"].shape == snap["A_eq"].shape
    scaled_back = snap["solver_A_eq"] @ np.diag(1.0 / scale)
    assert np.max(np.abs(np.asarray(scaled_back) - snap["A_eq"].toarray())) < 1e-10
    kkt = result["kkt_diagnostics"]
    assert kkt["available"]
    assert kkt["numerical_kkt_pass"]
    assert kkt["stationarity_inf"] <= 1e-8
    assert kkt["relative_primal_dual_gap"] <= 1e-8
    mapped = result["untransformed_block_duals"]
    assert mapped["available"]
    assert mapped["target_lp"] == "untransformed branch-aggregate LP"
    assert mapped["not_original_vertex_lp_certificate"]
    for block in mapped["blocks"].values():
        assert block["untransformed_block_dual"].shape == (block["dimension"],)


def test_fraction_oracle_on_multicycle_cactus_with_bridge():
    G = nx.Graph()
    G.add_edges_from([
        (0, 1, {"length": 1.0}), (1, 2, {"length": 2.0}),
        (2, 0, {"length": 3.0}), (1, 3, {"length": 0.5}),
        (3, 4, {"length": 1.5}), (4, 5, {"length": 2.0}),
        (5, 3, {"length": 2.5}), (5, 6, {"length": 1.0}),
    ])
    original = {v: 1.0 for v in G.nodes}
    adjusted = dict(original)
    lower = {v: 0.0 for v in G.nodes}
    upper = {v: 10.0 for v in G.nodes}
    oracle = fraction_cactus_oracle(
        G, 3, original, adjusted, lower, upper, max_nodes=20
    )
    assert oracle["exact"]
    assert oracle["bounds_ok"]
    assert oracle["median_ok"]
    assert oracle["cost"] == 0
    assert oracle["median_gap"] == 0


def test_exact_oracle_rejects_float_approximate_median_violation():
    G = nx.path_graph(3)
    for u, v in G.edges:
        G[u][v]["length"] = 1.0
    original = {0: 1.0, 1: 1.0, 2: 1.0}
    adjusted = {0: 2.0 + 1e-12, 1: 1.0, 2: 1.0}
    lower = {v: 0.0 for v in G.nodes}
    upper = {v: 10.0 for v in G.nodes}
    oracle = fraction_cactus_oracle(
        G, 1, original, adjusted, lower, upper, max_nodes=10
    )
    assert oracle["exact"]
    assert not oracle["median_ok"]
    assert oracle["median_gap"] > 0



def test_dense_solver_retains_kkt_snapshot_and_dual_map():
    G, w, lo, hi = _cycle_instance()
    result = solve_inverse_cactus(G, 0, w, lo, hi, mode="dense")
    assert result["success"]
    assert result["kkt_diagnostics"]["numerical_kkt_pass"]
    assert result["untransformed_block_duals"]["available"]
    assert result["lp_snapshot"]["A_eq"].shape == result["lp_snapshot"]["A_eq_unscaled"].shape


def test_direct_vertex_lp_kkt_diagnostics_recomputed_independently():
    G, w, lo, hi = _cycle_instance()
    c, A_ub, b_ub, A_eq, b_eq, bounds = _build_direct_lp_snapshot(
        G, 0, w, lo, hi
    )
    raw = solve_direct_lp(G, 0, w, lo, hi)
    metrics = diagnose_lp_solution(c, A_ub, b_ub, A_eq, b_eq, bounds, raw)
    assert metrics["numerical_kkt_pass"]
    assert metrics["relative_primal_dual_gap"] < 1e-8



def test_cycle_difference_operator_uses_direct_edge_gaps():
    G = nx.cycle_graph(6)
    lengths = [1e12, 1e-6, 1.0, 1e12, 2e-6, 2.0]
    for i, length in enumerate(lengths):
        G[i][(i + 1) % 6]["length"] = length
    block = get_root_blocks(G, 0)[0]
    transform = build_block_transform_DH_sparse_candidate(
        G, block, 0, sparse_only=True
    )
    D = transform["D_sparse"].toarray()
    assert np.isfinite(D).all()
    assert np.max(np.abs(D)) >= 1e6
    assert np.count_nonzero(D) <= 3 * len(transform["order"])



def test_exact_zero_cost_shortcut_is_certified_global_optimum():
    G = nx.path_graph(3)
    for u, v in G.edges:
        G[u][v]["length"] = 1.0
    weights = {0: 1.0, 1: 1.0, 2: 1.0}
    lower = {v: 0.0 for v in G.nodes}
    upper = {v: 5.0 for v in G.nodes}
    result = solve_inverse_cactus(
        G, 1, weights, lower, upper, exact_oracle_max_nodes=10
    )
    assert result["success"]
    assert result["objective"] == 0.0
    assert result["exact_primal_feasible"]
    assert result["optimality_certified"]
    assert result["certification_status"] == "certified_global_optimum_zero_cost"


def test_fraction_cycle_transform_matches_fast_transform_exactly():
    from thesis01.core import build_block_transform_DH_fraction
    rng = np.random.default_rng(20261112)
    for _ in range(30):
        n = int(rng.integers(5, 25))
        G = nx.cycle_graph(n)
        for u, v in G.edges:
            G[u][v]["length"] = float(10.0 ** rng.uniform(-2, 2))
        block = {"id": 0, "vertices": list(G.nodes), "edges": list(G.edges)}
        exact = build_block_transform_DH_fraction(
            G, block, 0, sparse_only=True, max_cycle_vertices=80
        )
        fast = build_block_transform_DH_sparse_candidate(
            G, block, 0, sparse_only=True
        )
        assert exact["order"] == fast["order"]
        diff = exact["DH"] - fast["DH"]
        assert (diff.nnz == 0 or np.max(np.abs(diff.data)) < 1e-12)
        assert exact["fraction_exact_internal"]


def test_fraction_cycle_fallback_handles_extreme_ordering():
    from thesis01.core import build_block_transforms
    G = nx.cycle_graph(12)
    lengths = [10.0 ** x for x in [12, -12, 8, -10, 11, -11,
                                    9, -9, 7, -8, 10, -7]]
    for i, length in enumerate(lengths):
        G[i][(i+1) % 12]["length"] = length
    block = {"id": 0, "vertices": list(G.nodes), "edges": list(G.edges)}
    transforms = build_block_transforms(G, [block], 0, mode="sparse")
    assert transforms[0]["fraction_transform"]
    assert transforms[0]["DH"].nnz <= 8 * len(transforms[0]["order"])


def test_fraction_lp_primal_dual_certificate_on_exact_small_lp():
    from scipy.optimize import linprog
    from thesis01.core import fraction_lp_primal_dual_certificate
    c = np.array([1.0, 2.0])
    A_ub = np.array([[-1.0, -1.0]])
    b_ub = np.array([-1.0])
    from scipy.sparse import csr_matrix
    A_eq = csr_matrix((0, 2))
    b_eq = np.empty(0)
    bounds = [(0.0, None), (0.0, None)]
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    cert = fraction_lp_primal_dual_certificate(
        c, A_ub, b_ub, A_eq, b_eq, bounds, result
    )
    assert cert["checked"]
    assert cert["exact_optimal"]
    assert cert["primal_exact"]
    assert cert["dual_feasible_exact"]
    assert cert["exact_gap"] == 0
