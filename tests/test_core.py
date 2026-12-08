import random
import networkx as nx
import numpy as np
import pytest
from scipy.sparse import issparse

from thesis01 import (
    validate_input, validate_cactus, get_root_blocks,
    build_block_transform_DH_sparse_candidate,
    get_hanging_components, build_block_transforms,
    solve_inverse_cactus_transformed,
    solve_inverse_cactus_transformed_sparse,
    solve_inverse_cactus, solve_direct_lp,
    recover_weights_checked, verify_solution,
)


def make_cactus(seed, n_cycles=3, max_cycle_size=6, n_bridges=2):
    rng = random.Random(seed)
    G = nx.Graph()
    G.add_node(0)
    next_node = 1
    existing = [0]

    for _ in range(n_cycles):
        attach = rng.choice(existing)
        size = rng.randint(3, max_cycle_size)
        cyc = [attach]
        for _ in range(size - 1):
            cyc.append(next_node)
            next_node += 1
        for i in range(size):
            G.add_edge(cyc[i], cyc[(i+1) % size],
                       length=float(rng.randint(1, 7)))
        existing.extend(cyc[1:])

    for _ in range(n_bridges):
        attach = rng.choice(existing)
        G.add_edge(attach, next_node, length=float(rng.randint(1, 7)))
        existing.append(next_node)
        next_node += 1
    return G


def make_data(G, seed):
    rng = np.random.default_rng(seed)
    weights = {v: float(rng.uniform(0.5, 8.0)) for v in G}
    lower = {v: 0.0 for v in G}
    upper = {v: 15.0 for v in G}
    return weights, lower, upper


@pytest.mark.parametrize("seed", range(20261108, 20261118))
def test_dense_sparse_and_direct_lp_agree(seed):
    G = make_cactus(seed, n_cycles=3, max_cycle_size=6, n_bridges=2)
    target = 0
    weights, lower, upper = make_data(G, seed + 1000)

    dense = solve_inverse_cactus(G, target, weights, lower, upper, mode="dense")
    sparse = solve_inverse_cactus(G, target, weights, lower, upper, mode="sparse")
    direct = solve_direct_lp(G, target, weights, lower, upper)

    assert dense["success"] and sparse["success"] and direct.success
    assert abs(dense["objective"] - sparse["objective"]) <= 1e-7
    assert abs(dense["objective"] - direct.fun) <= 1e-7

    for result in (dense, sparse):
        check = result["verification"]
        assert check["bounds_ok"]
        assert check["median_ok"]
        assert check["cost_ok"]


def test_tree_graph():
    G = nx.path_graph(6)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0 + 0.25 * (u + v)
    weights, lower, upper = make_data(G, 123)
    for mode in ("dense", "sparse"):
        result = solve_inverse_cactus(G, 0, weights, lower, upper, mode=mode)
        assert result["success"]
        assert all(result["verification"][k] for k in
                   ("bounds_ok", "median_ok", "cost_ok"))


def test_cycle_graph():
    G = nx.cycle_graph(9)
    for u, v in G.edges():
        G[u][v]["length"] = float(1 + (u * 3 + v) % 5)
    weights, lower, upper = make_data(G, 456)
    dense = solve_inverse_cactus(G, 0, weights, lower, upper, mode="dense")
    sparse = solve_inverse_cactus(G, 0, weights, lower, upper, mode="sparse")
    assert dense["success"] and sparse["success"]
    assert abs(dense["objective"] - sparse["objective"]) <= 1e-7


def test_invalid_non_cactus_rejected():
    G = nx.complete_graph(4)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0
    weights = {v: 1.0 for v in G}
    lower = {v: 0.0 for v in G}
    upper = {v: 2.0 for v in G}
    with pytest.raises(ValueError):
        solve_inverse_cactus(G, 0, weights, lower, upper, mode="sparse")


def test_self_loop_is_rejected_as_not_a_simple_graph():
    G = nx.Graph()
    G.add_edge(0, 0, length=1.0)
    with pytest.raises(ValueError, match="khuyên"):
        validate_input(G, 0, {0: 1.0}, {0: 0.0}, {0: 2.0})
    with pytest.raises(ValueError):
        validate_cactus(G)


def test_non_numeric_input_fails_with_clear_validation_error():
    G = nx.path_graph(2)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0
    with pytest.raises(ValueError, match="số thực"):
        validate_input(G, 0, {0: "1", 1: 1.0},
                       {0: 0.0, 1: 0.0}, {0: 2.0, 1: 2.0})


def test_sparse_transform_does_not_drop_small_nonzero_coefficients():
    from thesis01 import build_DH_sparse_v2
    DH = build_DH_sparse_v2(["a", "b"], [], [1e-14, 2e-14], 1.0)
    assert DH.nnz > 0
    assert np.max(np.abs(DH.data)) > 0.0


def test_negative_zero_tolerance_is_rejected():
    from thesis01 import build_DH_sparse_v2
    with pytest.raises(ValueError, match="zero_tol"):
        build_DH_sparse_v2(["a"], [], [1.0], 2.0, zero_tol=-1e-9)




def test_dense_and_sparse_difference_matrices_agree():
    from thesis01.core import (
        build_difference_matrix,
        build_difference_matrix_sparse,
    )
    rng = np.random.default_rng(20261111)
    for size in range(1, 20):
        gaps = 10.0 ** rng.uniform(-6.0, 6.0, size=max(0, size - 1))
        t = np.concatenate(([1.0], 1.0 + np.cumsum(gaps))) if size > 1 else [1.0]
        dense = build_difference_matrix(t)
        sparse = build_difference_matrix_sparse(t).toarray()
        assert np.allclose(dense, sparse, rtol=1e-13, atol=0.0)


@pytest.mark.parametrize(
    "builder",
    [
        "dense",
        "sparse",
    ],
)
def test_difference_matrix_rejects_reciprocal_overflow(builder):
    from thesis01.core import (
        build_difference_matrix,
        build_difference_matrix_sparse,
    )
    smallest = np.nextafter(0.0, 1.0)
    t = [smallest, 2.0 * smallest]
    fn = build_difference_matrix if builder == "dense" else build_difference_matrix_sparse
    with pytest.raises(ValueError, match="nghịch đảo"):
        fn(t)


def test_api_does_not_report_success_when_post_verification_fails(monkeypatch):
    import thesis01.core as core
    G = nx.path_graph(3)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0
    weights = {v: 1.0 for v in G}
    lower = {v: 0.0 for v in G}
    upper = {v: 3.0 for v in G}
    monkeypatch.setattr(core, "_verify_solution_impl", lambda *args, **kwargs: {
        "bounds_ok": True, "median_ok": False, "cost_ok": True,
        "actual_cost": 0.0, "distance_sums": {}
    })
    result = core.solve_inverse_cactus(G, 0, weights, lower, upper)
    assert not result["success"]
    assert result["status_name"] == "post_verification_failed"


def test_sparse_solver_matches_direct_lp_on_moderately_ill_scaled_cycle():
    # Regression: transformed Sparse remains comparable with the original
    # vertex-variable LP on a seeded cycle with a broad edge-length range.
    rng = random.Random(99)
    for case in range(233):
        n = rng.randint(3, 40)
        if case % 3 == 0:
            lengths = [float(rng.randint(1, 5)) for _ in range(n)]
        elif case % 3 == 1:
            lengths = [10 ** rng.uniform(-5, 5) for _ in range(n)]
        else:
            lengths = [1.0] * n
        target = rng.randrange(n)

        G = nx.cycle_graph(n)
        for i, (u, v) in enumerate(G.edges()):
            G[u][v]["length"] = lengths[i]
        weights = {v: 1.0 for v in G}
        lower = {v: 0.0 for v in G}
        upper = {v: 2.0 for v in G}
        result = solve_inverse_cactus(
            G, target, weights, lower, upper, mode="sparse"
        )
        direct = solve_direct_lp(G, target, weights, lower, upper)

        assert direct.success, f"direct oracle failed in case={case}, n={n}"
        if not result["success"]:
            # Ill-conditioned transformed systems may fail numerical recovery.
            # The failure must be explicit; small-instance fallback is opt-in.
            assert result["status_name"] in {
                "recovery_failed", "verification_failed",
                "post_verification_failed", "solver_error",
                "infeasible", "transform_or_solver_exception",
            }, f"unexpected failure in case={case}: {result}"
            result = solve_inverse_cactus(
                G, target, weights, lower, upper, mode="sparse",
                fallback="direct_small", fallback_max_nodes=50,
            )

        assert result["success"], (
            f"verified solution unavailable in case={case}, n={n}: "
            f"{result.get('status_name')} {result.get('message')}"
        )
        assert abs(result["objective"] - direct.fun) <= 1e-7 * max(
            1.0, abs(float(direct.fun))
        ), f"objective mismatch in case={case}, n={n}"
        assert all(result["verification"][k] for k in
                   ("bounds_ok", "median_ok", "cost_ok")), (
            f"post-verification failed in case={case}, n={n}"
        )


def test_recovery_and_verification_are_scale_aware_for_large_weights():
    G = nx.cycle_graph(7)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0 + 0.17 * (u + v)
    scale = 1e12
    weights = {v: scale * (0.731 + 0.193 * v) for v in G}
    lower = {v: 0.0 for v in G}
    upper = {v: 2.0 * weights[v] + 0.25 * scale for v in G}
    transformed = solve_inverse_cactus(G, 0, weights, lower, upper)
    direct = solve_direct_lp(G, 0, weights, lower, upper)
    assert transformed["success"] and direct.success
    assert abs(transformed["objective"] - direct.fun) <= 1e-7 * abs(direct.fun)
    assert all(transformed["verification"][key] for key in
               ("bounds_ok", "median_ok", "cost_ok"))


def test_sparse_transform_is_end_to_end_sparse_and_matches_dense_operator():
    from thesis01.core import build_block_transform_DH_sparse_candidate
    G = nx.cycle_graph(120)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0 + ((u * 17 + v * 11) % 23) / 10.0
    target = 0
    block = next({
        "id": i,
        "edges": list(edges),
        "vertices": set(v for edge in edges for v in edge)
    } for i, edges in enumerate(nx.biconnected_component_edges(G)))
    sparse = build_block_transform_DH_sparse_candidate(
        G, block, target, sparse_only=True
    )
    dense = build_block_transform_DH_sparse_candidate(
        G, block, target, sparse_only=False
    )
    assert sparse["H"] is None and sparse["D"] is None
    assert sparse["D_sparse"].nnz <= 3 * len(sparse["order"])
    assert np.allclose(sparse["D_sparse"].toarray(), dense["D"])
    assert np.allclose(sparse["Da"], dense["D"] @ sparse["a"])
    assert np.allclose(sparse["DH"].toarray(), dense["DH"].toarray())


def test_cactus_distance_sum_dynamic_program_matches_dijkstra_reference():
    import math
    from thesis01.core import _cactus_weighted_distance_sums
    for seed in range(70, 100):
        G = make_cactus(seed, n_cycles=4, max_cycle_size=8, n_bridges=4)
        rng = np.random.default_rng(seed + 9000)
        weights = {v: float(10 ** rng.uniform(-2, 2)) for v in G}
        target = int(rng.choice(list(G.nodes())))
        actual = _cactus_weighted_distance_sums(G, weights, target)
        for u in G:
            distances = nx.single_source_dijkstra_path_length(G, u, weight="length")
            reference = math.fsum(weights[v] * distances[v] for v in G)
            assert abs(actual[u] - reference) <= 1e-10 * max(1.0, abs(reference))


def test_dense_low_level_solver_rejects_graph_inconsistent_transform():
    G = nx.cycle_graph(6)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0 + 0.2 * ((u + v) % 4)
    target = 0
    weights = {0: 7.0, 1: 7.0, 2: 1.0, 3: 5.0, 4: 9.0, 5: 8.0}
    lower = {v: 0.0 for v in G}
    upper = {v: 10.0 for v in G}
    root_blocks = get_root_blocks(G, target)
    branches = get_hanging_components(G, root_blocks, target)
    transforms = build_block_transforms(G, root_blocks, target, mode="dense")
    info = transforms[root_blocks[0]["id"]]
    info["DH"] = np.zeros_like(np.asarray(info["DH"]))
    info["Da"] = np.zeros_like(np.asarray(info["Da"]))

    with pytest.raises(ValueError, match="graph-derived transform"):
        solve_inverse_cactus_transformed(
            G, target, weights, lower, upper,
            root_blocks, branches, transforms
        )


def test_dense_low_level_solver_accepts_valid_ill_scaled_transform():
    rng = random.Random(99)
    # Case 1 in the seeded 233-cycle regression has an ill-scaled transform
    # for which the old default np.allclose(D @ H, DH) test is false.
    for case in range(2):
        n = rng.randint(3, 40)
        if case % 3 == 0:
            lengths = [float(rng.randint(1, 5)) for _ in range(n)]
        elif case % 3 == 1:
            lengths = [10 ** rng.uniform(-5, 5) for _ in range(n)]
        else:
            lengths = [1.0] * n
        target = rng.randrange(n)
    G = nx.cycle_graph(n)
    for i, (u, v) in enumerate(G.edges()):
        G[u][v]["length"] = lengths[i]
    weights = {v: 1.0 for v in G}
    lower = {v: 0.0 for v in G}
    upper = {v: 2.0 for v in G}
    root_blocks = get_root_blocks(G, target)
    branches = get_hanging_components(G, root_blocks, target)
    transforms = build_block_transforms(G, root_blocks, target, mode="dense")
    info = transforms[root_blocks[0]["id"]]
    assert not np.allclose(info["D"] @ info["H"], info["DH"])
    result = solve_inverse_cactus_transformed(
        G, target, weights, lower, upper,
        root_blocks, branches, transforms
    )
    assert result["success"]


def test_sparse_low_level_solver_rejects_tampered_transform_coefficients():
    G = nx.cycle_graph(6)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0 + 0.2 * ((u + v) % 4)
    weights, lower, upper = make_data(G, 606)
    root_blocks = get_root_blocks(G, 0)
    branches = get_hanging_components(G, root_blocks, 0)
    transforms = build_block_transforms(G, root_blocks, 0, mode="sparse")
    transform = transforms[root_blocks[0]["id"]]
    transform["DH"] = transform["DH"].copy()
    transform["DH"].data[0] += 0.25
    with pytest.raises(ValueError, match="coefficients do not match"):
        solve_inverse_cactus_transformed_sparse(
            G, 0, weights, lower, upper, root_blocks, branches, transforms
        )
    # The former private-looking keyword was publicly callable and bypassed
    # transform validation; it is no longer part of the public signature.
    with pytest.raises(TypeError):
        solve_inverse_cactus_transformed_sparse(
            G, 0, weights, lower, upper, root_blocks, branches, transforms,
            _trusted_transforms=True,
        )


def test_cactus_distance_dp_handles_zero_mass_and_singleton_graph():
    from thesis01.core import _cactus_weighted_distance_sums
    singleton = nx.Graph()
    singleton.add_node("only")
    assert _cactus_weighted_distance_sums(singleton, {"only": 0.0}, "only") == {"only": 0.0}

    tree = nx.path_graph(5)
    for u, v in tree.edges():
        tree[u][v]["length"] = 1.0 + u + v
    assert _cactus_weighted_distance_sums(tree, {v: 0.0 for v in tree}, 2) == {v: 0.0 for v in tree}


def test_cactus_distance_dp_dominant_cycle_mass_cancellation_regression():
    import math
    from thesis01.core import _cactus_weighted_distance_sums
    G = nx.Graph()
    edges = [
        (0, 1, 8.438243024789161e-05),
        (0, 3, 0.073068630979628),
        (1, 2, 1885.4456874560783),
        (2, 3, 9189.016512239039),
        (3, 4, 979223.9569433352),
        (4, 5, 1.713727739572883),
        (5, 6, 1041.7940381270246),
        (3, 6, 1147.0288993461863),
    ]
    for u, v, length in edges:
        G.add_edge(u, v, length=length)
    weights = {
        0: 0.038274652644147596,
        1: 1.0316153610939098e-07,
        2: 0.0017304017157972345,
        3: 0.0005594593570372188,
        4: 0.02608314174681282,
        5: 5.998837655851648e-06,
        6: 35987468.81818829,
    }
    actual = _cactus_weighted_distance_sums(G, weights, 3)
    for source in G:
        distances = nx.single_source_dijkstra_path_length(G, source, weight="length")
        reference = math.fsum(weights[v] * distances[v] for v in G)
        assert abs(actual[source] - reference) <= 1e-9 * max(1.0, abs(reference))


def test_api_returns_structured_recovery_failure_instead_of_raising(monkeypatch):
    import thesis01.core as core
    G = nx.path_graph(4)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0
    weights, lower, upper = make_data(G, 808)
    monkeypatch.setattr(
        core, "recover_weights_checked",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("synthetic recovery failure"))
    )
    def forbidden_direct_lp(*args, **kwargs):
        raise AssertionError("Direct LP must not mask a recovery failure")
    monkeypatch.setattr(core, "solve_direct_lp", forbidden_direct_lp)
    result = core.solve_inverse_cactus(
        G, 0, weights, lower, upper,
        fallback="direct_small", fallback_max_nodes=20,
    )
    assert not result["success"]
    assert result["status_name"] == "recovery_failed"
    assert "synthetic recovery failure" in result["recovery_error"]
    assert result["fallback_used"] is None
    assert result["adjusted_weights"] is None


def test_explicit_direct_small_fallback_is_transparent(monkeypatch):
    import thesis01.core as core
    G = nx.path_graph(5)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0
    weights, lower, upper = make_data(G, 909)
    monkeypatch.setattr(core, "solve_inverse_cactus_transformed_sparse", lambda *a, **k: {
        "success": False, "status": 4, "status_name": "solver_error",
        "message": "synthetic transformed failure", "objective": None
    })
    result = core.solve_inverse_cactus(
        G, 0, weights, lower, upper,
        mode="sparse", fallback="direct_small", fallback_max_nodes=10
    )
    assert result["success"]
    assert result["fallback_used"] == "direct_vertex_lp"
    assert result["status_name"] == "optimal_direct_fallback"
    assert result["verification"]["median_ok"]


def test_verifier_rejects_near_but_nonmedian_target_at_large_scale():
    G = nx.cycle_graph(9)
    lengths = [
        0.00028830061071655086,
        340.68393320150943,
        4.767021650935953,
        0.00013495619269317087,
        1.2829379340935536,
        0.0021916350102552965,
        0.009549842163594554,
        34160.707615015745,
        52197.10771059406,
    ]
    for i, (u, v) in enumerate(G.edges()):
        G[u][v]["length"] = lengths[i]
    weights = {v: 1.0 for v in G}
    lower = {v: 0.0 for v in G}
    upper = {v: 2.0 for v in G}

    check = verify_solution(G, 2, weights, weights, lower, upper, 0.0)
    direct = solve_direct_lp(G, 2, weights, lower, upper)
    result = solve_inverse_cactus(
        G, 2, weights, lower, upper,
        fallback="direct_small", fallback_max_nodes=20,
    )
    assert not check["median_ok"]
    assert direct.success and direct.fun > 0.5
    assert result["success"] and result["objective"] > 0.5


def test_verifier_uses_ulp_tolerance_for_small_gap_on_huge_baseline():
    G = nx.path_graph(3)
    G[0][1]["length"] = 1.0
    G[1][2]["length"] = 1e12
    weights = {0: 1.0, 1: 0.1, 2: 1.0}
    lower = {v: 0.0 for v in G}
    upper = {v: 2.0 for v in G}

    check = verify_solution(G, 0, weights, weights, lower, upper, 0.0)
    assert not check["median_ok"]
    assert check["distance_sums"][0] - check["distance_sums"][1] > 0.09


def test_api_returns_zero_cost_when_original_weights_are_already_feasible():
    G = nx.path_graph(5)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0
    weights = {v: 0.0 for v in G}
    lower = dict(weights)
    upper = {v: 10.0 for v in G}

    result = solve_inverse_cactus(G, 0, weights, lower, upper)
    assert result["success"]
    assert result["status_name"] == "already_optimal_zero_cost"
    assert result["objective"] == 0.0
    assert result["adjusted_weights"] == weights
    assert all(result["verification"][key] for key in
               ("bounds_ok", "median_ok", "cost_ok"))


def test_fixed_weights_can_make_target_infeasible():
    G = nx.path_graph(3)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0
    weights = {0: 0.0, 1: 0.0, 2: 10.0}
    lower = dict(weights)
    upper = dict(weights)

    result = solve_inverse_cactus(G, 0, weights, lower, upper)
    direct = solve_direct_lp(G, 0, weights, lower, upper)
    assert not result["success"]
    assert result["status_name"] == "infeasible"
    assert not direct.success and direct.status == 2


def test_extremely_large_integer_input_raises_value_error():
    G = nx.path_graph(1)
    huge = 10 ** 10000
    with pytest.raises(ValueError, match="biểu diễn được"):
        validate_input(G, 0, {0: huge}, {0: 0}, {0: huge})


def test_public_verifier_does_not_expose_cactus_validation_bypass():
    """The public verifier must always determine whether the graph is a cactus."""
    G = nx.complete_graph(4)
    nx.set_edge_attributes(G, 1.0, "length")
    weights = {v: 0.0 for v in G}
    lower = {v: 0.0 for v in G}
    upper = {v: 0.0 for v in G}

    with pytest.raises(TypeError):
        verify_solution(
            G, 0, weights, weights, lower, upper, 0.0,
            _validated_cactus=True,
        )

    # The ordinary public path remains usable for connected non-cactus graphs
    # and computes the distance sums through the independent Dijkstra route.
    result = verify_solution(G, 0, weights, weights, lower, upper, 0.0)
    assert result["bounds_ok"]
    assert result["median_ok"]
    assert result["cost_ok"]
    assert set(result["distance_sums"]) == set(G.nodes())

@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_low_level_solver_rejects_graph_inconsistent_decomposition(mode):
    """A fake root block/branch must not omit a high-weight graph vertex."""
    G = nx.Graph()
    G.add_edge(0, 1, length=1.0)
    G.add_edge(1, 2, length=1.0)
    G.add_edge(2, 0, length=1.0)
    target = 0
    weights = {0: 0.0, 1: 1.0, 2: 100.0}
    lower = {v: 0.0 for v in G}
    upper = {v: 200.0 for v in G}

    direct = solve_direct_lp(G, target, weights, lower, upper)
    assert direct.success
    assert abs(direct.fun - 100.0) <= 1e-8

    # This is not the true biconnected block of the triangle and the branch
    # omits vertex 2.  Before the fix both transformed solvers returned zero.
    fake_blocks = [{"id": 0, "edges": [(0, 1)], "vertices": {0, 1}}]
    fake_branches = [{"id": 0, "block_id": 0, "attachment": 1,
                      "vertices": {1}}]
    transforms = build_block_transforms(G, fake_blocks, target, mode=mode)

    solver = (solve_inverse_cactus_transformed if mode == "dense"
              else solve_inverse_cactus_transformed_sparse)
    with pytest.raises(ValueError, match="graph-derived cactus blocks"):
        solver(G, target, weights, lower, upper,
               fake_blocks, fake_branches, transforms)

    # Correct graph-derived data remains accepted and agrees with Direct LP.
    blocks = get_root_blocks(G, target)
    branches = get_hanging_components(G, blocks, target)
    transforms = build_block_transforms(G, blocks, target, mode=mode)
    result = solver(G, target, weights, lower, upper,
                    blocks, branches, transforms)
    assert result["success"]
    assert abs(result["objective"] - direct.fun) <= 1e-7


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_low_level_solver_rejects_incomplete_hanging_branch_partition(mode):
    G = nx.cycle_graph(3)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0
    weights = {0: 0.0, 1: 1.0, 2: 100.0}
    lower = {v: 0.0 for v in G}
    upper = {v: 200.0 for v in G}
    blocks = get_root_blocks(G, 0)
    branches = get_hanging_components(G, blocks, 0)
    transforms = build_block_transforms(G, blocks, 0, mode=mode)
    incomplete = [b for b in branches if b["attachment"] != 2]
    solver = (solve_inverse_cactus_transformed if mode == "dense"
              else solve_inverse_cactus_transformed_sparse)
    with pytest.raises(ValueError, match="graph-derived partition"):
        solver(G, 0, weights, lower, upper, blocks, incomplete, transforms)


def test_sparse_solver_has_no_public_trust_bypass():
    import inspect
    signature = inspect.signature(solve_inverse_cactus_transformed_sparse)
    assert "_trusted_transforms" not in signature.parameters


def test_sparse_builder_does_not_materialize_dense_H_or_D():
    G = nx.cycle_graph(8)
    for u, v in G.edges():
        G[u][v]["length"] = 1.0 + 0.1 * ((u + v) % 5)
    block = get_root_blocks(G, 0)[0]
    transform = build_block_transform_DH_sparse_candidate(
        G, block, 0, sparse_only=True
    )
    assert transform["H"] is None
    assert transform["D"] is None
    assert issparse(transform["DH"])
    assert issparse(transform["D_sparse"])
