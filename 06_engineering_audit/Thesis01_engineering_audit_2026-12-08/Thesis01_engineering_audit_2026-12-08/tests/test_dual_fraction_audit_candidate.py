import importlib.util
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np

CORE = Path(__file__).with_name('thesis01_core_v1.0.10_candidate.py')
spec = importlib.util.spec_from_file_location('thesis01_core_candidate', CORE)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def test_fraction_audit_exact_and_rejects_one_ulp_style_perturbation():
    snapshot = {
        'c': np.array([1.0]), 'A_ub': np.array([[-1.0]]),
        'b_ub': np.array([-1.0]), 'A_eq': np.zeros((0, 1)),
        'b_eq': np.zeros(0), 'bounds': [(0.0, None)],
    }
    dual = {'inequality': [-1.0], 'equality': [],
            'lower': [0.0], 'upper': [0.0]}
    good = core.fraction_audit_vertex_lp_dual(snapshot, [1.0], dual)
    assert good['status'] == 'exact_optimal_certificate'
    assert good['exact_gap'] == 0
    bad = dict(dual, inequality=[-0.999999999999])
    rejected = core.fraction_audit_vertex_lp_dual(snapshot, [1.0], bad)
    assert rejected['status'] != 'exact_optimal_certificate'
    assert not rejected['stationarity_exact']


def test_dense_and_sparse_marginals_are_returned_in_original_coordinates():
    G = nx.cycle_graph(5)
    for u, v in G.edges:
        G[u][v]['length'] = 1.0
    weights = {v: (10.0 if v == 2 else 1.0) for v in G}
    lower = {v: 0.0 for v in G}
    upper = {v: 20.0 for v in G}
    for mode in ('dense', 'sparse'):
        result = core.solve_inverse_cactus(G, 0, weights, lower, upper, mode=mode)
        assert result['success']
        assert result['solver_path'] == f'transformed_{mode}'
        d = result['unscaled_lp_duals']
        assert d['available']
        snap = dict(result['lp_snapshot'])
        snap['A_eq'] = snap.get('A_eq_unscaled', snap['A_eq'])
        snap['b_eq'] = snap.get('b_eq_unscaled', snap['b_eq'])
        audit = core.fraction_audit_vertex_lp_dual(
            snap, result['raw_result'].x, d
        )
        assert audit['status'] == 'exact_optimal_certificate'


def test_scaling_conversion_formula_for_raw_marginals():
    result = SimpleNamespace(
        success=True,
        ineqlin=SimpleNamespace(marginals=np.array([-2.0])),
        eqlin=SimpleNamespace(marginals=np.array([3.0])),
        lower=SimpleNamespace(marginals=np.array([8.0, -6.0])),
        upper=SimpleNamespace(marginals=np.array([4.0, 10.0])),
    )
    d = core.unscale_lp_marginals_exact_coordinates(
        result, row_scale_ub=[5.0], row_scale_eq=[7.0],
        column_scale=[2.0, 4.0]
    )
    assert d['available']
    np.testing.assert_array_equal(d['inequality'], [-10.0])
    np.testing.assert_array_equal(d['equality'], [21.0])
    np.testing.assert_array_equal(d['lower'], [4.0, -1.5])
    np.testing.assert_array_equal(d['upper'], [2.0, 2.5])


def test_fraction_inputs_are_not_rounded_through_float():
    from fractions import Fraction as F
    snapshot = {
        'c': [F(1)], 'A_ub': [[F(-1, 3)]], 'b_ub': [F(-1)],
        'A_eq': [], 'b_eq': [], 'bounds': [(F(0), None)],
    }
    # min x subject to -(1/3)x <= -1, x >= 0; x=3 and y=-3.
    dual = {'inequality': [F(-3)], 'equality': [],
            'lower': [F(0)], 'upper': [F(0)]}
    audit = core.fraction_audit_vertex_lp_dual(snapshot, [F(3)], dual)
    assert audit['status'] == 'exact_optimal_certificate'
    assert audit['primal_objective'] == F(3)
    assert audit['dual_objective'] == F(3)
