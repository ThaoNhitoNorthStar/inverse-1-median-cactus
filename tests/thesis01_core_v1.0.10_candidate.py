# -*- coding: utf-8 -*-
"""Core algorithms for inverse weighted 1-median on cactus graphs.

Dense and sparse solvers preserve the mathematical LP formulation.
"""
from __future__ import annotations

import math
from numbers import Real
from collections.abc import Mapping
import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import (
    lil_matrix, csr_matrix, coo_matrix, issparse, block_diag
)

__version__ = "1.0.10-candidate"


def validate_input(G, target, weights, lower, upper):
    """Validate the public problem data before any numerical work."""
    if not isinstance(G, nx.Graph) or G.is_directed() or G.is_multigraph():
        raise ValueError("Đồ thị phải là đồ thị vô hướng đơn.")

    if G.number_of_nodes() == 0:
        raise ValueError("Đồ thị không được rỗng.")
    if nx.number_of_selfloops(G):
        raise ValueError("Đồ thị không được chứa khuyên (self-loop).")
    if not nx.is_connected(G):
        raise ValueError("Đồ thị phải liên thông.")
    if target not in G:
        raise ValueError("Đỉnh đích không thuộc đồ thị.")

    if not all(isinstance(d, Mapping) for d in (weights, lower, upper)):
        raise ValueError("weights, lower và upper phải là mapping theo đỉnh.")
    nodes = set(G.nodes())
    if not all(set(d) == nodes for d in (weights, lower, upper)):
        raise ValueError("Các từ điển trọng số và cận phải có cùng tập đỉnh.")

    def finite_real(value, label):
        # Reject strings, booleans, complex values and implicit coercions.
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{label} phải là số thực.")
        try:
            value = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"{label} phải biểu diễn được bằng số thực hữu hạn.") from exc
        if not math.isfinite(value):
            raise ValueError(f"{label} phải hữu hạn.")
        return value

    for v in G.nodes():
        w = finite_real(weights[v], f"Trọng số tại đỉnh {v}")
        lo = finite_real(lower[v], f"Cận dưới tại đỉnh {v}")
        hi = finite_real(upper[v], f"Cận trên tại đỉnh {v}")
        if lo < 0 or lo > w or w > hi:
            raise ValueError(f"Cận trọng số không hợp lệ tại đỉnh {v}.")

    for u, v, data in G.edges(data=True):
        length = finite_real(data.get("length", 1.0), f"Độ dài cạnh ({u}, {v})")
        if length <= 0:
            raise ValueError(f"Độ dài cạnh ({u}, {v}) phải dương.")

    return True


def validate_cactus(G):
    """Check that a connected simple undirected graph is a cactus."""
    if not isinstance(G, nx.Graph) or G.is_directed() or G.is_multigraph():
        raise ValueError("Đồ thị phải là đồ thị vô hướng đơn.")
    if G.number_of_nodes() == 0:
        raise ValueError("Đồ thị không được rỗng.")
    if nx.number_of_selfloops(G):
        raise ValueError("Đồ thị cactus không được chứa khuyên.")
    if not nx.is_connected(G):
        raise ValueError("Đồ thị phải liên thông.")

    # A biconnected block in a simple cactus is either one bridge or
    # a cycle. Count degrees directly instead of allocating a subgraph
    # object for every block.
    for block_edges in nx.biconnected_component_edges(G):
        degree = {}
        edge_count = 0
        for u, v in block_edges:
            edge_count += 1
            degree[u] = degree.get(u, 0) + 1
            degree[v] = degree.get(v, 0) + 1
        if edge_count == 1:
            continue
        if edge_count != len(degree) or any(d != 2 for d in degree.values()):
            raise ValueError("Đồ thị không phải cactus.")
    return True


def get_root_blocks(G, target):
    root_blocks = []

    for edges in nx.biconnected_component_edges(G):
        vertices = set()
        for u, v in edges:
            vertices.update([u, v])

        if target in vertices:
            root_blocks.append({
                "id": len(root_blocks),
                "edges": list(edges),
                "vertices": vertices
            })

    return root_blocks


def get_hanging_components(G, root_blocks, target):
    """Partition V minus {target} into components after deleting root-block edges.

    Traverses the original adjacency structure while skipping root edges;
    avoids copying the full NetworkX graph.
    """
    attachment_to_block = {}
    blocked_neighbors = {}
    node_rank = {v: i for i, v in enumerate(G.nodes())}

    for block in root_blocks:
        block_id = block["id"]
        if target not in block["vertices"]:
            raise ValueError("Khối gốc không chứa đỉnh đích.")
        for u, v in block["edges"]:
            blocked_neighbors.setdefault(u, set()).add(v)
            blocked_neighbors.setdefault(v, set()).add(u)
        for x in sorted(block["vertices"] - {target}, key=node_rank.__getitem__):
            if x in attachment_to_block:
                raise ValueError("Các khối gốc có đỉnh chung ngoài đỉnh đích.")
            attachment_to_block[x] = block_id

    attachment_vertices = set(attachment_to_block)
    visited = set()
    covered = set()
    branches = []

    for start in G.nodes():
        if start in visited:
            continue
        component = set()
        stack = [start]
        visited.add(start)

        while stack:
            u = stack.pop()
            component.add(u)
            for v in G.neighbors(u):
                if v in blocked_neighbors.get(u, ()) or v in visited:
                    continue
                visited.add(v)
                stack.append(v)

        if target in component:
            if component & attachment_vertices:
                raise ValueError("Phân rã thành phần treo không hợp lệ.")
            continue

        attachments = component & attachment_vertices
        if len(attachments) != 1:
            raise ValueError("Mỗi thành phần treo phải chứa đúng một đỉnh gắn kết.")

        attachment = next(iter(attachments))
        branches.append({
            "id": len(branches),
            "block_id": attachment_to_block[attachment],
            "attachment": attachment,
            "vertices": component
        })
        covered.update(component)

    expected = set(G.nodes()) - {target}
    if covered != expected:
        raise ValueError("Các thành phần treo không phủ hết V minus {target}.")
    if len(branches) != len(attachment_to_block):
        raise ValueError("Số thành phần treo không khớp số đỉnh gắn kết.")
    return branches


def _validate_cactus_decomposition(
    G, target, weights, lower, upper, root_blocks, branches
):
    """Rebuild and validate caller-supplied root blocks and hanging branches.

    The low-level transformed solvers are exported APIs.  Checking a supplied
    transform against a supplied block is insufficient if the block/branch
    decomposition itself omits vertices or is not the graph's canonical
    cactus decomposition.  Re-derive that decomposition from G and compare
    structural signatures before assembling any LP.
    """
    validate_input(G, target, weights, lower, upper)
    validate_cactus(G)

    expected_blocks = get_root_blocks(G, target)
    expected_branches = get_hanging_components(G, expected_blocks, target)

    def block_signature(items):
        signature = {}
        for block in items:
            block_id = block["id"]
            if block_id in signature:
                raise ValueError("Duplicate root block IDs in decomposition.")
            signature[block_id] = (
                frozenset(block["vertices"]),
                frozenset(frozenset(edge) for edge in block["edges"]),
            )
        return signature

    def branch_signature(items):
        signature = {}
        for branch in items:
            branch_id = branch["id"]
            if branch_id in signature:
                raise ValueError("Duplicate branch IDs in decomposition.")
            signature[branch_id] = (
                branch["block_id"], branch["attachment"],
                frozenset(branch["vertices"]),
            )
        return signature

    try:
        blocks_match = block_signature(root_blocks) == block_signature(expected_blocks)
        branches_match = branch_signature(branches) == branch_signature(expected_branches)
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid root-block/branch decomposition data.") from exc

    if not blocks_match:
        raise ValueError(
            "Supplied root blocks do not match the graph-derived cactus blocks."
        )
    if not branches_match:
        raise ValueError(
            "Supplied hanging branches do not match the graph-derived partition."
        )

    # Use the graph-derived objects from this point onward, not caller-owned
    # mutable containers.
    return expected_blocks, expected_branches




def prepare_lp_data(G, target, weights, lower, upper,
                    root_blocks, branches):

    def finite_sum(values, label):
        try:
            value = math.fsum(float(x) for x in values)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"{label} vượt phạm vi số thực biểu diễn.") from exc
        if not math.isfinite(value):
            raise ValueError(f"{label} không hữu hạn.")
        return value

    W = finite_sum(weights.values(), "Tổng trọng số ban đầu")

    branch_data = {}

    for branch in branches:
        i = branch["id"]
        vertices = branch["vertices"]

        branch_data[i] = {
            "block_id": branch["block_id"],
            "attachment": branch["attachment"],
            "vertices": vertices,
            "mass": finite_sum(
                (weights[v] for v in vertices), f"Khối lượng nhánh {i}"
            ),
            "lower_delta": finite_sum(
                (lower[v] - weights[v] for v in vertices),
                f"Tổng điều chỉnh dưới nhánh {i}"
            ),
            "upper_delta": finite_sum(
                (upper[v] - weights[v] for v in vertices),
                f"Tổng điều chỉnh trên nhánh {i}"
            )
        }

    target_bounds = (
        lower[target] - weights[target],
        upper[target] - weights[target]
    )

    return W, branch_data, target_bounds


def lp_status_name(status):
    status_map = {
        0: "optimal",
        1: "iteration_or_time_limit",
        2: "infeasible",
        3: "unbounded",
        4: "solver_error"
    }
    return status_map.get(status, "unknown")


def build_lp_result(result, W, branch_data, R,
                    nvar, ub_rows, ub_nnz, eq_nnz,
                    sparse_solver):

    common = {
        "success": bool(result.success),
        "status": int(result.status),
        "status_name": lp_status_name(result.status),
        "message": str(result.message),
        "objective": None,
        "delta_target": None,
        "branch_deltas": None,
        "total_branch_delta": None,
        "W": W,
        "branch_data": branch_data,
        "lp_nvars": nvar,
        "lp_ub_rows": ub_rows,
        "lp_ub_nnz": ub_nnz,
        "lp_eq_nnz": eq_nnz,
        "raw_result": result,
        "optimality_certified": False,
        "certification_status": "not_exactly_certified",
    }

    if result.success:
        common.update({
            "objective": float(result.fun),
            "delta_target": float(result.x[0]),
            "branch_deltas": {
                i: float(result.x[i + 1])
                for i in range(R)
            },
            "total_branch_delta": float(
                sum(result.x[i + 1] for i in range(R))
            )
        })

    return common




def diagnose_lp_solution(c, A_ub, b_ub, A_eq, b_eq, bounds, result,
                         *, row_scale_ub=None, row_scale_eq=None):
    """Recompute primal/dual KKT diagnostics from the exact LP arrays sent to HiGHS.

    This is a floating-point diagnostic, not an exact optimality certificate.
    Sparse matrices are copied and retained by the caller for reproducibility.
    """
    from scipy.sparse import issparse
    c = np.asarray(c, dtype=float)
    b_ub = np.asarray(b_ub, dtype=float)
    b_eq = np.asarray(b_eq, dtype=float)
    n = c.size
    if not result.success or result.x is None:
        return {"available": False, "classification": "solver_no_primal"}

    x = np.asarray(result.x, dtype=float)
    if x.shape != (n,) or not np.all(np.isfinite(x)):
        return {"available": False, "classification": "invalid_primal_vector"}

    def mv(A, v):
        return np.asarray(A @ v, dtype=float).reshape(-1)

    ub_lhs = mv(A_ub, x) if A_ub is not None else np.empty(0)
    eq_lhs = mv(A_eq, x) if A_eq is not None else np.empty(0)
    ub_violation = np.maximum(ub_lhs - b_ub, 0.0)
    eq_residual = eq_lhs - b_eq
    lower_violation, upper_violation = [], []
    for xi, bd in zip(x, bounds):
        lo, hi = bd
        lower_violation.append(max(0.0, lo - xi) if lo is not None else 0.0)
        upper_violation.append(max(0.0, xi - hi) if hi is not None else 0.0)
    lower_violation = np.asarray(lower_violation)
    upper_violation = np.asarray(upper_violation)

    ineqlin = getattr(result, "ineqlin", None)
    eqlin = getattr(result, "eqlin", None)
    lower = getattr(result, "lower", None)
    upper = getattr(result, "upper", None)
    if any(v is None or getattr(v, "marginals", None) is None
           for v in (ineqlin, eqlin, lower, upper)):
        return {
            "available": True, "classification": "primal_checked_duals_unavailable",
            "max_ub_violation": float(np.max(ub_violation, initial=0.0)),
            "max_eq_abs_residual": float(np.max(np.abs(eq_residual), initial=0.0)),
            "max_bound_violation": float(max(np.max(lower_violation, initial=0.0),
                                             np.max(upper_violation, initial=0.0)))
        }

    y_ub = np.asarray(ineqlin.marginals, dtype=float)
    y_eq = np.asarray(eqlin.marginals, dtype=float)
    y_lo = np.asarray(lower.marginals, dtype=float)
    y_hi = np.asarray(upper.marginals, dtype=float)
    # SciPy exposes marginals as objective derivatives with respect to RHS
    # and bounds; the KKT gradient convention is c - A^T*y - bound_marginals.
    stationarity = c.copy()
    if A_ub is not None:
        stationarity -= np.asarray(A_ub.T @ y_ub).reshape(-1)
    if A_eq is not None:
        stationarity -= np.asarray(A_eq.T @ y_eq).reshape(-1)
    stationarity -= y_lo + y_hi

    # For scipy/HiGHS minimization convention: <= marginals <= 0,
    # lower-bound marginals >= 0, upper-bound marginals <= 0.
    sign_ub = np.maximum(y_ub, 0.0)
    sign_lo = np.maximum(-y_lo, 0.0)
    sign_hi = np.maximum(y_hi, 0.0)
    comp_ub = y_ub * (b_ub - ub_lhs)
    comp_lo, comp_hi = [], []
    for i, (lo, hi) in enumerate(bounds):
        comp_lo.append(y_lo[i] * (x[i] - lo) if lo is not None else 0.0)
        comp_hi.append(y_hi[i] * (hi - x[i]) if hi is not None else 0.0)
    comp = np.concatenate([comp_ub, np.asarray(comp_lo), np.asarray(comp_hi)])
    dual_obj = float(np.dot(b_ub, y_ub) + np.dot(b_eq, y_eq))
    for i, (lo, hi) in enumerate(bounds):
        if lo is not None:
            dual_obj += float(lo * y_lo[i])
        if hi is not None:
            dual_obj += float(hi * y_hi[i])
    primal_obj = float(np.dot(c, x))
    gap = primal_obj - dual_obj
    scale = max(1.0, abs(primal_obj), abs(dual_obj))
    metrics = {
        "available": True,
        "classification": "kkt_diagnostic_only",
        "primal_objective_recomputed": primal_obj,
        "dual_objective_recomputed": dual_obj,
        "primal_dual_gap": gap,
        "relative_primal_dual_gap": abs(gap) / scale,
        "max_ub_violation": float(np.max(ub_violation, initial=0.0)),
        "max_eq_abs_residual": float(np.max(np.abs(eq_residual), initial=0.0)),
        "max_bound_violation": float(max(np.max(lower_violation, initial=0.0),
                                         np.max(upper_violation, initial=0.0))),
        "stationarity_inf": float(np.max(np.abs(stationarity), initial=0.0)),
        "dual_ub_sign_violation": float(np.max(sign_ub, initial=0.0)),
        "dual_lower_sign_violation": float(np.max(sign_lo, initial=0.0)),
        "dual_upper_sign_violation": float(np.max(sign_hi, initial=0.0)),
        "complementarity_inf": float(np.max(np.abs(comp), initial=0.0)),
    }
    eq_scale = max(1.0, float(np.max(np.abs(b_eq), initial=0.0)),
                   float(np.max(np.abs(eq_lhs), initial=0.0)))
    ub_scale = max(1.0, float(np.max(np.abs(b_ub), initial=0.0)),
                   float(np.max(np.abs(ub_lhs), initial=0.0)))
    stat_scale = max(1.0, float(np.max(np.abs(c), initial=0.0)),
                     float(np.max(np.abs(A_ub.T @ y_ub), initial=0.0)) if A_ub is not None else 0.0,
                     float(np.max(np.abs(A_eq.T @ y_eq), initial=0.0)) if A_eq is not None else 0.0,
                     float(np.max(np.abs(y_lo + y_hi), initial=0.0)))
    metrics["relative_eq_residual"] = metrics["max_eq_abs_residual"] / eq_scale
    metrics["relative_ub_violation"] = metrics["max_ub_violation"] / ub_scale
    metrics["relative_stationarity"] = metrics["stationarity_inf"] / stat_scale
    metrics["relative_complementarity"] = metrics["complementarity_inf"] / max(1.0, abs(primal_obj), abs(dual_obj))
    metrics["diagnostic_threshold"] = 1e-7
    metrics["numerical_kkt_pass"] = all(
        metrics[key] <= metrics["diagnostic_threshold"]
        for key in ("relative_eq_residual", "relative_ub_violation",
                    "relative_stationarity", "relative_complementarity",
                    "relative_primal_dual_gap")
    )
    metrics["classification"] = (
        "numerical_kkt_diagnostic_pass" if metrics["numerical_kkt_pass"]
        else "numerical_kkt_warning"
    )
    metrics["exact_certificate"] = False
    return metrics



def fraction_lp_primal_dual_certificate(c, A_ub, b_ub, A_eq, b_eq,
                                        bounds, result, *, max_nnz=5000):
    """Exact rational audit of a HiGHS LP primal/dual pair.

    Every finite float64 coefficient and returned value is interpreted as its
    exact binary rational. This routine certifies the LP represented by the
    supplied snapshot only; it does not by itself certify equivalence to the
    original vertex-median LP.
    """
    from fractions import Fraction
    if result is None or not getattr(result, "success", False) or result.x is None:
        return {"checked": False, "status": "no_successful_primal_dual_pair"}
    mats = [A_ub, A_eq]
    nnz = sum(int(M.nnz) if issparse(M) else int(np.count_nonzero(M)) for M in mats)
    if nnz > max_nnz:
        return {"checked": False, "status": "size_limit", "nnz": nnz, "max_nnz": max_nnz}
    f = _fraction_from_numeric
    cF = [f(v) for v in np.asarray(c, dtype=float)]
    xF = [f(v) for v in np.asarray(result.x, dtype=float)]
    def rows_as_fraction(M):
        if issparse(M):
            C = M.tocsr()
            for i in range(C.shape[0]):
                yield [(int(j), f(v)) for j, v in zip(C.indices[C.indptr[i]:C.indptr[i+1]],
                                                        C.data[C.indptr[i]:C.indptr[i+1]])]
        else:
            A = np.asarray(M, dtype=float)
            for i in range(A.shape[0]):
                yield [(j, f(v)) for j, v in enumerate(A[i]) if v != 0]
    Aub_rows=list(rows_as_fraction(A_ub)); Aeq_rows=list(rows_as_fraction(A_eq))
    bub=[f(v) for v in np.asarray(b_ub,dtype=float)]
    beq=[f(v) for v in np.asarray(b_eq,dtype=float)]
    ub_res=[sum((a*xF[j] for j,a in row),Fraction(0))-bub[i]
            for i,row in enumerate(Aub_rows)]
    eq_res=[sum((a*xF[j] for j,a in row),Fraction(0))-beq[i]
            for i,row in enumerate(Aeq_rows)]
    bound_res=[]
    for j,(lo,hi) in enumerate(bounds):
        if lo is not None and math.isfinite(float(lo)):
            bound_res.append(f(lo)-xF[j])
        if hi is not None and math.isfinite(float(hi)):
            bound_res.append(xF[j]-f(hi))
    primal_exact = all(v <= 0 for v in ub_res) and all(v == 0 for v in eq_res) and all(v <= 0 for v in bound_res)
    cobj=sum((cF[j]*xF[j] for j in range(len(cF))),Fraction(0))
    dual_available = (getattr(result,"ineqlin",None) is not None
                      and getattr(result,"eqlin",None) is not None
                      and getattr(result,"lower",None) is not None
                      and getattr(result,"upper",None) is not None)
    if not dual_available:
        return {"checked":True,"status":"primal_exact_only" if primal_exact else "primal_not_exact",
                "primal_exact":primal_exact,"primal_objective":cobj,
                "max_ub_violation":max(ub_res,default=Fraction(0)),
                "max_abs_eq_residual":max((abs(v) for v in eq_res),default=Fraction(0))}
    y=[f(v) for v in result.ineqlin.marginals]
    z=[f(v) for v in result.eqlin.marginals]
    alpha=[f(v) for v in result.lower.marginals]
    beta=[f(v) for v in result.upper.marginals]
    signs_ok=all(v<=0 for v in y) and all(v>=0 for v in alpha) and all(v<=0 for v in beta)
    station=[cF[j]-alpha[j]-beta[j] for j in range(len(cF))]
    for i,row in enumerate(Aub_rows):
        for j,a in row: station[j]-=a*y[i]
    for i,row in enumerate(Aeq_rows):
        for j,a in row: station[j]-=a*z[i]
    station_exact=all(v==0 for v in station)
    bound_terms=Fraction(0)
    for j,(lo,hi) in enumerate(bounds):
        if lo is not None and math.isfinite(float(lo)):
            bound_terms += f(lo)*alpha[j]
        elif alpha[j] != 0:
            signs_ok=False
        if hi is not None and math.isfinite(float(hi)):
            bound_terms += f(hi)*beta[j]
        elif beta[j] != 0:
            signs_ok=False
    dual_obj=sum((bub[i]*y[i] for i in range(len(y))),Fraction(0))
    dual_obj+=sum((beq[i]*z[i] for i in range(len(z))),Fraction(0))
    dual_obj+=bound_terms
    dual_feasible=signs_ok and station_exact
    gap=cobj-dual_obj
    certified=primal_exact and dual_feasible and gap==0
    return {
        "checked":True,
        "status":"exact_optimal_certificate" if certified else
                 ("exact_primal_and_dual_feasible_nonzero_gap" if primal_exact and dual_feasible else
                  "exact_primal_only" if primal_exact else "not_exactly_certified"),
        "primal_exact":primal_exact,
        "dual_signs_exact":signs_ok,
        "dual_stationarity_exact":station_exact,
        "dual_feasible_exact":dual_feasible,
        "primal_objective":cobj,
        "dual_objective":dual_obj,
        "exact_gap":gap,
        "exact_optimal":certified,
        "max_ub_violation":max(ub_res,default=Fraction(0)),
        "max_abs_eq_residual":max((abs(v) for v in eq_res),default=Fraction(0)),
        "max_abs_stationarity":max((abs(v) for v in station),default=Fraction(0)),
    }


def _attach_lp_diagnostics(lp_result, c, A_ub, b_ub, A_eq, b_eq, bounds,
                           *, row_scale_ub=None, row_scale_eq=None,
                           column_scale=None, solver_snapshot=None,
                           retain_matrices=True):
    """Attach reproducible LP snapshot and independently recomputed KKT metrics."""
    raw = lp_result["raw_result"]
    lp_result["kkt_diagnostics"] = diagnose_lp_solution(
        c, A_ub, b_ub, A_eq, b_eq, bounds, raw,
        row_scale_ub=row_scale_ub, row_scale_eq=row_scale_eq
    )
    lp_result["exact_lp_certificate"] = fraction_lp_primal_dual_certificate(
        c, A_ub, b_ub, A_eq, b_eq, bounds, raw, max_nnz=5000
    )
    lp_result["lp_scaling"] = {
        "row_scale_ub": None if row_scale_ub is None else np.asarray(row_scale_ub, dtype=float).copy(),
        "row_scale_eq": None if row_scale_eq is None else np.asarray(row_scale_eq, dtype=float).copy(),
        "column_scale": None if column_scale is None else np.asarray(column_scale, dtype=float).copy(),
        "note": "Snapshot stores solver arrays; diagnostics use original variable coordinates and the documented row/column scales."
    }
    if retain_matrices:
        lp_result["lp_snapshot"] = {
            "c": np.asarray(c, dtype=float).copy(),
            "A_ub": A_ub.copy() if hasattr(A_ub, "copy") else np.array(A_ub, copy=True),
            "b_ub": np.asarray(b_ub, dtype=float).copy(),
            "A_eq": A_eq.copy() if hasattr(A_eq, "copy") else np.array(A_eq, copy=True),
            "b_eq": np.asarray(b_eq, dtype=float).copy(),
            "A_eq_unscaled": A_eq.copy() if hasattr(A_eq, "copy") else np.array(A_eq, copy=True),
            "b_eq_unscaled": np.asarray(b_eq, dtype=float).copy(),
            "bounds": list(bounds),
        }
        if solver_snapshot is not None:
            lp_result["lp_snapshot"]["solver_c"] = np.asarray(solver_snapshot["c"], dtype=float).copy()
            lp_result["lp_snapshot"]["solver_A_ub"] = solver_snapshot["A_ub"].copy()
            lp_result["lp_snapshot"]["solver_A_eq"] = solver_snapshot["A_eq"].copy()
            lp_result["lp_snapshot"]["solver_bounds"] = list(solver_snapshot["bounds"])
    return lp_result





def _map_transformed_duals_to_untransformed_blocks(result, root_blocks,
                                                    block_info, row_scale_eq):
    """Map transformed equality multipliers back by lambda_B = D_B.T y_B.

    This is the exact algebraic row-operation inverse for the *untransformed
    branch-aggregate LP*. It is not, by itself, a certificate for the separate
    original-vertex LP.
    """
    if not result.success or getattr(result, "eqlin", None) is None:
        return {"available": False, "reason": "solver_has_no_dual_solution"}
    marginals = np.asarray(result.eqlin.marginals, dtype=float)
    row_scale_eq = np.asarray(row_scale_eq, dtype=float)
    offset = 1
    mapped = {}
    for block in root_blocks:
        bid = block["id"]
        info = block_info[bid]
        k = info["k"]
        y_scaled = marginals[offset:offset + k]
        scale = row_scale_eq[offset:offset + k]
        y_unscaled = scale * y_scaled
        D = info.get("D_sparse", info.get("D"))
        if D is None:
            return {"available": False, "reason": f"missing D for block {bid}"}
        lam = np.asarray(D.T @ y_unscaled, dtype=float).reshape(-1)
        DH = info["DH"]
        Da = np.asarray(info["Da"], dtype=float)
        # These products provide the original untransformed LP coefficients
        # without materializing H: H.T @ lambda = (D H).T @ y and
        # a.T @ lambda = (D a).T @ y.
        branch_dual_coefficients = np.asarray(
            DH.T @ y_unscaled, dtype=float
        ).reshape(-1)
        target_total_dual_coefficient = float(np.dot(Da, y_unscaled))
        mapped[bid] = {
            "transformed_row_dual": y_scaled.copy(),
            "unscaled_transformed_row_dual": y_unscaled.copy(),
            "untransformed_block_dual": lam,
            "branch_dual_coefficients_Ht_lambda": branch_dual_coefficients,
            "target_total_dual_coefficient_at_dot_a_lambda": target_total_dual_coefficient,
            "slack_dual_coefficients": lam.copy(),
            "mapping": "lambda_B = D_B.T @ y_B; H_B.T lambda_B = (D_B H_B).T y_B; a_B.T lambda_B = (D_B a_B).T y_B",
            "dimension": int(k),
        }
        offset += k
    if offset != marginals.size:
        return {"available": False, "reason": "unexpected equality dual dimension"}
    return {
        "available": True,
        "target_lp": "untransformed branch-aggregate LP",
        "not_original_vertex_lp_certificate": True,
        "blocks": mapped,
    }



def solve_inverse_cactus_transformed(
    G, target, weights, lower, upper,
    root_blocks, branches, block_transforms
):
    """
    Solve inverse weighted 1-median on a cactus graph
    using invertible block-wise difference transformations.

    Original variables:
        delta_target
        branch deltas
        S = sum(branch deltas)
        absolute-value auxiliaries

    Additional variables:
        h_B >= 0 for each root block

    Median constraints:
        D_B H_B (m_B + delta_B) + D_B h_B
            = D_B a_B * T

    where:
        T = W + delta_target + S

    The original objective and weight bounds are preserved.
    """

    # ---------------------------------------------------------
    # 1. Prepare original LP data
    # ---------------------------------------------------------

    root_blocks, branches = _validate_cactus_decomposition(
        G, target, weights, lower, upper, root_blocks, branches
    )

    W, branch_data, target_bounds = prepare_lp_data(
        G, target, weights, lower, upper,
        root_blocks, branches
    )

    R = len(branches)

    branch_lookup = {
        (b["block_id"], b["attachment"]): b["id"]
        for b in branches
    }

    if len(branch_lookup) != R:
        raise ValueError(
            "Duplicate (block_id, attachment) in branch data."
        )

    # ---------------------------------------------------------
    # 2. Validate transformed block data and count slacks
    # ---------------------------------------------------------

    block_info = {}
    total_slacks = 0

    for block in root_blocks:

        block_id = block["id"]

        if block_id not in block_transforms:
            raise KeyError(
                f"Missing transform for block {block_id}."
            )

        info = block_transforms[block_id]

        required_keys = {"order", "H", "D", "DH", "Da"}

        if not required_keys.issubset(info):
            raise KeyError(
                f"Block {block_id}: missing transform keys."
            )

        order = list(info["order"])

        H = np.asarray(info["H"], dtype=float)
        D = np.asarray(info["D"], dtype=float)
        DH = np.asarray(info["DH"], dtype=float)
        Da = np.asarray(info["Da"], dtype=float)

        k = len(order)

        if H.shape != (k, k):
            raise ValueError(
                f"Block {block_id}: invalid H shape."
            )

        if D.shape != (k, k):
            raise ValueError(
                f"Block {block_id}: invalid D shape."
            )

        if DH.shape != (k, k):
            raise ValueError(
                f"Block {block_id}: invalid DH shape."
            )

        if Da.shape != (k,):
            raise ValueError(
                f"Block {block_id}: invalid Da shape."
            )

        # Do not compare D @ H and the analytically constructed DH with
        # np.allclose here.  For severely ill-scaled but valid blocks, the
        # two mathematically equivalent constructions can differ by more
        # than the default elementwise tolerance because D is ill-conditioned.
        # Shape and finiteness are structural requirements; the transform
        # construction is independently covered by dense/sparse regression
        # tests.  A numerical allclose assertion here rejected valid blocks.
        if not (
            np.all(np.isfinite(H))
            and np.all(np.isfinite(D))
            and np.all(np.isfinite(DH))
            and np.all(np.isfinite(Da))
        ):
            raise ValueError(
                f"Block {block_id}: transform contains non-finite values."
            )

        expected = build_block_transform_DH_sparse_candidate(
            G, block, target, sparse_only=False
        )
        expected_DH = expected["DH"].toarray()
        if (
            order != expected["order"]
            or not np.array_equal(H, expected["H"])
            or not np.array_equal(D, expected["D"])
            or not np.array_equal(DH, expected_DH)
            or not np.array_equal(Da, expected["Da"])
        ):
            raise ValueError(
                f"Block {block_id}: dense transform coefficients do not "
                "match the graph-derived transform."
            )

        if np.linalg.matrix_rank(D) != k:
            raise ValueError(
                f"Block {block_id}: D is not invertible."
            )

        branch_ids = []

        for attachment in order:

            key = (block_id, attachment)

            if key not in branch_lookup:
                raise KeyError(
                    f"Missing branch for block {block_id}, "
                    f"attachment {attachment}."
                )

            branch_ids.append(branch_lookup[key])

        # Check no duplicate branch IDs within a block
        if len(set(branch_ids)) != k:
            raise ValueError(
                f"Block {block_id}: duplicate branch mapping."
            )

        block_info[block_id] = {
            "order": order,
            "H": H,
            "D": D,
            "DH": DH,
            "Da": Da,
            "branch_ids": branch_ids,
            "slack_offset": total_slacks,
            "k": k
        }

        total_slacks += k

    # Every branch must appear in exactly one root block
    mapped_branch_ids = [
        i
        for info in block_info.values()
        for i in info["branch_ids"]
    ]

    if (
        len(mapped_branch_ids) != R
        or set(mapped_branch_ids) != set(range(R))
    ):
        raise ValueError(
            "The transformed blocks do not map all branches "
            "exactly once."
        )

    # ---------------------------------------------------------
    # 3. Variable indexing
    # ---------------------------------------------------------

    idx_S = R + 1
    idx_abs_start = R + 2

    original_nvar = 2 * R + 3
    nvar = original_nvar + total_slacks

    def idx_delta(i):
        return i

    def idx_abs(i):
        return idx_abs_start + i

    def idx_slack(block_id, j):
        return (
            original_nvar
            + block_info[block_id]["slack_offset"]
            + j
        )

    # ---------------------------------------------------------
    # 4. Objective
    # ---------------------------------------------------------

    c = np.zeros(nvar, dtype=float)

    # Only absolute-value variables contribute to the objective
    c[idx_abs_start:idx_abs_start + R + 1] = 1.0

    # ---------------------------------------------------------
    # 5. Variable bounds
    # ---------------------------------------------------------

    bounds = [target_bounds]

    for i in range(R):
        data = branch_data[i]

        bounds.append((
            data["lower_delta"],
            data["upper_delta"]
        ))

    # S is unrestricted; equality defines its value
    bounds.append((None, None))

    # Absolute-value auxiliaries
    bounds += [(0, None)] * (R + 1)

    # Block-specific nonnegative slacks
    bounds += [(0, None)] * total_slacks

    if len(bounds) != nvar:
        raise RuntimeError(
            "Variable bounds do not match LP dimension."
        )

    # ---------------------------------------------------------
    # 6. Absolute-value inequalities
    # ---------------------------------------------------------

    ub_rows = 2 * (R + 1)

    A_ub = lil_matrix(
        (ub_rows, nvar),
        dtype=float
    )

    b_ub = np.zeros(ub_rows, dtype=float)

    row = 0

    for i in range(R + 1):

        # delta_i - abs_i <= 0
        A_ub[row, idx_delta(i)] = 1.0
        A_ub[row, idx_abs(i)] = -1.0
        row += 1

        # -delta_i - abs_i <= 0
        A_ub[row, idx_delta(i)] = -1.0
        A_ub[row, idx_abs(i)] = -1.0
        row += 1

    # ---------------------------------------------------------
    # 7. Equality constraints
    # ---------------------------------------------------------

    block_eq_rows = sum(
        info["k"] for info in block_info.values()
    )

    eq_rows = 1 + block_eq_rows

    A_eq = lil_matrix(
        (eq_rows, nvar),
        dtype=float
    )

    b_eq = np.zeros(eq_rows, dtype=float)

    # 7.1 S = sum(branch deltas)
    A_eq[0, idx_S] = 1.0

    for i in range(R):
        A_eq[0, idx_delta(i + 1)] = -1.0

    # 7.2 Transformed median equalities
    row = 1

    for block in root_blocks:

        block_id = block["id"]
        info = block_info[block_id]

        DH = info["DH"]
        Da = info["Da"]
        branch_ids = info["branch_ids"]

        k = info["k"]

        masses = np.array([
            branch_data[i]["mass"]
            for i in branch_ids
        ], dtype=float)

        # Constant term:
        # DH @ masses - Da * W
        #
        # Move to RHS:
        # b = Da * W - DH @ masses
        block_rhs = Da * W - DH @ masses

        for r in range(k):

            # Coefficients of branch delta variables
            for j, branch_id in enumerate(branch_ids):

                A_eq[row, idx_delta(branch_id + 1)] += (
                    DH[r, j]
                )

            # Shared total T = W + delta_target + S
            A_eq[row, idx_delta(0)] -= Da[r]
            A_eq[row, idx_S] -= Da[r]

            # D @ h_B
            for j in range(k):

                A_eq[row, idx_slack(block_id, j)] += (
                    info["D"][r, j]
                )

            b_eq[row] = block_rhs[r]

            row += 1

    if row != eq_rows:
        raise RuntimeError(
            "Unexpected transformed equality row count."
        )

    # ---------------------------------------------------------
    # 8. Convert to CSR and solve
    # ---------------------------------------------------------

    A_ub = A_ub.tocsr()
    A_eq = A_eq.tocsr()

    result = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10,
                 "dual_feasibility_tolerance": 1e-10},
    )

    # ---------------------------------------------------------
    # 9. Preserve original result interface
    # ---------------------------------------------------------

    lp_result = build_lp_result(
        result=result,
        W=W,
        branch_data=branch_data,
        R=R,
        nvar=nvar,
        ub_rows=A_ub.shape[0],
        ub_nnz=A_ub.nnz,
        eq_nnz=A_eq.nnz,
        sparse_solver=True
    )
    lp_result = _attach_lp_diagnostics(
        lp_result, c, A_ub, b_ub, A_eq, b_eq, bounds,
        row_scale_ub=np.ones(A_ub.shape[0]),
        row_scale_eq=np.ones(A_eq.shape[0]),
    )
    lp_result["untransformed_block_duals"] = _map_transformed_duals_to_untransformed_blocks(
        result, root_blocks, block_info, np.ones(A_eq.shape[0])
    )
    lp_result["unscaled_lp_duals"] = unscale_lp_marginals_exact_coordinates(
        result, row_scale_ub=np.ones(A_ub.shape[0]),
        row_scale_eq=np.ones(A_eq.shape[0]),
    )

    lp_result["transformed"] = True
    lp_result["lp_original_nvars"] = original_nvar
    lp_result["lp_slack_vars"] = total_slacks
    lp_result["lp_block_eq_rows"] = block_eq_rows
    lp_result["lp_eq_rows"] = A_eq.shape[0]

    if result.success:
        lp_result["block_slacks"] = {
            block_id: np.asarray([
                result.x[idx_slack(block_id, j)]
                for j in range(info["k"])
            ])
            for block_id, info in block_info.items()
        }

        lp_result["transformed_eq_residual"] = float(
            np.max(np.abs(A_eq @ result.x - b_eq))
        )

    return lp_result


def solve_inverse_cactus_transformed_sparse(
    G, target, weights, lower, upper,
    root_blocks, branches, block_transforms,
    validation_tol=1e-9
):
    """
    Sparse end-to-end block-transform and LP assembly.

    DH and D are stored as CSR. H is not constructed, and D is never
    materialized as a dense matrix. The invertibility of D follows from
    its block-lower-triangular construction and nonzero diagonal.
    validation_tol is retained for call compatibility. Transform dictionaries
    are always rebuilt from the graph and compared structurally.
    """

    if not np.isfinite(validation_tol) or validation_tol < 0:
        raise ValueError("validation_tol phải hữu hạn và không âm.")

    # ---------------------------------------------------------
    # 1. Prepare original LP data
    # ---------------------------------------------------------

    root_blocks, branches = _validate_cactus_decomposition(
        G, target, weights, lower, upper, root_blocks, branches
    )

    W, branch_data, target_bounds = prepare_lp_data(
        G, target, weights, lower, upper,
        root_blocks, branches
    )

    R = len(branches)

    branch_lookup = {
        (b["block_id"], b["attachment"]): b["id"]
        for b in branches
    }

    if len(branch_lookup) != R:
        raise ValueError(
            "Duplicate (block_id, attachment) in branch data."
        )

    branch_ids_all = [b["id"] for b in branches]

    if (
        len(set(branch_ids_all)) != R
        or set(branch_ids_all) != set(range(R))
    ):
        raise ValueError(
            "Branch IDs must be unique consecutive integers "
            "from 0 to R-1."
        )

    # ---------------------------------------------------------
    # 2. Validate transformed block data
    # ---------------------------------------------------------

    block_info = {}
    total_slacks = 0

    root_block_ids = [block["id"] for block in root_blocks]

    if len(set(root_block_ids)) != len(root_block_ids):
        raise ValueError("Duplicate root block IDs.")

    if set(root_block_ids) != set(block_transforms.keys()):
        raise ValueError(
            "Root block IDs and transform block IDs do not match."
        )

    for block in root_blocks:

        block_id = block["id"]

        info = block_transforms[block_id]

        required_keys = {"order", "DH", "Da", "D_sparse"}
        if not required_keys.issubset(info):
            raise KeyError(f"Block {block_id}: missing sparse transform keys.")
        order = list(info["order"])
        Da = np.asarray(info["Da"], dtype=float)
        DH_raw = info["DH"]
        DH = DH_raw.tocsr().astype(float) if issparse(DH_raw) else csr_matrix(np.asarray(DH_raw, dtype=float))
        D_sparse = info["D_sparse"].tocsr().astype(float)
        k = len(order)
        if k == 0 or DH.shape != (k, k) or D_sparse.shape != (k, k) or Da.shape != (k,):
            raise ValueError(f"Block {block_id}: invalid sparse transform shape.")
        if not (np.all(np.isfinite(Da)) and np.all(np.isfinite(DH.data)) and np.all(np.isfinite(D_sparse.data))):
            raise ValueError(f"Block {block_id}: non-finite sparse transform values.")
        diagonal = D_sparse.diagonal()
        if diagonal.size != k or np.any(diagonal == 0.0):
            raise ValueError(f"Block {block_id}: singular difference operator.")
        # Structural certificate: inspect sparse coordinates only.
        d_coo = D_sparse.tocoo()
        if np.any(d_coo.row < d_coo.col):
            raise ValueError(f"Block {block_id}: difference operator is not lower triangular.")

        expected = build_block_transform_DH_sparse_candidate(
            G, block, target, sparse_only=True
        )
        if order != expected["order"] or not np.array_equal(Da, expected["Da"]):
            raise ValueError(f"Block {block_id}: transform metadata is inconsistent with the graph.")
        dh_diff = (DH - expected["DH"]).tocsr()
        dh_diff.eliminate_zeros()
        d_diff = (D_sparse - expected["D_sparse"]).tocsr()
        d_diff.eliminate_zeros()
        if dh_diff.nnz or d_diff.nnz:
            raise ValueError(f"Block {block_id}: sparse transform coefficients do not match the graph-derived transform.")

        # Validate branch mapping
        branch_ids = []

        for attachment in order:

            key = (block_id, attachment)

            if key not in branch_lookup:
                raise KeyError(
                    f"Missing branch for block {block_id}, "
                    f"attachment {attachment}."
                )

            branch_ids.append(branch_lookup[key])

        if len(set(branch_ids)) != k:
            raise ValueError(
                f"Block {block_id}: duplicate branch mapping."
            )

        block_info[block_id] = {
            "order": order,
            "D_sparse": D_sparse,
            "DH": DH,
            "Da": Da,
            "branch_ids": branch_ids,
            "slack_offset": total_slacks,
            "k": k
        }

        total_slacks += k

    # Every branch must appear exactly once
    mapped_branch_ids = [
        branch_id
        for info in block_info.values()
        for branch_id in info["branch_ids"]
    ]

    if (
        len(mapped_branch_ids) != R
        or len(set(mapped_branch_ids)) != R
        or set(mapped_branch_ids) != set(range(R))
    ):
        raise ValueError(
            "The transformed blocks do not map all branches "
            "exactly once."
        )

    # ---------------------------------------------------------
    # 3. Variable indexing
    # ---------------------------------------------------------

    idx_S = R + 1
    idx_abs_start = R + 2

    original_nvar = 2 * R + 3
    nvar = original_nvar + total_slacks

    def idx_delta(i):
        return i

    def idx_abs(i):
        return idx_abs_start + i

    def idx_slack(block_id, j):
        return (
            original_nvar
            + block_info[block_id]["slack_offset"]
            + j
        )

    # ---------------------------------------------------------
    # 4. Objective
    # ---------------------------------------------------------

    c = np.zeros(nvar, dtype=float)

    c[idx_abs_start:idx_abs_start + R + 1] = 1.0

    # ---------------------------------------------------------
    # 5. Variable bounds
    # ---------------------------------------------------------

    bounds = [target_bounds]

    for i in range(R):

        data = branch_data[i]

        bounds.append((
            data["lower_delta"],
            data["upper_delta"]
        ))

    bounds.append((None, None))

    bounds += [(0, None)] * (R + 1)
    bounds += [(0, None)] * total_slacks

    if len(bounds) != nvar:
        raise RuntimeError(
            "Variable bounds do not match LP dimension."
        )

    # ---------------------------------------------------------
    # 6. Absolute-value inequalities
    # ---------------------------------------------------------

    ub_rows = 2 * (R + 1)

    A_ub = lil_matrix(
        (ub_rows, nvar),
        dtype=float
    )

    b_ub = np.zeros(ub_rows, dtype=float)

    row = 0

    for i in range(R + 1):

        A_ub[row, idx_delta(i)] = 1.0
        A_ub[row, idx_abs(i)] = -1.0
        row += 1

        A_ub[row, idx_delta(i)] = -1.0
        A_ub[row, idx_abs(i)] = -1.0
        row += 1

    # ---------------------------------------------------------
    # 7. Equality constraints
    # ---------------------------------------------------------

    block_eq_rows = sum(
        info["k"] for info in block_info.values()
    )

    eq_rows = 1 + block_eq_rows

    A_eq = lil_matrix(
        (eq_rows, nvar),
        dtype=float
    )

    b_eq = np.zeros(eq_rows, dtype=float)

    # 7.1 S = sum(branch deltas)
    A_eq[0, idx_S] = 1.0

    for i in range(R):
        A_eq[0, idx_delta(i + 1)] = -1.0

    # 7.2 Transformed median equalities
    row = 1

    for block in root_blocks:

        block_id = block["id"]
        info = block_info[block_id]

        DH = info["DH"]
        D_sparse = info["D_sparse"]
        Da = info["Da"]

        branch_ids = info["branch_ids"]
        k = info["k"]

        masses = np.asarray([
            branch_data[i]["mass"]
            for i in branch_ids
        ], dtype=float)

        # CSR @ dense vector returns a dense vector
        block_rhs = Da * W - DH @ masses

        for r in range(k):

            # Branch adjustment coefficients
            # Access only the required CSR row
            dh_row = DH.getrow(r)

            for j, value in zip(
                dh_row.indices,
                dh_row.data
            ):
                branch_id = branch_ids[int(j)]

                A_eq[
                    row,
                    idx_delta(branch_id + 1)
                ] += float(value)

            # Shared total T = W + delta_target + S
            A_eq[row, idx_delta(0)] -= Da[r]
            A_eq[row, idx_S] -= Da[r]

            # D @ h_B: insert only nonzeros from this sparse row.
            d_row = D_sparse.getrow(r)
            for j, value in zip(d_row.indices, d_row.data):
                A_eq[row, idx_slack(block_id, int(j))] += float(value)

            b_eq[row] = block_rhs[r]

            row += 1

    if row != eq_rows:
        raise RuntimeError(
            "Unexpected transformed equality row count."
        )

    # ---------------------------------------------------------
    # 8. Convert LP matrices to CSR
    # ---------------------------------------------------------

    A_ub = A_ub.tocsr()
    A_eq = A_eq.tocsr()

    A_eq_unscaled = A_eq.copy()
    b_eq_unscaled = b_eq.copy()
    row_max = np.asarray(abs(A_eq).max(axis=1).toarray(), dtype=float).reshape(-1)
    if np.any(~np.isfinite(row_max)) or np.any(row_max <= 0.0):
        raise ValueError("Sparse LP contains an invalid zero/non-finite equality row.")
    row_scale = 1.0 / row_max
    A_eq = A_eq.multiply(row_scale[:, None]).tocsr()
    b_eq = b_eq * row_scale

    # ---------------------------------------------------------
    # 9. Solve LP
    # ---------------------------------------------------------

    # Positive diagonal column scaling: x = column_scale * z.
    col_max_ub = np.asarray(abs(A_ub).max(axis=0).toarray()).reshape(-1)
    col_max_eq = np.asarray(abs(A_eq).max(axis=0).toarray()).reshape(-1)
    col_max = np.maximum(np.maximum(col_max_ub, col_max_eq), np.abs(c))
    column_scale = np.ones(nvar, dtype=float)
    active_cols = col_max > 0.0
    column_scale[active_cols] = 1.0 / col_max[active_cols]
    column_scale = np.clip(column_scale, 1e-12, 1e12)
    A_ub_solver = A_ub.multiply(column_scale[None, :]).tocsr()
    A_eq_solver = A_eq.multiply(column_scale[None, :]).tocsr()
    c_solver = c * column_scale
    bounds_solver = []
    for lo, hi in bounds:
        bounds_solver.append((
            None if lo is None else float(lo) / column_scale[len(bounds_solver)],
            None if hi is None else float(hi) / column_scale[len(bounds_solver)]
        ))
    if (not np.all(np.isfinite(c_solver))
            or not np.all(np.isfinite(A_ub_solver.data))
            or not np.all(np.isfinite(A_eq_solver.data))
            or any((lo is not None and not math.isfinite(lo)) or
                   (hi is not None and not math.isfinite(hi))
                   for lo, hi in bounds_solver)):
        raise ValueError("Column scaling produced non-finite LP data.")
    result = linprog(
        c_solver,
        A_ub=A_ub_solver,
        b_ub=b_ub,
        A_eq=A_eq_solver,
        b_eq=b_eq,
        bounds=bounds_solver,
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-10,
            "dual_feasibility_tolerance": 1e-10,
        },
    )
    if result.x is not None:
        # Convert primal variables and bound marginals back to original units.
        result.x = np.asarray(result.x, dtype=float) * column_scale
        if getattr(result, "lower", None) is not None:
            result.lower.marginals = np.asarray(result.lower.marginals, dtype=float) / column_scale
            result.lower.residual = np.asarray([
                np.inf if lo is None else result.x[j] - float(lo)
                for j, (lo, hi) in enumerate(bounds)
            ], dtype=float)
        if getattr(result, "upper", None) is not None:
            result.upper.marginals = np.asarray(result.upper.marginals, dtype=float) / column_scale
            result.upper.residual = np.asarray([
                np.inf if hi is None else float(hi) - result.x[j]
                for j, (lo, hi) in enumerate(bounds)
            ], dtype=float)

    # ---------------------------------------------------------
    # 10. Preserve original result interface
    # ---------------------------------------------------------

    lp_result = build_lp_result(
        result=result,
        W=W,
        branch_data=branch_data,
        R=R,
        nvar=nvar,
        ub_rows=A_ub.shape[0],
        ub_nnz=A_ub.nnz,
        eq_nnz=A_eq.nnz,
        sparse_solver=True
    )
    lp_result = _attach_lp_diagnostics(
        lp_result, c, A_ub, b_ub, A_eq, b_eq, bounds,
        row_scale_ub=np.ones(A_ub.shape[0]),
        row_scale_eq=row_scale,
        column_scale=column_scale,
        solver_snapshot={
            "c": c_solver, "A_ub": A_ub_solver, "A_eq": A_eq_solver,
            "bounds": bounds_solver,
        },
    )
    lp_result["lp_snapshot"]["A_eq_unscaled"] = A_eq_unscaled
    lp_result["lp_snapshot"]["b_eq_unscaled"] = b_eq_unscaled
    lp_result["untransformed_block_duals"] = _map_transformed_duals_to_untransformed_blocks(
        result, root_blocks, block_info, row_scale
    )
    lp_result["unscaled_lp_duals"] = unscale_lp_marginals_exact_coordinates(
        result, row_scale_ub=np.ones(A_ub.shape[0]),
        row_scale_eq=row_scale, column_scale=column_scale,
        bound_marginals_already_unscaled=True,
    )

    lp_result["transformed"] = True
    lp_result["sparse_DH"] = True
    lp_result["lp_original_nvars"] = original_nvar
    lp_result["lp_slack_vars"] = total_slacks
    lp_result["lp_block_eq_rows"] = block_eq_rows
    lp_result["lp_eq_rows"] = A_eq.shape[0]
    lp_result["lp_eq_nnz"] = A_eq.nnz

    if result.success:

        lp_result["block_slacks"] = {
            block_id: np.asarray([
                result.x[idx_slack(block_id, j)]
                for j in range(info["k"])
            ])
            for block_id, info in block_info.items()
        }

        lp_result["transformed_eq_residual"] = float(
            np.max(np.abs(A_eq @ result.x - b_eq))
        )

    return lp_result


def recover_weights_checked(
    weights, lower, upper, target, lp_result,
    tol=1e-8
):
    """
    Khôi phục trọng số từ nghiệm LP bằng cách phân phối
    điều chỉnh cùng dấu trong từng nhánh.

    Kiểm tra:
    - Tính khả thi của điều chỉnh tại đỉnh đích.
    - Tính khả thi của tổng điều chỉnh từng nhánh.
    - Tính phân hoạch của các nhánh.
    - Cận trọng số sau khôi phục.
    - Tổng điều chỉnh nhánh khớp nghiệm LP.
    - Chi phí thực tế khớp giá trị mục tiêu LP.
    - Tính hữu hạn và hợp lệ của dữ liệu LP.
    """

    import math

    if not lp_result.get("success", False):
        raise ValueError("Không có nghiệm LP thành công để khôi phục.")

    if not math.isfinite(float(tol)) or tol <= 0:
        raise ValueError("tol phải là số hữu hạn và dương.")

    tol = float(tol)

    def scaled_tol(*values, rel=1e-7):
        return max(tol, rel * max(1.0, *(abs(float(x)) for x in values)))

    nodes = set(weights)

    if set(lower) != nodes or set(upper) != nodes:
        raise ValueError("weights, lower và upper không cùng tập đỉnh.")

    if target not in nodes:
        raise ValueError("Đỉnh đích không thuộc tập trọng số.")

    for v in nodes:
        values = (weights[v], lower[v], upper[v])

        if not all(math.isfinite(float(x)) for x in values):
            raise ValueError(f"Dữ liệu không hữu hạn tại đỉnh {v}.")

        if lower[v] < 0 or lower[v] > weights[v] or weights[v] > upper[v]:
            raise ValueError(f"Cận trọng số không hợp lệ tại đỉnh {v}.")

    branch_data = lp_result["branch_data"]
    branch_deltas = lp_result["branch_deltas"]

    delta_target = float(lp_result["delta_target"])
    lp_objective = float(lp_result["objective"])

    if not math.isfinite(delta_target):
        raise ValueError("Điều chỉnh tại đỉnh đích không hữu hạn.")

    if not math.isfinite(lp_objective) or lp_objective < 0:
        raise ValueError("Mục tiêu LP phải hữu hạn và không âm.")

    # Khôi phục trọng số tại đỉnh đích.
    target_new = float(weights[target]) + delta_target

    target_tol = scaled_tol(lower[target], target_new, upper[target])
    if not (
        lower[target] - target_tol
        <= target_new
        <= upper[target] + target_tol
    ):
        raise ValueError(
            "Điều chỉnh tại đỉnh đích vi phạm cận trọng số."
        )

    adjusted = dict(weights)
    adjusted[target] = target_new

    # Kiểm tra phân hoạch và khôi phục từng nhánh.
    seen = set()

    if set(branch_data) != set(branch_deltas):
        raise ValueError(
            "Tập khóa branch_data và branch_deltas không trùng nhau."
        )

    for i, delta_raw in branch_deltas.items():

        delta = float(delta_raw)

        if not math.isfinite(delta):
            raise ValueError(f"Điều chỉnh nhánh {i} không hữu hạn.")

        vertices = set(branch_data[i]["vertices"])

        if target in vertices:
            raise ValueError(f"Nhánh {i} chứa đỉnh đích.")

        if not vertices.issubset(nodes):
            raise ValueError(f"Nhánh {i} chứa đỉnh ngoài đồ thị.")

        if seen.intersection(vertices):
            raise ValueError("Các nhánh bị giao nhau.")

        seen.update(vertices)

        # Khoảng điều chỉnh tổng hợp khả thi của nhánh.
        min_delta = math.fsum(
            lower[v] - weights[v] for v in vertices
        )
        max_delta = math.fsum(
            upper[v] - weights[v] for v in vertices
        )
        branch_tol = scaled_tol(delta, min_delta, max_delta)

        if delta < min_delta - branch_tol or delta > max_delta + branch_tol:
            raise ValueError(
                f"Tổng điều chỉnh nhánh {i} nằm ngoài khoảng khả thi."
            )

        # If the LP aggregate is at a feasible branch boundary, the
        # corresponding per-vertex solution is uniquely determined:
        # every vertex must be at its lower (or upper) bound.  Recover that
        # boundary directly instead of distributing the aggregate through
        # repeated floating-point subtraction, which can leave tiny residual
        # weights on vertices that must be at the bound.
        boundary_scale = max(
            1.0, abs(delta), abs(min_delta), abs(max_delta)
        )
        boundary_tol = 8.0 * math.ulp(boundary_scale)

        if abs(delta - min_delta) <= boundary_tol:
            for v in vertices:
                adjusted[v] = lower[v]
            continue

        if abs(delta - max_delta) <= boundary_tol:
            for v in vertices:
                adjusted[v] = upper[v]
            continue

        remaining = abs(delta)
        sign = 1.0 if delta >= 0 else -1.0

        # Thứ tự xác định để kết quả có tính tái lập.
        ordered_vertices = sorted(vertices, key=repr)

        for v in ordered_vertices:

            # Không dùng tol làm ngưỡng dừng phân phối.
            if remaining <= 0.0:
                break

            capacity = (
                upper[v] - adjusted[v]
                if sign > 0
                else adjusted[v] - lower[v]
            )

            capacity = max(0.0, float(capacity))
            amount = min(remaining, capacity)

            if amount <= 0.0:
                continue

            old_value = adjusted[v]
            new_value = old_value + sign * amount

            # A requested increment may be smaller than one ULP at this
            # vertex's current magnitude. This does not imply that the whole
            # branch increment is unrepresentable: another vertex in the
            # same branch may have a finer local float spacing. Skip this
            # vertex and let the deterministic scan try the remaining ones.
            # If no vertex can absorb the residual, the aggregate check below
            # still rejects the recovery rather than silently losing mass.
            if new_value == old_value:
                continue

            adjusted[v] = new_value
            remaining -= amount

            if remaining < 0.0:
                remaining = 0.0

        if remaining > branch_tol:
            raise ValueError(
                f"Không phân phối hết điều chỉnh tại nhánh {i}; "
                f"phần còn lại = {remaining}."
            )

        recovered_delta = math.fsum(
            adjusted[v] - weights[v] for v in vertices
        )

        # Distributing a large aggregate delta over many float weights can
        # accumulate a small rounding residual. Correct that residual on one
        # vertex with representable room so the recovered branch total tracks
        # the LP aggregate as closely as the input float grid permits.
        if recovered_delta != delta:
            for v in sorted(ordered_vertices, key=lambda x: abs(float(adjusted[x]))):
                correction = delta - recovered_delta
                if correction == 0.0:
                    break
                old_value = adjusted[v]
                candidate = old_value + correction
                if candidate == old_value:
                    continue
                if not (lower[v] <= candidate <= upper[v]):
                    continue
                old_error = abs(recovered_delta - delta)
                adjusted[v] = candidate
                candidate_delta = math.fsum(
                    adjusted[x] - weights[x] for x in vertices
                )
                if abs(candidate_delta - delta) < old_error:
                    recovered_delta = candidate_delta
                    if recovered_delta == delta:
                        break
                else:
                    adjusted[v] = old_value

        if abs(recovered_delta - delta) > scaled_tol(recovered_delta, delta):
            raise ValueError(
                f"Tổng điều chỉnh khôi phục tại nhánh {i} "
                "không khớp nghiệm LP."
            )

    # Các nhánh phải phủ chính xác V \ {target}.
    if seen != nodes - {target}:
        missing = nodes - {target} - seen
        extra = seen - (nodes - {target})

        raise ValueError(
            f"Phân hoạch nhánh không đầy đủ. "
            f"Thiếu={missing}, thừa={extra}."
        )

    # Kiểm tra cận tại mọi đỉnh.
    for v in nodes:
        bound_tol = scaled_tol(lower[v], adjusted[v], upper[v])
        if (
            adjusted[v] < lower[v] - bound_tol
            or adjusted[v] > upper[v] + bound_tol
        ):
            raise ValueError(
                f"Trọng số khôi phục tại đỉnh {v} vi phạm cận."
            )

    # Kiểm tra chi phí thực tế.
    actual_cost = math.fsum(
        abs(adjusted[v] - weights[v]) for v in nodes
    )

    if not math.isfinite(actual_cost):
        raise ValueError("Chi phí khôi phục không hữu hạn.")

    if abs(actual_cost - lp_objective) > scaled_tol(
        actual_cost, lp_objective, rel=1e-7
    ):
        raise ValueError(
            "Chi phí khôi phục không khớp mục tiêu LP: "
            f"thực tế={actual_cost}, LP={lp_objective}."
        )

    return adjusted



def _as_decimal(value):
    """Convert a finite real value to Decimal without losing its float value."""
    from decimal import Decimal
    if isinstance(value, Decimal):
        return value
    return Decimal.from_float(float(value))


def _prefix_suffix_decimal(values):
    """Decimal prefix/suffix sums without subtracting a dominant component."""
    from decimal import Decimal
    arr = list(values)
    n = len(arr)
    prefix = [Decimal(0)]
    suffix = [Decimal(0)] * (n + 1)
    for value in arr:
        prefix.append(prefix[-1] + value)
    running = Decimal(0)
    for i in range(n - 1, -1, -1):
        running += arr[i]
        suffix[i] = running
    return prefix, suffix


def _cycle_weighted_distance_sums(cycle_order, coordinates, circumference, masses):
    """Return Decimal weighted cycle-distance sums for every cycle vertex in O(k)."""
    from decimal import Decimal

    k = len(cycle_order)
    if k == 0:
        return {}
    t = [_as_decimal(coordinates[v]) for v in cycle_order]
    m = [_as_decimal(masses.get(v, Decimal(0))) for v in cycle_order]
    L = _as_decimal(circumference)
    t2 = t + [x + L for x in t]
    m2 = m + m
    prefix_m = [Decimal(0)]
    prefix_mt = [Decimal(0)]
    for ti, mi in zip(t2, m2):
        prefix_m.append(prefix_m[-1] + mi)
        prefix_mt.append(prefix_mt[-1] + mi * ti)

    result = {}
    j = 0
    for i, vertex in enumerate(cycle_order):
        if j < i:
            j = i
        limit = t[i] + L / Decimal(2)
        stop = i + k
        while j < stop and t2[j] <= limit:
            j += 1
        # Exclude the center's zero-distance mass to avoid cancellation.
        start = i + 1
        mass_cw = prefix_m[j] - prefix_m[start]
        moment_cw = prefix_mt[j] - prefix_mt[start]
        mass_ccw = prefix_m[stop] - prefix_m[j]
        moment_ccw = prefix_mt[stop] - prefix_mt[j]
        cw = moment_cw - t[i] * mass_cw
        ccw = (L + t[i]) * mass_ccw - moment_ccw
        result[vertex] = cw + ccw
    return result


def _cactus_weighted_distance_sums_decimal(G, weights, target):
    """Compute all cactus weighted-distance sums with 80-digit Decimal arithmetic."""
    from collections import defaultdict, deque
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 80
        block_edges = []
        block_vertices = []
        vertex_blocks = defaultdict(list)
        for edges_iter in nx.biconnected_component_edges(G):
            edges = list(edges_iter)
            vertices = set()
            for u, v in edges:
                vertices.add(u)
                vertices.add(v)
            bid = len(block_edges)
            block_edges.append(edges)
            block_vertices.append(vertices)
            for v in vertices:
                vertex_blocks[v].append(bid)

        # Build the rooted block-cut incidence tree in BFS order.
        parent_block_of_vertex = {target: None}
        parent_vertex_of_block = {}
        child_blocks = defaultdict(list)
        child_vertices = {}
        node_order = [("v", target)]
        queue = deque([("v", target)])
        while queue:
            kind, item = queue.popleft()
            if kind == "v":
                v = item
                for bid in vertex_blocks.get(v, ()):
                    if bid == parent_block_of_vertex[v] or bid in parent_vertex_of_block:
                        continue
                    parent_vertex_of_block[bid] = v
                    child_blocks[v].append(bid)
                    node_order.append(("b", bid))
                    queue.append(("b", bid))
            else:
                bid = item
                pvertex = parent_vertex_of_block[bid]
                # Preserve first-seen edge order without sorting. Child order
                # is irrelevant to the DP equations; linear construction avoids
                # O(k log k) sorting for a large cycle block.
                children = []
                child_seen = set()
                for u, v in block_edges[bid]:
                    for x in (u, v):
                        if x != pvertex and x not in child_seen:
                            child_seen.add(x)
                            children.append(x)
                child_vertices[bid] = children
                for v in children:
                    if v in parent_block_of_vertex:
                        raise ValueError("Block-cut incidence structure is not a tree.")
                    parent_block_of_vertex[v] = bid
                    node_order.append(("v", v))
                    queue.append(("v", v))

        if set(parent_block_of_vertex) != set(G.nodes()):
            raise ValueError("Block-cut traversal did not cover all vertices.")

        # Precompute parent-to-vertex distances and cycle geometry per block.
        geometry = {}
        for bid, edges in enumerate(block_edges):
            pvertex = parent_vertex_of_block[bid]
            vertices = block_vertices[bid]
            if len(edges) == 1:
                u, v = edges[0]
                x = v if u == pvertex else u
                length = _as_decimal(G[pvertex][x].get("length", 1.0))
                geometry[bid] = {
                    "kind": "bridge",
                    "dist_parent": {pvertex: Decimal(0), x: length},
                    "length": length,
                }
                continue

            # Build block-local adjacency once. Scanning G.neighbors(pvertex)
            # for every incident cycle is quadratic at high-degree articulation
            # vertices (e.g. a bouquet of triangles).
            block_adj = {}
            for u, v in edges:
                block_adj.setdefault(u, []).append(v)
                block_adj.setdefault(v, []).append(u)

            neighbors = block_adj.get(pvertex, ())
            if len(neighbors) != 2:
                raise ValueError("Invalid cycle block at parent articulation.")
            cycle_order = [pvertex]
            cycle_seen = {pvertex}
            previous, current = pvertex, neighbors[0]
            while current != pvertex:
                if current in cycle_seen:
                    raise ValueError("Cycle traversal repeated a vertex.")
                cycle_order.append(current)
                cycle_seen.add(current)
                next_vertices = [z for z in block_adj[current] if z != previous]
                if len(next_vertices) != 1:
                    raise ValueError("Invalid cycle block traversal.")
                previous, current = current, next_vertices[0]
                if len(cycle_order) > len(vertices):
                    raise ValueError("Cycle traversal did not terminate.")
            if len(cycle_order) != len(vertices):
                raise ValueError("Cycle traversal did not cover its block.")

            edge_lengths = [
                _as_decimal(
                    G[cycle_order[i]][cycle_order[(i + 1) % len(cycle_order)]].get("length", 1.0)
                )
                for i in range(len(cycle_order))
            ]
            circumference = sum(edge_lengths, Decimal(0))
            coordinates = {pvertex: Decimal(0)}
            forward = Decimal(0)
            for i in range(1, len(cycle_order)):
                forward += edge_lengths[i - 1]
                coordinates[cycle_order[i]] = forward
            backward = {}
            reverse = Decimal(0)
            for i in range(len(cycle_order) - 1, 0, -1):
                reverse += edge_lengths[i]
                backward[cycle_order[i]] = reverse
            dist_parent = {pvertex: Decimal(0)}
            for v in cycle_order[1:]:
                dist_parent[v] = min(coordinates[v], backward[v])
            geometry[bid] = {
                "kind": "cycle", "cycle_order": cycle_order,
                "coordinates": coordinates, "circumference": circumference,
                "dist_parent": dist_parent,
            }

        decimal_weights = {v: _as_decimal(weights[v]) for v in G.nodes()}
        vertex_mass = {}
        vertex_subtree_sum = {}
        block_mass = {}
        block_sum = {}

        # Bottom-up aggregation over the reversed incidence-tree traversal.
        for kind, item in reversed(node_order):
            if kind == "v":
                v = item
                child_ids = child_blocks.get(v, ())
                vertex_mass[v] = decimal_weights[v] + sum(
                    (block_mass[b] for b in child_ids), Decimal(0)
                )
                vertex_subtree_sum[v] = sum(
                    (block_sum[b] for b in child_ids), Decimal(0)
                )
            else:
                bid = item
                dist_parent = geometry[bid]["dist_parent"]
                children = child_vertices[bid]
                block_mass[bid] = sum(
                    (vertex_mass[v] for v in children), Decimal(0)
                )
                block_sum[bid] = sum(
                    (vertex_subtree_sum[v] + vertex_mass[v] * dist_parent[v]
                     for v in children), Decimal(0)
                )

        outside_mass = {target: Decimal(0)}
        outside_sum = {target: Decimal(0)}
        weighted_sums = {target: vertex_subtree_sum[target]}

        # Top-down rerooting; prefix/suffix sums avoid dominant-mass subtraction.
        for kind, item in node_order:
            if kind != "v":
                continue
            pvertex = item
            child_ids = child_blocks.get(pvertex, ())
            mass_prefix, mass_suffix = _prefix_suffix_decimal(block_mass[b] for b in child_ids)
            sum_prefix, sum_suffix = _prefix_suffix_decimal(block_sum[b] for b in child_ids)

            for i, bid in enumerate(child_ids):
                external_mass = (
                    outside_mass[pvertex] + decimal_weights[pvertex]
                    + mass_prefix[i] + mass_suffix[i + 1]
                )
                external_sum = outside_sum[pvertex] + sum_prefix[i] + sum_suffix[i + 1]
                children = child_vertices[bid]
                child_masses = {v: vertex_mass[v] for v in children}
                mass_prefix_v, mass_suffix_v = _prefix_suffix_decimal(vertex_mass[v] for v in children)
                sum_prefix_v, sum_suffix_v = _prefix_suffix_decimal(vertex_subtree_sum[v] for v in children)

                if geometry[bid]["kind"] == "bridge":
                    x = children[0]
                    length = geometry[bid]["length"]
                    distance_contrib = {
                        pvertex: vertex_mass[x] * length,
                        x: Decimal(0),
                    }
                else:
                    geom = geometry[bid]
                    distance_contrib = _cycle_weighted_distance_sums(
                        geom["cycle_order"], geom["coordinates"],
                        geom["circumference"], child_masses,
                    )

                dist_parent = geometry[bid]["dist_parent"]
                for j, x in enumerate(children):
                    sibling_mass = mass_prefix_v[j] + mass_suffix_v[j + 1]
                    sibling_sum = sum_prefix_v[j] + sum_suffix_v[j + 1]
                    outside_mass[x] = external_mass + sibling_mass
                    outside_sum[x] = (
                        external_sum
                        + external_mass * dist_parent[x]
                        + sibling_sum
                        + distance_contrib[x]
                    )
                    weighted_sums[x] = outside_sum[x] + vertex_subtree_sum[x]

        if set(weighted_sums) != set(G.nodes()):
            raise ValueError("Rerooting did not compute every weighted distance sum.")
        return weighted_sums


def _cactus_weighted_distance_sums(G, weights, target):
    """Float-valued wrapper for the high-precision cactus distance DP."""
    precise = _cactus_weighted_distance_sums_decimal(G, weights, target)
    return {v: float(value) for v, value in precise.items()}


def _verify_solution_impl(G, target, original_weights,
                           adjusted_weights, lower, upper,
                           lp_objective, assume_validated_cactus=False):
    """Internal verifier; the trusted flag is only used after API validation."""
    nodes = list(G.nodes())
    bounds_ok = all(
        math.isfinite(float(adjusted_weights[v]))
        and lower[v] - 1e-8 * max(1.0, abs(float(lower[v])), abs(float(adjusted_weights[v])))
        <= adjusted_weights[v]
        <= upper[v] + 1e-8 * max(1.0, abs(float(upper[v])), abs(float(adjusted_weights[v])))
        for v in nodes
    )

    try:
        actual_cost = math.fsum(
            abs(float(adjusted_weights[v]) - float(original_weights[v]))
            for v in nodes
        )
    except (OverflowError, ValueError):
        actual_cost = math.inf

    is_cactus = bool(assume_validated_cactus)
    if not is_cactus:
        try:
            validate_cactus(G)
            is_cactus = True
        except ValueError:
            is_cactus = False

    precise_distance_sums = None
    if is_cactus:
        # Do not silently fall back if the cactus dynamic program itself
        # fails: an implementation error must remain visible. Keep Decimal
        # values for the median comparison so a small gap is not lost beneath
        # a large common baseline.
        precise_distance_sums = _cactus_weighted_distance_sums_decimal(
            G, adjusted_weights, target
        )
        distance_sums = {
            v: float(value) for v, value in precise_distance_sums.items()
        }
    else:
        # Preserve standalone verifier behavior for connected non-cactus
        # graphs, but stream distances to keep memory linear.
        distance_sums = {}
        for u in nodes:
            try:
                distances_u = nx.single_source_dijkstra_path_length(
                    G, source=u, weight="length"
                )
                value = math.fsum(
                    float(adjusted_weights[v]) * float(distances_u[v])
                    for v in nodes
                )
            except (OverflowError, ValueError, KeyError):
                value = math.inf
            distance_sums[u] = value

    all_finite = all(math.isfinite(x) for x in distance_sums.values())
    if is_cactus:
        from decimal import Decimal, localcontext
        # The DP runs with 80-digit Decimal arithmetic. This tiny relative
        # allowance covers its final precision rounding, not LP feasibility
        # residuals; the latter must be repaired or rejected by verification.
        with localcontext() as ctx:
            ctx.prec = 80

            def median_roundoff_decimal(a, b):
                scale = max(1.0, abs(float(a)), abs(float(b)))
                return Decimal.from_float(128.0 * math.ulp(scale))

            median_ok = bool(all_finite and all(
                precise_distance_sums[target] <= precise_distance_sums[u]
                + median_roundoff_decimal(
                    precise_distance_sums[target], precise_distance_sums[u]
                )
                for u in nodes
            ))
    else:
        # Standalone non-cactus verification uses float64 Dijkstra sums.
        def median_roundoff(a, b):
            scale = max(1.0, abs(float(a)), abs(float(b)))
            return 128.0 * math.ulp(scale)

        median_ok = bool(all_finite and all(
            distance_sums[target] <= distance_sums[u]
            + median_roundoff(distance_sums[target], distance_sums[u])
            for u in nodes
        ))
    cost_ok = bool(
        math.isfinite(actual_cost)
        and math.isfinite(float(lp_objective))
        and abs(actual_cost - float(lp_objective))
        <= 1e-7 * max(1.0, abs(actual_cost), abs(float(lp_objective)))
    )

    return {
        "bounds_ok": bounds_ok,
        "median_ok": median_ok,
        "cost_ok": cost_ok,
        "actual_cost": actual_cost,
        "distance_sums": distance_sums
    }


def verify_solution(G, target, original_weights,
                    adjusted_weights, lower, upper, lp_objective):
    """Independently verify a candidate without allowing validation bypasses.

    This public entry point always determines graph structure itself. The
    optimized trusted path is private and used only by solve_inverse_cactus
    after validate_input() and validate_cactus() have succeeded.
    """
    return _verify_solution_impl(
        G, target, original_weights, adjusted_weights, lower, upper,
        lp_objective, assume_validated_cactus=False,
    )


def _finite_reciprocal_gap(gap, *, context):
    """Return 1/gap, rejecting positive finite gaps whose reciprocal overflows."""
    gap = float(gap)
    if not np.isfinite(gap) or gap <= 0.0:
        raise ValueError(f"{context}: khoảng cách phải dương và hữu hạn.")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        value = float(np.divide(1.0, gap))
    if not np.isfinite(value):
        raise ValueError(f"{context}: nghịch đảo khoảng cách không hữu hạn.")
    return value


def build_difference_matrix(t):
    """
    Xây dựng ma trận D theo công thức sai phân trong luận văn.
    t phải tăng nghiêm ngặt.
    """
    t = np.asarray(t, dtype=float)
    s = len(t)

    if s == 0:
        return np.zeros((0, 0))
    if not np.all(np.isfinite(t)):
        raise ValueError("Các khoảng cách phải hữu hạn.")
    if np.any(t <= 0):
        raise ValueError("Các khoảng cách phải dương.")

    if np.any(np.diff(t) <= 0):
        raise ValueError("Các khoảng cách phải tăng nghiêm ngặt.")

    D = np.zeros((s, s), dtype=float)
    D[0, 0] = 1.0

    if s == 1:
        return D

    # Hàng thứ hai: sigma_2
    dt_prev = t[1] - t[0]
    inv_prev = _finite_reciprocal_gap(
        dt_prev, context="build_difference_matrix"
    )
    D[1, 0] = -inv_prev
    D[1, 1] = inv_prev

    # Các hàng tiếp theo: sigma_j - sigma_{j-1}
    for j in range(2, s):
        dt = t[j] - t[j - 1]
        dt_prev = t[j - 1] - t[j - 2]

        inv = _finite_reciprocal_gap(
            dt, context="build_difference_matrix"
        )
        inv_prev = _finite_reciprocal_gap(
            dt_prev, context="build_difference_matrix"
        )
        D[j, j] = inv
        D[j, j - 1] = -inv - inv_prev
        D[j, j - 2] = inv_prev

    if not np.all(np.isfinite(D)):
        raise ValueError(
            "build_difference_matrix: hệ số ma trận sai phân không hữu hạn."
        )
    return D


def build_difference_matrix_sparse_from_gaps(gaps):
    """Build the O(k)-nnz difference operator from exact adjacent edge gaps.

    Unlike differencing cumulative coordinates, this avoids cancellation when
    consecutive cycle coordinates are close relative to the circumference.
    """
    gaps = [float(g) for g in gaps]
    size = len(gaps) + 1 if gaps else 1
    if any((not math.isfinite(g)) or g <= 0.0 for g in gaps):
        raise ValueError("Adjacent edge gaps must be positive and finite.")
    if size == 1:
        return csr_matrix([[1.0]], dtype=float)
    rows, cols, data = [0], [0], [1.0]
    invs = [_finite_reciprocal_gap(g, context="build_difference_matrix_sparse_from_gaps")
            for g in gaps]
    for j, inv in enumerate(invs, start=1):
        if j == 1:
            rows.extend((j, j)); cols.extend((0, 1))
            data.extend((-inv, inv))
        else:
            inv_prev = invs[j - 2]
            rows.extend((j, j, j)); cols.extend((j - 2, j - 1, j))
            data.extend((inv_prev, -inv_prev - inv, inv))
    return coo_matrix((data, (rows, cols)), shape=(size, size), dtype=float).tocsr()


def build_difference_matrix_sparse(t):
    """Build the invertible finite-difference operator with O(k) storage."""
    t = np.asarray(t, dtype=float)
    size = len(t)
    if size == 0:
        return csr_matrix((0, 0), dtype=float)
    if not np.all(np.isfinite(t)) or np.any(t <= 0):
        raise ValueError("Các khoảng cách phải dương và hữu hạn.")
    gaps = np.diff(t)
    if np.any(gaps <= 0):
        raise ValueError("Các khoảng cách phải tăng nghiêm ngặt.")
    rows, cols, data = [0], [0], [1.0]
    for j in range(1, size):
        gap = float(gaps[j - 1])
        inv = _finite_reciprocal_gap(
            gap, context="build_difference_matrix_sparse"
        )
        if j == 1:
            rows.extend((j, j)); cols.extend((0, 1))
            data.extend((-inv, inv))
        else:
            prev_gap = float(gaps[j - 2])
            inv_prev = _finite_reciprocal_gap(
                prev_gap, context="build_difference_matrix_sparse"
            )
            rows.extend((j, j, j)); cols.extend((j - 2, j - 1, j))
            data.extend((inv_prev, -inv_prev - inv, inv))
    if not np.all(np.isfinite(data)):
        raise ValueError(
            "build_difference_matrix_sparse: hệ số ma trận sai phân không hữu hạn."
        )
    return coo_matrix((data, (rows, cols)), shape=(size, size)).tocsr()


def build_DH_sparse_v2(P, Q, a, L, zero_tol=0.0):

    P = list(P)
    Q = list(Q)
    a = np.asarray(a, dtype=np.longdouble)
    L = np.longdouble(L)

    p = len(P)
    q = len(Q)
    k = p + q

    if len(a) != k:
        raise ValueError("Kích thước a không khớp P + Q.")
    if len(set(P + Q)) != k:
        raise ValueError("P và Q phải rời nhau và không chứa phần tử trùng.")
    if not np.isfinite(zero_tol) or zero_tol < 0:
        raise ValueError("zero_tol phải hữu hạn và không âm.")

    if not np.isfinite(L) or L <= 0:
        raise ValueError("L phải dương và hữu hạn.")

    if not np.all(np.isfinite(a)) or np.any(a <= 0):
        raise ValueError("Khoảng cách phải dương và hữu hạn.")

    if p > 1 and np.any(np.diff(a[:p]) <= 0):
        raise ValueError("P không tăng nghiêm ngặt.")

    if q > 1 and np.any(np.diff(a[p:]) <= 0):
        raise ValueError("Q không tăng nghiêm ngặt.")

    rows, cols, values = [], [], []

    def add_entry(i, j, value):
        if abs(value) > zero_tol:
            converted = float(value)
            if not math.isfinite(converted) or converted == 0.0:
                raise ValueError(
                    "DH coefficient is not representable as finite nonzero float64."
                )
            rows.append(int(i))
            cols.append(int(j))
            values.append(converted)

    # 1. Khối cùng phía.
    for start, end in [(0, p), (p, k)]:

        s = end - start

        if s == 0:
            continue

        x = a[start:end]

        for j in range(s):

            col = start + j

            # Hàng đầu tiên.
            add_entry(start, col, 2.0 * x[0])

            # Hàng sai phân bậc nhất.
            if j >= 1:
                add_entry(start + 1, col, 2.0)

            # Sai phân bậc hai:
            # chỉ có -2 tại hàng j+1 khi 1 <= j <= s-2.
            if 1 <= j <= s - 2:
                add_entry(start + j + 1, col, -2.0)

    # 2. Khối khác phía.
    def add_cross_block(row_start, row_end,
                        col_start, col_end):

        x = a[row_start:row_end]
        s = len(x)

        if s == 0:
            return

        # Columns are traversed in increasing a[col], hence c decreases.
        # Maintain the hinge breakpoint with one monotone pointer instead
        # of performing a binary search for every column.
        pos = None
        for col in range(col_start, col_end):

            c = L / 2.0 - a[col]
            if pos is None:
                pos = int(np.searchsorted(x, c, side="right"))
            else:
                while pos > 0 and x[pos - 1] > c:
                    pos -= 1

            def g(z):
                return 2.0 * max(0.0, z - c)

            # Hàng đầu tiên.
            add_entry(row_start, col, g(x[0]))

            if s >= 2:
                slope_1 = (
                    g(x[1]) - g(x[0])
                ) / (x[1] - x[0])

                add_entry(row_start + 1, col, slope_1)

            # Two second-difference rows around the hinge can be nonzero.
            for r in (pos, pos + 1):

                if r < 2 or r >= s:
                    continue

                slope_current = (
                    g(x[r]) - g(x[r - 1])
                ) / (x[r] - x[r - 1])

                slope_previous = (
                    g(x[r - 1]) - g(x[r - 2])
                ) / (x[r - 1] - x[r - 2])

                add_entry(
                    row_start + r,
                    col,
                    slope_current - slope_previous
                )

    add_cross_block(0, p, p, k)
    add_cross_block(p, k, 0, p)

    return coo_matrix(
        (values, (rows, cols)),
        shape=(k, k),
        dtype=float
    ).tocsr()


def build_block_transform_DH_sparse_candidate(
    G, block, target, zero_tol=0.0, sparse_only=True
):
    """
    Bo dung bien doi khoi:
        - Bridge: giu cong thuc cu.
        - Cycle: dung truc tiep DH bang V2.

    Sparse mode returns order, P, Q, a, DH, Da and D_sparse.
    With sparse_only=False, dense H and D are also materialized for
    the dense/reference path. With sparse_only=True, neither is allocated.
    """

    # ------------------------------------------------------------
    # 1. Kiem tra dau vao
    # ------------------------------------------------------------

    if "vertices" not in block or "edges" not in block:
        raise ValueError("Block phai co vertices va edges.")

    vertices = set(block["vertices"])

    if target not in vertices:
        raise ValueError("target khong thuoc block.")

    if len(vertices) < 2:
        raise ValueError("Block phai co it nhat hai dinh.")

    B = nx.Graph()

    for edge in block["edges"]:

        if len(edge) != 2:
            raise ValueError(f"Canh khong hop le: {edge}")

        u, v = edge

        if u == v:
            raise ValueError("Khong ho tro khuyen trong block.")

        if not G.has_edge(u, v):
            raise ValueError(
                f"Canh ({u}, {v}) khong ton tai trong G."
            )

        raw_length = G[u][v].get("length", 1.0)

        try:
            length = float(raw_length)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                f"Do dai canh ({u}, {v}) khong hop le."
            )

        if not np.isfinite(length) or length <= 0:
            raise ValueError(
                f"Do dai canh ({u}, {v}) phai duong va huu han."
            )

        B.add_edge(u, v, length=length)

    if set(B.nodes()) != vertices:
        raise ValueError(
            "Tap dinh trong edges khong khop voi block['vertices']."
        )

    if not nx.is_connected(B):
        raise ValueError("Block khong lien thong.")

    x_vertices = vertices - {target}

    # ------------------------------------------------------------
    # 2. Xu ly bridge
    # ------------------------------------------------------------

    if len(block["edges"]) == 1:

        if B.number_of_edges() != 1 or len(vertices) != 2:
            raise ValueError("Block mot canh khong hop le.")

        x = next(iter(x_vertices))
        distance = float(B[target][x]["length"])

        order = [x]
        P = [x]
        Q = []

        a_values = {x: distance}

        a = np.array([distance], dtype=float)
        H = None if sparse_only else np.array([[2.0 * distance]], dtype=float)
        D = None if sparse_only else np.array([[1.0]], dtype=float)
        D_sparse = csr_matrix([[1.0]], dtype=float)
        DH = csr_matrix([[2.0 * distance]], dtype=float)
        Da = np.array([distance], dtype=float)
        return {"order": order, "P": P, "Q": Q, "a": a,
                "H": H, "D": D, "D_sparse": D_sparse,
                "DH": DH, "Da": Da}

    # ------------------------------------------------------------
    # 3. Kiem tra va duyet chu trinh
    # ------------------------------------------------------------

    if B.number_of_edges() != B.number_of_nodes():
        raise ValueError(
            "Block khong phai chu trinh: so canh khac so dinh."
        )

    if any(B.degree(v) != 2 for v in B.nodes()):
        raise ValueError(
            "Block chu trinh phai co bac 2 tai moi dinh."
        )

    neighbors = sorted(B.neighbors(target), key=repr)

    if len(neighbors) != 2:
        raise RuntimeError(
            "Chu trinh khong co dung hai lang gieng tai target."
        )

    cycle_order = [target]
    previous = target
    current = neighbors[0]

    while current != target:

        cycle_order.append(current)

        next_candidates = [
            v for v in B.neighbors(current)
            if v != previous
        ]

        if len(next_candidates) != 1:
            raise RuntimeError(
                "Khong the xac dinh thu tu chu trinh."
            )

        next_vertex = next_candidates[0]
        previous, current = current, next_vertex

        if len(cycle_order) > len(vertices):
            raise RuntimeError(
                "Duyet chu trinh khong ket thuc."
            )

    if len(cycle_order) != len(vertices):
        raise RuntimeError(
            "Thu tu chu trinh khong khop tap dinh block."
        )

    if set(cycle_order) != vertices:
        raise RuntimeError(
            "Thu tu chu trinh khong khop tap dinh block."
        )

    # ------------------------------------------------------------
    # 4. Tinh toa do va chu vi
    # ------------------------------------------------------------

    edge_lengths = [
        np.longdouble(B[cycle_order[i]][cycle_order[(i + 1) % len(cycle_order)]]["length"])
        for i in range(len(cycle_order))
    ]
    circumference_ld = np.sum(np.asarray(edge_lengths, dtype=np.longdouble), dtype=np.longdouble)
    circumference = float(circumference_ld)
    if not np.isfinite(circumference) or circumference <= 0:
        raise ValueError("Chu vi chu trinh khong hop le.")

    coordinates = {target: np.longdouble(0.0)}
    forward = np.longdouble(0.0)
    for i in range(1, len(cycle_order)):
        forward += edge_lengths[i - 1]
        coordinates[cycle_order[i]] = forward

    backward = {}
    reverse = np.longdouble(0.0)
    for i in range(len(cycle_order) - 1, 0, -1):
        reverse += edge_lengths[i]
        backward[cycle_order[i]] = reverse

    # Use reverse cumulative edge lengths on Q instead of L-coordinate;
    # subtraction near the cycle endpoint can erase small positive edges.
    a_values = {
        x: min(coordinates[x], backward[x])
        for x in x_vertices
    }

    # ------------------------------------------------------------
    # 5. Phan chia P, Q va sap xep
    # ------------------------------------------------------------

    # The traversal order already sorts P by a=coordinate and Q by
    # a=L-coordinate when Q is traversed in reverse. Avoid O(k log k)
    # sorting; the cycle partition is constructed in O(k).
    traversal = cycle_order[1:]
    P = [x for x in traversal if coordinates[x] <= circumference_ld / 2.0]
    Q = [x for x in reversed(traversal) if coordinates[x] > circumference_ld / 2.0]

    order = P + Q

    a_ld = np.asarray([a_values[x] for x in order], dtype=np.longdouble)
    a = np.asarray(a_ld, dtype=float)

    p = len(P)
    q = len(Q)
    k = p + q

    # Build D from the actual edge gaps between consecutive vertices in each
    # side order. Never recover a tiny gap by subtracting rounded coordinates.
    D_blocks = []
    for side in (P, Q):
        if side:
            side_gaps = [
                float(B[side[j - 1]][side[j]]["length"])
                for j in range(1, len(side))
            ]
            D_blocks.append(build_difference_matrix_sparse_from_gaps(side_gaps))
    D_sparse = block_diag(D_blocks, format="csr") if D_blocks else csr_matrix((0, 0))

    # D*a is analytically [a_1, 1, 0, ...] on each side; fill it directly to
    # avoid cancellation in sparse matrix multiplication.
    Da = np.zeros(k, dtype=float)
    offset = 0
    for side in (P, Q):
        if side:
            Da[offset] = float(a_ld[offset])
            if len(side) > 1:
                Da[offset + 1] = 1.0
            offset += len(side)

    # Dense matrices exist only in dense mode.
    if sparse_only:
        H = None
        D = None
    else:
        D = D_sparse.toarray()
        H = np.zeros((k, k), dtype=float)
        for i in range(k):
            for j in range(k):
                same_side = ((i < p and j < p) or (i >= p and j >= p))
                hval = (np.longdouble(2.0) * min(a_ld[i], a_ld[j])
                        if same_side else
                        max(np.longdouble(0.0),
                            np.longdouble(2.0) * (a_ld[i] + a_ld[j]) - circumference_ld))
                H[i, j] = float(hval)

    # Build DH with extended-precision coordinates and hinge arithmetic.
    DH = build_DH_sparse_v2(
        P,
        Q,
        a_ld,
        circumference_ld,
        zero_tol=zero_tol
    ).tocsr()

    return {
        "order": order,
        "P": P,
        "Q": Q,
        "a": a,
        "H": H,
        "D": D,
        "D_sparse": D_sparse,
        "DH": DH,
        "Da": Da
    }


def build_block_transform_DH_dense(G, block, target):
    """Build the same block transform as Sparse, materializing DH as ndarray."""
    result = build_block_transform_DH_sparse_candidate(
        G, block, target, zero_tol=0.0, sparse_only=False
    )
    result = dict(result)
    result["DH"] = result["DH"].toarray()
    return result



def build_block_transform_DH_fraction(G, block, target, *, sparse_only=True,
                                      max_cycle_vertices=80):
    """Exact-rational cycle transform fallback for numerically unresolved ordering.

    Input edge lengths are interpreted as exact binary rationals of their
    float64 values. Dense Fraction arithmetic is deliberately restricted to
    small cycles; only the resulting sparse D and DH are retained in sparse
    mode.
    """
    from fractions import Fraction
    vertices = set(block["vertices"])
    if target not in vertices or len(vertices) < 2:
        raise ValueError("Invalid block or target for Fraction transform.")
    B = nx.Graph()
    for u, v in block["edges"]:
        if not G.has_edge(u, v):
            raise ValueError("Block edge is absent from graph.")
        raw = float(G[u][v].get("length", 1.0))
        if not math.isfinite(raw) or raw <= 0:
            raise ValueError("Cycle edge lengths must be positive finite floats.")
        B.add_edge(u, v, length=Fraction.from_float(raw))
    if set(B.nodes()) != vertices or not nx.is_connected(B):
        raise ValueError("Invalid connected block decomposition.")
    if B.number_of_edges() == 1:
        x = next(v for v in vertices if v != target)
        d = B[target][x]["length"]
        df = float(d)
        if not math.isfinite(df) or df <= 0:
            raise ValueError("Bridge length is not representable.")
        return {
            "order": [x], "P": [x], "Q": [], "a": np.array([df]),
            "H": None if sparse_only else np.array([[2.0 * df]]),
            "D": None if sparse_only else np.array([[1.0]]),
            "D_sparse": csr_matrix([[1.0]]),
            "DH": csr_matrix([[2.0 * df]]), "Da": np.array([df]),
            "fraction_transform": True,
        }
    if B.number_of_edges() != B.number_of_nodes() or any(B.degree(v) != 2 for v in B):
        raise ValueError("Fraction fallback supports cycle blocks only.")
    if len(vertices) > max_cycle_vertices:
        raise ValueError(f"Fraction cycle fallback limited to {max_cycle_vertices} vertices.")
    nbrs = sorted(B.neighbors(target), key=repr)
    cycle = [target]
    prev, cur = target, nbrs[0]
    while cur != target:
        cycle.append(cur)
        nxts = [v for v in B.neighbors(cur) if v != prev]
        if len(nxts) != 1:
            raise ValueError("Cannot order cycle.")
        prev, cur = cur, nxts[0]
        if len(cycle) > len(vertices):
            raise ValueError("Cycle traversal did not terminate.")
    if len(cycle) != len(vertices):
        raise ValueError("Cycle traversal omitted vertices.")
    edge_gaps = [B[cycle[i]][cycle[(i+1) % len(cycle)]]["length"]
                 for i in range(len(cycle))]
    L = sum(edge_gaps, Fraction(0))
    coords = {target: Fraction(0)}
    forward = Fraction(0)
    for i in range(1, len(cycle)):
        forward += edge_gaps[i-1]
        coords[cycle[i]] = forward
    backward = {}
    rev = Fraction(0)
    for i in range(len(cycle)-1, 0, -1):
        rev += edge_gaps[i]
        backward[cycle[i]] = rev
    half = L / 2
    traversal = cycle[1:]
    P = [v for v in traversal if coords[v] <= half]
    Q = [v for v in reversed(traversal) if coords[v] > half]
    order = P + Q
    aF = [min(coords[v], backward[v]) for v in order]
    p, q, k = len(P), len(Q), len(order)
    if len(set(order)) != k or k != len(vertices)-1:
        raise ValueError("Exact cycle partition is incomplete.")
    # Exact D in block diagonal side order.
    Drows = [[Fraction(0) for _ in range(k)] for __ in range(k)]
    offset = 0
    side_gaps = []
    for side in (P, Q):
        if not side:
            continue
        Drows[offset][offset] = Fraction(1)
        gaps = [B[side[j-1]][side[j]]["length"] for j in range(1, len(side))]
        invs = [1/g for g in gaps]
        for j, inv in enumerate(invs, start=1):
            if j == 1:
                Drows[offset+j][offset+j-1] = -inv
                Drows[offset+j][offset+j] = inv
            else:
                ip = invs[j-2]
                Drows[offset+j][offset+j-2] = ip
                Drows[offset+j][offset+j-1] = -ip-inv
                Drows[offset+j][offset+j] = inv
        side_gaps.append(gaps)
        offset += len(side)
    # Exact H, then exact D H. This fallback is intentionally small-only.
    HF = [[Fraction(0) for _ in range(k)] for __ in range(k)]
    for i in range(k):
        for j in range(k):
            same = (i < p) == (j < p)
            if same:
                HF[i][j] = 2 * min(aF[i], aF[j])
            else:
                HF[i][j] = max(Fraction(0), 2*(aF[i]+aF[j])-L)
    DHF = [[sum((Drows[i][r]*HF[r][j] for r in range(k)), Fraction(0))
            for j in range(k)] for i in range(k)]
    DaF = [sum((Drows[i][j]*aF[j] for j in range(k)), Fraction(0))
           for i in range(k)]
    def as_float(x, label):
        z = float(x)
        if not math.isfinite(z) or (x != 0 and z == 0.0):
            raise OverflowError(f"{label} coefficient is not representable in float64.")
        return z
    ddata, drow, dcol = [], [], []
    dhdata, dhrow, dhcol = [], [], []
    for i in range(k):
        for j in range(k):
            if Drows[i][j]:
                drow.append(i); dcol.append(j)
                ddata.append(as_float(Drows[i][j], "D"))
            if DHF[i][j]:
                dhrow.append(i); dhcol.append(j)
                dhdata.append(as_float(DHF[i][j], "DH"))
    Ds = coo_matrix((ddata, (drow, dcol)), shape=(k,k)).tocsr()
    DHs = coo_matrix((dhdata, (dhrow, dhcol)), shape=(k,k)).tocsr()
    avec = np.asarray([as_float(x, "a") for x in aF], dtype=float)
    Dav = np.asarray([as_float(x, "Da") for x in DaF], dtype=float)
    H = np.asarray([[as_float(x, "H") for x in row] for row in HF], dtype=float) if not sparse_only else None
    D = Ds.toarray() if not sparse_only else None
    return {"order": order, "P": P, "Q": Q, "a": avec, "H": H, "D": D,
            "D_sparse": Ds, "DH": DHs, "Da": Dav, "fraction_transform": True,
            "fraction_exact_internal": True}



def build_block_transforms(G, root_blocks, target, mode="sparse",
                           fraction_fallback_max_cycle_vertices=80):
    """Build block transforms, with an exact small-cycle ordering fallback."""
    if mode not in {"dense", "sparse"}:
        raise ValueError("mode phải là 'dense' hoặc 'sparse'.")
    sparse_only = mode == "sparse"
    result = {}
    for block in root_blocks:
        bid = block["id"]
        try:
            if mode == "dense":
                info = build_block_transform_DH_dense(G, block, target)
            else:
                info = build_block_transform_DH_sparse_candidate(
                    G, block, target, sparse_only=True
                )
        except (ValueError, OverflowError, FloatingPointError, np.linalg.LinAlgError):
            info = build_block_transform_DH_fraction(
                G, block, target, sparse_only=sparse_only,
                max_cycle_vertices=fraction_fallback_max_cycle_vertices
            )
        result[bid] = info
    return result


def _build_direct_lp_snapshot(G, target, weights, lower, upper):
    """Build the original vertex-variable LP matrices for solving and audit."""
    nodes = list(G.nodes())
    n = len(nodes)
    index = {v: i for i, v in enumerate(nodes)}
    distances = dict(nx.all_pairs_dijkstra_path_length(G, weight="length"))
    c = np.r_[np.zeros(n), np.ones(n)]
    A_ub, b_ub = [], []
    for u in nodes:
        if u == target:
            continue
        row = np.zeros(2*n)
        for v in nodes:
            row[index[v]] = distances[target][v] - distances[u][v]
        A_ub.append(row)
        b_ub.append(0.0)
    for v in nodes:
        i = index[v]
        row1 = np.zeros(2*n)
        row1[i], row1[n+i] = 1.0, -1.0
        A_ub.append(row1)
        b_ub.append(weights[v])
        row2 = np.zeros(2*n)
        row2[i], row2[n+i] = -1.0, -1.0
        A_ub.append(row2)
        b_ub.append(-weights[v])
    bounds = (
        [(lower[v], upper[v]) for v in nodes]
        + [(0, None)]*n
    )
    return c, np.asarray(A_ub), np.asarray(b_ub), csr_matrix((0, 2*n)), np.empty(0), bounds


def solve_direct_lp(G, target, weights, lower, upper, method="highs", options=None):
    """Reference LP in the original vertex-weight variables."""
    validate_input(G, target, weights, lower, upper)
    if method not in {"highs", "highs-ds", "highs-ipm"}:
        raise ValueError("method phải là 'highs', 'highs-ds' hoặc 'highs-ipm'.")
    if options is not None and not isinstance(options, Mapping):
        raise ValueError("options phải là mapping hoặc None.")
    c, A_ub, b_ub, A_eq, b_eq, bounds = _build_direct_lp_snapshot(
        G, target, weights, lower, upper
    )
    return linprog(
        c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
        method=method, options=options
    )


def _fraction_from_numeric(value):
    """Interpret numeric input exactly, including binary64 values as rationals."""
    from fractions import Fraction
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Boolean values are not valid exact numeric data.")
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Non-finite value in exact oracle.")
        return Fraction.from_float(value)
    try:
        return Fraction(value)
    except Exception as exc:
        raise ValueError("Value cannot be represented as an exact rational.") from exc


def fraction_cactus_oracle(G, target, weights, adjusted_weights, lower, upper,
                           *, max_nodes=50):
    """Exact small-graph primal oracle using Fraction shortest paths.

    This checks bounds, exact adjustment cost, and whether target is a global
    weighted 1-median by comparing exact weighted-distance objectives at every
    vertex. It is an exact feasibility/upper-bound oracle, not a dual certificate.
    """
    from fractions import Fraction
    import heapq
    validate_input(G, target, weights, lower, upper)
    validate_cactus(G)
    if not isinstance(adjusted_weights, Mapping) or set(adjusted_weights) != set(G.nodes()):
        raise ValueError("adjusted_weights must map every graph vertex exactly once.")
    if (isinstance(max_nodes, bool) or not isinstance(max_nodes, int)
            or max_nodes < 1):
        raise ValueError("max_nodes must be a positive integer.")
    n = G.number_of_nodes()
    if n > max_nodes:
        raise ValueError(f"Exact Fraction oracle limited to {max_nodes} vertices; got {n}.")
    nodes = list(G.nodes())
    exact_w = {v: _fraction_from_numeric(adjusted_weights[v]) for v in nodes}
    exact_orig = {v: _fraction_from_numeric(weights[v]) for v in nodes}
    exact_lo = {v: _fraction_from_numeric(lower[v]) for v in nodes}
    exact_hi = {v: _fraction_from_numeric(upper[v]) for v in nodes}
    bounds_ok = all(exact_lo[v] <= exact_w[v] <= exact_hi[v] for v in nodes)

    adjacency = {v: [] for v in nodes}
    for u, v, data in G.edges(data=True):
        length = _fraction_from_numeric(data.get("length", 1.0))
        adjacency[u].append((v, length))
        adjacency[v].append((u, length))

    # Stream one exact Dijkstra run at a time. Runtime remains all-sources
    # shortest-path work, but peak distance storage is O(n), not O(n^2).
    objective_by_vertex = {}
    for candidate in nodes:
        dist = {candidate: Fraction(0)}
        heap = [(Fraction(0), 0, candidate)]
        tie = 1
        while heap:
            du, _, u = heapq.heappop(heap)
            if du != dist.get(u):
                continue
            for v, length in adjacency[u]:
                nd = du + length
                old = dist.get(v)
                if old is None or nd < old:
                    dist[v] = nd
                    heapq.heappush(heap, (nd, tie, v))
                    tie += 1
        if len(dist) != n:
            raise ValueError("Exact oracle found a disconnected graph.")
        objective_by_vertex[candidate] = sum(
            (exact_w[v] * dist[v] for v in nodes), Fraction(0)
        )
    target_value = objective_by_vertex[target]
    median_ok = all(target_value <= value for value in objective_by_vertex.values())
    cost = sum((abs(exact_w[v] - exact_orig[v]) for v in nodes), Fraction(0))
    return {
        "exact": True,
        "bounds_ok": bounds_ok,
        "median_ok": median_ok,
        "cost": cost,
        "target_weighted_distance": target_value,
        "minimum_weighted_distance": min(objective_by_vertex.values()),
        "median_gap": target_value - min(objective_by_vertex.values()),
        "objective_by_vertex": objective_by_vertex,
        "vertices": n,
        "distance_storage": "O(n) streamed per candidate",
        "time_method": "exact all-sources Dijkstra; O(n) runs",
        "interpretation": "Exact for the supplied numeric values, including their exact binary64 rational values."
    }



def solve_inverse_cactus(
    G, target, weights, lower, upper, mode="sparse",
    fallback="none", fallback_max_nodes=200,
    exact_oracle_max_nodes=0
):
    """End-to-end API.

    `fallback="direct_small"` explicitly enables the dense original-variable
    LP for eligible transform/solver and post-verification failures on small
    graphs. Weight-recovery exceptions are returned as `recovery_failed` and
    are never routed through this fallback. The default is `none`.
    """
    validate_input(G, target, weights, lower, upper)
    validate_cactus(G)
    if mode not in {"dense", "sparse"}:
        raise ValueError("mode phải là 'dense' hoặc 'sparse'.")
    if fallback not in {"none", "direct_small"}:
        raise ValueError("fallback phải là 'none' hoặc 'direct_small'.")
    if isinstance(fallback_max_nodes, bool) or not isinstance(fallback_max_nodes, int) or fallback_max_nodes < 1:
        raise ValueError("fallback_max_nodes phải là số nguyên dương.")
    if (isinstance(exact_oracle_max_nodes, bool)
            or not isinstance(exact_oracle_max_nodes, int)
            or exact_oracle_max_nodes < 0):
        raise ValueError("exact_oracle_max_nodes phải là số nguyên không âm.")

    # The unchanged weights are a globally optimal zero-cost solution whenever
    # the target is already a weighted 1-median. Check this before constructing
    # an ill-conditioned transformed LP; nonnegative adjustment cost proves
    # optimality immediately once the independent verifier accepts it.
    initial_check = _verify_solution_impl(
        G, target, weights, weights, lower, upper, 0.0,
        assume_validated_cactus=True,
    )
    if all(initial_check[key] for key in ("bounds_ok", "median_ok", "cost_ok")):
        zero_result = {
            "success": True,
            "status": 0,
            "status_name": "already_optimal_zero_cost",
            "message": "The original weights already make the target a weighted 1-median; zero adjustment is globally optimal.",
            "objective": 0.0,
            "adjusted_weights": dict(weights),
            "verification": initial_check,
            "solver_path": "initial_solution_check",
            "fallback_used": None,
            "optimality_certified": False,
            "certification_status": "zero_cost_shortcut_numerically_verified",
        }
        if exact_oracle_max_nodes and G.number_of_nodes() <= exact_oracle_max_nodes:
            zero_result["exact_oracle"] = fraction_cactus_oracle(
                G, target, weights, weights, lower, upper,
                max_nodes=exact_oracle_max_nodes,
            )
            zero_result["exact_primal_feasible"] = bool(
                zero_result["exact_oracle"]["bounds_ok"]
                and zero_result["exact_oracle"]["median_ok"]
            )
            zero_result["exact_oracle_classification"] = (
                "exact_primal_feasible_upper_bound"
                if zero_result["exact_primal_feasible"]
                else "numerical_solution_not_exactly_primal_feasible"
            )
            zero_result["optimality_certified"] = bool(
                zero_result["exact_primal_feasible"]
                and zero_result["exact_oracle"]["cost"] == 0
            )
            zero_result["certification_status"] = (
                "certified_global_optimum_zero_cost"
                if zero_result["optimality_certified"]
                else zero_result["exact_oracle_classification"]
            )
        return zero_result

    def direct_fallback(result, reason):
        result["fallback_used"] = None
        result["fallback_reason"] = reason
        if fallback != "direct_small":
            return result
        if G.number_of_nodes() > fallback_max_nodes:
            result["fallback_skipped"] = (
                f"Graph has {G.number_of_nodes()} vertices; limit is {fallback_max_nodes}."
            )
            return result
        last_error = None
        nodes = list(G.nodes())
        # Retry the dense reference LP with the interior-point HiGHS backend
        # when the default HiGHS strategy reports an indeterminate status on
        # badly scaled but still feasible small instances.
        direct_attempts = (
            ("highs", None),
            ("highs", {"primal_feasibility_tolerance": 1e-10,
                       "dual_feasibility_tolerance": 1e-10}),
            ("highs-ipm", None),
            ("highs-ipm", {"primal_feasibility_tolerance": 1e-10,
                           "dual_feasibility_tolerance": 1e-10}),
            ("highs-ds", {"primal_feasibility_tolerance": 1e-10,
                          "dual_feasibility_tolerance": 1e-10}),
        )
        for direct_method, direct_options in direct_attempts:
            try:
                direct = solve_direct_lp(
                    G, target, weights, lower, upper,
                    method=direct_method, options=direct_options,
                )
                result["raw_direct_result"] = direct
                if not direct.success:
                    last_error = str(direct.message)
                    continue
                dc, dAu, dbu, dAe, dbe, dbounds = _build_direct_lp_snapshot(
                    G, target, weights, lower, upper
                )
                result["direct_lp_snapshot"] = {
                    "c": dc.copy(), "A_ub": dAu.copy(), "b_ub": dbu.copy(),
                    "A_eq": dAe.copy(), "b_eq": dbe.copy(),
                    "bounds": list(dbounds),
                }
                result["direct_kkt_diagnostics"] = diagnose_lp_solution(
                    dc, dAu, dbu, dAe, dbe, dbounds, direct,
                    row_scale_ub=np.ones(dAu.shape[0]),
                    row_scale_eq=np.empty(0),
                )

                adjusted_direct = {}
                invalid_value = None
                for i, v in enumerate(nodes):
                    value = float(direct.x[i])
                    if not math.isfinite(value):
                        invalid_value = v
                        break
                    # HiGHS may return a bound value a few ulps outside its box.
                    # Project only onto the declared interval, then re-check
                    # actual cost and median feasibility below.
                    adjusted_direct[v] = min(
                        max(value, float(lower[v])), float(upper[v])
                    )
                if invalid_value is not None:
                    last_error = (
                        f"Direct LP returned a non-finite weight at vertex {invalid_value}."
                    )
                    continue

                direct_check = _verify_solution_impl(
                    G, target, weights, adjusted_direct, lower, upper,
                    float(direct.fun), assume_validated_cactus=True
                )
                result["fallback_verification"] = direct_check
                if not all(direct_check[key] for key in
                           ("bounds_ok", "median_ok", "cost_ok")):
                    last_error = (
                        f"Direct LP ({direct_method}) failed post-verification: "
                        f"{direct_check}"
                    )
                    continue
                if exact_oracle_max_nodes and G.number_of_nodes() <= exact_oracle_max_nodes:
                    result["exact_oracle"] = fraction_cactus_oracle(
                        G, target, weights, adjusted_direct, lower, upper,
                        max_nodes=exact_oracle_max_nodes,
                    )
                    result["exact_primal_feasible"] = bool(
                        result["exact_oracle"]["bounds_ok"]
                        and result["exact_oracle"]["median_ok"]
                    )
                    result["exact_oracle_classification"] = (
                        "exact_primal_feasible_upper_bound"
                        if result["exact_primal_feasible"]
                        else "numerical_solution_not_exactly_primal_feasible"
                    )
                    result["optimality_certified"] = False
                    result["certification_status"] = result["exact_oracle_classification"]

                result.update({
                    "success": True,
                    "status": int(direct.status),
                    "status_name": "optimal_direct_fallback",
                    "message": (
                        "Direct vertex-variable LP fallback succeeded with "
                        f"{direct_method} after transformed path failure: {reason}"
                    ),
                    "objective": float(direct.fun),
                    "adjusted_weights": adjusted_direct,
                    "verification": direct_check,
                    "fallback_used": "direct_vertex_lp",
                    "fallback_solver": direct_method,
                    "fallback_solver_options": direct_options,
                })
                return result
            except (ValueError, OverflowError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"

        result["fallback_error"] = last_error or "Direct LP fallback failed."
        return result

    try:
        root_blocks = get_root_blocks(G, target)
        branches = get_hanging_components(G, root_blocks, target)
        transforms = build_block_transforms(G, root_blocks, target, mode=mode)
        if mode == "dense":
            result = solve_inverse_cactus_transformed(
                G, target, weights, lower, upper,
                root_blocks, branches, transforms
            )
            solver_path = "transformed_dense"
        else:
            result = solve_inverse_cactus_transformed_sparse(
                G, target, weights, lower, upper,
                root_blocks, branches, transforms
            )
            solver_path = "transformed_sparse"
        result["solver_path"] = solver_path
    except (ValueError, OverflowError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
        result = {
            "success": False,
            "status": None,
            "status_name": "transform_or_solver_exception",
            "message": f"{type(exc).__name__}: {exc}",
            "objective": None,
            "adjusted_weights": None,
            "verification": None,
            "solver_path": f"transformed_{mode}"
        }
        return direct_fallback(result, result["message"])

    if not result["success"]:
        return direct_fallback(result, result.get("message", "Transformed solver failed."))

    try:
        adjusted = recover_weights_checked(
            weights, lower, upper, target, result
        )
    except (ValueError, OverflowError, FloatingPointError, np.linalg.LinAlgError) as exc:
        result["success"] = False
        result["status_name"] = "recovery_failed"
        result["recovery_error"] = f"{type(exc).__name__}: {exc}"
        result["message"] = str(result.get("message", "")) + " | Weight recovery failed: " + str(exc)
        # Recovery failure is a reconstruction defect, not a transformed-solver
        # failure. Keep it observable; do not mask it with a different LP.
        result["adjusted_weights"] = None
        result["verification"] = None
        result["fallback_used"] = None
        return result

    try:
        verification = _verify_solution_impl(
            G, target, weights, adjusted, lower, upper,
            result["objective"], assume_validated_cactus=True
        )
    except (ValueError, OverflowError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
        result["success"] = False
        result["status_name"] = "verification_failed"
        result["verification_error"] = f"{type(exc).__name__}: {exc}"
        result["message"] = str(result.get("message", "")) + " | Verification failed: " + str(exc)
        return direct_fallback(result, result["message"])

    result["adjusted_weights"] = adjusted
    result["verification"] = verification
    result["fallback_used"] = None
    result["success"] = bool(
        verification["bounds_ok"]
        and verification["median_ok"]
        and verification["cost_ok"]
    )
    if not result["success"]:
        result["status_name"] = "post_verification_failed"
        result["message"] = (
            str(result.get("message", ""))
            + " | Post-solve verification failed."
        )
        return direct_fallback(result, result["message"])
    if exact_oracle_max_nodes and G.number_of_nodes() <= exact_oracle_max_nodes:
        exact_check = fraction_cactus_oracle(
            G, target, weights, adjusted, lower, upper,
            max_nodes=exact_oracle_max_nodes,
        )
        result["exact_oracle"] = exact_check
        result["exact_primal_feasible"] = bool(
            exact_check["bounds_ok"] and exact_check["median_ok"]
        )
        result["exact_oracle_classification"] = (
            "exact_primal_feasible_upper_bound"
            if result["exact_primal_feasible"]
            else "numerical_solution_not_exactly_primal_feasible"
        )
        result["optimality_certified"] = False
        result["certification_status"] = (
            "exact_primal_feasible_no_exact_dual_certificate"
            if result["exact_primal_feasible"]
            else "numerical_solution_not_exactly_primal_feasible"
        )
    else:
        result["optimality_certified"] = False
        result["certification_status"] = (
            "numerical_kkt_pass_no_exact_certificate"
            if result.get("kkt_diagnostics", {}).get("numerical_kkt_pass")
            else "numerical_kkt_warning_no_exact_certificate"
        )
    return result



def unscale_lp_marginals_exact_coordinates(result, *, row_scale_ub=None,
                                           row_scale_eq=None,
                                           column_scale=None,
                                           bound_marginals_already_unscaled=False):
    """Return solver marginals in the unscaled LP coordinates.

    Convention: A_solver = diag(row_scale) A diag(column_scale),
    c_solver = diag(column_scale)c, and x = diag(column_scale)z.
    HiGHS row marginals therefore multiply by row_scale; raw bound marginals
    are divided by column_scale. Set bound_marginals_already_unscaled=True
    when the caller has already converted the bound marginals. No rounding
    or tolerance is applied.
    """
    if result is None or not getattr(result, "success", False):
        return {"available": False, "reason": "no_successful_result"}
    def vec(name):
        obj = getattr(result, name, None)
        if obj is None or getattr(obj, "marginals", None) is None:
            return None
        return np.asarray(obj.marginals, dtype=float).copy()
    yu, ze, al, be = (vec("ineqlin"), vec("eqlin"),
                      vec("lower"), vec("upper"))
    if any(v is None for v in (yu, ze, al, be)):
        return {"available": False, "reason": "missing_marginals"}
    rsu = np.ones(yu.size) if row_scale_ub is None else np.asarray(row_scale_ub, dtype=float)
    rse = np.ones(ze.size) if row_scale_eq is None else np.asarray(row_scale_eq, dtype=float)
    cs = np.ones(al.size) if column_scale is None else np.asarray(column_scale, dtype=float)
    if rsu.shape != yu.shape or rse.shape != ze.shape or cs.shape != al.shape or be.shape != al.shape:
        return {"available": False, "reason": "scaling_dimension_mismatch"}
    if (np.any(~np.isfinite(rsu)) or np.any(~np.isfinite(rse)) or
            np.any(~np.isfinite(cs)) or np.any(rsu <= 0) or
            np.any(rse <= 0) or np.any(cs <= 0)):
        return {"available": False, "reason": "invalid_scaling"}
    if bound_marginals_already_unscaled:
        lower_out, upper_out = al, be
    else:
        lower_out, upper_out = al / cs, be / cs
    return {"available": True, "inequality": yu * rsu,
            "equality": ze * rse, "lower": lower_out, "upper": upper_out,
            "coordinate_system": "unscaled_original_variables_and_rows"}


def fraction_audit_vertex_lp_dual(snapshot, primal_x, dual, *, max_nnz=200000):
    """Independent exact Fraction audit for a vertex-LP primal/dual certificate.

    snapshot keys: c, A_ub, b_ub, A_eq, b_eq, bounds.
    dual keys: inequality, equality, lower, upper.
    All finite numeric inputs are interpreted as exact binary rationals.
    A certificate is issued only if primal feasibility, dual signs,
    stationarity, every complementary-slackness product, and zero gap
    hold exactly. This routine does not infer graph/LP equivalence.
    """
    from fractions import Fraction
    try:
        c = [_fraction_from_numeric(v) for v in np.asarray(snapshot["c"], dtype=object).reshape(-1)]
        x = [_fraction_from_numeric(v) for v in np.asarray(primal_x, dtype=object).reshape(-1)]
        bu = [_fraction_from_numeric(v) for v in np.asarray(snapshot["b_ub"], dtype=object).reshape(-1)]
        be = [_fraction_from_numeric(v) for v in np.asarray(snapshot["b_eq"], dtype=object).reshape(-1)]
        yu = [_fraction_from_numeric(v) for v in dual["inequality"]]
        ze = [_fraction_from_numeric(v) for v in dual["equality"]]
        al = [_fraction_from_numeric(v) for v in dual["lower"]]
        bt = [_fraction_from_numeric(v) for v in dual["upper"]]
        bounds = list(snapshot["bounds"])
        def rows(M):
            if issparse(M):
                C = M.tocsr()
                return [[(int(j), _fraction_from_numeric(v))
                         for j, v in zip(C.indices[C.indptr[i]:C.indptr[i+1]],
                                         C.data[C.indptr[i]:C.indptr[i+1]])]
                        for i in range(C.shape[0])]
            A = np.asarray(M, dtype=object)
            return [[(j, _fraction_from_numeric(A[i, j]))
                     for j in range(A.shape[1]) if A[i, j] != 0]
                    for i in range(A.shape[0])]
        ur, er = rows(snapshot["A_ub"]), rows(snapshot["A_eq"])
        n = len(c)
        if len(x) != n or len(bounds) != n or len(al) != n or len(bt) != n:
            raise ValueError("variable_dimension_mismatch")
        if len(ur) != len(bu) or len(ur) != len(yu) or len(er) != len(be) or len(er) != len(ze):
            raise ValueError("row_dimension_mismatch")
        nnz = sum(map(len, ur)) + sum(map(len, er))
        if nnz > max_nnz:
            return {"checked": False, "status": "size_limit", "nnz": nnz}
        ub_lhs = [sum((a*x[j] for j,a in row), Fraction(0)) for row in ur]
        eq_lhs = [sum((a*x[j] for j,a in row), Fraction(0)) for row in er]
        ub_slack = [bu[i]-ub_lhs[i] for i in range(len(bu))]
        eq_res = [eq_lhs[i]-be[i] for i in range(len(be))]
        lower_slack, upper_slack = [], []
        for j,(lo,hi) in enumerate(bounds):
            lower_slack.append(None if lo is None else x[j]-_fraction_from_numeric(lo))
            upper_slack.append(None if hi is None else _fraction_from_numeric(hi)-x[j])
        primal_ok = (all(s >= 0 for s in ub_slack) and all(v == 0 for v in eq_res)
                     and all(s is None or s >= 0 for s in lower_slack)
                     and all(s is None or s >= 0 for s in upper_slack))
        signs_ok = (all(v <= 0 for v in yu) and all(v >= 0 for v in al)
                    and all(v <= 0 for v in bt))
        station = list(c)
        for row,y in zip(ur,yu):
            for j,a in row: station[j] -= a*y
        for row,z in zip(er,ze):
            for j,a in row: station[j] -= a*z
        for j in range(n): station[j] -= al[j] + bt[j]
        station_ok = all(v == 0 for v in station)
        comp_ub = [ub_slack[i]*(-yu[i]) for i in range(len(yu))]
        comp_lo = [None if lower_slack[j] is None else lower_slack[j]*al[j] for j in range(n)]
        comp_hi = [None if upper_slack[j] is None else upper_slack[j]*(-bt[j]) for j in range(n)]
        comp_ok = (all(v == 0 for v in comp_ub) and
                   all(v is None or v == 0 for v in comp_lo) and
                   all(v is None or v == 0 for v in comp_hi))
        pobj = sum((c[j]*x[j] for j in range(n)), Fraction(0))
        dobj = sum((bu[i]*yu[i] for i in range(len(yu))), Fraction(0))
        dobj += sum((be[i]*ze[i] for i in range(len(ze))), Fraction(0))
        for j,(lo,hi) in enumerate(bounds):
            if lo is not None: dobj += _fraction_from_numeric(lo)*al[j]
            elif al[j] != 0: signs_ok = False
            if hi is not None: dobj += _fraction_from_numeric(hi)*bt[j]
            elif bt[j] != 0: signs_ok = False
        gap = pobj-dobj
        certified = primal_ok and signs_ok and station_ok and comp_ok and gap == 0
        return {"checked": True,
                "status": "exact_optimal_certificate" if certified else "not_exactly_certified",
                "primal_feasible_exact": primal_ok, "dual_signs_exact": signs_ok,
                "stationarity_exact": station_ok, "complementarity_exact": comp_ok,
                "primal_objective": pobj, "dual_objective": dobj,
                "exact_gap": gap, "exact_optimal": certified,
                "max_abs_stationarity": max((abs(v) for v in station), default=Fraction(0)),
                "max_abs_equality_residual": max((abs(v) for v in eq_res), default=Fraction(0)),
                "min_inequality_slack": min(ub_slack, default=Fraction(0))}
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return {"checked": False, "status": "invalid_certificate_input", "reason": str(exc)}
