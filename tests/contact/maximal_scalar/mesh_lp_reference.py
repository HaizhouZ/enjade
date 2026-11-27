"""Independent box-LP reference for numerically sensitive velocity mesh rows."""
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog


def highs_reference(matrix, rhs, caps, weights):
    """Bound-preserving presolve; keep an exact dual bound for ill-conditioned mesh constraints."""
    matrix = matrix.copy()
    matrix.sum_duplicates()
    bounds = list(map(Fraction, rhs))
    upper = list(map(Fraction, caps))
    cost = list(map(Fraction, weights))
    rows = []
    for start, end in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        rows.append([(j, Fraction(a)) for j, a in zip(matrix.indices[start:end], matrix.data[start:end]) if a])
    # a_j*x_j <= b - min(sum_{k != j} a_k*x_k). Do this in rational
    # arithmetic so a zero bound or a redundant row is an exact implication.
    for _ in range(2):
        prior = upper.copy()
        for row, bound in zip(rows, bounds):
            budget = bound - sum(a*prior[j] for j, a in row if a < 0)
            for j, a in row:
                if a > 0:
                    upper[j] = min(upper[j], budget/a)
    assert min(cost) >= 0 and min(upper) >= 0
    kept = [i for i, row in enumerate(rows) if sum(a*upper[j] for j,a in row if a>0) > bounds[i]]
    # All other columns can be raised to their upper bounds: their cost is
    # nonnegative and they only relax the remaining inequalities.
    columns = sorted({j for i in kept for j,a in rows[i] if a>0 and upper[j]>0})
    movable = set(columns)
    scaled_rows = [{j:a*upper[j] for j,a in rows[i] if j in movable} for i in kept]
    reduced_rhs = [bounds[i]-sum(a*upper[j] for j,a in rows[i] if j not in movable) for i in kept]
    scales = [max(abs(v) for v in row.values()) for row in scaled_rows]
    reference = np.array(upper, dtype=float)
    fixed_cost = sum(cost[j]*v for j,v in enumerate(upper) if j not in movable)
    dual_bound = fixed_cost
    if columns:
        lhs = [[float(row.get(j,0)/scale) for j in columns] for row,scale in zip(scaled_rows,scales)]
        objective = [cost[j]*upper[j] for j in columns]
        opt = linprog(-np.array(objective,dtype=float), A_ub=lhs,
                      b_ub=[float(b/scale) for b,scale in zip(reduced_rhs,scales)],
                      bounds=(0,1), method='highs-ds', options={'presolve':False,
                      'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
        if not opt.success:
            raise RuntimeError(opt.message)
        reference[columns] *= opt.x
        # For any y >= 0, b*y + sum(max(c-A.T*y,0)) bounds a box LP.
        # Evaluate this independently of the floating-point solver's status.
        y = [Fraction(float(max(0,-v)))/scale for v,scale in zip(opt.ineqlin.marginals,scales)]
        dual_bound += sum(b*v for b,v in zip(reduced_rhs,y))
        for j,c in zip(columns,objective):
            dual_bound += max(0,c-sum(row.get(j,0)*v for row,v in zip(scaled_rows,y)))
    return reference, dual_bound, len(kept), len(columns)
