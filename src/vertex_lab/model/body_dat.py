# ruff: noqa: E741
"""DAT divide planes with rigid-curve bounds, accepted once per whole body."""

import tilelang.language.common as T


@T.macro
def curve_fraction(c, kappa, budget, gamma, result):
    # Solve .5*kappa*a*a + c*a <= budget. The stable branch avoids
    # cancellation at small budgets; a negative initial budget is not feasible.
    result[0] = 1.0
    if budget < 0:
        result[0] = 0.0
    elif c + 0.5 * kappa > budget:
        root = T.alloc_var("float32", init=1.0)
        if kappa > 0:
            d = T.sqrt(c * c + 2 * kappa * budget)
            if c >= 0:
                root = 2 * budget / T.max(d + c, 1e-30)
            else:
                root = (d - c) / kappa
        elif c > 0:
            root = budget / c
        result[0] = T.max(0.0, T.min(1.0, T.min(gamma * root, root - 1e-3)))
