# Coupled contact metric experiment

User authorized this isolated candidate on 2026-11-03. Not a production law,
fallback, or accepted repair. Preserve native VT/EE, native baseline, current
AOT, FP32 runtime, and all solver budgets. First stage is offline FP64 only;
no reference solution may be written into a simulation. Production contracts
and mathematics remain unchanged.

## First-stage definition

Use every retained normal row of a saved full soft/6D native system. J is its
normal generalized-coordinate Jacobian. Extract B by subtracting actual mesh
J_vector^T H J_vector from the captured matrix; D=diag(B)>0, including native
planes/material/inertia. This is a diagnostic extraction, not a proposed FP32
runtime subtraction of large nearly equal matrices. c=100 is the historical
local-scale coefficient, reused without fitting.

Physical incoming normal load p0=J^T (episode*max(n dot lambda,0)). Define
q=D^-1 p0/c and b=g+Jq, where g is the native conditional effective depth,
computed on the frozen geometry. The sole proposed normal constitutive family is

    u = argmin_v 1/2 v^T D v subject to Jv >= b,
    p = c D u.

The cone-constrained dual has metric W/c, W=J D^-1 J^T. W is NOT replaced
by its diagonal. Its row multiplier is nonnegative and J^T lambda=p.
For one row this gives max(0,lambda0+c*g/W_ee), the old local normal scale.
Do not interpret p as the actual simulation displacement; p is the candidate
normal force, later balanced against material/inertia by the ordinary primal
system. Infeasible constraints are a failed candidate state, never a reason to
remove rows, add diagonal regularization, or reduce penetration requests.

For a fixed nondegenerate active set, with Z spanning the rows of
J_active D^-1/2, the physical response tangent is

    H = c D^1/2 Z^T Z D^1/2.

It is symmetric positive semidefinite and follows from differentiating b-J dx.
The full candidate preserves the native tangential contribution in frozen linear
comparisons ONLY. That comparison is NOT a full Coulomb-consistent runtime law.
Full friction, frame warmstart and a budget-compatible implementation are
mandatory before any enabled trajectory. A global iterative QP is an offline
oracle and is explicitly prohibited as an extra runtime solve.

## Required algebra and raw-state gates

1. Single row reproduces the historical local compliance scale.
2. Duplicate rows with identical gap, and additional convex-interpolated rows
   whose gaps interpolate consistently, preserve p,H and next-step response.
   A true new independent inequality must change the response when binding.
   Replacing a vertex inequality with an edge inequality changes the feasible
   set and is NOT a representation-invariance test.
3. Store physical p0, not one full copy of lambda per duplicate. Equivalent row
   multiplier distributions with the same J^T lambda must give the same result.
4. Check primal feasibility, dual nonnegativity, force balance,
   complementarity, and finite-difference tangent; reject unresolved optimizer
   status. Do not clip multipliers after solving and claim the same solution.
5. Verify original capture/output hashes and original native trajectory identity;
   all captured inputs remain read-only. Save outputs in a fresh directory.
6. On real saved states compare original frozen direct displacement with the
   candidate normal-force/tangent replacement, keeping all other terms fixed.
   This does not prove nonlinear stability or permit Franka acceptance.

The disabled first-stage control returns captured p,H and reconstructs the
captured matrix/RHS; it does not substitute a numerical re-evaluation of native
branches. A future runtime adapter must first pass complete bitwise native
neutrality before enabling any intervention.
