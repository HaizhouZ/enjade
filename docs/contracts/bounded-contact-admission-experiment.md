# DAT bound tightening and admission

For the maximization problem with rows Ax ≤ b and box 0 ≤ x ≤ U, a positive entry a_ij gives

    x_j ≤ (b_i + sum over a_ik < 0 of |a_ik| U_k) / a_ij.

The other positive terms are nonnegative. A synchronous sweep from the input box can therefore reduce multiple caps without removing any feasible solution. The implementation rounds caps outward. Every original row remains in the solver.

For a nonnegative objective, the tightened upper corner is optimal if it satisfies every original inequality and box bound. Otherwise the solver must resolve the remaining couplings. For a restricted solve, check omitted rows before accepting the solution and admit violated rows in batches.

See the [frozen-input measurements](../records/paper-controlled-results.md) and [build instructions](../build.md).
