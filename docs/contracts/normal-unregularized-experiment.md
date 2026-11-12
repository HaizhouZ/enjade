# Normal regularizer removal — diagnostic only

User authorization: 2026-11-12, “关掉正则试试”. Not approved for production adoption.

Compare current155 FB sandwich against normal-only d=b instead of
1.01b+.01a²s. Preserve residual phi, derivatives a/b, physical history,
tangent FB, projection, geometry, DAT, line search, bulk and PCG budgets.
The same normal function must feed assembly and search. Recovery uses their
frozen F/H. Literal removal has no denominator floor or replacement regularizer;
b=0 singularities are diagnostic failures, not authorization for a solver change.

Use only the allowlisted production-update runner. Disabled intervention must
match saved155 full q/trial/anchor/body_pose exactly, with same model/initialstate.
Candidate uses current native AOT plus explicitly recorded process-local response
compilation overrides, never historical artifacts. Save failed trajectories and
status. GPU queued observation only; no added host observation in stepping.
No Franka before sandwich acceptance, no GMRES or dense solver.

## Weaker regularization follow-up
2026-11-12 user authorizes reducing rather than removing the same normal term.
Fixed diagnostic grid epsilon=.01 (disabled native), .001, .0001 in
`d=(1+epsilon)b+epsilon*a*a*s`. All original controls and acceptance limitations
above apply. Use shared normal formula for assembly and direct line-search
calls. No tangent change, no adaptive tuning, no floor. Do not label smaller
epsilon as smaller displacement response: at loaded zero gap K=1/(epsilon*s).
