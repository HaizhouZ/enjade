# Frozen-recovery directional work (isolated experiment)

For a frozen contact Jacobian J, direction d=J Δx, normal n, initial force f and
symmetric assembled response H, the production recovered force at step fraction
α is P(f−αHd). P first clamps the normal component to nonnegative, then projects
the tangent onto its Coulomb disk. It is this particular sequential projection,
not a Euclidean projection onto the three-dimensional Coulomb cone.

The contact directional work is

$$W_c(\alpha)=-\int_0^\alpha P(f-tHd)^T d\,dt.$$

The assembled quadratic already contributes −α fᵀd + α²dᵀHd/2. Its replacement
therefore adds W_c(α)+α fᵀd−α²dᵀHd/2. Force/response use their already assembled
weights; no episode or area weight may be applied a second time.

Writing f−tHd=n(a_n+t b_n)+(a_t+t b_t), integration intervals split at the
normal zero and at roots of |a_t+t b_t|²−μ²(a_n+t b_n)². The normal and sticking
contributions are affine and integrated exactly in real arithmetic. The sliding
term is smooth within each interval except a degenerate zero tangent; split
also at its norm minimum and use quadrature with an independent accuracy oracle.

This work is specific to a frozen row and one search direction. Friction need
not define a global conservative potential. Armijo on this model neither bounds
per-contact physical-frame work nor certifies DAT acceptance or a converged
implicit-Euler step. A zero f and H stays zero in this model, but is reevaluated
by native assembly on the next outer. No contact is permanently disabled.
