# Positive upper bound of loaded closest-feature geometry stiffness

Let r(q,u)=sum_i w_i(u) q_i be a closest-feature separation, d=|r|>0,
n=r/d, J=partial_q r with fixed feature coordinatesu, and B=partial_u r.
On a fixed interior feature branch, B^T r=0 and M=B^T B. Let
C=partial_q(B^T r)=B^T J+(partial_q B)^T r. Differentiating the minimized
squared distance and then its square root gives

Hess(d)=[J^T(I-nn^T)J-C^T M^{-1}C]/d.

For fixed compressive scalar load L>=0, normal force is L grad(d).
Its geometric stiffness (negative force derivative) is
K_geo=(L/d)[C^T M^{-1}C-J^T(I-nn^T)J].
The positive semidefinite matrix K_bound=(L/d) C^T M^{-1}C satisfies
K_bound-K_geo=(L/d)J^T(I-nn^T)J >=0. It is a curvature upper bound
at this configuration, NOT a global quadratic majorizer across feature changes.
At a fixed vertex branch u is empty and K_bound=0. Edge/triangle branches use
one/two free closest-feature coordinates. Normalize columns of B and rows of C
by the same edge lengths without changing the product. Degenerate two-column
Gram matrices use their positive-eigenvalue pseudoinverse at FP32 resolution;
record degeneracy rather than introducing a physical tuning parameter.

The experiment adds K_bound to the frozen primal matrix with unchanged RHS.
Thus it is a modified-Newton/step-regularization experiment. It is NOT the full
signed geometric Newton step, does not add an anchor-to-trial force correction,
and does not claim exact linearization of DAT/normal transport/friction.
The usual physical force recovery still uses its unchanged F,H,J, not K_bound;
the additional step term is not published as a physical contact force.
A smaller motion can result from a conservative step; support and locking must
be inspected, not just motion amplitude. No theoretical convergence guarantee.
