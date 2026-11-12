# Velocity source attribution — experimental diagnosis only

User requests whether side-directed normal contact produces frame121 velocity
and overshoot. Replay110 normal-outer1/both-outer1 without any numerical change.
Use current AOT, exact120 state, same420frames5x10,target/fullcontacts/history.
Queue sparse assembled system, all current mesh row inputs/normals, body basis,
rawPCG step and post-line-search/pre-DAT trial and post-DAT accepted positions
for121's five outers. Require complete trajectory/accepted-alpha equality to110.

Offline on each actual coupled sparse operator A, split signed affine RHS into
finger-cloth normal horizontal(XY), normal vertical(Z), finger tangential,
other mesh normal/tangential, and remaining bulk/plane/joint terms. Keep A intact,
including all cross couplings. Solve each RHS using sparse direct factorization
only as an additive diagnostic. Preserve actual residual r=b-A*x by adding
-A^-1*r, so the sum reconstructs the ACTUAL original PCG x. Do not call the
sum of exact RHS solutions the actual motion or conflate affine RHS with final
physical forces. Ground/material/joint couplings remain in A.

Map body solve coordinates through the recorded basis and rest-point Jacobian.
Account for actual line-search selection, initialized trial, and DAT/joint
acceptance separately, and reconstruct end121 displacement/dt exactly. Report
cloth/material point and relative-to-finger vectors in mm and mm/s. Attribution
is conditional on each recorded operator/geometry: it is not a nonlinear
counterfactual trajectory, unique causal partition, or production repair.
No new GMRES, dense runtime solve, force clipping or physical law changes.
