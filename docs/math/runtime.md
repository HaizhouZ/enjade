# Dynamic state transitions

For integration step duration $h$, physical prior position $x^n$, velocity $v^n$, mass $m_i$, gravity $g$ and external force $f_i$, active vertices use

$$y_i=x_i^n+h v_i^n+h^2(g+f_i/m_i).$$

Prescribed vertices use the supplied target $p_i$ in place of $y_i$, without overwriting $x^n$. Prediction displacement is $y-r$, where $r=x^n$; the selected DAT filters it before publication. Native VBD fixes r between collision refreshes and accumulates color increments as specified in [per-color](per-color.md). Dual-state PCG uses a separate trial and anchor. Physical prior and inertial target stay fixed for the integration step. Final velocity is $(x^{n+1}-x^n)/h$ from committed positions.

Material and per-color equations are unchanged from [per-color](per-color.md). Membrane coefficients are supplied directly in the existing surface-law units; isotropic tetrahedral coefficients may be built from $\mu=E/[2(1+\nu)]$, $\lambda=E\nu/[(1+\nu)(1-2\nu)]$. Reference matrices are inverse rest-edge matrices; tet rest volumes must be positive.

VT contact weights are $(1,-b_0,-b_1,-b_2)$ on vertex and triangle, with barycentric closest point $b$; EE weights are $(1-s,s,-(1-t),-t)$. Their unit normal points along the weighted separation. Plane contact has one weight 1 and inward unit normal $n$. Depth is $d=\rho-n\cdot\sum_j w_jx_j$, with plane offset included in $\rho$. Use $c_0=\max(\rho-n\cdot\sum_jw_jx_j^n,0)$ and the existing projected force/dual law. Slip uses physical prior positions and fixed plane velocity zero.

For an identity match with old/new normals $n_o,n$ satisfying $n_o\cdot n>0.5$, retain $l_n=\max(\lambda_o\cdot n_o,0)$, project the old tangential multiplier into the new tangent plane and clamp its norm to $\mu l_n$. On the first solve refresh of a integration step, multiply the transferred multiplier by $\alpha\gamma$ and stiffness by $\gamma$, lower-bounded by $k_{start}$. Later sweep refreshes use factors 1. Unmatched/incompatible contacts start with zero multiplier and $k_{start}$. This follows the existing experimental contact history law.

Detection distinguishes geometric DAT candidates from force-bearing contacts. The selected search determines the candidate set and exclusions. Native proximity candidates and actual-motion dynamic-radius candidates do not have identical coverage. DAT constrains the selected pairs; this is not a general continuous-collision or floating-point nonintersection certificate.

For an active plane contact, preserve the existing stabilized projected force and dual law. Force-bearing contacts retain normal curvature $k nn^T$ and the existing force-gated friction/compressive damping. At zero projected force the curvature is zero for soft vertices and $k J_r^T nn^T J_r$ for a rigid body, including the existing area weight. Inactive contacts contribute nothing. This rigid-only active-set damping penalizes the solver increment, adds no force and is not physical velocity damping. Prior-depth stabilization and multiplier warmstart are unchanged (authorized 2026-10-18).

For a retained mesh/primitive contact at zero projected force, let $J=[J_s,J_r]$ be its frozen relative-point Jacobian and $K=\gamma k nn^T$ its area-weighted retained normal curvature. The solve contribution is $\operatorname{diag}(0,J_r^T K J_r)$, with zero soft/rigid cross blocks; force-bearing contacts retain the complete existing $J^T K J$ approximation. Restricting both rows and columns preserves symmetry and positive semidefiniteness. This restriction does not remove contact identities or multiplier history and does not change the physical force or dual law.
