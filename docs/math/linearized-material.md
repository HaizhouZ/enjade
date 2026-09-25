# Frozen material model within one sweep

At sweep entry $\bar x$, prepare element force $f_e$ and symmetric approximate operator $K_e$. At color entry use

$$f_i^{mat}(x)=f_i^{mat}(\bar x)-\sum_j K_{ij}(x_j-\bar x_j),\qquad H_i^{mat}=K_{ii}.$$

Inertia and contact retain their current-state equations. Solve only each original3×3 vertex block. This is a different nonlinear iteration, with refreshed force at the next sweep; no global linear solve and no claim of equal finite-budget trajectory.

For membrane $F=(a,b)$, $J=\sqrt{\max(|a|^2|b|^2-(a^Tb)^2,10^{-20})}$, $l=\lambda+\mu$, $s=l(J-\alpha)$ with the native signed-floor definition of $\alpha$. Native force uses $P=\mu F+s\nabla_F J$. The chosen full operator is

$$K_F=\mu I+lgg^T+\max(s,0)\nabla_F^2 J+K_{damp},\quad g=\nabla_F J.$$

Use the native algebraic regularized-J expressions; do not differentiate the floor branch. For $J$ above the floor, the area Hessian blocks are $(|b|^2I-bb^T-g_ag_a^T)/J$, $(|a|^2I-aa^T-g_bg_b^T)/J$, and $(2ab^T-ba^T-(a^Tb)I-g_ag_b^T)/J$, with the other cross block transposed. This extension has the original vertex diagonal blocks; it is not asserted globally PSD. Full blocks are pulled back by rest shape gradients and multiplied by rest area. Damping uses the original Gram-metric force and Gauss–Newton operator.

For tetrahedra use the native $P=\mu F+l(J-\alpha)\operatorname{cof}F$ and $K_F=\mu I+l\,\mathrm{vec}(\operatorname{cof}F)\mathrm{vec}(\operatorname{cof}F)^T+K_{damp}$, with native rest volume and Gram damping. This deliberately retains the native omission of determinant-geometric curvature; it is not the exact material Hessian.

For bending use the native dihedral force and $K_e=k_{effective}gg^T$, with native current/previous validity gates and angle wrapping for damping only. No additional material projection. All element shape-gradient sums vanish, so the full operator annihilates a uniform translation (up to floating-point roundoff). Off-diagonal blocks are essential; even though $K_{ji}=K_{ij}^T$, an individual $K_{ij}$ need not be symmetric.
