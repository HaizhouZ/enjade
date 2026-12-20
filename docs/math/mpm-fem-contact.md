# Grid elasticity and contact coupling

Each occupied cell contributes one hexahedral quadrature point.
Let $u_i$ denote nodal displacement, $g_i$ the center shape gradient
and $S_c$ the [reconstructed stretch](mpm-lite.md). The cell deformation
and grid objective are

$$
\begin{aligned}
L_c &= I+\sum_i u_i g_i^\top,\qquad F_c=L_c S_c,\\
E(u)&=\sum_i\frac{m_i}{2h^2}\|u_i-hv_i^*\|^2+
\sum_c V_c\psi(F_c).
\end{aligned}
$$

$v_i^*$ includes the external acceleration. Independent finite element
and body coordinates join this system with their own inertia and forces.

## Eliminate dependent samples

Choose the nearest grid plane to each collision sample. Ties prefer the
first axis in $x,y,z$ order. The two remaining coordinates select a face.
For face fractions $a,b$, the four corner weights are

$$
B_s=((1-a)(1-b),(1-a)b,a(1-b),ab).
$$

Hold the face and its weights fixed during the step. The sample position
is $y_s^0+B_s u$ with the same interpolation in each component. Weights
sum to one, so the map preserves translation and affine variation along
the face. It retains the initial offset normal to the face.

A sample has no independent inertia. For a contact force $f_s$,
virtual work gives $\delta u^\top B^\top f_s=(B\delta u)^\top f_s$.
For independent coordinates $q_f$, set $T=\operatorname{diag}(B,I_f)$.
Contact contributes $T^\top f$ and $T^\top H T$, including the cross
blocks between grid and independent coordinates. The shared motion
fraction in DAT preserves the embedding by linearity.

## Project the constitutive tangent

Write $A=F^{-\top}$ and $a=\mu-\lambda\log J$ for the elastic model.
The first derivative and its exact derivative are

$$
\begin{aligned}
P&=\mu F-aA,\\
H_{ij,kl}&=\mu\delta_{ik}\delta_{jl}
+\lambda A_{ij}A_{kl}+a A_{il}A_{kj}.
\end{aligned}
$$

For $F=U\operatorname{diag}(\sigma_i)V^\top$, the three diagonal modes
$U_i V_i^\top$ couple through

$$
D_{ij}=\mu\delta_{ij}+\frac{\lambda}{\sigma_i\sigma_j}
+\frac{a\delta_{ij}}{\sigma_i^2}.
$$

The symmetric and antisymmetric pairs
$(U_i V_j^\top\pm U_j V_i^\top)/\sqrt2$ have eigenvalues
$\mu\pm a/(\sigma_i\sigma_j)$. Clamp these six values and the three
eigenvalues of $D$ at zero. Use the resulting positive semidefinite
tangent with nodal gradients $S_c^\top g_i$. The stress still uses $P$.

## Preserve the cell domain

For a proposed increment $\Delta L_c$, take
$A_c=L_c^{-1}\Delta L_c$. The cell bound limits the fraction to

$$
\alpha=\min\left(1,\frac{0.9}{\max_c\|A_c\|_F}\right)
$$

with a full step for zero change. Along the resulting segment,
$\|t\alpha A_c\|_2\le0.9$ for $0\le t\le1$. Thus $I+t\alpha A_c$
stays nonsingular, preserving the sign of the determinant. Particle
determinants and domain bounds are checked separately.

**Implementation.** See `model/mpm_lite.py` (`_embedding`),
`model/mpm_solver.py` (`constitutive_psd` and `_hex_step_bound`)
and `model/mpm_step.py`. Numerical checks are in `tests/test_mpm.py`.
