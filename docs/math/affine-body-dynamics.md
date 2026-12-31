# Affine body dynamics

With `affine_bodies=True`, a material point $X$ relative to the rest
center of mass moves to $x=p+AX$. The twelve coordinates are
$q=(p,A_{:1},A_{:2},A_{:3})$, in column order. The point Jacobian is
$J_X=[I,X_1I,X_2I,X_3I]$. A fixed material witness therefore contributes
$J_X^\top f$ and $J_X^\top KJ_X$ in these coordinates.

## Inertia and orthogonality

Given mass $m$ and inertia tensor $\mathcal I$ about the center of mass,
the second moment is $S=\tfrac12\operatorname{tr}(\mathcal I)I_3-\mathcal I$.
This follows from $\mathcal I=\operatorname{tr}(S)I_3-S$.
For a three-dimensional mass distribution with $S\succ0$,

$$
M=\operatorname{diag}(m,S)\otimes I_3,\qquad
\widetilde q=q^n+h\dot q^n+h^2 M^{-1}f_{\rm ext}.
$$

Initial angular velocity gives $\dot A=[\omega]_\times A$.
Subsequent matrix velocities evolve independently. The body's inertial
and orthogonality contributions are

$$
E_b(q)=\frac{(q-\widetilde q)^\top M(q-\widetilde q)}{2h^2}
+c\|C\|_F^2,\qquad C=A^\top A-I_3.
$$

The orthogonality gradient is $4cAC$. Its exact Hessian applied to $D$
is $4c[DC+A(D^\top A+A^\top D)]$. Dropping $4cDC$ gives the
Gauss–Newton tangent. Its quadratic form is
$2c\|D^\top A+A^\top D\|_F^2$. It matches the exact tangent at $C=0$.
Orthogonality alone allows reflections. Assembly checks the determinant
separately.

## Why twelve solve directions remain

For invertible $A$, use three translations, three rotations
$D=[\omega]_\times A$ and six strain directions $D=A^{-\top}S_j$,
where $S_j$ form a Frobenius-orthonormal basis of symmetric matrices.
Write the change of coordinates as $\delta q=B\delta z$.
Rotations give $\delta C=0$ and the strain directions give $\delta C=2S_j$.
Consequently

$$
B^\top H_\perp^{\rm GN}B=\operatorname{diag}(0_6,8cI_6),\qquad
(B^\top\nabla E_\perp)_{6+j}=4c\langle C,S_j\rangle_F.
$$

Assembly adds the stiff orthogonality block directly in these coordinates.
It transforms the other terms by $B^\top H B$ and the point Jacobians by
$J_X B$. The [PCG solve](residual-forwarding-experiment.md) retains all
twelve directions. The motion used for recovery is $B\delta z$.

## Finite trial motion

For a proposed matrix increment $\alpha D$, write
$C_1=A^\top D+D^\top A$ and $C_2=D^\top D$. The exact residual is
$C+\alpha C_1+\alpha^2 C_2$. Subtracting the Gauss–Newton model from
the energy change gives the line-search correction

$$
2c\alpha^2\langle C,C_2\rangle_F
+2c\alpha^3\langle C_1,C_2\rangle_F
+c\alpha^4\|C_2\|_F^2.
$$

For a convex primitive $K$ the support value in direction $n$ is
$h_{p+AK}(n)=n^\top p+h_K(A^\top n)$. For a sphere of rest radius
$r$ centered at $c_0$ this is $n^\top(p+A c_0)+r\|A^\top n\|$.
A capsule takes the maximum over its two end spheres. The [plane constraint](dual-state-dat.md)
accounts for the transformed radius.

For two shapes, a pair of witnesses gives an upper distance bound
$U=\|x_a-x_b\|$. Along a unit separating normal the support gap
$L=\min_a n^\top x_a-\max_b n^\top x_b$ gives a lower bound
$\max(0,L)$. These geometric bounds concern the actual shapes.
The [motion fractions](dual-state-dat.md) used during acceptance live
in a separate space from the twelve solve coordinates.

**Implementation.** See `domains/rigid/affine.py` (`orthogonality` and
`orthogonality_correction`), `solver/assembly/bsr/affine.py` (`_assemble_system`)
and `tests/test_affine.py`. Background: Lan et al.,
[Affine Body Dynamics](https://arxiv.org/abs/2201.10022).
