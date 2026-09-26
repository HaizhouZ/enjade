# Compact precomputation identities

Derived at the user's request on 2026-09-26 from `tile_math.membrane`, `tet`,
`bending`, and `contact`. This is a proposed representation of the existing
nonlinear per-color equations, not a frozen material model or a runtime default.
Identities below are exact in real arithmetic; FP32 and branch parity are untested.

## Membrane and tet: remove the rest-frame basis

Let $d=2$ for a triangle and $d=3$ for a tet. Use current edge columns
$E=[x_1-x_0,\ldots,x_d-x_0]\in\mathbb R^{3\times d}$ and inverse rest-edge
matrix $P$. The conventional deformation gradient is $F=EP$; the current code
stores its transpose. Define

$$s_0=-\mathbf1,\quad s_i=e_i\ (i>0),\quad
g_i=P^Ts_i,\quad M=PP^T,\quad S=E^TE,\quad S_n=E_n^TE_n.$$

Let $v$ be rest area/volume, $\kappa=v\mu$ and
$\eta=v\,\mathrm{damping}/h$ when the original positive-damping branch is enabled,
otherwise $\eta=0$. Positive rest measure and $h>0$ are assumed, as in the model.
Precompute symmetric matrices

$$\boxed{W=\sqrt{2\eta}\,M,\qquad B=\kappa M-W S_n W.}$$

No division by damping or shear modulus is used; zero damping gives $W=0$.
Keep the original material-enable predicate separately. Materials remain
independent between worlds.

The native Gram-damping force and positive diagonal block are

$$f_i^d=-2\eta F(F^TF-F_n^TF_n)g_i,$$
$$H_i^d=2\eta[(g_i^Tg_i)FF^T+(Fg_i)(Fg_i)^T].$$

The second identity follows by expanding the native upper-triangle sum, whose
off-diagonal metric entries have weight two:
$\sum_{ab}(F_ag_b+F_bg_a)(F_ag_b+F_bg_a)^T
=2\|g\|^2FF^T+2(Fg)(Fg)^T$.
Substitute $F=EP$, $g=P^Ts$ and $M=PP^T$ to obtain

$$\boxed{f_i^{\mu+d}=-E(B+WSW)s_i,}$$
$$\boxed{H_i^d=(s_i^TWs_i)(EWE^T)+(EWs_i)(EWs_i)^T.}$$

The remaining shear block is the constant scalar
$H_i^\mu=\kappa(s_i^TMs_i)I$. Sum these scalars over material incidences once:

$$\boxed{\sigma_i^{mat}=\sum_{e\ni i}\kappa_e s_{ei}^TM_es_{ei}.}$$

Thus the local base block is $(m_i/h^2+\sigma_i^{mat})I$; the inertial force
remains unchanged. The local material calculation needs neither $P$, $F_n^TF_n$,
the raw material coefficients, nor a material-ID lookup. It evaluates current
$E$ and its small products. For streaming evaluation, use
$u=Ws$, $r=Eu$, $f^{\mu+d}=-E(Bs)-EW(E^Tr)$, avoiding an explicit $S$ temporary.
For $d=3$, $W,B$ occupy twelve scalars total; for $d=2$, six.

## Tet volume term

Use the original $\ell=\lambda+\mu$ and
$\alpha=1+\mu/\operatorname{signed\_floor}(\ell)$, preserving its floor definition.
Precompute $\delta=\det P$ through

$$a=v\ell\delta^2,\qquad b=v\ell\alpha\delta.$$

With current $t=\det E$ and $c_i=\operatorname{cof}(E)s_i$,

$$\boxed{f_i^{vol}=-(at-b)c_i,\qquad H_i^{vol}=a c_ic_i^T.}$$

This follows from $J=\delta t$ and
$\operatorname{cof}(F)g_i=\delta\operatorname{cof}(E)s_i$.
It preserves the native omission of determinant-geometric curvature; it is not
a claim about the exact full elastic Hessian. Negative current determinants
are not clamped or removed by this transformation.

**Tet record: $W_6,B_6,a,b$ = 14 FP32 scalars per element.**
Current force and block are the sums above plus the constant vertex base.

## Membrane area term

Precompute $z=\det M$, $a=v\ell$, $b=v\ell\alpha$.
For $K=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$, compute

$$J=\sqrt{\max(z\det S,10^{-20})},\quad
d_i={z\over J}E\operatorname{adj}(S)s_i,\quad u_i=EKs_i,$$
$$q=aJ-b,\qquad r={\max(0,q)\over J}.$$

Then the native area contributions are

$$\boxed{f_i^{area}=-q d_i,}$$
$$\boxed{H_i^{area}=rz\|u_i\|^2I+(a-r)d_id_i^T-rz u_iu_i^T.}$$

Here $\det(F^TF)=\det M\det S$ and the source vector
$F_1g_{i0}-F_0g_{i1}=\det(P)EKs_i$ up to the stated sign convention.
Its outer product therefore needs only $z$, not the rest-frame basis.
The source's regularized-$J$ algebra is retained even below its floor;
these are not derivatives of a newly introduced floor branch.

**Membrane record: $W_3,B_3,z,a,b$ = 9 FP32 scalars per triangle.**
Retain the original material-enable predicate and current degeneracy behavior.

## Bending and contact

For bending, cache $k=\mathrm{stiffness}\,L_0$,
$\eta_b=\mathrm{damping}\,L_0/h$ if the old-angle validity and damping predicates
allow it, otherwise zero. Together with $\theta_0,\theta_n$, this is four scalars.
Evaluate current angle and gradient using the original geometry/validity routine:

$$f_i^b=-[k(\theta-\theta_0)+\eta_b\operatorname{wrap}(\theta-\theta_n)]g_i,
\qquad H_i^b=(k+\eta_b)g_ig_i^T.$$

Preserve the original stiffness/topology gate, current validity and wrap branch.
Current bending geometry is not precomputed across colors.

For contact, cache $q_n^c=\sum_jw_jx_j^n+\mathrm{slipOffset}$, so
$\mathrm{slip}=\sum_jw_jx_j-q_n^c$. This replaces all old-position gathers and
the separate slip-offset read in local. Retain current force, multiplier and
clamp calculations. For the original activation $A=[f_c\cdot n>0]$,
$T=[\mu>0]$, $D=[n\cdot\mathrm{slip}<0]$, the native local block is

$$H_i^c=A w_i^2\{T k_n I+[(1-T)k_n+D k_d/h]nn^T\}.$$

This is the native positive solve block, not the exact Coulomb-force derivative.
Full-frame Jacobian Gram cancellation applies to its equal-weight normal and
tangential part; normal-only and damping terms retain their direction. Do not
cache the live activation or $k_n$, and do not form a global contact Gram matrix.

## Validity of the representation

Rest/material/topology changes invalidate $W,a,b,z,\sigma^{mat}$ and affected
records. A timestep change also changes $W$ and bending damping. Physical prior
positions change $B$ and $\theta_n$ each substep. Contact identity/weights/slip
offset changes and new physical prior positions invalidate $q_n^c$; normal and
contact geometry follow the existing refresh epochs. Plastic rest changes must
invalidate the rest-dependent coefficients.

Every current-coordinate, force, dual, contact and DAT branch retains its
original epoch. This removes redundant representation and arithmetic, not
nonlinear state updates. Reassociation, the new square-root scaling and different
Gram evaluation order require GPU comparison, especially near determinant,
area-floor, contact and angle-wrap branches. No numerical parity or speedup has
yet been measured for this proposed representation.
