# Membrane forces and the projected tangent

For a nondegenerate triangle let $F=[f_0,f_1]$ be the $3\times2$ deformation
gradient, $G=F^\top F$, $J=\sqrt{\det G}$ and $n=(f_0\times f_1)/J$.
The standard stable Neo-Hookean membrane uses shear coefficient $\mu$
and an area penalty with coefficients $\widehat\lambda,\alpha$.
For membrane Lamé parameters $\mu,\lambda$ the usual nondegenerate
coefficients are $\widehat\lambda=\mu+\lambda$ and
$\alpha=1+\mu/\widehat\lambda$. Up to an additive constant, the
elastic density and stress are

$$
\begin{aligned}
\psi(F)&=\tfrac12\mu\|F\|_F^2+
 \tfrac12\widehat\lambda(J-\alpha)^2,\\
P&=\mu F+s\,\partial_F J,\qquad
s=\widehat\lambda(J-\alpha).
\end{aligned}
$$

For rest area $A_0$ and shape gradient $b_i$ the vertex force is
$-A_0 P b_i$. The solver keeps this elastic force and approximates its
tangent for the [linear solve](residual-forwarding-experiment.md).
Metric damping adds a separate term based on the previous physical metric.

## Split the perturbation

For normal perturbations $\delta F=n u^\top$, the two-dimensional
curvature block is

$$
N=\mu I_2+\frac{\max(s,0)}{J}\operatorname{cof}(G).
$$

The cofactor matrix is positive semidefinite. At stress-free unit rest
$s=-\mu$, hence $N=\mu I_2$. This deliberately retains stiffness for
out-of-plane perturbations even when the exact energy Hessian would
give zero curvature.

Within the tangent plane, the two base eigenvalues are
$p=\max(\mu+s,0)$ and $m=\max(\mu-s,0)$. The kernel stores their
half-sum and half-difference and adds the positive area-gradient
outer product $\widehat\lambda\,\partial_F J\otimes\partial_F J$.
The projected elastic approximation has no coupling between the
normal and tangent perturbations.

## Assemble the vertex blocks

Stack the shape gradients as rows of $B$. Normal displacements of the
three vertices have stiffness $A_0 B N B^\top$. The diagonal and
off-diagonal blocks consume the same factors. Finite differences of
the energy test the force. For the projected tangent, compare its
action to the split above.

**Implementation.** `solver/assembly/bsr/runtime.py` contains `membrane_factors`
and `membrane_tangent_coefficients`. The optional `pd_cloth` path uses
`nh_membrane_projection` instead. `api/materials.py` converts the
shell parameters to membrane coefficients.
