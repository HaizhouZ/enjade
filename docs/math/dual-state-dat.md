# Displacement truncation and the accepted motion

At a [trial update](runtime.md), let $r_i$ be the current anchor and
$d_i=x_i^{\rm trial}-r_i$ the remaining chord. A scalar displacement
truncation (DAT) update moves a soft vertex along

$$
x_i(t)=r_i+t\alpha_i d_i,\qquad 0\le t\le1,\qquad 0\le\alpha_i\le u_i\le1.
$$

The cap $u_i$ includes applicable plane restrictions. The next trial can
remain ahead of the new anchor.

## Separation constraints

Take a fixed unit separating normal $n$ at the anchor, oriented toward
the positive side. A vertex–triangle candidate has three cross-side
endpoint pairs and an edge–edge candidate has four. For each pair
$(a,b)$ with collision half-thicknesses $r_i^{\rm col}$, form

$$
\begin{aligned}
g &= n^\top(r_a-r_b)-r_a^{\rm col}-r_b^{\rm col},\\
c_a &= n^\top d_a,\qquad c_b=-n^\top d_b.
\end{aligned}
$$

The projected separation at time $t$ is
$g+t(c_a\alpha_a+c_b\alpha_b)$. Common motion cancels for equal
fractions. Nonnegative separation for all cross-side pairs extends
to the two convex primitives by interpolation, including linearly
interpolated thickness. A plane uses the gap $n^\top r_i-b-r_i^{\rm col}$.
The force onset radius in the [contact law](contact-complementarity.md)
is an additional distance outside these surfaces.

## Local passes

For a valid initial separation $g\ge0$, reserve a fraction $1-\gamma$
of the gap. Here $\gamma$ is `dat_gamma` (default 0.9), distinct from
the contact history parameter `gamma`. Write $p_i=\max(c_i,0)$ and $m_i=\max(-c_i,0)$.
Start with zero fractions. When $m_a+m_b>0$, each closing endpoint
receives the common upper bound

$$
U_{ab}^{k+1}=\min\left(1,
\frac{\gamma g+p_a\alpha_a^k+p_b\alpha_b^k}{m_a+m_b}\right).
$$

Each owner takes the minimum of its cap and all applicable bounds.
Opening motion increases the next budget. This map is monotone, so
iterating from zero gives $\alpha^{k+1}\ge\alpha^k$. Consequently,

$$
\begin{aligned}
m_a\alpha_a^{k+1}+m_b\alpha_b^{k+1}
&\le\gamma g+p_a\alpha_a^k+p_b\alpha_b^k\\
&\le\gamma g+p_a\alpha_a^{k+1}+p_b\alpha_b^{k+1}.
\end{aligned}
$$

Thus the projected gap along the segment is at least $(1-t\gamma)g$
after any pass, in exact arithmetic. Reducing an opening endpoint
independently afterwards can invalidate the bound. The implementation
rounds the closing sum up and the budget down and allows for publication
roundoff. The argument assumes valid normals, complete candidates and
nonnegative initial gaps.

For curved rigid paths, a remainder bound
$\|x(s)-r-sv\|\le\kappa s^2/2$ gives the conservative coefficient
$\pm n^\top v-\kappa/2$ because $s^2\le s$ on $[0,1]$.
The scalar rigid update shares its fraction across the body's proxies.

## Hybrid final step

Hybrid DAT uses local passes on intermediate updates and a coupled
linear program on the terminal update. For `cloth_final_lp="scalar"`,
write the accepted displacement as $u_i z_i d_i$ with $0\le z_i\le1$.
The solver maximizes retained motion

$$
\sum_i u_i\|d_i\|_1 z_i
$$

subject to the endpoint constraints. With `"component"`, each coordinate
has its own fraction. The scalar choice preserves each chord's direction.
A zero chord contributes zero objective and zero motion.

For an affine body with motion columns $D_j$, the program selects
$q=q_0+\sum_j D_j z_j$. The fraction variables differ from the
[twelve dynamical coordinates](affine-body-dynamics.md).
For a round primitive against a plane, put $u=A_0^\top n$,
$v_j=D_{A,j}^\top n$ and $L=\sum_j\|v_j\|$. For $\|u\|>0$,

$$
\left\|u+\sum_j z_j v_j\right\|
\le \|u\|+\sum_j z_j
\frac{u^\top v_j+L\|v_j\|/2}{\|u\|}.
$$

This follows by applying the tangent bound of the square root to the
squared norm and using $\|\sum z_j v_j\|^2\le L\sum z_j\|v_j\|$.
It gives a linear upper bound on the radius term of the support function.

**Implementation.** See `core/geometry/simplex/common.py` (`pair_fraction`),
`solver/hybrid_dat/dat_refine.py`, `solver/hybrid_dat/dat_joint.py` and
`solver/hybrid_dat/analytic.py` (`pack_spatial`). Tests include
`tests/test_dat_component_rows.py` and `tests/test_dat_retain.py`.
