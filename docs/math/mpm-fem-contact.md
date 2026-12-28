# Grid elasticity and contact coupling

Each occupied cell contributes one hexahedral quadrature point.
Let $u_i$ denote nodal displacement and $g_i$ the center shape gradient.
Using the [Stable Neo-Hookean moments](mpm-lite.md), the grid objective
for elastic histories $F_p$ is

$$
\begin{aligned}
L_c &= I+\sum_i u_i g_i^\top,\\
E(u)&=\sum_i\frac{m_i}{2h^2}\|u_i-hv_i^*\|^2+
\sum_{c,p} w_{cp} V_p\psi(L_c F_p).
\end{aligned}
$$

$v_i^*$ includes the external acceleration. Independent finite element
and body coordinates join this system with their own inertia and forces.

## Eliminate dependent samples

For particle samples and skins with continuous embedding, order the fractional cell coordinates as
$a\ge b\ge c$ and use the corresponding axis permutation $i,j,k$.
From the low cell corner $o$ the four nodes and weights are

$$
(o,\ o+e_i,\ o+e_i+e_j,\ o+e_i+e_j+e_k),\qquad
B_s=(1-a,\ a-b,\ b-c,\ c).
$$

The weights sum to one and reproduce the sample's three coordinates.
Swapping tied axes changes only a zero-weight node. Neighboring cells
induce the same triangulation on the common face. This Freudenthal
interpolant is continuous and applies only to the sampling map.
Hold it fixed within each step and use $y_s^0+B_s u$ for motion.

Because $\sum_i B_{si} x_i=y_s^0$, distributing $f_s$ gives
$\sum_i x_i\times(B_{si} f_s)=y_s^0\times f_s$. This exact moment arm
is required for particle advection. Projecting the sample onto a grid
face would discard its normal offset in this identity.

For the default closed-skin embedding, choose the nearest
grid plane to each collision sample. Ties prefer the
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
blocks between grid and independent coordinates. A common fraction couples distant nodes and is disallowed for supported mixed mesh contacts.

## Local Hybrid DAT

In unit-coordinate Hybrid DAT for solid mesh scenes, assign one
$\alpha_i\in[0,1]$ per grid node. For each VT or EE endpoint inequality
substitute $\Delta y_s=\sum_i B_{si}\alpha_i\Delta u_i$. A node shared
by both endpoints has coefficient
$(B_{ri}-B_{li})n^\top\Delta u_i$ in the closing direction. An
independent FEM endpoint retains its own modes. Merge repeated
columns before summing positive coefficients to screen a row.
An embedded pair can involve eight distinct grid nodes.

A short chord may hide cancellation. For each coordinate, sum positive
and negative weighted displacements separately and expand the swept
search envelope to contain both extrema. Intermediate passes start
with zero fractions. For a row $c^\top\alpha\le b$, each closing
node receives the bound
$(b-\sum_{c_j<0}c_j\alpha_j^{old})/\sum_{c_j>0}c_j$.
Use the minimum over rows and one. For nonnegative gaps the iterates
increase monotonically and opening motion can only loosen the bound.
The terminal spatial LP uses the expanded columns. After either pass
recompute sample motion from accepted nodal motion. Samples never
receive an independent truncation.

**Implementation.** See `model/mpm_solver.py` for embedding, `solver/mpm_assembly.py`
for assembly, `solver/grid_product.py` for the matrix-free product and
`model/mpm_step.py` for coupling. Numerical
checks are in `tests/test_mpm_stable.py` and `tests/test_mpm_coupling.py`.
