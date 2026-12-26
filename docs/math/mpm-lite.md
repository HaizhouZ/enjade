# Material points and cell-centered transfer

In MPM Lite, particles carry mass $m_p$, rest volume $V_p$, position
$x_p$, velocity $v_p$, deformation $F_p$ and velocity gradient $G_p$.
The grid evaluates bulk response at cell centers. Let $\Delta$ denote
grid spacing and $h$ the time step.

## Transfer to cell centers

For trilinear weights $w_{cp}$ on the eight neighboring centers, accumulate
mass, volume and affine momentum. The three elastic moments are defined below.

$$
\begin{aligned}
m_c&=\sum_p w_{cp}m_p,& V_c&=\sum_p w_{cp}V_p,\\
p_c&=\sum_p w_{cp}m_p[v_p+\alpha G_p(x_c-x_p)].
\end{aligned}
$$

The transfer also accumulates $\alpha m_pG_p$ with the same weights.
All solids use $\alpha=1$.
Each center contributes to its eight corner nodes. The center value
of each trilinear basis function is $1/8$. Its gradient has components
$g_{ij}=(2b_{ij}-1)/(4\Delta)$ for corner bits $b_{ij}\in\{0,1\}$.

### Angular momentum at grid transfer

Let $r=\operatorname{frac}(x_p/\Delta-1/2)$ componentwise. The second
moment around the particle is diagonal. Trilinear center weights give
variance $\Delta^2 r_i(1-r_i)$ and equal corner weights add
$\Delta^2/4$. For $D_{ii}=\Delta^2(1/4+r_i(1-r_i))$ and $B=G_pD$,
the angular momentum deposited about the material center $c$ is

$$
\sum_p m_p [(x_p-c)\times v_p+
(B_{32}-B_{23},B_{13}-B_{31},B_{21}-B_{12})].
$$

This diagnostic describes unload before external impulses. Moving points
apart at a cut changes the grid phase even if $G_p$ stays fixed. The formula
does not imply conservation during contact, cutting or the return transfer.

### Opening a cut

An instantaneous displacement from $x$ to $y$ changes the second moment
from $D$ to $E$ in the transfer above. To keep the affine angular momentum
of each particle, require $G'E - E(G')^T=GD-DG^T$. Preserve the symmetric
part of $G$ by setting $G'=G+W$ for a skew matrix $W$. For $i\ne j$,

$$
W_{ij}=\frac{G_{ij}(D_{jj}-E_{jj})-G_{ji}(D_{ii}-E_{ii})}{E_{ii}+E_{jj}}.
$$

The diagonal entries of $E$ are at least $\Delta^2/4$. Each pair therefore
has a unique solution. The common factor $\Delta^2$ cancels. Compute the
new phase at the position rounded to storage precision. The operation
requires no exchange of spin between particles. It runs at the edit only
and does not update $F$ or perform a plastic return. A zero opening keeps
the stored gradient unchanged. The separate orbital correction and
limitations are given in the [transfer contract](../contracts/mpm-fem-contact.md#particle-opening-and-momentum).

The kinetic energy of the individual stencil contributions before nodal
averaging is $\tfrac12\sum_p m_p(\lVert v_p\rVert^2+
\operatorname{tr}(G_pD_pG_p^T))$. Preserving angular momentum and strain
rate does not constrain this energy or the later exchange of momentum
between orbital and affine components.

## Stable Neo-Hookean solids

For solids the energy uses $K=\lambda+\mu$ and $J=\det F$.

$$
\psi(F)=\tfrac{\mu}{2}(\|F\|^2_F-3)
 +\tfrac K2(J-1)^2-\mu(J-1).
$$

With $F_p$ fixed during the grid solve, the incremental map $L$ acts on
the left. To evaluate $\sum_p w_{cp}V_p\psi(LF_p)$ exactly, accumulate
$B=\sum_p w_{cp}V_p F_p F_p^\top$, $s_1=\sum_p w_{cp}V_p J_p^e$
and $s_2=\sum_p w_{cp}V_p (J_p^e)^2$, where $J_p^e=\det F_p$ denotes
the elastic determinant. These moments already contain volume.
With $C=\operatorname{cof}(L)$ the stress and PSD approximation are

$$
P=\mu L B+[K s_2\det L-(K+\mu)s_1]C,\qquad
H[D]=\mu D B+K s_2(C:D)C .
$$

The tangent drops the pressure times the derivative of the cofactor.
It is a Gauss–Newton approximation. The matrix-free operator stores two $3\times3$ factors per active
slot. Neither formula takes a logarithm or inverse of the trial map.

An inverted trial cell can move through zero volume. A reflected
particle history would otherwise keep its sign under small multiplicative
updates. At entry and after transfer, repair elastic determinants at or
below $10^{-8}$ in a proper singular frame. Hold the two largest stretches
fixed. For their product $A$, the minimizing third signed stretch is
$(K+\mu)A/(\mu+K A^2)$. At near-rank-one collapse restore the second
axis to unit stretch when $A<10^{-4}$. With no resolved direction
(largest stretch below $10^{-4}$), restart from identity. Those degenerate
cases have no unique rotation. A repair changes elastic history only and
suppresses plastic flow for that step. This local numerical repair cannot
untangle a self-intersecting collision surface.

## Transfer back

After the [coupled grid solve](mpm-fem-contact.md), form
$v_c=\sum_i v_i/8$ and $G_c=\sum_i v_i g_i^\top$. Interpolate both
to the particle centers. Update $F_p^+=(I+hG_p^+)F_p$.
For stable elastic solids with an explicit surface, trilinearly interpolate
the accepted eight nodal velocities at the old particle position for
advection. This avoids an additional center average near contact. The
center gradient still updates the affine and deformation histories.
Particle-sampled contact
takes the accepted sample position and its finite-difference velocity
instead. The deformation update still uses the center gradient.
[Sand](mpm-sand.md) then relaxes the elastic state.

**Implementation.** See `solver/mpm_transfer.py` for transfer kernels and
`model/mpm_step.py` for the order of `transfer_in` and `transfer_out`.
Background: [MPM Lite, equations 1–17](https://arxiv.org/html/2602.07853v1).
