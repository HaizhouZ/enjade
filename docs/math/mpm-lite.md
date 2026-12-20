# Material points and cell-centered transfer

In MPM Lite, particles carry mass $m_p$, rest volume $V_p$, position
$x_p$, velocity $v_p$, deformation $F_p$ and velocity gradient $G_p$.
The grid evaluates bulk response at cell centers. Let $\Delta$ denote
grid spacing and $h$ the time step.

## Transfer to cell centers

For trilinear weights $w_{cp}$ on the eight neighboring centers, accumulate
mass, volume, affine momentum and volume-weighted Kirchhoff stress.

$$
\begin{aligned}
m_c&=\sum_p w_{cp}m_p,& V_c&=\sum_p w_{cp}V_p,\\
p_c&=\sum_p w_{cp}m_p[v_p+G_p(x_c-x_p)],\\
V_c\tau_c&=\sum_p w_{cp}V_p\tau_p.
\end{aligned}
$$

The transfer also accumulates $m_pG_p$ with the same weights.
Each center contributes to its eight corner nodes. The center value
of each trilinear basis function is $1/8$. Its gradient has components
$g_{ij}=(2b_{ij}-1)/(4\Delta)$ for corner bits $b_{ij}\in\{0,1\}$.

## Reconstruct an elastic stretch

For $J=\det F>0$, the compressible Neo-Hookean model has

$$
\begin{aligned}
\psi(F)&=\tfrac\mu2(\|F\|_F^2-3)-\mu\log J+
\tfrac\lambda2(\log J)^2,\\
\tau(F)&=\mu(FF^\top-I)+\lambda\log J\,I.
\end{aligned}
$$

Given $\tau_c=U\operatorname{diag}(t_i)U^\top$, seek a symmetric positive
stretch $S$ giving the same stress. With $\mu,\lambda>0$, solve for
$z=\lambda\log\det S$ using

$$
b_i=(t_i+\mu-z)/\mu,\qquad
\sum_i\log b_i-2z/\lambda=0.
$$

On $z<\min_i(t_i+\mu)$ the left side decreases from positive infinity
to negative infinity. Its unique root gives
$S=U\operatorname{diag}(\sqrt{b_i})U^\top$. For $\lambda=0$, use
$b_i=1+t_i/\mu$ directly with positive $b_i$. The
[liquid model](mpm-liquid.md) has its own scalar reconstruction.

## Transfer back

After the [coupled grid solve](mpm-fem-contact.md), form
$v_c=\sum_i v_i/8$ and $G_c=\sum_i v_i g_i^\top$. Interpolate both
to the particle centers. Update $F_p^+=(I+hG_p^+)F_p$.
With ordinary transfer $x_p^+=x_p+h v_p^+$. Particle-sampled contact
takes the accepted sample position and its finite-difference velocity
instead. The deformation update still uses the center gradient.
[Sand](mpm-sand.md) then relaxes the elastic state.

**Implementation.** See `model/mpm_lite.py` for transfer kernels and
`model/mpm_step.py` for the order of `transfer_in` and `transfer_out`.
Background: [MPM Lite, equations 1–17](https://arxiv.org/html/2602.07853v1).
