# Area-weighted shell contact

For fixed reference area $A_*$, let stored multiplier $\ell_e$ and penalty $k_e$ retain the existing AL units. Pressure and pressure penalty are $p_e=\ell_e/A_*$ and $\kappa_e=k_e/A_*$. The physical row force is $f_e=(A_e/A_*)\ell_e$. The same dimensionless weight multiplies its force Jacobian, damping and friction response. The friction coefficient is unchanged, so $\|f_t\|\le\mu f_n$ follows from the existing projected law.

A shell vertex owns lumped rest area $A_i=\sum_{T\ni i}A_T/3$. Let $b_{ei}=|w_{ei}|$ be its interpolation participation. Partition incident live rows by opposing connected surface and the sign of their reaction normal against a fixed incident face's current normal. Within group $G_i(e)$, define

$$A_e=\sum_{i\in e,\;i\;\mathrm{soft}} c_e A_i\frac{b_{ei}}{\sum_{g\in G_i(e)}b_{gi}},$$

where $c_e=1$ for soft-rigid and $1/2$ for soft-soft. Contributions with $b_{ei}=0$ vanish. Each group conserves its allocated vertex area (with the stated symmetric half factor), including subdivision into identical rows. Separate opposing surfaces/sides each have their own area budget. Plane rows use $A_e=A_i$. Pure rigid interactions retain their preceding discrete formulation.

Areas/groups are frozen during an outer linear solve. No derivative of this discrete partition is included. Warmstart and AL update continue in pressure-equivalent units, so a change of row area changes integrated force without reinterpreting the stored traction. Multiplying only the gradient, only the normal stiffness, or only new multipliers would be inconsistent. The DAT feasible set does not use these weights.

This is not a proof of continuum contact convergence: changing sampling can change the contacted vertex domain, local side groups and multiplier field. Persistent unloaded rows still share area. A crease or tangential contact can change the discrete side. Equal fixed iteration budgets need not yield equal nonlinear errors. These limitations require scenario evidence and must not be replaced by a claim of exact mesh independence.

## Saturated friction response

Let $z=\ell_t-k s_t$, $R=\mu f_n$ and $P=I-nn^T$. The force remains
$f=f_n n+\Pi_{\|t\|\le R}(z)$. Define $a=0$ if $R=0$, otherwise
$a=\min(1,R/\|z\|)$, with $a=1$ at $z=0$.
The frozen response is
$H=k a P+(k_n+k_d)nn^T$ on a loaded row, zero on an unloaded row.
Equivalently its stored coefficients are $\alpha=ka$ and
$\beta=k_n+k_d-\alpha$, so normal stiffness does not shrink with tangential
saturation. Area and episode multiply both force and matrix.
For the Huber potential $h_R(z)$ (quadratic inside the disk, linear in its
radius outside),
$h_R(z)=\min_{0<a\le1}[a\|z\|^2/2+R^2(1/a-1)/2]$.
Freezing its minimizing $a$ gives a tangent quadratic upper bound of the same
potential, not its exact saturated Hessian. The same frozen matrix is used in
$f-H\Delta x$ recovery.
