# Dynamic state transitions

For substep duration $h$, physical prior position $x^n$, velocity $v^n$, mass $m_i$, gravity $g$ and external force $f_i$, active vertices use

$$y_i=x_i^n+h v_i^n+h^2(g+f_i/m_i).$$

Prescribed vertices use the supplied target $p_i$ in place of $y_i$. Prediction displacement is $y-r$ relative to the collision reference $r=x^n$; original planar DAT produces the initial iterate. Each collision refresh sets $r=x$ and accumulated displacement to zero. The inertial target and physical prior position remain fixed throughout that substep. After the last sweep $v^{n+1}=(x^{n+1}-x^n)/h$.

Material and per-color equations are unchanged from [per-color](per-color.md). Membrane coefficients are supplied directly in the existing surface-law units; isotropic tetrahedral coefficients may be built from $\mu=E/[2(1+\nu)]$, $\lambda=E\nu/[(1+\nu)(1-2\nu)]$. Reference matrices are inverse rest-edge matrices; tet rest volumes must be positive.

VT contact weights are $(1,-b_0,-b_1,-b_2)$ on vertex and triangle, with barycentric closest point $b$; EE weights are $(1-s,s,-(1-t),-t)$. Their unit normal points along the weighted separation. Plane contact has one weight 1 and inward unit normal $n$. Depth is $d=\rho-n\cdot\sum_j w_jx_j$, with plane offset included in $\rho$. Use $c_0=\max(\rho-n\cdot\sum_jw_jx_j^n,0)$ and the existing projected force/dual law. Slip uses physical prior positions and fixed plane velocity zero.

For an identity match with old/new normals $n_o,n$ satisfying $n_o\cdot n>0.5$, retain $l_n=\max(\lambda_o\cdot n_o,0)$, project the old tangential multiplier into the new tangent plane and clamp its norm to $\mu l_n$. On the first solve refresh of a substep, multiply the transferred multiplier by $\alpha\gamma$ and stiffness by $\gamma$, lower-bounded by $k_{start}$. Later sweep refreshes use factors 1. Unmatched/incompatible contacts start with zero multiplier and $k_{start}$. This follows the existing experimental contact history law.

Detection distinguishes broad geometric DAT candidates from force-bearing contacts. Nonincident surface pairs whose bounds overlap are considered; nonzero closest separation defines the normal. An optional rest-distance exclusion is an explicit collision parameter. Exact coincident contacts have no unique separation normal; do not invent a material force direction. Planar DAT is retained and is not a continuous collision guarantee.
