# Dynamic state transitions

For substep duration $h$, physical prior position $x^n$, velocity $v^n$, mass $m_i$, gravity $g$ and external force $f_i$, active vertices use

$$y_i=x_i^n+h v_i^n+h^2(g+f_i/m_i).$$

Prescribed vertices use the supplied target $p_i$ in place of $y_i$, without overwriting $x^n$. Per DAT §3.7 their remaining displacement $p_i-x_i$ is proposed again at each update and subject to the same bounds. A finite budget may end before the target is reached; the next substep starts from the accepted position and uses the newly supplied target. Prediction displacement is $y-x^n$; motion-covered DAT filters the prediction before publication. Each subsequent color uses its current accepted position as the collision reference and filters only its new increment. The inertial target and physical prior position remain fixed throughout that substep. After the last sweep $v^{n+1}=(x^{n+1}-x^n)/h$.

Material and per-color equations are unchanged from [per-color](per-color.md). Membrane coefficients are supplied directly in the existing surface-law units; isotropic tetrahedral coefficients may be built from $\mu=E/[2(1+\nu)]$, $\lambda=E\nu/[(1+\nu)(1-2\nu)]$. Reference matrices are inverse rest-edge matrices; tet rest volumes must be positive.

VT contact weights are $(1,-b_0,-b_1,-b_2)$ on vertex and triangle, with barycentric closest point $b$; EE weights are $(1-s,s,-(1-t),-t)$. Their unit normal points along the weighted separation. Plane contact has one weight 1 and inward unit normal $n$. Depth is $d=\rho-n\cdot\sum_j w_jx_j$, with plane offset included in $\rho$. Use $c_0=\max(\rho-n\cdot\sum_jw_jx_j^n,0)$ and the existing projected force/dual law. Slip uses physical prior positions and fixed plane velocity zero.

For an identity match with old/new normals $n_o,n$ satisfying $n_o\cdot n>0.5$, retain $l_n=\max(\lambda_o\cdot n_o,0)$, project the old tangential multiplier into the new tangent plane and clamp its norm to $\mu l_n$. On the first solve refresh of a substep, multiply the transferred multiplier by $\alpha\gamma$ and stiffness by $\gamma$, lower-bounded by $k_{start}$. Later sweep refreshes use factors 1. Unmatched/incompatible contacts start with zero multiplier and $k_{start}$. This follows the existing experimental contact history law.

Detection distinguishes motion-covered DAT candidates from force-bearing contacts. DAT includes every nonincident VT/EE pair with overlapping conservative motion bounds; force-contact exclusions do not remove DAT constraints. Strict current separation is a precondition; coincident/intersecting pairs cannot be silently assigned a safe factor. Under complete coverage and valid halfspace bounds, the filtered linear transition is nonintersecting; a floating-point implementation must establish these predicates conservatively.
