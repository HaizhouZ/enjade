# Native physical-force complementarity

Current FB and minmap normal and tangent definitions are owned by
[physical-force FB](fb-physical-force.md). Both unknowns are physical force; the
former weighted normal block and inverse are superseded.

For minmap use $\phi=-\min(g,s f_n)$, with $(w,c)=(1,0)$ when
$g\le s f_n$, and $(0,s)$ otherwise. Use the same physical-force increment
regularization $d=1.01c+0.01w^2s$ and elimination
$F=f_n+\phi/d$, $K=w/d$. Use the same min function for the radial slip and friction-cone slack.

Area-normalized storage represents physical force per frozen area factor $A$.
Use $A s_j$ for each directional compliance and multiply the resulting force
and curvature by $A$ once. This is a unit conversion; it introduces no hidden
force multiplier or inverse nonlinear mapping.
