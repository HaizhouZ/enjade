# Physical-force FB block

Both normal and tangent unknowns are physical forces in N. Gap/displacement g
is in m, compliance s in m/N. No weighted solve multiplier or force/dt² state.
The normal gap $g_n$ is the current signed separation along the contact normal, measured from the collision surface including its thickness. At a trial displacement the normal residual uses the geometric gap at that trial.
The physical history is f=(fn,ft). The normal scale and tangent mean compliance
come from the existing bulk diagonal, not a new tuned coefficient.

Normal residual: phi=sqrt(gn²+(sn*fn)²)-gn-sn*fn.
At nonzero root radius r, w=1-gn/r and c=sn*(1-sn*fn/r).
The differential is dphi=-w*dgn-c*dfn. The origin uses w=0,c=sn,
retaining the prior inactive generalized-derivative choice.

For minmap use $\phi=-\min(g_n,s_nf_n)$, with $(w,c)=(1,0)$ when $g_n\le s_nf_n$ and $(0,s_n)$ otherwise. Both forms use the same regularizer and physical variables.

Keep the existing numerical regularizer evaluated in these physical variables:
dn=1.01*c+.01*w²*sn. The frozen equation is
w*Jn*dx+dn*dfn=phi. Therefore
Fn=fn+phi/dn, Kn=w/dn, fn_new=Fn-Kn*Jn*dx.
There is no outside multiplication by w. At gn=0,fn>0, phi=0, so dx=0
preserves fn exactly. At gn>0,fn=0, phi=w=0 and Fn=Kn=0.
This is a new physical-variable block, not an algebraic relabeling of the old
weighted block Kn=w²/dn. The old normal history inverse is not used.

For the radial tangential FB approximation, use R=mu*max(fn,0) by default,
where fn is the incoming load in the current contact frame. With assembly
freezing disabled, use the affine intercept Fn in its place. The radial approximation
requires a tangent evaluation point inside this disk. For R>0, use
ft_eval=ft when |ft|<=R, otherwise ft_eval=R*ft/|ft|. This is a local
evaluation copy; the persistent physical history ft is unchanged. The ft symbol
in the tangent equations below denotes ft_eval. At a projected boundary use
ell=R exactly, avoiding a negative b from roundoff. This repairs the previously
unguarded outside-disk input; it is not algebraically equivalent to that invalid
negative-denominator branch. Freeze this radius and scalar coefficient during one solve.
Force-work search recomputes Fn at each sampled position. The default radius
stays fixed across samples, as do history and compliance. Let a=|gt|, ell=|ft|,
sbar=(s1+s2)/2, b=sbar*(R-ell), h=sqrt(a²+b²)-b.
e=sbar*h/(a+sbar*R-sqrt(a²+b²)).
For minmap the same radial construction uses $P=\min(a,b)$, $h=a-P$, and $e=\bar{s}h/(\bar{s}\ell+P)$. For FB, $P=a+b-\sqrt{a^2+b^2}$. Both laws use the same frozen tangent equation and disk.
In the admissible cone b>=0 use h=a²/(sqrt(a²+b²)+b) and denominator
sbar*ell+a-h to avoid cancellation. For a=ell=0, R>0 the continuous limit is
e=0, not the old unit-dependent 1/dt fallback. A zero radius has
zero tangent force/curvature. Inputs are projected physical force histories.

The retained frozen tangent equation is
(gt+e*ft)+(diag(1.01*e+.01*st))*dft+Jt*dx=0.
Consequently Ft=ft-(gt+e*ft)/dtangent and Kt=1/dtangent componentwise.
The residual gt+e*ft encodes the radial FB magnitude and opposing direction;
it is not an elastic constitutive law. At static admissible gt=0, e=0 and
Ft=ft. At sliding gt=-a*ft/ell and ell=R, e=a/R, so Ft=ft too.
This retains the existing frozen radial approximation; it is not the exact
Jacobian of the complete coupled normal/friction residual. No new full-Jacobian
solver or copied normal derivative is introduced.

Combine bulk balance and the frozen force response F-K*J*dx to obtain
(B+J^T*K*J)dx = bulk_rhs+J^T*F, accounting for the adapter's existing subtraction
of native contact contributions. K is diagonal and nonnegative for admissible
inputs, so the original primal PCG remains applicable when B is SPD.
The existing episode factor multiplies the assembled F/K. Recover from these
same F/K and accepted dx. By default project the tangential force onto the
disk with radius mu*max(Fn-Kn*dx_n,0). Freezing recovery instead uses
mu*max(fn,0). Save the projected force directly. History transport/episode policy is otherwise unchanged.

## Finite compliant layer

For configured width $w$, signed gap $g$ from the outer contact surface and row normal compliance $c$, evaluate complementarity on $g+\min(w,\rho F_n)$ with $\rho=0.01c$. In loaded equilibrium the compression is $-g=\min(w,\rho F_n)$. Linearize about the transported force and solve the two affine branches at their common force $w/\rho$. The soft branch adds $a\rho$ to the regularized denominator, where $a$ is the normal gap derivative weight.
