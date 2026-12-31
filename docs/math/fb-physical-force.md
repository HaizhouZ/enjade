# Fischer–Burmeister and minimum-map response

This page derives the intercept and curvature of one
[contact row](contact-complementarity.md). In the notation below $g$ is
the signed gap from force onset, $\lambda$ is the incoming normal load,
$s>0$ is the normal compliance and $w$ is the effective compliant width.
The implementation returns zero normal response for zero compliance.

The scene width defaults to 0.1 mm and is capped separately at the
mesh and plane onset radii. On mixed deformable–rigid mesh rows, a
positive body width overrides the mesh width. The largest such width
among participating rigid corners wins. A zero body width leaves the
scene setting in effect.

## Normal residual

Evaluate the residual at $x=g+m$, $m=\min(w,\rho\lambda)$,
$\rho=0.01s$, and $y=s\lambda$. First hold $m$ fixed and define
$d\phi=-a\,dx-b\,d\lambda$.

For `normal_form="fb"`, let $r=\sqrt{x^2+y^2}$.

$$
\phi=r-x-y,\qquad a=1-x/r,\qquad b=s(1-y/r).
$$

At $r=0$ the kernel uses $(a,b)=(0,s)$. For `normal_form="minmap"`,

$$
\phi=-\min(x,y),\qquad
(a,b)=\begin{cases}(1,0)&x\le y,\\(0,s)&x>y.\end{cases}
$$

Both forms use the same regularized coefficient
$D=1.01b+0.01a^2s$. At zero width the frozen equation for a gap change
$\delta g=J_n d$ gives

$$
a\,\delta g+D\,\delta\lambda=\phi,\qquad
F_n=\lambda+\phi/D,\qquad K_n=a/D.
$$

The recovered normal candidate is $F_n-K_n\delta g$. For $w=0$, $g=0$
and $\lambda>0$, both laws give $F_n=\lambda$ and $K_n=100/s$.
For $g>0$ and $\lambda=0$ both give $F_n=K_n=0$.

## Finite compliant width

For $w>0$, keep the change in the bounded shift explicitly. At zero
displacement the new intercept solves the piecewise affine equation

$$
D(F_n-\lambda)+a[\min(w,\rho F_n)-m]=\phi.
$$

At the crossover $\lambda_*=w/\rho$ the residual left to resolve is
$L=\phi-D(\lambda_*-\lambda)-a(w-m)$. Select the branch **at assembly**.

$$
(D_*,\phi_*)=
\begin{cases}
(D+a\rho,\ \phi+a(m-\rho\lambda)) & L<0,\\
(D,\ \phi-a(w-m)) & L\ge0.
\end{cases}
$$

Then $F_n=\lambda+\phi_*/D_*$ and $K_n=a/D_*$. The slope stays fixed
during this solve. Both branches agree on the intercept at $L=0$. The
hard branch supplies the slope there. The numerical coefficient $D$
controls the update, while $w$ bounds the compression at equilibrium.

## Tangential response

Let $R=\mu\max(\lambda_{\rm disk},0)$. The default assembly uses the
incoming normal load. A zero radius gives zero tangent force and curvature.
Otherwise project a local copy $t$ of the incoming tangential history onto
the disk. Set

$$
a_t=\|u_t\|,\quad \ell=\|t\|,\quad
\bar s=(s_1+s_2)/2,\quad b_t=\bar s(R-\ell).
$$

For Fischer–Burmeister take $P=a_t+b_t-\sqrt{a_t^2+b_t^2}$.
For the minimum map take $P=\min(a_t,b_t)$. The optional sliding
predictor (`pdas`) can set $b_t=0$ for a predicted sliding row.
The frozen radial coefficient is

$$
e=\frac{\bar s(a_t-P)}{\bar s\ell+P}.
$$

For each tangent direction $j$, solve the frozen equation
$u_j+e t_j+(1.01e+0.01s_j)\delta t_j+J_jd=0$.

$$
K_j=\frac{1}{1.01e+0.01s_j},\qquad F_j=t_j-K_j(u_j+e t_j).
$$

At rest $e=0$, including the zero-over-zero case. During ideal sliding
$\ell=R$ and $u_t=-a_t t/R$, so $e=a_t/R$ and $F_t=t$.
The kernel uses rationalized expressions and evaluates the reciprocal
when $e$ would be large. Freezing $e$ and the radius gives a symmetric
response with nonnegative curvature in each axis. Derivatives of a
changing radius or sliding direction are omitted from this local model.

## Which load sets the friction limit?

`ContactSettings.freeze_friction_limit` selects the normal load separately
for assembly (including line search) and the final disk projection.

| Setting | Assembly | Recovery |
| --- | --- | --- |
| `"assembly"` (default) | Incoming | Recovered |
| `"neither"` | Predicted intercept | Recovered |
| `"recovery"` | Predicted intercept | Incoming |
| `"both"` | Incoming | Incoming |

The predicted intercept is reevaluated at a line-search sample. Recovery
uses the actual chosen trial increment. When the load decreases, a
projection based on the incoming load can exceed the disk for the new load.

**Implementation.** See `normal_complementarity`, `normal_response`,
`tangent_from_frame` and `project_recovered_force` in `core/geometry/response.py`.
The corresponding numerical checks are in `tests/test_contact_compliance.py`.
