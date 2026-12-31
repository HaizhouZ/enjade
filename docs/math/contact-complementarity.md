# Contact geometry and force balance

A contact row couples two material points. For a vertex against a triangle
or a pair of edges, the signed interpolation weights $w_i$ are positive on
one side and negative on the other. Freeze the witnesses and unit normal
$n$ from the anchor. At the trial positions $x_i$ define

$$
x_{\rm rel}=\sum_i w_i x_i,\qquad
\xi=\sum_i |w_i| r_i,\qquad
g=n^\top x_{\rm rel}-\xi-r_0.
$$

Here $r_i$ is a collision half-thickness and $r_0$ is the force onset
radius outside the physical surfaces. Against a plane $n^\top x=b$,
replace $n^\top x_{\rm rel}$ by $n^\top x_i-b$ and use the plane radius.
A positive $g$ indicates separation beyond the force onset. The code stores
`depth` with the opposite sign. The search margin selects candidates.
[Geometric acceptance](dual-state-dat.md) protects the physical surfaces.

## State and compliance

Resolve the incoming force into the normal component $\lambda_n\ge0$ and
two tangent components $\lambda_t$. Slip $u_t$ is the tangential relative
displacement over the physical step, measured in length units. Transport
a retained force into the current frame before assembly. The transport in
`warmstart_force` requires a live match and $n_{\rm old}^\top n>0.5$.
Otherwise the incoming force starts at zero.

Let $J$ map a generalized increment to the three components of contact
motion. For each direction $j$, define

$$
s_j=\sum_{a:\,D_a>0}\frac{J_{ja}^2}{D_a},
\qquad D_a=B_{aa}.
$$

$B$ is the bulk tangent used for the compliance estimate. Combine all
contributions to a shared degree of freedom **before** squaring. This
matters when several contact corners belong to the same rigid body.
In metre units $s_j$ is measured in metres per newton. For weighted
shells use the [area conversion](contact-area.md).

## Equilibrium and the linear solve

For compliant width $w$ and $\rho=0.01s_n$, the normal law is

$$
0\le \lambda_n\ \perp\ g+\min(w,\rho\lambda_n)\ge0.
$$

On a loaded row $-g=\min(w,\rho\lambda_n)$. At zero width this reduces
to hard complementarity. Friction requires
$\|\lambda_t\|\le\mu\lambda_n$. During sliding the limiting force is
$-\mu\lambda_n u_t/\|u_t\|$.

The [frozen contact equations](fb-physical-force.md) produce an affine
response $F-KJd$. Each row adds $J^\top F$ to the right-hand side and
$J^\top KJ$ to the [trial system](runtime.md). The intercept may be
signed, and a row with zero intercept may still supply curvature.
After the trial step, clamp the recovered normal load at zero and project
the tangent force onto the selected Coulomb disk. This projection enforces
the disk bound for that load. Sliding direction and normal
complementarity also depend on convergence of the outer iterations.

## Closing motion and weighting

For a mesh row, let $u_n$ be the normal component of displacement from
the prior witness. If the normal intercept is positive and $u_n<0$,
the damping coefficient $\eta$ adds $-\eta u_n n$ to the force and
$\eta nn^\top$ to the response. The row's activation factor multiplies
both quantities. Area weighting applies to both as well.

**Implementation.** `core/geometry/response.py` defines the frame, compliance
and history transport. `interactions/contact/contact_area.py` evaluates the rows.
`interactions/contact/recovery.py` uses the same force and symmetric response for recovery.
