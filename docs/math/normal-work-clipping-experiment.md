# Endpoint normal-work restriction: experimental mathematics

This is an isolated research definition, not a production contact law.
Let $r_0,r_1$ be corresponding contact-point relative positions at physical
timestep start and candidate end. Let $n$ be the frozen row normal,
$u=n^T(r_1-r_0)$, and $\lambda\geq0$ the normal force recovered at the end.
The tested restriction is $W=\lambda u\leq0$. Force has units N,
displacement m and work J. With step $h$, impulse $P=h\lambda$ and average
relative velocity $U=(r_1-r_0)/h$, this equals $P n^T U$.
Outer iterates are alternative endpoints, not physical substeps.

## Shortening is not generally a nonzero feasible correction

For a frozen scalar recovery $\lambda(u)=\max(0,a-ku)$ with $a,k>0$,
take a separating candidate $0<u<a/k$. For every $0<\alpha\leq1$,

$$W(\alpha)=\alpha u(a-k\alpha u)>0.$$

Thus shortening this physical normal displacement only reaches nonpositive
work at $\alpha=0$. The other admissible branch is $u\geq a/k$, which requires
**increasing**, not shortening, the separating displacement. This proof concerns
physical start-to-end displacement, not a PCG correction measured from trial.

For $a=2$ N, $k=10^4$ N/m and $u=0.15$ mm:

| Step fraction | Endpoint force (N) | Work (microjoule) |
| --- | ---: | ---: |
| 1 | 0.5 | 75 |
| 0.5 | 1.25 | 93.75 |
| 0.1 | 1.85 | 27.75 |
| 0 | 2 | 0 |

Zero-force separation instead starts at 0.20 mm. This establishes a limitation
of DAT-like shortening with this exact force sample; it does not prove that
jointly solving force and motion, or a different discrete work law, is impossible.

## Endpoint normals and curved contact

Consider a particle on the exterior of a fixed circle, with endpoints
$q_0=(0,R)$ and $q_1=R(\sin\theta,\cos\theta)$ and outward endpoint normal
$n_1=q_1/R$. Both endpoints satisfy exact nonpenetration. Nevertheless,

$$n_1^T(q_1-q_0)=R(1-\cos\theta)>0\quad(0<|\theta|<\pi).$$

For positive support force, imposing the tested work restriction forbids this
nonzero tangential advance while keeping contact on the circle. Along the
actual circular path, normal force is orthogonal to the instantaneous tangent
and does zero continuous work. Endpoint-force times chord is not that integral.

This also occurs in an exact implicit-Euler contact solution. For gravity
$(0,-g)$, choose

$$\lambda=m\frac{g-R(1-\cos\theta)/h^2}{\cos\theta},\qquad
v_1=(q_1-q_0)/h,\qquad
v_0=v_1-h[(0,-g)+(\lambda/m)n_1].$$

Then the initial velocity is tangent, the momentum equation and position update
are exact, and $\lambda>0$ for the values below. This is a discrete solution,
**not a claim of continuous-energy conservation by implicit Euler**.

For $R=0.02$ m, $h=0.01$ s, $m=0.01$ kg, $g=9.81$ m/s²,
$\theta=0.05$ rad: $\lambda=0.095720146$ N,
$n_1^T(q_1-q_0)=24.994792$ micrometre and $W=2.392505$ microjoule.
These values are not used as tolerances. The incompatibility holds for every
nonzero angle, even in exact arithmetic. This is an applicability counterexample,
not evidence that curved contact caused the planar sandwich vibration.

## Projection metric and equilibrium

For a chosen halfspace with gradient $a$, metric $B\succ0$, and violation $u$,
$\delta=-B^{-1}a\,u/(a^TB^{-1}a)$ minimizes $\delta^TB\delta$ on its boundary.
For the frozen native system $Ad=b$, this changes residual by $-A\delta$.
Force recovery from the corrected displacement does not undo that change.

For a soft-only endpoint proposal with fixed rigid endpoints, let $g_i$ be the
row's material-weighted normal gradient on soft vertex $i$ and $M_i^{-1}$ its
physical inverse mass. A violated frozen halfspace of size $v>0$ has the
mass-metric correction

$$\delta q_i=-\frac{v M_i^{-1}g_i}{\sum_j g_j^T M_j^{-1}g_j}.$$

For a force-unloaded halfspace, replace the normal gradient by the gradient
of the affine force and use the positive force as $v$. The squared metric
distance is $v^2/\sum_j g_j^TM_j^{-1}g_j$, permitting comparison of the two
branches when neither holds. A retained positive force still requires the
non-opening branch. Zero denominators give no reachable correction on the
chosen movable variables. This preserves components orthogonal to the chosen
gradient for one row, unlike multiplying a complete vertex displacement by
one factor. Shared rows and geometric restrictions may remove that freedom;
independent projection passes are not a proof of joint feasibility or stability.

Physical inverse-mass weighting gives equal-and-opposite translational impulses
for an isolated pair. Scalar stiffness-diagonal weighting need not preserve
physical center-of-mass motion. For equal masses and diagonal stiffnesses
$(100,1)$, a unit relative correction is distributed as $(-1/101,100/101)$;
its sum is $99/101$, not zero. Full mechanical stiffness coupling must not be
inferred from a scalar diagonal approximation.

## Local factors and zero-budget dependencies

With recovered positive normal forces frozen, assign a factor
$0\leq\alpha_j\leq1$ to each soft vertex or rigid body. For linear paths the
work constraints reduce to $C\alpha\leq0$, where $C_{ij}$ is that owner's
contribution to contact $i$'s relative normal displacement from the physical
frame start. Zero-force rows impose no work restriction. Maximizing
$\sum_j s_j\alpha_j$, with $s_j$ the sum of proposed vertex displacement lengths
owned by $j$, preserves as much of that displacement score as possible. This is
a geometric feasibility objective, not momentum equilibrium or mechanical energy.

The two inequalities $\alpha_1\leq\alpha_2$ and
$\alpha_2\leq\alpha_1$ permit common movement $(1,1)$. A simultaneous
zero-start iteration $\alpha_1^{k+1}=\alpha_2^k$,
$\alpha_2^{k+1}=\alpha_1^k$ remains at $(0,0)$ forever. Thus a zero result from
that propagation is not evidence that the work constraints prohibit common motion.

For rigid rotation, let $R(\alpha)=\exp(\alpha[\omega]_\times)$,
$\theta=\|\omega\|$, and let $r$ be the row's weighted lever vector for that
body. For fixed row normal $n$, the difference between the rotation arc and its
endpoint chord in the row projection is bounded by

$$|n^T[R(\alpha)-((1-\alpha)I+\alpha R(1))]r|
\leq \tfrac12\|n\|\|r\|\theta^2\alpha(1-\alpha)
\leq \tfrac12\|n\|\|r\|\theta^2\alpha.$$

The first bound follows from the second-derivative bound for scalar linear
interpolation. Adding the final expression to each body's chord coefficient
gives a conservative linear work constraint for its actual rotation arc. Sum
weights and lever vectors per body before applying the bound; proxies do not
receive independent factors. This only bounds work for the specified frozen
rows. It does not imply collision freedom, completeness of those rows as
collision candidates, or safety of the swept motion.

## Local factor clipping is not a total-energy contraction (037)

Consider two equal point masses m linked by a one-dimensional spring of stiffness
k at rest. The unmodified candidate translates both points by d over step h.
A local factor correction changes their displacements from (d,d) to (0,d).
The retained positive contact force acts only on the first point, along d. Its
endpoint work after correction is zero. Nevertheless the spring extends by d:

    E_elastic(after) - E_elastic(before) = k d² / 2
    K(after) - K(before) = -m d² / (2h²)
    Delta(E_elastic+K) = (k - m/h²) d² / 2.

For m=0.001kg, k=100N/m, h=0.01s, d=0.001m, the correction adds50µJ elastic
energy while removing5µJ kinetic energy: net+45µJ. This is a counterexample to
energy contraction of the correction map, NOT a claim that either candidate is
a converged physical step or that the sandwich behaves like this toy exactly.
It leaves the prescribed contact force unchanged, as did the final-acceptance
experiment. It is not a no-go theorem for coupled constrained solves.

## Work bounds that include a frozen affine force response

For a fixed material correspondence and normal, write the relative endpoint
as $r(\alpha)$, its physical timestep origin as $r_0$, and the captured normal
response as $\lambda(r)=\max(0,f_0+c^T(r-r_*))$. The condition is the union

$$n^T(r(\alpha)-r_0)\leq0
\quad\text{or}\quad f_0+c^T(r(\alpha)-r_*)\leq0.$$

An additional retained-force work condition requires the first halfspace if
the retained force is positive. Otherwise, a conservative branch choice with
a feasible zero-motion origin is: use the second halfspace when
$f_0+c^T(r_0-r_*)\leq0$, and the first halfspace otherwise. For $c=0$ and
nonpositive constant force there is no work restriction. Normalize a nonzero
$c$ by its norm to express the second constraint in displacement units. The
rigid rotation remainder bound applies to this normalized direction as well.

This restricts both retained-force work and work under the affine response;
it does not establish force balance, optimal retained motion, or freedom from
locking. Choosing the branch containing zero motion can forbid a reachable
unloaded endpoint in another branch. Finite-precision feasibility still needs
an endpoint check. No interpretation of outer iterates as physical substeps
is used in this construction.

An alternative local propagation keeps both halfspaces. For one row
$\sum_j c_j\alpha_j\leq b$ at nonnegative current factors, split
$P=\sum_{c_j>0}c_j\alpha_j$ and $B=b-\sum_{c_j\leq0}c_j\alpha_j$.
If $P\leq B$, this halfspace already holds. If $0\leq B<P$, scaling only
positive-coefficient factors by $B/P$ reaches its boundary. If $B<0$, that
positive-coefficient shrink cannot reach the halfspace. For a disjunction,
leave the row unchanged if either branch holds; otherwise choose a reachable
branch with the smaller squared factor change. Simultaneous reductions from
other rows can invalidate a satisfied branch, so finite-pass union residuals
must be checked. This is not a global optimality or convergence-rate claim.

Saved128pass feedback states035/036 exhibit elastic-energy increases in80/200
corrections, maximum0.0984µJ. Native-form membrane and hinge potentials are
evaluated offline in037, with rest/rigid-motion invariance and analytic-gradient
checks. Endpoint force/chord work is not a total-energy certificate. The exact
role of these changes in subsequent vibration remains unproven.
