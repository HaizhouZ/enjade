# Fixed low penalty and multiplier extrapolation (experimental)

Normal gap g is positive on separation. Physical contact force has unit N.
Let s>0 be the bulk-diagonal contact compliance (m/N), and k=(4/1.05)/s.
This value matches the FB normal tangent at g<0 and zero normal multiplier;
it does not match FB at other states. Native episode weight e and additional
normal separation-damping coefficient eta retain their meanings.

At an outer iteration freeze the contact normal n and the last two physical
force vectors f_j and f_(j-1). Predict only the normal multiplier:

    L = max(0, n dot [f_j + beta (f_j - f_(j-1))]).

Use beta=0 for nonconsecutive rows or the first outer of a frame. The history
factor either retains f_j or zeros the entire seed vector on nonconsecutive
rows, including frame start. In both cases beta does not span frame boundaries.
Tangent seeds remain those of the chosen history factor, without extrapolation.

With the existing effective gap g (including its unchanged offset branch),
assemble f_n=max(0,L-k*g). Its frozen derivative is k when active and zero
otherwise. L is held fixed during this solve: no beta factor multiplies k.
Existing episode weight and active separation damping are applied identically
to force and response. Denote the resulting vector force and response F,H.
Primal assembly uses J^T F and J^T H J; recovery uses

    f_(j+1) = project_cone(F - H J delta_x).

The same F,H are used in assembly and recovery. Extrapolation changes the RHS
and can change the active branch, but cannot raise the active normal derivative
above the base derivative at the same input and episode. It may still cause
force overshoot; there is no convergence or monotonicity claim for beta>0.
The tangent approximation and physical cone projection are inherited, not a
claim that this is the exact generalized Hessian of a coupled Coulomb problem.

## FB normal response cap and first-outer force initialization

Define p=dt² lambda_internal, a=s*p, r=hypot(g,a), phi=r-g-a,
w=1-g/r, c=s*(1-a/r). Use the existing zero-root branch. The existing normal
linearization has d=1.01*c+.01*w²*s, t=phi+d*p. Its eliminated normal force
and tangent, before episode weighting, are F=w*t/d and K=w²/d.

Set kmax=(4/1.05)/s. Replace d by d'=max(d,w²/kmax), and t by
 t'=t+(d'-d)*p. Consequently t'-d'*p=t-d*p: the nonlinear residual is unchanged.
The diagonal increment damps the dual increment, rather than changing the
residual or scaling force after recovery. Eliminating this SAME damped system
uses F'=w*t'/d', K'=w²/d'<=kmax. Recover force using F'-K'*J*delta_x, project,
and retain internal p_new=f_new/w as before (zero when w=0).

At the first outer, seed p=gamma*max(n dot previous physical force,0) for
 gamma in {0,.5,1}. At later outers use the existing carried internal multiplier.
The cap applies at every outer and is independent of gamma. Gamma=0 plus
uncapped d recovers the existing reference exactly. The capped gamma=0 case
is a separate baseline: low vibration is a hypothesis, not guaranteed.
This is a damped FB Newton step; it is not the undamped Newton step or an
exact solution to complementarity. There is no additional gap-based force gate.

A physical normal force L is represented by w(g,s,p)*p, not by p itself.
For L>0 the function p*(1-g/hypot(g,s*p)) is monotone for p>=0.
For g>=0 its solution lies in [L,L+g/s]; for g<0 in [L/2,L]. For L=0 choose p=0.
Thus bracketed scalar inversion gives a physically matched first-outer seed.
This changes the FB evaluation point; it does not force the assembled residual
or recovered force to remain equal to L. The capped D/RHS and subsequent
complementarity correction still apply. No convergence guarantee is inferred.

## Physical continuation and tangent initialization factors

With frozen current normal n and previous physical force f_old, the normal
continuation candidate sets L=max(n dot f_old,0) and recomputes p from w*p=L
at each consecutive outer. The existing policy instead carries p=f_old/w_old;
if w changes between outers, w_new*p need not equal f_old. Recomputing p is an
initialization of the damped FB system, not a guarantee of a better Newton step.
The same capped d',t' and F',K' then apply; the normal derivative cap is unchanged.

Independently, first-outer AL tangent predictor is
 T = gamma_t*(I-n*n^T)*f_old - k_t*(I-n*n^T)*slip, gamma_t in {0,1}.
The reference AL normal used for its tangent cone remains unchanged; gamma_t
only changes this tangent RHS before the existing clip. It does not scale k_t
or alter the subsequent FB normal replacement or final physical cone projection.
For all later outers retain the original tangent predictor. This factor changes
an initial multiplier, not positions, friction coefficient or the slip origin.

## Coherent assembled normal used by tangent predictor (isolated factor)

Let T0 be the unchanged unprojected AL tangent predictor, e the episode weight,
and F_n,K_n the capped FB normal force/response after episode weighting.
Define T=projection_to_disk(e*T0,mu*max(F_n,0)) and k_t'=e*k_t when F_n>0,
otherwise0. Assemble F=F_n*n+T and H=K_n*n*n^T+k_t'*(I-n*n^T), using the
orthonormal contact frame for reconstruction. Recover with the same F,H and
existing final physical cone projection. The normal derivative remains K_n;
no old AL-normal activity or curvature is added back. This retains the existing
frozen AL tangent approximation (including its saturated-branch approximation),
not a claim of the exact coupled Coulomb generalized derivative.

In the inherited composite baseline, if the reset AL seed is0 and g>0, its
normal predictor and tangent response are0 even if mapped FB normal force>0.
This is an algebraic difference, not proof of a trajectory failure mechanism.

## Exact tangent response for a fixed friction radius (experimental)

Let $P=I-nn^T$, $z=e(L_t-k_t s_t)$, $R=\mu\max(F_n,0)$, and
$T=\Pi_{B_R}(z)$. Freeze $R$, $n$, $e$ and the multiplier while differentiating
the local displacement. For $R>0$, the projection derivative is

$$D=\begin{cases}P,&\|z\|\le R,\\
\dfrac{R}{\|z\|}(P-uu^T),&\|z\|>R,\quad u=z/\|z\|.\end{cases}$$

At the boundary the inside derivative is a generalized-Jacobian choice. For
$R=0$ the map is constant and $D=0$. The tangent response is $H_t=e k_t D$,
so $0\preceq H_t\preceq e k_t P$. Force evaluation is unchanged. The convex
potential, for $e k_t>0$, is

$$\Psi(s_t)=\max_{\|f\|\le R}
\left[-f\cdot s_t-\frac{\|f-eL_t\|^2}{2e k_t}\right].$$

Its gradient is $-T$ and its generalized Hessian is $H_t$. Thus the local
frozen-radius model has a symmetric PSD response without adding a stiffness
parameter. Together with the existing PSD bulk approximation and normal
response this preserves the existing PCG matrix assumptions. This does not
prove convergence with ten inexact PCG iterations or global trajectory stability.

The same $F,H$ must assemble the primal system and recover its linear force.
Final projection remains unchanged for this single-factor experiment and may
alter that linear force after solving. Updating $R$ within the derivative would
also produce normal-to-tangent terms; they are intentionally lagged here. This
is an exact derivative of the frozen-radius law, not an exact coupled Coulomb
Newton method. At a converged outer state radius is refreshed consistently.
The projection representation is the standard Alart–Curnier construction; see
[GetFEM contact documentation](https://getfem.org/userdoc/model_contact_friction.html).

## Quadratic majorization of that same fixed-radius potential

Define $h_R(z)=\|z\|^2/2$ for $\|z\|\le R$, otherwise
$h_R(z)=R\|z\|-R^2/2$. Up to a constant independent of slip,
$\Psi(s_t)=h_R(eL_t-e k_t s_t)/(e k_t)$.
For $R>0$ an exact variational identity is

$$h_R(z)=\min_{0<w\le1}
\left[\frac{w}{2}\|z\|^2+\frac{R^2}{2}(w^{-1}-1)\right].$$

The minimizer is $w=\min(1,R/\|z\|)$, with $w=1$ at zero. Fixing this
weight at the current point gives a global quadratic upper bound touching
the potential with identical gradient. Its Hessian is $H_t=e k_t wP$.
This retains the radial curvature discarded by exact Newton on a sliding
branch, while reducing the overly conservative full $e k_t P$ curvature.
It is an auxiliary-variable quadratic solve for the same potential, not a
change in friction coefficient or force law. At $R=0$ the potential is constant
and set $H_t=0$. The same final recovery/projection limitations still apply.
