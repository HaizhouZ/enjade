# Preconditioned conjugate gradients and residual forwarding

The [trial update](runtime.md) solves $Hd=f$ with a symmetric block sparse
matrix assembled at the current outer iteration. On the free subspace,
assume $H$ is positive definite. Then solving this system is equivalent
to minimizing $Q(d)=\tfrac12 d^\top Hd-f^\top d$.

## What crosses an outer iteration?

Suppose the previous linear solve produced $d_k$ with residual
$r_k=f_k-H_kd_k$ and the full step was applied. Then

$$
f_{k+1}=r_k+(f_{k+1}-f_k+H_kd_k).
$$

For an unchanged quadratic the parenthesis vanishes. Adding $r_k$ again
would double the remaining error. EnJade carries the **next search
direction** $e$ and evaluates it against the new matrix. The history
buffer is cleared at the beginning of each physical time step.

## Seed and projected recurrence

For $e\ne0$, compute $w=He$ and $\eta=e^\top w$. Minimization along
$e$ gives

$$
d_0=e\frac{e^\top f}{\eta},\qquad
r_0=f-Hd_0,\qquad e^\top r_0=0.
$$

The quadratic decreases by $(e^\top f)^2/(2\eta)$ from its value at zero.
Use the projector $P=I-ew^\top/\eta$. Since $e^\top HP=0$, a subsequent
step along $Pv$ keeps the residual orthogonal to $e$. With zero history,
take $d_0=0$ and $P=I$.

Let $z_i=M^{-1}r_i$, $\rho_i=r_i^\top z_i$ and $p_0=Pz_0$. For a
nonzero search direction, the recurrence in exact arithmetic is

$$
\begin{aligned}
\alpha_i &= \rho_i/(p_i^\top H p_i),\\
d_{i+1} &= d_i+\alpha_i p_i,\\
r_{i+1} &= r_i-\alpha_i H p_i,\\
\beta_i &= \rho_{i+1}/\rho_i,\\
p_{i+1} &= P(z_{i+1}+\beta_i p_i).
\end{aligned}
$$

The numerator uses $r_i^\top P z_i=r_i^\top z_i$. Eligible kernels also
remove roundoff drift by adding $e(e^\top r)/\eta$ to $d$ and updating
$r$ consistently. When $\rho>0$, the next solve receives $p/\sqrt{\rho}$.
The seed displacement is invariant to any nonzero rescaling of $e$.

## Preconditioner and budget

- The default block Jacobi preconditioner inverts a $3\times3$ block
  per free soft vertex and a $6\times6$ or $12\times12$ block per dynamic
  body, according to its coordinates.
- On supported meshes, `pcg_radius` from 1 to 3 selects neighborhoods for
  a sparse inverse factor $G$. Its application is $G^\top(Gr)$. The radius
  controls the search for entries, not the number of matrix applications.
  `pcg_neighbors` limits the off-diagonal blocks to 6 or 9. If the factor
  is disabled for a solve, the kernel uses the native block preconditioner.
- With `residual_forwarding=True` one slot in `inner` pays for the seed,
  even on the first outer iteration. A budget of 10 allows nine ordinary
  updates. With forwarding off, all ten updates are available. Material
  point worlds disable forwarding.

## Two stopping tests

The tolerance $\varepsilon_{\rm in}$ set by `inner_rtol` tests the linear residual after seeding and after updates.
The reference is the original right-hand side, so the comparison is
$\|r_i\|_2^2\le \varepsilon_{\rm in}^2\|f\|_2^2$. For systems with body
coordinates the kernel also masks $\rho$ at or below $2^{-40}$ times
the initial block-preconditioned product $f^\top M_{\rm block}^{-1}f$.

`outer_speed` tests the **raw direction** before line search and contact
recovery. For a soft increment $d_s$ and affine increments $(\Delta p,\Delta A)$,
the maximum over the world is

$$
v_*=\frac1h\max\left\{\|d_s\|_\infty,\,
 2\max_b\|\Delta p_b\|_\infty,\,
 2R\max_b\|\operatorname{vec}(\Delta A_b)\|_\infty\right\}.
$$

Here $R$ is the largest rest-point one-norm among the bodies. Omit absent
terms. With an eligible adaptive schedule and more than two outer iterations
available, a direction below the threshold triggers the terminal update.
The first outer iteration precedes this decision. The final direction
still goes through recovery and acceptance.

**Implementation.** See `solver/pcg/pcg.py` (`_pcg`, `apply_factor`),
`solver/preconditioner/multihop.py` (`unpack`, `factor`, `sort_reverse`),
`execution/scheduler/outer.py` and `execution/scheduler/control.py` (`decide`). `Simulation.execution_report()`
reports the recorded update counts when early exits are enabled.
