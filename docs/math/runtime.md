# One implicit time step

Follow a free vertex through a step of duration $h$. Its position and velocity
at entry are $x_i^n,v_i^n$. For mass $m_i>0$, gravity $g$ and external force
$f_i^{\rm ext}$ the inertial target is

$$
y_i=x_i^n+h v_i^n+h^2(g+f_i^{\rm ext}/m_i).
$$

The inertial contribution at trial position $x_i$ has force
$m_i(y_i-x_i)/h^2$ and tangent $m_i I/h^2$. A prescribed vertex follows
its target and has no free increment. The physical prior and inertial target
stay fixed through the outer iterations.

## From geometry to a direction

The anchor starts at $x^n$. Hybrid displacement truncation (DAT) and global
continuous collision detection (CCD) search the predicted motion before the
first solve. Local DAT can already advance the anchor during prediction.

At each outer iteration, contact detection supplies witnesses and a frame at
the anchor. The solver evaluates the contact gap and slip at the trial.
Write $b$ for the noncontact force imbalance and $B$ for its positive
tangent approximation, so the predicted imbalance after motion $d$ is
$b-Bd$. Include inertia, material and joint terms in this pair.
For each contact $c$, the map $J_c$ takes a generalized displacement to
relative contact motion. The [contact model](contact-complementarity.md)
returns an intercept $F_c$ and a frozen response $K_c$.

$$
\begin{aligned}
0 &\simeq b-Bd+\sum_c J_c^\top(F_c-K_cJ_c d),\\
H &= B+\sum_c J_c^\top K_cJ_c,\\
f &= b+\sum_c J_c^\top F_c,\qquad Hd=f.
\end{aligned}
$$

The [linear solve](residual-forwarding-experiment.md) approximates $d$ on
the free coordinates. Its residual $f-Hd$ refers to this assembly. The next
iteration reevaluates forces after updating the trial and contact history.

## From a direction to a committed frame

1. Choose the trial increment $u=\alpha d$. Without line search $\alpha=1$.
2. Recover contact forces from $F_c-K_cJ_cu$ and project them onto the
   admissible normal and friction sets. Advance the trial and update the
   [joint multipliers](robot-articulation.md).
3. Apply [geometric acceptance](dual-state-dat.md) to motion from the
   anchor toward the updated trial. The anchor may move only partway.
   The standard solver keeps the trial for the next iteration.
4. After the terminal update, commit the anchor. A free vertex reports
   $v_i^{n+1}=(x_i^{n+1}-x_i^n)/h$.

The trial step length and the geometric acceptance fractions have different
jobs. Force recovery uses $u$ before geometric truncation. A contact can
therefore limit the committed displacement even after a full trial step.

## Optional line search

For a frozen system, the quadratic change along $d$ is

$$
\Delta Q(\alpha)=-\alpha f^\top d
 +\tfrac12\alpha^2 d^\top H d.
$$

The search corrects this estimate for the terms it reevaluates along
the direction. For mesh contact, `linesearch_method="endpoint"` uses the
endpoint force. The `"integral"` option estimates contact work using
quadrature. The dedicated rigid search uses quadrature.

For the local search, the nine candidates are $2^{-j}$ with $j=0,\ldots,8$.
Endpoint search takes the largest passing candidate. Integral search
takes the passing candidate with the lowest estimated work. Both return
zero when no candidate passes.

For the endpoint test, let $f_c(\alpha)$ denote the force recomputed at
the candidate with frozen witnesses, history and compliance. Remove
the quadratic contact contribution from $\Delta Q$ and substitute
$-\alpha f_c(\alpha)^\top J_c d$ for that row. Integral search uses
$-\int_0^\alpha f_c(t)^\top J_c d\,dt$ with a numerical error estimate.

The work test requires a finite negative starting slope $s$, estimated change $W$ and error
estimate $\epsilon\ge0$ satisfying

$$
W+\epsilon\le 10^{-4}\alpha s,\qquad
\epsilon\le 0.01\max(-W,10^{-14}).
$$

This test evaluates a proposed step. It does not supply a global potential
for the friction law.

**Implementation.** `solver/vertex_kernels.py` computes the prediction.
`execution/dual_state_step.py` orchestrates `_prepare_frame`,
`finish_outer` and `commit_frame`. See `solver/dual_state_local_pcg.py`
for the vertex transitions, `solver/linesearch/soft_linesearch.py` for `accepts_work`,
and `execution/scheduler/outer.py` for the terminal solve.
