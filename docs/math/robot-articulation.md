# Joint constraints and drives

Each joint connects two frames. Write $p_p,p_c$ for their world origins,
$U_p,U_c$ for their world axes and $d=p_c-p_p$. A frame attached to a body
has origin $p+Ar$ and axes $AU_{\rm local}$. With rigid coordinates $A$
is a rotation. A fixed world endpoint has no solve columns.

## Relative coordinates

The parent-frame coordinates of the displacement and the child's first
axis are $u=U_p^{-1}d$ and $v=U_p^{-1}U_c e_x$. For rigid frames the inverse
equals the transpose. The [affine solver](affine-body-dynamics.md) uses the
inverse even when the frame is slightly strained. For $u$ its derivative is

$$
\delta u=U_p^{-1}(\delta d-\delta U_p\,u).
$$

The same identity applies to $v$ with $\delta d$ replaced by
$\delta U_c e_x$. With length scale $\ell$ and $D=U_c-U_p$, the active
residual rows are

| Joint | Equality residual $C$ | Driven coordinate |
| --- | --- | --- |
| Ball | $d$ | None |
| Revolute | $(d,\ell D e_z)$ | $\operatorname{atan2}(v_y,v_x)$ |
| Fixed | $(d,\ell\operatorname{vec}D)$ | None |
| Prismatic | $(u_x,u_y,\ell\operatorname{vec}D)$ | $u_z$ |

Unused entries in the twelve-row buffer are zero. The revolute angle
uses the nearest continuous branch relative to the previous physical
step. Its local differential is
$(v_x\,\delta v_y-v_y\,\delta v_x)/(v_x^2+v_y^2)$ away from singularity.
The branch convention assumes rotation of less than $\pi$ per step.

## Equality forces

With stiffness $k$, multiplier $\lambda$ and Jacobian $J=\partial C/\partial q$,
the augmented term is $\lambda^\top C+\tfrac12 k\|C\|^2$. It contributes

$$
b_{\rm joint}=-J^\top(\lambda+kC),\qquad
H_{\rm joint}=kJ^\top J.
$$

The parent–child block $kJ_p^\top J_c$ couples both bodies. At frame
entry multiply $\lambda$ by the warm-start factor. After a valid trial
update the code adds $kC(q_{\rm trial})$ to $\lambda$. The committed
coordinate and equality error are evaluated at the accepted pose.
They can differ from the trial values when DAT truncates the motion.

## Scalar drives

For scalar coordinate $s$, previous coordinate $s^n$, targets $s_*,v_*$,
gains $k_p,k_d$ and effort $\tau$, the drive term is

$$
E_{\rm drive}=\tfrac12 k_p(s-s_*)^2
+\frac{k_d}{2h}(s-s^n-hv_*)^2-\tau s.
$$

With $j=\partial s/\partial q$, the right-hand side gains
$j^\top[\tau-k_p(s-s_*)-k_d((s-s^n)/h-v_*)]$ and the tangent gains
$(k_p+k_d/h)j^\top j$. Effort denotes torque for revolute joints and
force for sliders. Setting both gains to zero gives direct effort control.

## Correction to the joint work

For a scalar constraint or drive, let $f_0$ denote the frozen reaction
and $k_*$ its tangent weight. At step length $\alpha$, write $u$ for
the actual change of its coordinate and $v=\alpha Jd$ for the linear
prediction. The integral-search correction to the quadratic model is

$$
(u-v)\left[-f_0+\tfrac12 k_*(u+v)\right].
$$

It vanishes for a coordinate linear in the body state. The endpoint
search instead uses the difference of directional derivatives at the
candidate. Both use $k_*=k_p+k_d/h$ for a drive.

**Implementation.** `interactions/joint/joint.py` defines `affine_joint_geometry` and
`_joint_state`. `core/layout/joints.py` contains host geometry and unit conversion.
`domains/rigid/affine.py` implements `joint_work_correction`.
The [trial update](runtime.md) and contact recovery share this outer loop.
