# Dual state with PCG

Production runtime installs `DualStateSolve` directly. The unadopted CPU dense
`coupled_contact` candidate and its public option are removed. Solver installation
and world replacement validate supported contact/MPM/outer-gate combinations
before changing installed settings or worlds; rejection preserves existing state.
This preflight does not promise rollback after unrelated allocation/build failures.

Models with explicit rigid bodies additionally use the rigid-body lifecycle defined below and the [joint constraints](robot-articulation.md). Prediction, trial update, DAT acceptance and commit invoke that component for poses alongside soft positions. Geometry proxies are not fixed particle targets or independently accepted vertices. The clauses below describe the unchanged soft-only specialization; the rigid extension does not introduce another outer loop.

The existing installer uses the sole [PCG local solve](local-only-pcg.md), authorized2026-10-13. BSR+PCG is the default; independent FEM VBD was removed on 2026-10-14. This document owns the unchanged dual-state lifecycle. RF resets at physical-step entry; an explicit RF-off request changes only history use inside the same PCG.

1. At frame entry initialize anchor and material prior from the previously accepted state. Initialize soft and dynamic ABD trial from the inertial target. This is the sole initialization policy, with no selectable anchor or DAT-clipped initial guess. The existing 6D rigid pose initialization is unchanged. Fixed soft vertices and kinematic rigid bodies retain their prescribed target behavior. No plane-specific initial trial correction is applied.
2. Bind anchor as current position/reference with displacement trial-anchor. Run the retained dynamic-radius search and the [dual-state DAT acceptance](dual-state-dat-acceptance.md) once, then publish its FP32 fused-multiply-add endpoint to anchor. The first acceptance resets motion coverage; subsequent outer acceptances use retained incremental coverage. DAT's prescribed endpoint is trial, not a separate prescribed target. Every collision-eligible surface soft vertex must also satisfy each analytic plane's geometric half-space throughout this accepted segment. Intersect its mesh DAT fraction with the plane fractions before publishing anchor; this applies to prediction and every outer, including soft-only worlds. Use the existing DAT safety factor, without inflating the geometric plane by the AL contact radius or changing trial/AL. The plane limit may be fused into endpoint publication, with no additional search or launch. An initially infeasible anchor is not repaired by this truncation. Preserve existing surface nonintersection scope; this path does not add the old standalone tetrahedral inversion guard.
3. At each outer, refresh slot geometry at anchor from the retained DAT candidate queue, then publish native contact incidence; warmstart only on first outer. Search cache preparation is owned by anchor refresh and never by trial/dual publication. Bind trial to current position, Q32 and reference.
4. Call the local solve with the configured inner budget. When explicitly enabled, [area-weighted contact](contact-area.md) supplies consistently integrated contact forces and curvature at the current outer; its pressure-equivalent history remains owned by contact response. After any line search scales the direction, recover mesh/plane force from the SAME frozen response and relative-point Jacobian: `f-H*J*dx`. Project the recovered force to nonnegative normal and its Coulomb disk. Cache it before trial publication consumes the direction. Accept the displacement into trial, with fixed/massless vertices taking prescribed targets. Publish the recovered force into existing history; preserve native penalty-growth bookkeeping and lifetime rules. A zero force/curvature row stays zero during this writeback but is reevaluated at the next assembly. Do not change physical old position/inertia/material prior.
5. Advance anchor toward trial through one DAT acceptance. Trial is immutable during DAT. No spring between states and no DAT overwrite of trial.
6. After the outer budget or explicitly enabled absolute outer convergence, commit anchor and velocity (anchor-old_q)/dt without another dual update. Preserve trial contact histories for original next-step warmstart. At the next frame initialize trial according to step 1. Acceptance is a budgeted result, not a convergence claim.

Global status latches local PCG diagnostic failures before publication and existing DAT/nonfinite/overflow failures. A failed world cannot publish a new trial/anchor endpoint; runtime rejects the step. No fallback or solver switch. Fixed topology/materials; install before stepping/capture. Explicitly reject material regrouping on installed path; reset/replacement requires reinstall.

Extra state is two FP32 position buffers per batch. State switches publish the arrays required by the next consumer. Q32 is a local
material-input view: trial_bind and commit publish its aligned four-component
row; DAT-only anchor_bind/anchor_accept and the intermediate trial_step need not
publish this view. Q/reference/displacement/factors retain their original
transition semantics. Rigid proxy publication retains its own ownership. No allocations or host scalar reads inside captured execution. Graph warmup/capture saves/restores state buffers. Existing prediction/dual completion kernels are instantiated with search updates disabled; force/dual laws are unchanged.

Validate state transition identities, unchanged histories in DAT, trial-only assembly, anchor-only contact refresh, warmstart once, one DAT per prediction/outer, fixed targets, distinct worlds, failure latch, eager/captured equivalence and live inputs. Run fresh and loaded grasp W1/W8 at specified budget. Timing exclusively Nsight; include all added state work. Preserve failure artifacts and distinguish short-run validation from full grasp quality.

This installed owner uses the existing runtime. Native PCG execution is removed; state transitions, budgets and physical parameters are preserved.

## 帧内小步调度（2026-11-01）

用户要求去除同一输出帧内小步之间的帧初 DAT。输出帧第一个小步沿用步骤2；后续小步更新物理 prior、target、速度及必要的 anchor/trial 绑定，但不执行独立帧初 DAT 或重建候选。每个 outer 的接触更新、求解、乘子和 DAT 接受保留。单个小步的行为保持不变；多个 world 及图捕获遵循相同顺序。检查首次 outer 使用的接触候选及几何覆盖，不能仅凭帧末状态宣称连续碰撞安全。

## Absolute outer termination (2026-10-09)

When explicitly enabled, finish the first outer normally (including warmstart,
AL and DAT). Before subsequent solves, refresh current contact geometry and
assemble the current trial RHS, using the current AL state. Test the maximum
absolute free-DOF force in N and body torque in Nm, separately. Do not divide by
an initial norm, use a preconditioned norm, or consume the leftover inner-PCG
residual. Tolerances are runtime values independent of scene size/world count.

Also require trial-anchor positional agreement and the absolute AL projection
residual in metres: for contact, the change from applying the existing normal/
friction multiplier projection divided by its stiffness (and weighted by its
live episode); for joints, the current length-scaled constraint error. Analytic
planes use their own contact state and relaxation law. These extra conditions
prevent stopping at stationary force with unresolved constraints. Nonfinite
values and existing diagnostic/status errors never count as convergence.

All worlds in a packed batch must pass. Independent batches stop independently.
Converged batches skip the remaining solve, dual updates and DAT work and commit
the existing anchor, with the existing velocity/warmstart rules. The check reuses
ordinary assembly; it adds no second assembly at a tested state. The maximum
budget remains a cap, not a convergence guarantee. CUDA graphs use device
conditional looping, with no host residual reads, allocation or runtime build.
Fixed-budget execution stays unchanged when outer_atol is None. Measured
residuals and actual completed outer counts are exposed for validation.

For multi-block dual completion, plane AL consumes its own trial row and then
publishes that row's anchor/reference and trial-anchor displacement in the same
launch. Mesh-contact AL subsequently consumes the immutable Trial buffer directly,
not the republished current Q. Rigid motion/curve publication remains after AL
and before DAT, preserving its global dependency. This removes the separate
vertex anchor_bind traversal for those outers; initial prediction binding and
small fused-world transitions retain their original path. No AL law is changed.

### 输出帧内状态连续（2026-11-01）

用户要求同一输出帧仅首个小步执行双状态与PCG历史的帧初初始化；后续小步保留trial和PCG历史，anchor从上个小步已提交状态继续，同时重新计算本小步惯性target并更新本步必要的prior、速度和接触几何。关节和接触历史仅在首小步执行帧初衰减，后续小步仍执行必需的关节prior、接触几何及乘子更新；运动学目标仍须按原控制语义更新。每个小步执行其outer和DAT，单小步行为不变。

## Native AL force update
Native force update uses frozen linear recovery followed by
normal/Coulomb projection. It is unconditional for mesh and analytic-plane rows;
there is no selectable endpoint-force update. History publication reads only the
recovery output. The normal AL activation at the completed trial remains solely
a penalty-growth predicate; it must not recompute tangential force or replace
the recovered history. Warmstart, episode lifetime, DAT and initial state stay
unchanged.
