# Dual state with retained local PCG

Models with explicit rigid bodies additionally use the authorized [rigid-body lifecycle](multi-rigid-body-proposal.md). Prediction, trial update, DAT acceptance and commit invoke that component for poses alongside soft positions. Geometry proxies are not fixed particle targets or independently accepted vertices. The clauses below describe the unchanged soft-only specialization; the rigid extension does not introduce another outer loop.

Explicitly installed path authorized 2026-10-02. Default VBD and local-only PCG remain unchanged. This document owns the new state lifecycle; the existing local-only PCG interface is used on trial with its kernels/layout unchanged. No coarse space, persistent trial, new tangent cache or world scheduler. RF remains off unless explicitly selected; the user-authorized RF extension follows [local RF](local-pcg-residual-forwarding.md) and resets history at physical-step entry.

1. At physical-step entry copy accepted position to anchor. Run existing prediction and material-prior preparation once from accepted state. Use [plane-aware initialization](plane-contact.md) for the soft starting iterate and publish the prediction as trial; keep physical old position/inertial target unchanged thereafter. This changes only initialization, never the PCG endpoint or accepted state directly.
2. Bind anchor as current position/reference with displacement trial-anchor. Run the retained dynamic-radius search and the [dual-state DAT acceptance](dual-state-dat-acceptance.md) once, then publish its FP32 fused-multiply-add endpoint to anchor. The first acceptance resets motion coverage; subsequent outer acceptances use retained incremental coverage. DAT's prescribed endpoint is trial, not a separate prescribed target. Every collision-eligible surface soft vertex must also satisfy each analytic plane's geometric half-space throughout this accepted segment. Intersect its mesh DAT fraction with the plane fractions before publishing anchor; this applies to prediction and every outer, including soft-only worlds. Use the existing DAT safety factor, without inflating the geometric plane by the AL contact radius or changing trial/AL. The plane limit may be fused into endpoint publication, with no additional search or launch. An initially infeasible anchor is not repaired by this truncation. Preserve existing surface nonintersection scope; this path does not add the old standalone tetrahedral inversion guard.
3. At each outer, refresh slot geometry at anchor from the retained DAT candidate queue, then publish native contact incidence; warmstart only on first outer. Search cache preparation is owned by anchor refresh and never by trial/dual publication. Bind trial to current position, Q32 and reference.
4. Call LocalPCG with the configured inner budget. When explicitly enabled, [area-weighted contact](contact-area.md) supplies consistently integrated contact forces and curvature at the current outer; its pressure-equivalent history remains owned by contact response. Accept its complete displacement into trial, with fixed/massless vertices taking prescribed targets. Evaluate original plane and self-contact AL update once at this trial endpoint using the anchor contact geometry. Do not change physical old position/inertia/material prior.
5. Advance anchor toward trial through one DAT acceptance. Trial is immutable during DAT. No spring between states and no DAT overwrite of trial.
6. After the outer budget or explicitly enabled absolute outer convergence, commit anchor and velocity (anchor-old_q)/dt without another dual update. Preserve trial contact histories for original next-step warmstart. Reset trial from prediction next step. Acceptance is a budgeted result, not a convergence claim.

Global status latches local PCG diagnostic failures before publication and existing DAT/nonfinite/overflow failures. A failed world cannot publish a new trial/anchor endpoint; runtime rejects the step. No fallback or solver switch. Single color, fixed topology/materials; install before stepping/capture. Explicitly reject material regrouping on installed path; reset/replacement requires reinstall.

Extra state is two FP32 position buffers per batch. State switches publish the arrays required by the next consumer. Q32 is a local
material-input view: trial_bind and commit publish its aligned four-component
row; DAT-only anchor_bind/anchor_accept and the intermediate trial_step need not
publish this view. Q/reference/displacement/factors retain their original
transition semantics. Rigid proxy publication retains its own ownership. No allocations or host scalar reads inside captured execution. Graph warmup/capture saves/restores state buffers. Existing prediction/dual completion kernels are instantiated with search updates disabled; force/dual laws are unchanged.

Validate state transition identities, unchanged histories in DAT, trial-only assembly, anchor-only contact refresh, warmstart once, one DAT per prediction/outer, fixed targets, distinct worlds, failure latch, eager/captured equivalence and live inputs. Run fresh and loaded grasp W1/W8 at specified budget. Timing exclusively Nsight; include all added state work. Preserve failure artifacts and distinguish short-run validation from full grasp quality.

This installed wrapper uses the native runtime. The standalone PCG runtime and its numerical helpers are removed. Source cleanup must preserve its local kernels, state transitions, budgets and parameters unchanged.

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

For the prepared strided cloth layout, trial_bind publication is fused into the
first material-state producer. This producer evaluates material inputs directly
from immutable Trial, never a Q32 row another block may still be publishing. Its
completion precedes the second producer and all contact/local consumers. No
inter-block barrier, duplicated reduction, or additional world specialization.

For multi-block dual completion, plane AL consumes its own trial row and then
publishes that row's anchor/reference and trial-anchor displacement in the same
launch. Mesh-contact AL subsequently consumes the immutable Trial buffer directly,
not the republished current Q. Rigid motion/curve publication remains after AL
and before DAT, preserving its global dependency. This removes the separate
vertex anchor_bind traversal for those outers; initial prediction binding and
small fused-world transitions retain their original path. No AL law is changed.
