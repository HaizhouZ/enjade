# Native contact offset continuity experiment

Isolated FP32 experiment for the 2026-11-03 contact-vibration investigation;
not a production default or accepted repair. Native VT/EE, identity, history,
geometry, DAT and the native solver remain the baseline.

The single intervention is the mesh normal force's effective depth: use
`depth - offset` on both sides of zero, instead of `depth` for negative depth
and `depth - offset` otherwise. The existing branch has a downward jump of
up to `k*offset` as penetration increases through zero. This experiment tests
that discontinuity, not a change in row sampling, area, penalty or budget.
The endpoint penalty increment is unchanged: negative depth already gives a
zero increment, while the positive-depth law is identical. Force recovery
uses the modified frozen force and its consistently active native curvature.

After native birth publication, before the ordinary support/assembly stages,
an eager diagnostic republishes the existing frozen inputs. Disabled, it copies
them unchanged and republishes numerical membership; its entire 200-frame
trajectory must match the separately run native trajectory bitwise before the
enabled arm runs. Enabled, only negative-depth, positive-offset, force-bearing
rows change. Recompute their projected normal force, tangential Coulomb clamp
and native episode-scaled curvature in FP32. All other response bytes stay
unchanged. No second assembly or extra linear solve is permitted. No history,
identity, support or DAT row is removed; zero-force numeric membership follows
the existing publication rule. Reject damping/analytic/area scenarios in this
first diagnostic because they are outside this adapter's verified scope.

Use the versioned curved-split fixture, 200 frames, 10ms, 5 outer x PCG10,
RF on, line search off, DAT2, one substep, 6D and the current native AOT.
Save complete trajectories, actual settings/initial states/AOT/source hashes,
per-outer row/state snapshots and intervention counts in a fresh directory.
Offline FP64 diagnostics may reconstruct Gram matrices and nodal loads, but
never write values into the FP32 simulation. Passing neutrality or lowering
motion is not physical acceptance. No Franka before all sandwich cases pass.
