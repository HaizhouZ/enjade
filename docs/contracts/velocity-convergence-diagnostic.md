# One-timestep velocity convergence — isolated diagnostic

User requests comparison of actual velocity accuracy, after114 showed a local
velocity impulse changes grasp. Restore exact shared120 state, apply the same121
robot command, then retain this complete pre-step input onGPU. Run original
normal-only pulse5x10 and require q/poses/acceptedalpha at121 match110. Replay
that same one-step control in the suite before interpreting any other cell.

Only diagnostic computation budget varies: outer5,20,80,320,640 with inner10 for
existing minmap, full-frame FB, normal-only first-outer softening, and both-only
first-outer softening. Additionally minmap andFB at80,320,640 with inner50 and200
check sensitivity to the linear solve. All runs reset the exact pre-step GPU
state and time; rebind current PCG runtime with declared inner count. Same target,
VT/EE, history, dt, model, command, line search andDAT; no trajectory thereafter.
No physical algorithm is adopted. Original5x10 controls remain unchanged.

Record accepted world positions after every outer and committed velocity after
121. All quantities export after each completed timestep; no new mid-outer host
observations. For every case verify complete starting-state arrays against the
common input, not just positions. Failures remain rows in the report. A failed
case must restore simulator status plus full state before the next independent
case; never continue its incomplete trajectory.

Use114's fixed13vertex patch and local contact normals/finger interpolation.
Compute velocity relative to the fingers and fixed-material point, physical
vertex/body endpoints, maximum/RMS differences across outer andinner refinements.
Require the final two refinements and independent-law candidates to agree before
using either as a reference. Publish absolute mm/s and equivalent displacement
perdt; a plateau in motion alone is not a full force/constraint convergence proof.
Without a common converged solution, explicitly leave physical accuracy ranking
unresolved; do not label the larger budget reference 'ground truth'.

## Physical endpoint verification (isolated read-only extension)
Replay the existing normal-pulse5x10, minmap5x10, FB5x10, FB320x200 and
FB640x200 cells. Preserve the original complete input and verify endpoints plus
accepted step lengths against117. Capture the last outer after preparation and
before solve, raw proposed direction, and final accepted state using queued
GPU copies only. Export after the timestep; no state intervention.
Evaluate normal complementarity, Coulomb capacity and maximum-dissipation
stick/slip residual using actual physical force histories and displacement.
Independently assemble cloth force balance from material force corners, inertia
target and physical mesh/plane forces. Report the preparation-to-endpoint change
so a pre-step residual is never mislabeled an endpoint residual. Cloth residual
alone can disprove full equilibrium but cannot validate rigid/joint equilibrium.
A zero accepted step is not convergence; inspect the existing line-search
objective and rejection conditions when physical residual persists. Keep the
original5x10 computation and physical model untouched.

If saved per-outer motion localizes a discontinuity, the same read-only endpoint
replay may capture outers40–49 of FB640x200, keeping the normal5x10 control and
full FB outer trajectory identical to117. This captures existing numerical path,
not a new intervention, budget or trajectory. Report actual pre/post motion,
contact identities/normals and recovered physical forces at the discontinuity.
