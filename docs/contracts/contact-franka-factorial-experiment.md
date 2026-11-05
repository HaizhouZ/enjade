# Coherent normal-stiffness transfer experiment

Experimental only. User authorized redoing the incorrect experiment2026-11-05.
This supersedes the old factorial76/77 adapter, whose assembled tangential force
was clipped against a different normal force. Archived outputs remain evidence
of that composite algorithm only. Current native already has linear recovery.

## Intervention
At each outer freeze candidate normal K from the existing FB coefficients and
local diagonal scale. Preserve native tangential stiffness kt. Evaluate normal
fn=max(0,lambda_n-K*gap), then clip tangent against mu*fn, and activate both
normal/tangent curvature from THAT fn. Keep native approximate AL Gram form,
using K normal and kt tangent. Multiply force and Gram by the same episode.
New/frame-start force seeds: compare zero versus physical history; normal
internal variable carries within the frame and feeds K, as before. No radial
friction, bulk inverse, extra solve, preconditioner change or feature deletion.

Publish candidate BSR/RHS. Native PCG/RF remains. Force recovery uses projection
of f-H J dx after line search. Preserve native geometric history and penalty
growth; publish the resulting force and corresponding episode afterwards.

## Line search
Candidate normal K and native kt stay frozen throughout that outer's search.
Keep native nine lengths, Armijo selection, bulk/material/ABD/joint terms.
Replace only contact work corrections with the piecewise analytic integral of
this SAME projected AL force law (normal K, tangent kt). Subtract the same
candidate linear/quadratic contact terms already in BSR/RHS. FP32 throughout.
Use branch roots for depth/activation/friction splits. Validate the integral
against independent offline FP64 quadrature, and native contact work for K=kt.
No source/AOT replacement or line-search disabling in Franka.

## Required execution and evidence
Use tests/contact/run_franka_factor.py as the single scenario entry.
Preflight: native/disabled bitwise neutrality and sparse/dense assembly oracle.
Sandwich: same original flat fixture,200frames,dt.01,5outer/PCG10,RF,DAT2,LSoff,
native,disabled,zero x2,history x2. Verify target everyframe and full geometry.
Then explicitly requested Franka transfer, no recipe tuning after sandwich:
immutable accepted model/motion/meta from build/production-acceptance/franka-combined,
1260frames,dt1/120,ABD,jointDAT,DAT8,LSon,5x10,RF,one substep,targetinitial.
Native,disabled,zero,history with identical GPU recorded controls. Fresh output,
source/input/actual AOT hashes, full trajectories, force/work consistency checks.
Completion is not physical acceptance. Franka failures must be reported as such.

## Control requirements
Franka zero/history cases require completed sibling preflight/native/disabled
controls from the same source and current AOT. The runner checks fingerprints
and bitwise control results before creating an enabled output directory.
No old result-folder code or original grid source is an executable dependency.
The retired audit adapter remains only in historical source snapshots.

## Status
The completed experiment failed Franka grasp acceptance. Retention of this
entry is for diagnosis, not production adoption or permission to skip sandwich
acceptance on future runs. See the handoff for the measured results.
