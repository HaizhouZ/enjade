# Grasp closing regression diagnostic

Isolated diagnostic only. Not a production alternative or fallback.

Use the versioned high-stiffness grasp, identical material arrays, mass, topology,
motion, dt=1/120, 20 outer × 5 inner with RF. Run frames 0–105, before lifting.
Saved histories and source snapshots are evidence, not production authority.

1. Load the archived solver package explicitly. Record actual source hashes and
   reject mixed imports from another solver package.
2. Replay the pre-persistence and lifecycle-only snapshots. The latter must
   reproduce its archived trajectory exactly before attributing differences.
3. On an isolated copy of lifecycle-only source, allow separate diagnostics:
   - Remove retention beyond the ordinary physical margin; leave the changed
     geometry dispatch and history matching intact.
   - Restore candidate-based publication for all contacts: disable the old-live
     publication pass and allow existing identities in candidate publication.
     Preserve original active-gated response and solver stages.
   These are tests of individual implementation changes, not suggested defaults.
4. Compare same-input contact data by complete (kind,left,right) identity.
   Positions, normals, weights, histories and forces must be associated with
   the same stage. Queue ordering is not a physical difference.
5. Additional arithmetic source substitutions may isolate algebraically
   equivalent material/geometry evaluation, recording exact source diff.
   Do not change material energy, parameters, tolerances, or solver budgets.
6. Report both wave shape and a declared fixed material-region height history.
   Height is not an oscillation amplitude or physical correctness certificate.
   A short replay does not certify complete grasp success.

All source substitutions live under diagnostic results, never replace production
files. Keep the regression ticket open until its underlying issue is resolved and
verified. No timing claims without Nsight measurements.

Additional component diagnostics: on lifecycle-only source, suppress only damping
of out-of-margin retained pairs (normal/friction/AL unchanged), or suppress their
entire assembled force and tangent while retaining the original lifetime and AL
updates. The latter is an explicit diagnostic hook after response and before local
assembly; it is not a production design. Keep array shapes fixed for graph capture,
record the hook source hash, and do not benchmark this diagnostic implementation.

To isolate the earlier change, an archived pre-persistence replay may disable
only DAT's analytic-plane intersection while leaving the plane force/AL unchanged.
This deliberately restores the old incomplete feasibility check for diagnosis;
it must not be adopted as a fix or described as collision-safe.

Current moving-plane diagnostic may increase inner or outer budgets independently
from frame 0, preserving all physical inputs, motion, RF and acceptance. Compare
both trial and anchor geometry in the same fixed material region. These runs are
budget-sensitivity measurements, not a claimed exact reference or new defaults.

Read-only force decomposition may replay selected frames eagerly, zero one
material table for an assembly subtraction, and evaluate the actual PCG action
on its proposed displacement. Restore tables/workspaces before proceeding and
require bitwise frame-end trial/anchor equivalence. Independently reconstruct
plane and mesh forces with correct units and vertex ordering. Report explicit
b-Hd separately from the freshly assembled nonlinear force before AL changes.
A force-model mismatch is not by itself an implementation bug: the solver uses
an approximate positive tangent. Do not change the tangent or force law here.

For direct f6-to-current attribution, isolated copies of current source may undo
only the analytic-ground DAT limit (both cap preparation and endpoint clamp),
or restore the former mesh response semantics (no episode weighting, no
zero-force normal curvature, no retention outside the physical margin), or both.
Keep ground force/AL and all physical parameters unchanged. Use the same explicit
moving-plane experimental acceptance as the current reference. Disabling the
geometric ground limit is intentionally unsafe evidence collection, never a fix.
Record exact source substitutions, source hashes and fully isolated imports.
After these reversals, an isolated diagnostic may restore the archived pre-relative
DAT component as a whole and then separately restore the old algebraically
equivalent membrane area arithmetic. Record the component file list and hashes;
do not attribute an entire component replacement to an individual internal line.
These invalid/obsolete combinations remain diagnostic only, not candidates for
production or evidence of a collision-safe solution.
