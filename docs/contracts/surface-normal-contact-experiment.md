# Coplanar internal-feature normal experiment

Isolated diagnostic authorized by the active contact-discretization goal. Not a
production path, not a claim of CIPC, and not an accepted contact model.

1. Load the saved curved-split sandwich model. Run original native contact,
   identical native response republication, surface-normal replacement, and
   surface-normal replacement with fixed-order all-row area allocation. Repeat
   each full200-frame trajectory twice under actual-state provenance checks.
   Keep10ms,5outer,PCG10,RFon,LSoff,DAT2,one substep,6D and original materials.
2. Precompute connected coplanar rigid patches using the existing mesh utility.
   Only an interior vertex or internal edge belonging to one such patch is
   eligible. Preserve true creases, boundary features and all original rows.
3. After native refresh and warmstart, before numeric assembly, locate the soft
   witness from the native interpolation. Replace the response normal only when
   its projection lies inside an actual patch triangle and on the outside of
   the patch. Use the patch's outward normal with the native pair orientation.
   Evaluate projection/membership in FP32; a32eps barycentric allowance is a
   geometric roundoff allowance, not a physical contact activation threshold.
4. Retain IDs, coefficients, keys, current world-vector history, penalty and
   episode. Recompute the existing offset from the same old relative position
   with the new normal, alpha and unchanged contact radius. Re-evaluate force/H
   with the existing native contact law and rebuild the numeric active list.
   Original recovery and dual consume this same changed normal and offset.
   Native warmstart has already run; this is explicitly a post-warmstart
   geometry intervention, not a claim of an alternative exact history transport.
5. Optional area allocation is the existing all-row minimum nodal budget with
   canonical FP32 summation. Scale force/H together and retain original inverse
   unit conversion at recovery. No active-force-dependent sampling or row deletion.
6. Do not change collision detection, DAT, PCG, solver iterations, history
   lifetime or production sources/AOT. Original native is the baseline; the
   republication arm isolates the adapter's response/active-list publication.

Audit unchanged row supports and non-normal history fields bitwise; independently
check patch membership, normal unit length and complete active-list publication.
Report modified-row counts, whole trajectories and late relative-height motion.
A low motion statistic alone does not establish physical contact, no locking or
Franka coverage. If this fails, retain the evidence and do not promote it.
