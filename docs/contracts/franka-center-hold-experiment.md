# First grasp at cloth center, lift and hold

User-requested application test, not a change to the production contact solver.
Use the frozen Franka model and initial state with native FB/no decay, physical
half-thickness0.1mm, full VT/EE, dt1/120 and5×10. Preserve joint gains and live
gravity feedforward. The default recorded/second-fold modes remain unchanged.

Select the nine rest vertices nearest the geometric cloth center. Observe their
accepted positions; use the existing approach, descent, closing speeds and actual
aperture/pad-entry predicates starting at frame0. Center the hand on their actual
mean. For the initially flat sheet, include the geometric finger tip in the entry
region plus the existing contact radius (tip_margin=0,
entry_contact_margin=model.contact.radius): the second-fold3mm interior margin would prevent even
attempting closure on a flat sheet at the ground. Keep the physical tip and
ground clearance unchanged; do not attach, reposition or alter physical state. Once grip entry is
observed, lift the hand vertically0.30m with a2s cubic smoothstep trajectory.
Then hold the same target and closed-finger command for3s and end without release.
No pad coverage or cloth tracking pause once lifting begins. Coverage is a
measurement, not proof of all contact lost. Hold duration is not a success gate.
The existing Cartesian integral tracking correction applies during lift/hold;
timeouts and unreachable IK still report failure.

Report accepted hand and cloth heights, fixed material-point motion relative to
the hand, minimum cloth-ground clearance, final contact observations where
available, and the video. Sequence completion alone is not grasp acceptance.

Expose this only as --center-hold on run_franka_gpu.py. Optional --motion-only
changes saved fields only: preserve q, poses, commands, line search and dt; omit
per-outer trial/anchor arrays from the file. Sampling and solver steps remain
unchanged. Record the storage selection. Verify motion-only vs full recordings
on identical native controls and check the center-mode transition logic.
