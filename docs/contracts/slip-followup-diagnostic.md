# Slip follow-up — read-only diagnosis

Replay110 normal-outer1 and both-outer1, retaining the original common120
checkpoint and original interventions, controller,5x10,targetinitial,VT/EE,AOT.
No algorithm change. Extend existing queued physical finger-row observations
to90–260 inclusive, covering closure and first lift; export after simulation.
Require full q/poses/commands and acceptedalpha exact source110. Stop report
interpretation on mismatch. Save actual forces, frozen normals, identities,
weights and positions; distinguish recovered pre-DAT force from accepted motion.

Analyze whether friction exists after slip onset, whether it opposes the actual
relative tangential motion, whether loaded contact persists and whether the
same cloth patch remains with the fingers. Rowwise work uses committed frame
displacement and the frozen contact interpolation; report positive work without
claiming it proves a wrong friction law. Static friction is a motion condition,
not force being inside the Coulomb disk. Do not infer dynamic causality from
force totals alone. Compare the two paths after121 when the law is identical.
Keep incomplete root-cause claims open; no adoption or corrective intervention.

User correction: focus before closure completes, on whether inward friction
moves cloth into a wrinkle. Extend read-only capture with final-outer plane
state/active buffers110–160. Compare inward finger friction, actual cloth/finger
motion, accumulated material compression and wrinkle height/location. Ground
friction is measured, not presumed the cause. Record loss of an existing fold
separately from never forming one. No additional intervention.

Continue the user's preclosure trace by reusing the existing queued frame121
motion snapshots and copying the existing line-search work buffers after each
outer. Require the two full replays to match123, including accepted alpha and
all cloth outer positions. Explain first differences in accepted motion and
step selection; do not equate frozen-model work with true physical accuracy.
No new intervention, matrix solve, contact change or iteration-budget change.

For the requested merit/update consistency check, also copy the existing plane
state/compliance/depth and recovered force during frame121. Independently
evaluate the selected minmap force law and its normal/tangent work along the
recorded direction; compare quadrature accuracy and frozen recovery at the
recorded selected step. Report deliberate nonlinear-vs-linear approximation
differences separately from implementation errors. No correction is authorized
by this diagnostic alone.
