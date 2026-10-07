# Franka carries a bag of sand
Authorized 2026-10-07: carry a plastic bag containing sand from the floor onto a shelf, then render the actual trajectory promptly.

Experimental demo, not a replacement for existing material/solver defaults:
1. Use dynamic Franka links with native joint PD and gravity feedforward. Only joint control inputs may be written while stepping. No bag pins, bag-neck attachment, soft vertex target motion, or kinematic moving-body targets. Grasp, load transfer and release must arise from finger/bag contact and friction.
2. Use an independent plastic-film FEM shell and MPM sand particles, coupled through the existing particle-contact/transpose interface and DAT.
3. MPMSand explicitly selects neo-Hookean elastic prediction followed by pressure-dependent frictional plastic relaxation. It is not liquid, and is not the Hencky implementation of Klar et al. Track plastic volume separately; preserve total volume through return mapping. No particle relocation.
4. Close fingers, lift clear of shelf, translate, lower, open fingers and withdraw. Floor/shelf have actual collision geometry. Publish accepted robot, FEM and particle states.
5. Validate constitutive yield, energy reduction, objectivity, volume bookkeeping and captured-state restoration; check final bag support and particle containment. Render saved states with translucent plastic film and granular display. Report accepted joint error, grip/load retention and final support. Disclose approximate granular continuum. A slip/failure must remain a failure; no prescribed attachment fallback.

## Densely filled bag
The user requires a tightly filled bag with recognizable sand, not a spill demonstration. Size the initial bag around the unchanged sand mass, with a narrow graspable neck and no large empty body cavity. Preserve dynamic contact grasp and the carry/place sequence. Render-only grain detail may improve readability but must be labelled as detail of a continuum, not independent simulated grains. Never resize particle positions or prescribe bag fit while stepping.

## Sealed ground-sack demo
Authorized2026-10-07: replace the requested presentation with a sealed construction-style sack resting on the floor. This separate demo has no robot, open neck, attachments or pins. Its closed FEM shell and MPM fill settle dynamically under gravity with native contact,20x5 budget. Use an opaque woven sack exterior rendered from accepted FEM vertices, with a stitched closed perimeter. Do not render the liquid-style unconstrained sand reconstruction. Surface grain decoration is not needed for an opaque closed sack. Preserve old captures. Report particle containment and material/cavity-volume diagnostics separately; absence of visible sand does not certify continuum containment.

## Two Frankas supporting the sealed sack
Authorized2026-10-07: two dynamic Frankas insert open fingers underneath opposing sides of the sealed ground sack, lift together, translate to the shelf and withdraw after placing it. Keep the closed sack and corrected exterior render. Only native joint drive targets/efforts may move the robots; bag and MPM positions remain solver-owned with no pins/attachments. Initial and planned insertion geometries must avoid prescribed penetration of the floor. Validate actual lift, placement after withdrawal, finite states, containment and joint residuals. A failed lift is a failed task, even if all particle centers remain inside.

For edge retention, a vertical jaw arrangement may place the lower finger under the bag and upper finger above its edge. Close through native finger drives before lifting, then open on the shelf before withdrawal. No bag/particle target or attachment is introduced.

Short plan-only requests retain the initial/insertion clearance checks at frames0,60,75. Plan through the required preflight horizon independently of the requested output length, and return only the requested frames. Reject negative frame counts explicitly.
