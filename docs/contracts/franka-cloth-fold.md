# Franka cloth fold demonstration

Authorized2026-10-06: run old-normal/new-tangent and show Franka folding; use the independent-finger cloth material with lower stiffness, retaining Franka fingers. This is an isolated demonstration, not adoption of a production membrane approximation.

1. Copy current source into the run's source directory; replace only the membrane normal block with the already verified old block mu I + max(s,0)/J cof(FᵀF). Keep corrected tangential block, forces and all other solver stages. Record source hashes.
2. Keep the native dynamic Franka, its existing collision geometry and joint drives, unpinned37cm square cloth,20outer×5PCG+RF,dt1/120. Material uses the saved successful independent-finger coefficients with membrane and bending rigidities halved; preserve areal density, Poisson ratio and material damping times through ShellMaterial. Contact settings remain those of Franka, including zero contact damping.
3. Keep initial approach/closure/preload. Drive the hand over a diagonal fold arc, lower onto the opposite corner, open fingers, withdraw and allow settling. IK generates joint references only. Physical poses and cloth positions come solely from the coupled solver.
4. Save references, actual controls, accepted trajectories, material provenance, stretch, joint error, corner transport and release motion. Render real-time full-arm/detail views. Completion requires a visible released fold, not merely successful hand IK or a lifted corner. Preserve failures; do not fake success with attachments or direct position writes.

Resolution study: expose `--grid` independently of the fixed material configuration. Save the selected grid in metadata; all physical dimensions, collision settings, source variant, control references,dt and iteration budget remain unchanged. Do not recalibrate material or contact coefficients to compensate for vertex count.
