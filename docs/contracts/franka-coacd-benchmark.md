# Franka CoACD benchmark

Status: isolated experiment authorized 2026-10-11; production adoption awaits user approval.

1. Load the unchanged Franka collision inputs; split disconnected solids and perform offline CoACD decomposition with recorded parameters and input hashes. Save prepared convex geometry separately.
2. Build the original cloth scene with either the source triangle geometry or those prepared convex pieces. Preserve rigid mass/inertia, frames, joints, controls, cloth/material/contact settings and iteration budgets. Use existing convex_parts input; no production solver changes.
3. Run the identical complete grasp and validate hold height and bilateral finger loads. Preserve failures and accepted prefixes.
4. Restore a state at the same selected physical frame before each timed full step. Compare W1/W8 using the same precompiled library, device and measurement method. Exclude asset preparation and compilation from simulation timing; report them separately. Performance alone does not establish physical equivalence of approximate geometry.
