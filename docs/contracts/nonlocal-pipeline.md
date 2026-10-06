# Native VBD nonlocal pipeline

The default VBD path uses the retained native proximity search and per-color DAT. MotionDAT is removed at the user's request (2026-10-02). This restores the existing fast DAT dispatch, not its deleted independent motion-coverage/rounded-endpoint validation path.

1. Predict and prepare physical material history once. Refresh prediction candidates and DAT reference geometry. Truncate the prediction before publishing it.
2. At each sweep, refresh native candidates, slot geometry and contact incidence; transfer warmstart only on the first sweep. Fix the collision reference for this sweep.
3. In color order, local solve adds its increment to displacement from that reference. Native DAT merges candidate factors by atomic minimum, then apply publishes reference plus the scaled accumulated displacement. Preserve the existing candidate exclusions, geometry, prescribed-particle flags and truncation formula.
4. The final color uses the existing final-DAT entry followed by fused vertex completion. A following sweep resets reference/displacement and prepares its search state; the final sweep publishes velocity. Self dual follows vertex publication.
5. Keep graph state restoration, capacity/nonfinite failure checks, material histories and AL force laws. Do not add an independent per-color search or silently expand the native candidate radius.

The default VBD candidate set is the retained native search set; it is not a complete arbitrary-motion collision certificate. The explicit dual-state PCG path uses [dynamic-radius DAT](dynamic-radius-dual-local-pcg-experiment.md) with its actual trial-anchor displacement.

Analytic force/dual plane response follows [plane contact](plane-contact.md). Its optional dual-state initialization is not used by native VBD.
