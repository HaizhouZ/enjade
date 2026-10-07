# Franka liquid pouring demo

Authorized2026-10-07: Franka holds one cup and pours into another.

1. Construct metre-unit hollow closed-wall rigid cups, an articulated Franka and weakly compressible MPM liquid initially in the source cup. Represent the already-established grasp with a fixed hand/cup constraint, visibly positioned between the fingers. The receiver is stationary.
2. Joint targets specify a smooth tilt/hold/return. The demo uses prescribed kinematic joint trajectories to set robot and source-cup targets; native body contact/DAT owns accepted poses. The liquid remains dynamically solved. Label this as kinematic control, not dynamic grasp validation. Do not overwrite accepted poses or liquid positions to manufacture transfer.
3. Attach all bodies and joints through the existing MPM/FEM contact component. Preserve body contact and grid/contact condensation; joints retain connected-body collision exclusions. Dynamic articulation remains an explicitly selected diagnostic mode. Geometry, diagnostics and graph snapshots follow existing ownership.
4. Record actual particle/body trajectories and accepted joint errors. Diagnose escaped liquid separately from received/source liquid; report volume and determinant extrema. Failed runs are not successful demonstrations.
5. Render saved trajectories, with optional render-only fluid reconstruction and existing robot meshes. Clearly disclose established grasp, weak compressibility, resolution, budget and any remaining limitations.
