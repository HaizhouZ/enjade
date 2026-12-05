# MPM native contact complementarity

2026-11-20: The user requested migration of MPM from AL to the shared physical-force FB/minmap contact path, removing AL. The requested order is actual contact-free compliance on the compact MPM grid and independent FEM coordinates; composition and summation of shared solve columns before squaring; mesh and plane contact including rigid and joint terms; and working MPM entry points and examples.

- [x] Publish contact-free compact grid and FEM diagonal before response; include rigid bulk terms in compact solve coordinates.
- [x] Compose contact Jacobians with the four-corner embedding and sum repeated columns before normal and tangent compliance reduction.
- [x] Integrate mesh and plane response and compact assembly with shared physical contact. MPM does not expose line search; no line-search path was added.
- [x] Migrate MPM examples to the current MPMAlgo and Simulation APIs and remove their AL selections.
- [x] Verify compact Jacobian reduction, grid/FEM bulk diagonal and fixed columns, FB/minmap plane response, graph execution and a complete short drop scenario.
- [ ] Verify the contract's four complete MPM scenarios and broader physical acceptance, including dynamic rigid/joint response and full trajectories. One-frame example runs are smoke tests only.

Applicable references: `contracts/mpm-fem-contact.md`, `contracts/contact-complementarity.md`, `contracts/contact-area.md`, `math/mpm-fem-contact.md`, `math/contact-complementarity.md`, and `math/fb-physical-force.md`.

Implementation composes the geometry Jacobian with the embedding and compact row mapping before compliance reduction. Contact-free MPM grid and FEM diagonals are prepared from the same material factors as direct BSR assembly. Rigid diagonal terms are prepared by the existing body component and moved to the compact offset. Plane and mesh wrappers share geometry and response kernels with ordinary contact; MPM supplies the composed Jacobian. The earlier geometry-index response and inherited FEM-only bulk preparation did not represent these MPM solve coordinates and were replaced for this path.

Verification:

- `python tests/mpm/check_compliance.py`: GPU reduction agrees with an independent dense composed-Jacobian oracle for repeated grid columns, FEM, rigid and prescribed columns.
- `python tests/mpm/check_bulk_diagonal.py`: movable compact diagonals match the assembled contact-free BSR operator for a stress-free liquid grid and a separate FEM triangle; the pinned FEM row publishes zero compliance. The fixture covers 12 grid-only rows and 15 grid/FEM rows.
- `python tests/mpm/check_plane_blocks.py`: both forms match the independent embedded-plane force, BSR block and preconditioner oracle.
- `python tests/mpm/check_plane_complementarity.py`: FB and minmap each produce positive recovered normal force on an embedded liquid sample; after one step its free/plane heights were 0.29891667/0.30000001 m.
- `python tests/mpm/check_device_run.py`: initialization, embedding and sealed multi-step graph checks passed.
- `examples/mpm_lite_contact.py`, FB and minmap, static slab, defaults (20 outer, 5 inner, dt 1/240 s, gravity −9.81 m/s²), 30 rendered frames / 120 graph steps, fresh outputs `/tmp/vertex-mpm-fb-drop-20261120` and `/tmp/vertex-mpm-minmap-drop-20261120`: both completed without solver errors. Minimum collision-surface clearance was 1.9993/1.9965 mm, minimum determinant 0.89580/0.89566, peak contacts 49/45, and minimum particle clearance 9.969/9.979 mm. This verifies the short drop's nonpenetration and determinant checks, not general physical acceptance.
- The dynamic-slab FB/minmap example and liquid bag, sealed sand bag, Franka pour, Franka sand bag and two-Franka sand bag each advanced one rendered frame without a solver error. These short runs verify entry and execution only; two-Franka did not complete its lift/place task in one frame.

## MPM adaptive outer residual, 2026-11-20

- [x] Trace the assembled MPM force/torque residual and its compact row layout.
- [x] Verify the adaptive gate reads compact grid/FEM force and rigid force/torque rows after assembly, including independent compact-row oracle.
- [x] Verify FB and minmap contact scenarios against fixed-budget MPM and record the result.

Evidence: `model.mpm_solver._numeric` writes the compact RHS; `_finish` masks fixed rows and validates it without publishing it into the geometry-indexed residual. The previous outer gate read that residual using geometry `soft_vertex_count`, missing compact grid force and potentially misclassifying rigid torque. The gate now reads the assembled compact RHS and uses `layout[1]` as the first rigid row and `layout[2]` as the end. The relevant outer termination contract is `contracts/dual-state-local-pcg.md`; the contact definitions remain in `math/contact-complementarity.md` and `math/fb-physical-force.md`. Native gate AOT and manifest were rebuilt. `tests/performance/check_outer_gate_native.py` passed the compact-row force/torque oracle, all six variants and graph/failure checks; `tests/performance/check_outer_gate.py` passed the non-MPM regression. `tests/mpm/check_outer_complementarity.py` passed for both FB and minmap with positive plane contact force: zero tolerance reproduced the fixed 20-outer budget and contact force, while 0.001 N and 1e-5 m tolerances converged after five and three outer iterations respectively, with particle position within 1e-5 m of fixed budget. Both final force residuals were 0.00012457 N.

## Final typed AOT full-scenario checks

The four historical MPM scenes are elastic480, liquid480, sand480 and pour1040 (`repository-structured-inputs.md`, 2026-10-15). Replayed the current public examples at their default frame counts and budgets, plus the dynamic slab case. All used FB, dt 1/240 s, 20 outer × 5 inner, 4 physical steps per rendered frame. The loaded source-checkout native artifact manifest SHA-256 was `aa3e0fdb9a9cfcdf6f2ea121ec43b7fb1cdcdafcde6f8e4d9b23b3e9189b97cc`; PCG artifact manifest SHA-256 was `095b7bae3dc043cd9aba299c40ab0cd9bc66384782ae839f488847a51c37aaf3`. Outputs are fresh `/tmp/mpm-final-{elastic,dynamic,liquid,sand,pour}-20261120` directories, containing actual settings and per-frame checks.

- Elastic slab: 480/480 steps, error none, minimum sampled surface/slab clearance 1.9987 mm, minimum J 0.895790, final J 0.973602, peak 49 contacts. The entry point's particle clearance gate passed. 64 particles, 13 nodes, 0.05 m spacing, gravity −9.81 m/s².
- Dynamic slab: 480/480 steps, error none, minimum sampled particle/slab clearance 12.700 mm, minimum J 0.989996. Initial cube velocity is −0.1 m/s and gravity zero; slab's final vertical velocity is −0.075316 m/s, with subsequent separation. Frame-sampled contact counts are zero, so they do not measure the initial transient contact count.
- Liquid and independent FEM bag: 480/480 steps, error none, 992 particles and 265 FEM vertices, no particle centers outside at 121 rendered-frame checks, pinned rim error zero, minimum sampled J 0.945962, final volume ratio 0.996761. Containment is sampled per rendered frame, not a proof of volume-level non-overlap.
- Sealed sand and independent FEM: 480/480 steps, error none, 1568 particle centers inside at all 121 rendered-frame checks, minimum sampled J 0.936525, final 0.956440. Final signed mesh cavity volume is 2687.79 mL versus J-weighted material volume 3687.39 mL. The diagnostic discrepancy is not resolved by checking centers; shell self-intersection, material overlap and discretization would require further analysis. The historical record reports 1568 centers inside and final min J 0.96310, but does not report these volume metrics, so this evidence does not establish whether the discrepancy is a new regression.
- Kinematic Franka pour: failed at physical step 676 after 675 accepted steps, device error 32; 168 complete rendered frames were saved. At the last complete frame 545/572 particles were in the receiver, 27 outside both cups, minimum sampled J 0.948509, minimum z 16.856 mm. The original run did not preserve MPM status at the failed step; error 32 alone does not identify its cause.

A second, read-only capture using the same default model, prescribed trajectory, time step and iteration budgets diverged from the first run at rendered frame 2 by 2.98e-8 m and failed instead at step 789 after 788 completed steps. Its raw device state was `[3, 788, 32, 789]`, MPM status 2, integration status `[[743, 0, 32]]` and assembly diagnostic `[[0, 0, 0]]`. Accepted particle/sample 505 had x=0.010675974 m below the transfer domain's 0.0125 m lower bound by 1.824 mm. Its rendered path went from near the receiver bottom at frame 130 to above the receiver rim at frame 170 and beyond the table's x=0.24 m edge by frame 190. The historical four-point pour also had status 2 and the same transfer-domain lower bound after particles left the table; one historical instance crossed z rather than x. This is a similar pre-existing failure condition, not proof of identical causation or that the FB/minmap migration has no effect. It does not recover the first run's exact step-676 state. Capture: `build/checks/unified-complementarity/mpm/mpm-final-pour-failure-20261120.npz` and `/tmp/mpm-final-pour-capture-20261120.log`.

Full-scenario acceptance remains open: pour failed, and the sand volume discrepancy needs an independent physical interpretation. The robot pour is included as the historical MPM trajectory, not as Franka grasp or robot acceptance.

A third run with the same defaults and read-only failure capture failed at step 654 after 653 completed: device state `[2, 653, 32, 654]`, MPM status 2, integration status `[[738, 0, 32]]`, assembly diagnostic zero. Particle 450 z=0.012116992 m crossed the 0.0125 m lower bound by 0.383 mm. Capture `build/checks/unified-complementarity/mpm/mpm-final-pour-failure-20261120b.npz`. Both captured repeats independently identify transfer-domain failures, while neither captures the original step 676. The existing historical error and these observations do not determine whether the migration changed failure likelihood or trajectory.

## Fixed outer count, 2026-11-20

User request: remove adaptive outer termination.

- [x] Remove its public options, scheduler branch and AOT kernels.
- [x] Verify fixed-count execution and embedded FB/minmap contact.

Workflow contract: `contracts/dual-state-local-pcg.md`. Physical contact uses `math/contact-complementarity.md`.

CMake configuration passed. The manifest recipe reused the existing libraries and generated bindings for 29 modules and 417 kernels. The outer gate has no module or operations in the manifest. No kernels were recompiled.

Passed `tests/check_solver_configuration.py`, `tests/performance/check_device_run.py`, `tests/mpm/check_plane_complementarity.py` and `tests/mpm/check_device_run.py`. The cloth graph recorded exactly four refreshes per integration step over two integration steps, including after reset. The embedded liquid sample used eight sweeps at 1/240 s. For both FB and minmap, the one-step positions and contact forces matched the pre-removal fixed-count run exactly, with and without the plane. The MPM graph test used a temporary trimesh installation for its test geometry.
