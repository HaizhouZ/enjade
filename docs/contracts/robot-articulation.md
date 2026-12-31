# Robot Articulation and Actuation

User-authorized on 2026-10-02, explicitly without joint limits. This component extends existing multi-rigid-body dynamics; models without joints add no execution stages. It supports fixed and floating bases, fixed/revolute/prismatic/spherical joints, and position, velocity, and effort drives on revolute/prismatic joints. It is not an inverse-kinematics solver or trajectory planner.

## Lifecycle

1. The model provides two endpoint owners, center-of-mass local joint frames, joint type, constraint parameters, and initial drive values. `parent = -1` denotes the world; `child` must be a body. Static/kinematic endpoints add no unknowns, while prescribed motion still enters constraints.
2. Each physics step saves joint-coordinate priors from the committed state and applies one explicit warmstart scaling to constraint multipliers. Drive targets are set by the caller and remain modifiable after graph capture.
3. Each outer computes joint residuals, Jacobians, drive forces, and PSD tangents at trial, contributing to the existing body-block preconditioner and unified PCG/RF system. Inner iterations freeze these quantities and retain parent-child cross blocks rather than solving joints before contacts. State updates for soft bodies, free rigid bodies, and articulated rigid bodies execute in parallel within the same launch.
4. After the trial update, equality-constraint AL multipliers update once at trial, and existing DAT advances the anchor. DAT does not modify trial, and joints perform no separate post-DAT projection.
5. After committing the anchor, accepted joint coordinates, velocities, and constraint errors are exported; continuous rotational coordinates unwrap relative to the physics-step prior. Reset reinstalls initial state, and all mutable joint state participates in graph snapshots.

Maximal-coordinate AL joints do not claim exact equality satisfaction under finite budgets. Translation, axis, and orientation errors must be checked separately for trial and anchor; extra error introduced by DAT truncation counts toward scene acceptance, and reporting trial convergence alone is insufficient. There is no implicit joint recovery, hard constraint projection, budget expansion, or soft-body fallback. Exceptions follow existing world failure policy.

## Data and Interface Ownership

`JointModel` owns `parent`/`child`, `kind`, parent/child local `position`/`quaternion` (joint `z`-axis is the free axis), `length_scale`, `stiffness`, `warmstart`, drive targets and gains, and `collide_connected`. The model stores all inputs and converts them according to physical units. Joint topology determines group compatibility, while instance parameters and state remain independent. Multiple robots and independent bodies may share a scene.

`JointState` owns multipliers, physics-step prior coordinates, committed coordinates/velocities, current responses, endpoint assembly blocks, and diagnostics. `World` provides `set_joint_control` and `joint_snapshot`; scalar control is exposed only for revolute and prismatic joints and explicitly rejected for fixed/ball joints. `effort` may be combined with position/velocity drives; there is no torque saturation or joint limit. Angles are in `rad`, angular velocities in `rad/s`, and prismatic coordinates in model length units. Gain units are defined in the math documentation.

Adjacent collisions are excluded by default via `collide_connected=False` for that body pair; non-adjacent links still self-collide normally. World-parent joints generate no filter. Filtering takes effect at the shared pair-ownership entry point for search, contact, and DAT without adding a separate search engine.

## Solve Data Path

Each outer computes Jacobians and weights once inside the joint block, reusing them in shared memory to emit both endpoints' 6D RHS vectors, symmetric diagonal blocks, and parent-child cross blocks directly. Jacobians and weights are not written to global cache, and no separate joint-contribution kernel is launched. Bodies assemble these blocks together with inertia and contact into BSR in fixed adjacency order; PCG consumes only the complete BSR and performs no separate joint pullback. Contact, inertia, and joints share the same 6x6 block preconditioner and PCG/RF scalars. Production runs contain no host readbacks, NumPy solves, or per-robot Python loops.

## URDF Input

Loads standard tree URDFs including link mass/inertia, collision geometry, local transforms, and `fixed`/`revolute`/`continuous`/`prismatic` joints; floating base is selected by entry-point argument. URDF lengths are in `m` and inertias in `kg·m²`, with optional whole-model conversion to `cm` after loading. Contact uses collision meshes rather than visual meshes. Fixed links are rigidly merged with parallel-axis inertia aggregation so no redundant fixed unknowns are introduced; the programmatic API still supports fixed constraints. A geometry-free fixed world root may map to the world; every dynamic merged group must explicitly provide valid mass and inertia. Links without collision geometry are allowed and still participate in inertia, joints, and drives with empty surface arrays, without fabricating placeholder collision points or dummy triangles. A scene may consist solely of such bodies with zero geometric vertices. Static merged groups without inertia use positive-definite storage placeholders that never enter the unknown equations. URDF `limit` tags are not enforced as limits, and their `effort`/`velocity` fields are not treated as implicit saturation. Unimplemented extensions such as `mimic` or `transmission` must be rejected rather than silently dropped. Joint drives are set explicitly by the caller. Resource paths must resolve to real files, with `package://` paths resolved through explicit mappings and missing paths raising errors.

## Acceptance

Check constraint Jacobians and drive-force gradients via independent finite differences, and verify GPU RHS, diagonal blocks, `Ap`, symmetry, and parent-child cross terms against explicit matrices. Verify static/kinematic endpoints, free axes, action-reaction, meter/centimeter scaling, and continuous angles. Verify gravity/actuated chains, two-finger grasping with contact, fixed and floating bases, multi-world independence, and bitwise replay across graph capture and reset. Joint-free legacy paths must add zero dispatches and pass regressions. Record errors and budgets; failing contact-articulation scenes must not be substituted with collision-free motion tests.

## Device Control (2026-10-15)

Saved per-frame joint references may be supplied directly as device input: frame `f` reads row `f` as the target, computes finite-difference target velocity from adjacent rows over the same frame duration, and still computes gravity feedforward from the current committed pose. Preparation validates finiteness across the entire table; each frame reads only two adjacent rows without re-interpolating or scanning the table. Exceeding the reference row count fails explicitly. This interface is for full-scene baseline replay; it does not export state for CPU control during execution and does not overwrite physical state with saved rigid/cloth trajectories.

Initial joint coordinates and body-joint incidence are generated on GPU from input frames and poses, preserving the original FP64 initial-state calculation and joint/side ordering; the CPU only loads inputs and allocates storage. Initial rigid rotational rates are generated on GPU from angular velocities and input quaternions at the same precision without downloading physics tables during model preparation.

HPC control uses the device step counter and user-supplied joint keyframes to compute targets and one-step finite-difference target velocities along the existing smoothstep trajectory. State-dependent tree gravity feedforward reads committed rigid poses on GPU, sums in the original subtree traversal order, and writes directly to existing joint-control storage without exporting poses to CPU and re-uploading every frame. Keyframes, initial joint gains, and masses are user inputs; the GPU prepares joint descendant order. Feedforward is an applied control and does not alter physical gravity, joint AL, drive energy, or contact. Control runs before advancing each physics frame while keeping substep budgets unchanged. Invalid trees or malformed keyframes fail explicitly without introducing pose-feedback stand-ins or default controllers.

## Device Kinematic Trajectories

Accepts a pre-specified scalar joint reference sequence; linearly interpolates between adjacent references per physics step, executes FK on GPU in verified parent-before-child tree order, and writes existing `BodyTarget` and `JointControl`. Fixed joints consume no reference columns. Root pose keeps its input value, child bodies use `parent_frame * axis_rotation * inv(child_frame)`, and prismatic joints translate along the parent frame's `z`-axis. Graphs contain no Python FK, reference readbacks, or per-joint host writes.

Rigid state declarations and update helpers are owned centrally by the existing rigid lifecycle component, passing only fields consumed by callers. Removing dead host forwarding and unreachable completion branches does not alter device stages, synchronization, or physical state order.

`URDFCfg(path=path, self_collision=False)` disables pairs within that robot instance; contact with soft bodies and external objects remains enabled. The resulting model carries explicit excluded body pairs through cloning and save/load. This uses the same exclusion mechanism as non-colliding connected joints.

`ContactSettings.rigid_dat=False` disables DAT acceptance constraints involving any rigid body, including rigid/plane constraints. Soft/soft and soft/plane DAT remain active. Detection, normal/friction response, and joints are unchanged. This setting deliberately relinquishes continuous non-penetration for interactions involving a rigid body; it does not claim that a soft endpoint remains certified against an untruncated rigid endpoint. Default is enabled.

## G1 Collision-Free Comparison Conditions

Using the same URDF does not guarantee verified identical dynamics inputs. The reference side retains original fixed links and independently aggregates mass, center of mass, and full inertia per fixed-connected group to compare against loaded results; initial velocities must be computed via Jacobian at the same merged center of mass. Non-equivalent inputs must be rejected before timing, never treating mass equality as full verification. GPU Euler serves as the performance reference; high-speed accuracy is checked against a subdivided RK4 reference together with timestep-refinement error.

The G1 benchmark defaults to `1 ms`, `20 outer x 10 PCG`, joint penalty stiffness `1e7`, and `warmstart = 0.95`. Penalty stiffness is an explicit numerical setting for this benchmark, not a physical material parameter; CLI options retain reproducibility for values such as `1e5`. Do not modify general `JointModel` defaults or claim AL stability for arbitrary robots or timesteps from this benchmark. Report joint attachment residuals and motion errors relative to reference separately; small residuals alone do not mean motion error is acceptable.

### Multi-World Trajectories

Independent trajectories bind their own targets and preloads in world order while sharing the physics frame counter. Closed-loop control reads observations only from its own world. Worlds advance together once all worlds have prepared their next segment, recording state independently at frame end.

Contact observations read back only the required physical state and parameter slices without transferring search scratch buffers, preserving contact identities, ordering, and force units.
