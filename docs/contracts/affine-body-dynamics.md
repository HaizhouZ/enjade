# Full Affine Body Dynamics (ABD)

`affine_bodies=True` selects the full 12-DOF affine body model while retaining 6D rigid bodies as the default. Both share the runtime lifecycle, BSR+PCG solver, and dual-state pipeline, while defining their own state, inertia, and material terms. Resets and CUDA graph capture preserve the model choice without manual owner swapping. Joint-block DAT serves ABD only; disabling `joint_dat` falls back to ordinary multi-pass DAT.

## Workflow

1. The model provides mass, center-of-mass inertia, initial affine state and velocity, motion mode, and orthogonality energy coefficient. Pose inputs are converted only at the loading boundary; the affine state is the sole physical state.
2. Each step builds inertial targets from the committed affine state while keeping trial and anchor separate.
3. Constant affine inertia, orthogonality potential, contacts, and joints assemble on the trial state alongside deformable materials in the unified BSR+PCG solve, without projecting back to 6D rigid motion.
4. The existing line search accepts trial increments on the actual state and shared energy; joint AL state remains owned by the existing lifecycle.
5. DAT keeps fixed half-planes and the multi-pass Jacobi framework. Joint blocks use maximal-coordinate Jacobi and output true affine increments; material points move linearly with no rotational curvature term and no post-publication SO(3) or FK override.
6. Velocities and surfaces commit from the actual affine anchor; visualization poses are derived outputs only and never overwrite physical state.
7. Reset and graph snapshots cover all affine states, velocities, and histories. Online compute runs in FP32 on GPU with no host solve.

## Interface Boundaries

- Each body's 12 unknowns form four 3D BSR nodes; contacts pull back via constant material-coordinate Jacobians.
- Orthogonality gradients use the exact energy; PCG tangents use an explicit Gauss–Newton PSD approximation without hiding deformation DOFs.
- Prismatic joints under moving parents are bilinear constraints; dynamics use exact affine residuals/derivatives. First-order acceptance is not exact for nonlinear constraints and must be verified independently.
- Spheres and capsules use affine-image geometry and support points rather than fixed-radius rigid distance formulas.
- Sphere/capsule-to-plane LP rows use conservative linear upper bounds on the full support function, independently checked against actual affine support points in tests.
- `orthogonality_energy` defaults to `1e5 kg·length²/s²` in model length units (representing $c$ directly) and scales with length squared on unit conversion.
- Joint blocks tighten upper bounds on normalized inequalities and check original rows across passes, without adding standalone endpoint checks or global fallbacks.

## Reduction & Acceptance

Establish a full 12D reference before any Schur-complement reduction; elimination must preserve contact/joint cross terms and match recovered increments. Acceptance covers mass/energy/derivatives, force/torque pullback, mixed BSR action, affine trajectories, primitive support, joint residuals, multi-world, graph/reset, and Franka/G1 benchmarks.

## Performance Constraints

Accepted rows process only constraints containing affine material points; pure deformable rows remain handled by scalar DAT. Motion columns are read-only during single-row construction and may be cached per block without altering row coefficients, filtering, ordering, or candidate coverage.

## Material Creation API

`AffineMaterial(orthogonality_energy=1e5)` provides an immutable, serializable configuration matching `ShellMaterial`; `create_body(points, triangles, mass=..., inertia=..., **body_options)` returns a `BodyModel` with local COM-centered SI geometry. `AffineMaterial.from_stiffness(stiffness=..., volume=...)` converts Pa stiffness and m³ reference volume into $c$ (both finite and positive; not Young's modulus, no inferred volume/density).

Legacy 6D joint LP has been removed; joint blocks require full ABD (independent 6D rigid bodies and scalar DAT remain supported).
