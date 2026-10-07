# MPM Lite

Authorized2026-10-06; implicit grid solve chosen by user. Separate solver component for volumetric elastic particles; existing cloth/robot paths are unchanged.

1. Validate particle positions, positive rest volumes/density, elastic or liquid material, timestep and grid domain. Allocate persistent particle and grid state once.
2. Unload particle mass, affine momentum, velocity gradient, rest volume and extensive Kirchhoff stress to cell centers using trilinear weights. No averaging deformation gradients. Normalize and reconstruct a symmetric positive stretch reference from stress. Gather mass and affine momentum to nodes; external gravity defines inertial target.
3. If a material collision surface is attached, delegate integration to [the FEM/contact component](mpm-fem-contact.md). Otherwise integrate backward Euler on the grid using8-color VBD node updates with a3x3 local solve, positive-determinant step restriction and local objective backtracking. Particle arrays are absent from the solve interface. Grid boundary nodes have prescribed zero velocity. Number of sweeps is explicit; completion at fixed budget is not a convergence claim.
4. Load grid velocities/gradients to centers and then particles; advect and update particle deformation history. Use the same old-position interpolation weights during unloading/loading. Domain and determinant failures must be reported; never silently clamp particle positions or erase elastic deformation.
5. Publish particle positions and diagnostics. CUDA graph capture restores all state after warmup; no host read during captured substeps. Diagnostic synchronization is explicit.

First implementation:3D homogeneous compressible neo-Hookean elastic material, uniform Cartesian grid, stationary grid-aligned container walls, pure PIC velocity loading as in paper eq4. No FLIP/plasticity/multi-material claim. Rigid mesh contact is available through the explicitly attached FEM/contact component. Nodal implicit method follows VBD multicolor scheduling, using the existing3x3 numerical solve where applicable; this is not the dual-state cloth PCG/DAT pipeline. Dense grid allocation is explicit. P2C float atomics permit roundoff-level nondeterminism, which must be disclosed and tested with tolerance.

MPMLiquid explicitly selects a shear-free log-volume barotropic material. Stress reconstruction and particle volume history follow [the liquid math](../math/mpm-liquid.md); this is a physical material choice, not a deformation-repair fallback.
