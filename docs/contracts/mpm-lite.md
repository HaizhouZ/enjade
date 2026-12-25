# MPM Models and Particle-Grid Transfers

The standalone grid VBD integrator has been removed and is no longer built or exposed as a fallback.

Material definitions, particle states, mass/momentum/stress transfers, and material history updates are retained without averaging deformation gradients, preserving central transfers and domain/determinant checks. Canonical positions for collision surfaces and particle-contact mode are defined by the material-specific four-node interpolation and DAT acceptance in `mpm-fem-contact.md`; particle-contact velocity equals accepted displacement divided by `dt`. Stable elastic interior particles advect by trilinear grid interpolation. Central gradients update material history.

MPM advances through the coupled PCG solver with the matrix-free solid grid operator specified in [MPM-FEM Contact](mpm-fem-contact.md). Math references: [MPM Lite](../math/mpm-lite.md), [Sand](../math/mpm-sand.md).

All MPM Lite derived quantities—initial particle state, masses, Lamé parameters, sand cone parameters, dependent-surface temporary masses, and diagnostic determinants—are computed on GPU. Material constants stay on GPU with no host round-trips. CUDA graph runs wrap unload, coupled solve, load, and sand history updates; GPU tracks step counts and failure latches while explicit snapshots compute and validate finiteness on device before export.
