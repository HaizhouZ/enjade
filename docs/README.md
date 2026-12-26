# EnJade Documentation

This directory holds the engineering specifications, math definitions, and usage
guides for EnJade. Sphinx user documentation lives in [sphinx/index.rst](sphinx/index.rst).

## Build, Usage & Release

- [Architecture ownership and executable contracts](contracts/architecture.md)
- [Build & AOT Kernels](build.md) — native CUDA/CuTe AOT build, wheel packaging, and artifact verification
- [Material & Model Usage](material-usage.md) — cloth, tetrahedral FEM, and ABD rigid materials
- [Material scenes](material-usage.md#creating-a-material-scene) — FEM, bonded sheets, Cosserat rods, solid MPM and ST-FLIP
- [Robot Modeling & URDF](robot-usage.md) — programmatic bodies/joints and Franka cloth example
- [MPM Lite Usage](mpm-lite-usage.md) — solid MPM models and FEM coupling
- [Release Status](release.md) and [Release Checklist](release-checklist.md)
- [Known Issues](sphinx/known_issues.rst)

## Operational Guides (`records/`)

- [Solid simulation acceptance status](records/solid-status.md)
- [Solid contact, fracture and scale measurements](records/solid-1224.md)
- [GPU rods, paper, FEM, MPM and ST-FLIP verification](records/materials-1224.md)
- [ST-FLIP hydrostatics, coupling, resolution and film comparisons](records/stflip-balance.md)

- [Contact Vibration Handoff & Production Defaults](records/contact-vibration-handoff.md)
- [Mesh Scheduler, Hybrid DAT & Global CCD Throughput](records/throughput.md)
- [CUDA Graph Capture & Device Windows (`capture_run`)](records/refill.md)

## Production Contracts (`contracts/`)

- [Dual-State Step Lifecycle & Scheduling](contracts/dual-state-local-pcg.md)
- [PCG Assembly, BSR Solve & Residual Forwarding](contracts/pcg.md)
- [Contact Complementarity](contracts/contact-complementarity.md)
- [Contact Area Weighting](contracts/contact-area.md)
- [Contact Identity, History & Publication](contracts/contact-storage.md)
- [Plane Contact](contracts/plane-contact.md)
- [Primitive Analytic Geometry](contracts/primitive-geometry.md)
- [Baseline Search & BVH8](contracts/runtime-search.md)
- [Dual-State DAT Acceptance & Point DAT](contracts/dual-state-dat-acceptance.md)
- [Dynamic-Radius DAT](contracts/dynamic-radius-dat.md)
- [Articulated Joint DAT](contracts/joint-block-dat.md)
- [Trial Line Search](contracts/trial-linesearch.md)
- [Membrane Tangent](contracts/membrane-tangent.md)
- [Affine Body Dynamics (ABD)](contracts/affine-body-dynamics.md)
- [Robot Articulation & Actuation](contracts/robot-articulation.md)
- [MPM Lite](contracts/mpm-lite.md) and [MPM-FEM Contact](contracts/mpm-fem-contact.md)

## Mathematics (`math/`)

- [Runtime & Timestep](math/runtime.md)
- [Units](math/units.md)
- [Contact Complementarity](math/contact-complementarity.md)
- [FB Physical Force](math/fb-physical-force.md)
- [Contact Area](math/contact-area.md)
- [Dual-State DAT](math/dual-state-dat.md)
- [Residual Forwarding](math/residual-forwarding-experiment.md)
- [Solver Cost Model](math/solver-cost-model.md)
- [Membrane Tangent](math/membrane-tangent.md)
- [Paired FEM Shell Interfaces](math/shell-cohesion.md)
- [Affine Body Dynamics](math/affine-body-dynamics.md)
- [Robot Articulation](math/robot-articulation.md)
- [Cosserat rod](math/cosserat.md)
- [MPM Lite](math/mpm-lite.md), [MPM Sand](math/mpm-sand.md), [MPM-FEM Contact](math/mpm-fem-contact.md)
