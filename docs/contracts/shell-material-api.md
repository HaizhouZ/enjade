# Shell material and scene construction API

Authorized 2026-10-06 by “motosim的用户api就很好 直接实现”. This is a construction API change, not a constitutive or solver change. Follow MotoSim's separation of named materials, reusable mesh assets and object bindings. Keep the existing `Model`, robot importer and `Simulation` execution interfaces.

## Public workflow

1. Register a named `ShellMaterial` through `SceneBuilder.add_shell_material`. Inputs are SI: `young` (Pa), `poisson`, `thickness` (m), `density` (kg/m³), `membrane_damping_time` and `bending_damping_time` (s). Damping defaults to zero. Optional `bending_modulus` (N·m) explicitly overrides plate bending for fabrics with independently specified bending rigidity.
2. Register rest geometry through `add_mesh`. Register instances with `add_shell_object(name, mesh, shell_material, position=..., pinned_vertices=...)`. Several objects can reuse an asset or material without sharing mutable model arrays. The 3D mesh defines the stress-free rest metric; this API does not import a different UV rest metric.
3. Add planes and call `build(contact=...)` to obtain the existing SI `Model`. The builder compiles masses, reference geometry and all material arrays once, before runtime. It must reject invalid inputs, duplicate names and unresolved references. Global `ContactSettings` remain separate from shell material; thickness must not silently override collision radius or enable contact damping.
4. Attach a robot through the existing `robot.to_model(model)` and run the existing simulation. No callbacks, runtime material conversion, extra launches or solver branches are added.

The only supported shell constitutive model is the existing `stable_neo_hookean` membrane plus native dihedral bending. A requested `stvk`, anisotropic model or unsupported keyword must fail rather than silently select this model. This is the shell-construction subset of MotoSim's API, not an implementation of its contact-material mixing, UV shells, scene serialization or solver.

## Material compilation

Compilation is device preparation: reference geometry, hinge topology, area-lumped mass and mapped bending coefficients are generated on GPU and remain there. CPU handles declaration/loading/checks and resource metadata only. GPU construction retains source triangle/corner and accumulation order; serialization and independent diagnostics use explicit export. No CPU numerical fallback or compatibility download is permitted.

`ShellMaterial` owns validation and conversion. Preserve the existing plane-stress mapping: surface modulus S=young×thickness, mu=S/(2(1+poisson)), lambda=S×poisson/(1-poisson²), and native metric damping mu×membrane_damping_time. Plate rigidity defaults to young×thickness³/(12(1-poisson²)). Optional bending_modulus replaces only this rigidity. Map it with the existing rest-edge-length/adjacent-area helper; set hinge damping to the resulting native hinge coefficient×bending_damping_time. Area-lump density×thickness from the input rest geometry. Pinning changes flags, not mass. No tuning based on time step, PCG budget or contact load.

Construct in metres; `Model.to_length_unit` remains the sole whole-model conversion. Material values must be finite, young/thickness/density positive, -1<poisson<0.5, and damping/optional bending nonnegative. Meshes must contain valid nondegenerate consistently wound triangles and no massless isolated vertices.

## Migration and verification

Franka uses an explicit versioned material configuration, independent of the historical soft-gripper benchmark. Retain its current material values, contact inputs, controls, trajectory and solver budget in this API migration. Save the effective material input in run metadata. The example must not write material coefficients into `Model.data`.

Verify analytic mass and plate scaling, damping, multiple materials/instances, input ownership, invalid inputs, metre/centimetre conversion, serialization, and old/new Franka compiled inputs. Compare the compiled inputs before deciding whether a simulation rerun is necessary; exact equality plus unchanged solver/control requires no repeated full grasp video.

## Mesh refinement contract, 2026-10-06

For fixed physical geometry and ShellMaterial inputs, changing mesh resolution must not rescale material constants, density, physical contact radius/margin, controller trajectory, dt or solver budget. Mass uses rest-area quadrature; membrane energy/dissipation use rest triangle measures; native hinge coefficient is B*l/(A_left+A_right), consumed with one further rest-edge length in the kernel. Do not divide material stiffness by vertex count or add a reference-grid calibration. Free boundary hinges contribute zero energy.

Verification compares total mass, homogeneous membrane energy, homogeneous metric-rate dissipation and sampled cylindrical bending over21/41/75 grids using the same physical fields. The hinge discretization has boundary and orientation errors: do not claim exact rotational/triangulation independence. These checks establish material scaling, not mesh-independent finite-budget contact trajectories. Current AL stiffness/beta are per-contact numerical parameters without surface quadrature; their aggregate response changes with sampling. Contact quadrature and iterative-solve convergence require separate evidence before claiming full-scene independence.

Opt-in area-weighted dual-state shell contact now follows [contact-area](contact-area.md). The fixed reference area belongs to contact settings, not ShellMaterial. Legacy zero reference area retains the preceding law; area partition does not alter rest masses or constitutive coefficients.
