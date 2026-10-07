# MPM Lite implementation

## 2026-10-06 request
User requests committing the second fold, implementing MPM Lite and producing a demo. Fold committed0a5c570. User selects implicit grid integration connected to VBD/PCG.
- [x] Read official paper/reference; distinguish particle resampling from grid-only integration.
- [x] Implement native TileLang3D Unload/implicit Integrate/Load with a public material/settings API. Use VBD's multicolor nodal minimization; do not run particle quadrature within iterations.
- [x] Verify stress reconstruction, extensive transfer conservation, cell energy gradient/Hessian and implicit objective descent against independent CPU oracles.
- [x] Run and render a full3D elastic collision/drop demo; report time step, iterations, deformation validity and limitations.
- [x] Keep cloth solver/materials unchanged; no claim of robot/FEM two-way coupling or plasticity without implementation.

References: Feng et al., MPM Lite, arXiv2602.07853v1, sections3–5; officialhttps://github.com/f1shel/mpm-lite. Local reference checkout/home/harper/Documents/mpm-lite b419654 contains additional local work and will not be modified. Reference monolithic2D explicit example inspected; its optional GRAD_APIC=False is not the paper's affine transfer. Native implementation uses the paper equations1–11 and incremental potential16–17.

## Implementation and verification

Implemented `src/vertex_lab/mpm_lite.py` public `MPMMaterial`/`MPMSettings`/`MPMLite` and native numerical kernels in `tile_mpm_lite.py`. Particle unload/load are separate from integration. The8-color nodal incremental-potential solve reuses native `tile_local_pcg.inverse3` for local systems; it does not replace existing cloth VBD/PCG. Material is compressible neo-Hookean logJ, derived through paper's general isotropic stress inversion; no claim to reproduce Hencky plasticity or split-NH reference demo. Stress inversion uses8Jacobi sweeps and40scalar bisections. Particle history validation and cell inversion flags are latched; fixed boundary nodes are zero velocity. A local step can be rejected after12backtracks and remain unchanged; fixed-budget completion does not imply convergence.

`tests/mpm/check_implicit.py` passes: independent CPU autograd verifies local gradient/Hessian, direct-energy comparison verifies rank-one line-search difference; GPU transfers conserve mass/linear momentum/rest volume/extensive stress, reproduce affine nodal velocity and reconstruct SPD references reproducing stress within tolerance. GPU VBD objective across5sweeps:0.1711847985→0.1703229443→0.1703229283→0.1703229249→0.1703229244→0.1703229243. Graph capture restores initial particle state; eager/captured3-step positions/velocity/F agree within atomic-roundoff tolerance. Injected particle inversion correctly raises through the failure latch. P2C atomic summation is explicitly not bitwise deterministic.

First bring-up corrected immutable DSL accumulator scope, static gravity tuple indexing and contiguous particle-matrix allocation. The initial objective test's arbitrary1% decrease criterion was replaced with a significant absolute decrease plus per-sweep monotonicity: the converged objective gap in this small-dt test is only0.5%, so requiring1% would be a wrong oracle. No material or algorithm weakening was used to pass it.

Demo `results/mpm-lite/elastic-blocks`:3456particles,33³nodes/32³cells, homogeneous E20kPa,nu.25,rho500kg/m³; dt1/240,10VBDsweeps×8colors each physical step,4physical steps per60Hz frame. Completed720steps/180frames/3physical seconds with no failure. Over sampled frames minJ.4445446,maxJ1.1963160,maxprincipalstretch1.3813567,minz.0739733m; boundary's highest fixed node layer isz.0625m. Final maximum particle speed.04287m/s. State tests latch invalidJ every step. Recorded2.05s stepping+CPUdiagnostics wall time excludes JIT/rendering and is NOT a Nsight GPU-stage benchmark or claimed optimized throughput.

Rendered actual saved positions at60fps with `scripts/render_mpm_lite.py`; inspected initial/intermediate/final frames and particle metrics. Pagehttp://127.0.0.1:8787/mpm-lite/index.html includes video, source project and numerical scope. Rendering uses particles directly with no reconstructed/deformed surface. Standalone-path limitations: dense grid, one shared velocity field, no-slip static grid boundary, no plasticity/FEM/robot coupling, no PCG implementation and no multiworld scaling claim. Numerical core uses TileLang; Torch provides storage/capture, NumPy/CPUautograd only tests/diagnostics.

- [x] Reference method read and native3D public API implemented.
- [x] Implicit grid VBD with no particle reads during solve.
- [x] Mathematical, transfer, failure and graph tests pass; Ruff and whitespace checks pass.
- [x] Full demo completed, actual video and results published.
- [x] Existing cloth solver/defaults unchanged. Prior second-fold commit0a5c570 completed before this work.

MPM Lite changes are not committed: user requested committing the preceding fold and then implementing this new component.

## 2026-10-06 contact request
User: “接触接入了没 没的话接入”. Existing implementation has only fixed grid velocities; no independent collider interface.
User clarified that the paper's mesh conversion should connect to the existing FEM/rigid contact solve. The preliminary independent grid/particle collider proposal was superseded before implementation.

- [x] Preserve the paper's eight-node hexahedral energy in the existing PCG solve.
- [x] Connect a dependent material surface to existing AL/friction/rigid/DAT, including dynamic rigid reaction.
- [x] Verify embedding virtual work, cell derivatives, condensed symmetry, surface inertia cancellation and graph state restoration/replay.
- [x] Run a complete rigid-contact drop, check particle separation every step, render actual geometry and update the existing page.

User confirms “对，接入现有 FEM/刚体接触”. Work now follows contracts/mpm-fem-contact.md. Required checks: exact hexahedral cell energy vs existing MPM; embedding adjoint work and symmetric condensed contact action; no added surface inertia; DAT maintains embedding; dynamic rigid reaction; eager/captured equality; visual contact scenario. This is not completed by exposing a mesh or by testing independent collision projection.

Coupled implementation first oracle passes: native dynamic slab receives vz=-.00739574m/s, total linear momentum delta=[3.93e-7,6.68e-8,7.15e-7]kgm/s. Condensed operator uAv=-724048.14094 and vAu=-724048.11468, uAu=917396.67197. Full capture restores MPM/surface/rigid states and replay passes. However the initial8-vertex material surface fails the full drop: corners stop at slabtop+.5mm while internal particles reachz.1502m below slabtop.175m. This exposed a geometry-resolution discrepancy; the later automatic surface subdivision and full-step particle checks below resolve this specific drop case. The coarse run remains a failed test, not a passed contact demo.


## FEM/contact implementation evidence
- Native LocalPCG now accepts an optional condensed operator hook; normal worlds keep the existing path. MPM supplies exact one-point8-node neo-Hookean bulk gradients and PSD9x9 constitutive tangents. No tetrahedral substitution.
- A supplied closed material surface is automatically midpoint-subdivided to edge length<=grid spacing. Composite weights collapse from64 corner entries to27 unique grid nodes. Contact rows are dependent DOFs: artificial assembly diagonal is removed, forces use B^T, and actions use B^T H B including native rigid cross terms. No membrane energy is added.
- DAT ownership can group dependent vertices under the same acceptance unknown. This participates in native monotone joint acceptance before publication; it is not a post-hoc minimum which could break relative-motion safety. Existing worlds have no ownership map and retain per-vertex behavior.
- Initial8-corner surface failed particle/slab separation despite feasible corners. Automatic grid-scale subdivision resolves this case with98vertices/192triangles. `results/mpm-lite/fem-contact-verified` completes360physicalsteps/90frames,20outer×5PCG,dt1/240,64materialparticles,13³nodes. Every physical step checks particles against the wide horizontal slab. No detected penetration or inverted particle; sampled minJ.86569482, minimum surface/slab gap.4983395mm, minimum output-frame particle clearance10.15133mm. Native slots have45settled contacts, peak47. The coarse failed run is retained and explicitly marked failure, not published as a successful demo.
- Dynamic rigid oracle with tangential motion: body velocity [.00761747,.00017881,-.0176096]m/s, in the expected normal/friction directions; Coulomb impulse bound passes. Total momentum discrepancy [-2.967e-5,1.499e-6,1.419e-5]kgm/s at fixed20×5 budget. Condensed uAv=-862864.22097 vs vAu=-862864.12249; uAu positive. These are fixed-budget checks, not exact momentum/convergence claims.
- Standalone MPM tests still pass with unchanged objective sequence. Native rigid regression passes3frames, max rigid geometry error2.65e-8. The regression exposed an existing zero-plane ABI mismatch in the small-scene fused DAT prepare: Table declared0planes while storage uses1dummyplane. HEAD had this mismatch; declaration now matches max(1,planes), consistent with the other DAT kernels. No contact mathematics change in this fix.
- Capture restoration is bitwise for persistent state. Eager/captured comparison must account for FP32 atomic resampling: raw G has units1/s, so compare dt*G for its physical deformation effect. Preliminary discrepancies were ~5e-6m/s in velocity and ~4e-4/s in G (~1.7e-6 per step); a too-tight uniform3e-6 tolerance was not a valid mixed-unit oracle. Final test includes an independently restored eager-repeat control and uses the standalone MPM test's2e-5 absolute/2e-4relative tolerance (G scaled bydt). Final run passes: all compared particle/grid/rigid tensors agree exactly in this run except body pose (maximum graph error 2.27e-13; independently restored eager-repeat error 5.68e-14). Atomic transfers are still not promised bitwise deterministic across runs.
- Rendering uses the actual dependent surface/body geometry and a software z-buffer. Centroid-sorted large slab triangles created false visual occlusion and were replaced, without editing simulation coordinates.

## Completion checks
All three MPM checks (`check_implicit.py`, `check_fem_contact.py`, `check_coupled.py`) and the native rigid three-frame regression pass. The updated contact page is served at http://127.0.0.1:8787/mpm-lite/index.html?v=fem-contact. The final z-buffered frame was visually inspected. Current coupling is one elastic MPM component with a supplied closed material surface and native rigid bodies; plastic topology change, additional cloth/joints, RF and throughput optimization remain outside this implementation's verified scope. No MPM commit has been made.
