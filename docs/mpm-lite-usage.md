# MPM Lite

The native `vertex_lab.solver.mpm_lite` component implements3D implicit MPM Lite with8-color grid VBD. It follows Feng et al.'s particle→center→grid and grid→center→particle sequence. The nonlinear solve does not access particles. Material is compressible neo-Hookean with log-volume energy; it is not a port of the reference demo's Hencky plasticity law.

```python
import numpy as np
from vertex_lab.solver.mpm_lite import MPMLite, MPMMaterial, MPMSettings

h = 1 / 32
local = (np.indices((12, 12, 12)).reshape(3, -1).T + 0.5) * (h / 2)
sim = MPMLite(
    local + [0.3, 0.3, 0.3],
    rest_volumes=(h / 2)**3,
    material=MPMMaterial(young=2e4, poisson=0.25, density=500),
    settings=MPMSettings(nodes=33, spacing=h, dt=1/240, sweeps=10),
)
sim.enable_graph()  # compilation/warmup restores the starting particle state
sim.step(4)         # four actual physical steps, not four nonlinear iterations
state = sim.snapshot()
```

All quantities use SI. A sweep visits each of8 node colors once. The demo runs4physical steps per60Hz output frame; this is separate from the unchanged cloth20×5 configuration. `step(check=True)` synchronizes the failure latch; `snapshot()` transfers state to CPU. `check=False` may batch calls, but call `check()` before consuming results. A failed state is terminal for that instance.

```sh
.venv/bin/python tests/mpm/check_implicit.py
.venv/bin/python examples/mpm_lite.py --output results/mpm-lite/demo
.venv/bin/python scripts/render_mpm_lite.py results/mpm-lite/demo
```

The demo is two volumetric elastic blocks colliding and falling onto the stationary boundary band. That band prescribes no-slip grid velocity: it is not DAT/CCD surface contact. One shared grid velocity can couple nearby bodies and does not provide a separate frictional interface. The standalone configuration has no independent frictional contact. The optional FEM/rigid interface is described below. No plasticity, articulated-robot coupling, adaptive grid or multiworld performance claim. A separate liquid material and independent FEM attachment are described below. P2C usesFP32 atomic summation and is not bitwise deterministic. Positive cell determinant does not guarantee particle determinant; the implementation separately latches invalid particle/domain states.

Independent tests cover particle/cell/node conservation, affine velocity transfer, stress-to-stretch reconstruction, objective derivatives/local energy differences and monotonic GPU VBD descent, plus eager/captured comparison. Fixed sweeps are a budget, not a proof of nonlinear convergence. The existing cloth solver and its material/contact defaults are unchanged.

Sources: [paper](https://arxiv.org/html/2602.07853v1), [official project](https://mpmlite.github.io/), [reference repository](https://github.com/f1shel/mpm-lite).


## Existing FEM/rigid contact

```python
bridge = sim.attach_fem_contact(surface_vertices, surface_triangles, bodies, inner=5)
sim.enable_graph()
sim.step()
body_state = bridge.world.body_snapshot()
```

Attach before stepping/capture. `surface_vertices`/`surface_triangles` describe a closed material surface in SI; `bodies` are the existing `BodyModel` objects (static, kinematic or dynamic). The constructor automatically subdivides the surface to the grid length scale. Read the resulting topology from `bridge.surface_triangles` and positions from `bridge.surface_positions`. Existing `bridge.world.set_body_target(...)` controls kinematic bodies. The current interface uses closed rigid meshes, including a box for the floor, rather than analytic planes.

Grid integration then runs through native dual-state LocalPCG, existing AL/friction, rigid6DOF blocks and DAT. `settings.sweeps` specifies outer iterations and `inner` the PCG budget (the demo uses20×5 per physicaldt). No membrane or independent mass is added to the material surface. Its 27-node interpolation and transpose condense contact into grid DOFs. A common DAT fraction per MPM component preserves the embedding; this is conservative and can limit throughput/motion in larger scenes. RF and joints are not exposed by this bridge. This is a first verified coupling, not a performance-optimized implementation.

```sh
.venv/bin/python tests/mpm/check_fem_contact.py
.venv/bin/python tests/mpm/check_coupled.py
.venv/bin/python examples/mpm_lite_contact.py --output results/mpm-lite/contact-demo
.venv/bin/python scripts/render_mpm_lite.py results/mpm-lite/contact-demo
```

The contact demo drops an elastic cube onto a static rigid box using the actual native mesh contact. It checks particle/slab penetration every physical step. A separate test checks dynamic rigid reaction, Coulomb friction, condensed operator symmetry and capture restoration. Surface resolution remains a geometric accuracy requirement; a coarse eight-corner surface can miss face-interior motion even when its vertices remain feasible. The automatic subdivision fixed this discrepancy in the tested case; general topology-changing or fractured material is not covered.


## Liquid in a hanging FEM bag

`MPMLiquid(bulk_modulus=5e4, density=1000)` selects a weakly compressible barotropic liquid with zero elastic shear modulus. Its bulk modulus is deliberately much lower than water's; this is not an incompressible-water claim. PIC transport adds numerical dissipation; no physical viscosity/cavitation model is included.

Pass `fem=bag_model` to `sim.attach_fem_contact(...)` to attach an independent SI `Model` constructed with `ShellMaterial.create_model(...)`. Its mass, membrane/bending coefficients and pinned vertices remain native FEM unknowns. Read `bridge.fem_positions` for its simulated positions. For liquid, call `sim.attach_fem_contact(fem=bag_model, inner=5)` without a material surface: all particles become dependent contact samples against bag triangles. There is no liquid elastic skin or fixed boundary topology. Point-sampled contact does not certify a continuum surface between particles.

```sh
.venv/bin/python tests/mpm/check_liquid.py
.venv/bin/python tests/mpm/check_liquid_bag.py
.venv/bin/python examples/mpm_liquid_bag.py --output results/mpm-lite/bag-demo
.venv/bin/python scripts/render_mpm_liquid_bag.py results/mpm-lite/bag-demo
```

The bag is suspended through its fixed rim. All other shell vertices are dynamic; liquid pressure loads the bag through the shared contact solve. The movie's right panel hides the front fabric for visibility only; the full mesh remains in the simulation. The trajectory records raw liquid particles, dependent surface and FEM positions. The report records containment, determinant/volume and fixed-rim errors; finite iteration completion is not a convergence certificate.

### Studio rendering (optional, separate environment)

The particle/cutaway renderer above remains the diagnostic view. To generate a continuous liquid surface and a path-traced presentation of exactly the same trajectory:

```sh
.venv/bin/python scripts/reconstruct_bag_liquid.py results/mpm-lite/bag-demo \
  --output results/mpm-lite/bag-studio/surfaces
uv venv /tmp/vertex-bag-render --python .venv/bin/python
uv pip install --python /tmp/vertex-bag-render/bin/python bpy==4.3.0
/tmp/vertex-bag-render/bin/python scripts/render_bag_studio.py results/mpm-lite/bag-demo \
  --output results/mpm-lite/bag-studio --width 1280 --samples 32
ffmpeg -framerate 30 -pattern_type glob -i 'results/mpm-lite/bag-studio/studio-*.png' \
  -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart \
  results/mpm-lite/bag-studio/video.mp4
```

The renderer requires an NVIDIA OptiX device and installs outside the solver environment. `--frame 80 --width 960` renders a preview. Default stride2 samples the60Hz trajectory at30Hz; the movie plays at physical speed. Reconstruction uses2.5mm voxels,8mm density smoothing and16 Taubin display-smoothing iterations; each closed surface is volume-matched to the saved physical volume. It is not solver collision geometry. Thin-film shading, cyan liquid tint, seams and rigid support hardware are presentation choices; the hardware represents the fixed rim, with no separately simulated cable dynamics. No wave animation, mesh subdivision or change of FEM positions is applied.
