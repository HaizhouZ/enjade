# Solid fracture and material validation

```python
from enjade import FiberMaterial, Model, Plasticity, Simulation, Topology

sheet = FiberMaterial().box([.15, .15, .12], divisions=16,
                         plasticity=Plasticity(yield_strain=.002, yield_angle=.06))
sim = Simulation(sheet)
sim.enable_graph()
sim.step()
editor = Topology(sim)
event = editor.cut([.075, 0, .12], [1, 0, 0], radius=.04)
sim.step()
# Poll between accepted steps for a tensile crack, with a finite blade radius.
event = editor.fracture(critical_strain=.04, radius=.03)

solid = Model.mesh([[0,0,0], [.1,0,0], [0,.1,0], [0,0,.1]],
                   tets=[[0,1,2,3]], solid=(1e5,.3,0),
                   plasticity=Plasticity(yield_stress=1000, hardening=3000))
```

The solid uses multiplicative J2 plasticity with an isochoric plastic
part. The inverse plastic deformation is carried in the inverse rest map.
The deviatoric Kirchhoff trial stress is μ dev(bₑ). Radial return scales
the principal stress differences and solves for a common squared-stretch
shift preserving the determinant. Linear isotropic hardening uses the
equivalent plastic log-strain increment. The update is split after an
accepted step. Inspect `world.reference_snapshot()["equivalent_plastic_strain"]`.
The strain-and-angle law remains available for rods and shells.

The carton uses a continuous FEM shell with welded panel seams and
two reinforcement directions per triangle. The shell nodes carry all
displacements. The longitudinal direction runs up each wall and along
the x axis on the base. The paper example uses 16 intervals per side.

`cut` processes a plane or finite disk in the current pose. Crossing
edges are bisected in a consistent order. Nodes on opposite crack lips
are duplicated inside the disk. Shell cuts can snap to avoid children
narrower than collision thickness. Child rest maps inherit elastic
deformation, previous creases and accumulated hardening. Child volumes
and shape functions supply a nodal mass estimate. The transfer then
balances the endpoint masses so that interpolated fields integrate to
their original values. Loads are partitioned by shape functions. Each
original connected component balances its own opening and spin. A mesh
with free DOFs retains its clamps. A fully prescribed component moves
with its targets. See [opening checks](../material-usage.md#paper-interfaces-and-fracture)
for the supported collision geometry. The new reset pose has the new topology.
The host event [transfers surviving contacts](../contracts/mpm-fem-contact.md#contact-state-across-a-topology-event),
rebuilds the BSR incidence and recaptures a prior step graph. Reacquire
world views after an event. Device-owned runs must end
before cutting. For a strain-based mesh failure, `fracture` initiates one
feasible crack in descending order of the ratio of principal tensile log
strain to the scalar or per-element threshold. It
requires explicit polling. In FEM the crack stays in the original
component of that element. This is a local initiation rule without
fracture-energy regularization.

In a coupled FEM and MPM world the cutter acts on the deformable mesh
and carries the accepted particle state forward. Use `material="mpm"` to select a
particle cut in a mixed world. [Separate particle fields](../mpm-lite-usage.md)
support through cuts and partially linked interfaces. The blade may
translate within its plane at the accepted pose. Elastic surface cuts
cap simple star-shaped contours. A finite surface notch needs a blade
tip inside the body. Sweeping an explicit MPM skin, mixed shell/tet
cuts, arbitrary nonmanifold caps and
continuous cutting during a captured device run remain unsupported.

```sh
python examples/material_fracture.py --output results/material-fracture
python -m pytest -q tests/test_fracture.py tests/test_mpm_coupling.py
```

The load and cut clips are independent. The cut clip imparts 0.12 m/s
to the detached half. It does not measure fracture-induced recoil.
The historical filled network has been retired. Its measurements do
not describe the current FEM carton. Mimserver w23 results below give median step time and a single event
including replacement and graph capture. Vectorizing intact elements
and hinge transfer reduced the carton event from 97.4 to 53.2 ms.

| Model | Nodes | Step ms | Cut ms | Initial / loaded / unloaded length mm |
|---|---:|---:|---:|---|
| J2 bar | 160 | 0.83 | 36.2 | 144 / 172.54 / 164.04 |
| Filled network | 1,313 | 0.84 | 53.2 | 120 / 122.86 / 122.04 |
| Rod | 39 | 0.69 | 33.6 | 200 / 207.24 / 204.98 |

## Rod, paperboard and FEM

The original comparison used main at `c20c80e` on mimserver GPU 3.

```sh
python examples/fiber_plasticity.py --output results/plastic
python examples/fiber_plasticity.py --elastic --output results/elastic
python -m pytest -q tests/test_fiber_plasticity.py tests/test_mpm_coupling.py
```

Both examples use unit-coordinate Hybrid DAT, 240 steps at 1/240 s,
5 sweeps and 5 PCG iterations. Medians of ten-step blocks after warmup
were 1.02 ms for the plastic 12-section rod and 1.15 ms for the open
carton. Elastic controls measured 0.79 and 1.10 ms. The deliberately
soft carton buckled after landing, reaching a maximum 3.12 rad rest
angle change. This demonstrates severe folding. For stiffer paperboard
set the separate plate rigidity as in the [material guide](../material-usage.md).

A separate zero-gravity test pulls the rod end with 0.32 N and a stiffer
carton rim with 20 N for 24 steps, then releases each for 216 steps.
Local residual extensions were approximately 0.56 and 0.66 mm. Elastic
controls returned within 0.02 mm of their initial lengths. Other tests
cover an analytic fiber force, zero reinforcement, a signed crease,
shell and tet principal strain return, reset isolation and serialization.
The rod's cross section is compliant. Material parameters are illustrative
and require calibration for a specific rope or carton.
