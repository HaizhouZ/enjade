# Cloth, shell, rod, fiber and ABD materials

## One solid system

Use `SolidSystem` to compose an SI world from a FEM model or bonded plies,
a Cosserat strand or bundle, and an MPM domain. Any of the three may be
omitted. The same `step`, `reset` and `topology` entry points work across
these combinations. The system drives the existing Simulation or CudaRod
and adds bond forces when needed. Rebuild the checkout's native modules
with `cmake --build build/cmake --target rod cohesion` after updating.

```python
import numpy as np
from enjade import (CosseratMaterial, MPMAlgo, MPMClay, MPMSettings,
                    ShellMaterial, SolidSystem)

q = np.array([[.20, .20, .22], [.28, .20, .22],
              [.20, .28, .22], [.28, .28, .22]])
sheet = ShellMaterial(thickness=.0003).create_model(q, [[0, 1, 2], [1, 3, 2]])
strand = CosseratMaterial().create_rod(np.linspace([.16, .31, .40], [.36, .31, .40], 13))
cfg = MPMSettings(nodes=17, spacing=.04, dt=.001, sweeps=5)
x = (np.indices((4, 2, 2)).reshape(3, -1).T - [1.5, .5, .5]) * .009 + .31
clay = MPMAlgo(x, .008**3, material=MPMClay(), settings=cfg)
system = SolidSystem(fem=sheet, rod=strand, mpm=clay)
system.set_forces(np.zeros_like(q), material="fem")
system.step()
system.topology.cut([.31, .31, .31], [1, 0, 0], material="mpm", gap=0)
system.step()
print(system.time, system.mpm.fragment_count, system.positions("rod").shape)
```

* Configure plasticity on the input material or mesh. Pass a `BondedSheets`
  object directly as `fem` to include its damage law. The material-specific
  yield criteria and units are unchanged.
* Supply an unbound MPM domain. For explicit collision skins also specify
  `mpm_surface=(vertices, triangles)`. The system inherits time step,
  gravity and outer sweep count from MPM when present. Otherwise the
  default step is 1/240 s, gravity is (0, 0, −9.81) m/s² and sweeps are 10.
  The default inner PCG budget is 5. Time step and gravity must match MPM.
* Read `system.positions(material)` and `system.velocities(material)`
  in material order. Rod rows represent section centers. MPM rows
  represent particles. For contact diagnostics only, use
  `system.world.model.material_slice(material)` to index the current packed
  surface. Ranges change on edits. Never cache them across a cut.
* `system.set_forces(array, material="rod")` preserves gravity and
  torques. Use `material="fem"` for independent FEM node loads.
  `system.world.set_targets(array, material="fem")` and
  `system.world.set_kinematics(q, v, material="fem")` operate on that same
  range. These commands do not drive MPM grid nodes.
* Use `system.topology.cut`, `fracture` or `tear` between steps as described
  below. The editor rebinds the interface history immediately after a
  successful change. Reacquire the current `system.world` and `system.mpm`
  after edits. `system.reset()` clears the elapsed time and interface damage
  on the **current** topology and keeps the event log.
* This host interface owns one world. Use one owner per particle state and
  per bond history. Advance only the owner. Native multi-world and captured
  multi-step workflows remain separate.

## Cosserat rod with independent section rotations

See [kinematics and limits](math/cosserat.md). Use `CudaRod(rod, dt)` for
free motion and `system.set_load(forces=..., torques=...)` for loads in N
and N m. Angular velocity uses rad/s. Optional `yield_strain` is dimensionless.
`yield_curvature` and `yield_twist` use inverse metres.

Build the `rod` CMake target and install the Python `rod` extra. The following
example starts from a fresh rod. The CUDA graph owns the live state until
`download()` copies it to the host. Keep using `check()` at synchronization
boundaries. After failure reset before continuing.

```python
import numpy as np
from enjade import CosseratRod, CudaRod

rod = CosseratRod(np.linspace([0., 0., .035], [.2, 0., .035], 11))
system = CudaRod(rod, .004, ground=True, iterations=8)
for _ in range(60):
    system.step()
system.download()
print(system.fit_error)
left, right = system.cut(4, .5, gap=.0015)
system.step()
system.download()
```

`set_load(forces=..., torques=..., gravity=...)` sets persistent rod loads.
Use `mesh=sheet` with a deformable SI model or `obstacles=bodies` with
triangulated static bodies. For articulated bodies add `joints=joints` and
`ground=True`. With the low-level CudaRod constructor, the
mesh defaults to the MPM gravity if present, otherwise zero. Set
`mesh_gravity` to override it, subject to matching MPM. The strand's own
acceleration follows its load command. The tube prediction removes the
mesh gravity increment before the shared solver adds it back.
`contact=True` enables self-contact without a ground plane. One bundle
shares one material. Use `system.cut` or `system.fracture(critical_strain)`
between accepted steps. The new graph remaps point loads, recomputes body
loads from mass and preserves unambiguous plane history. For mesh
contacts, the other strands, unaffected obstacles and independent
materials retain matching contacts. The split strand is fitted to new
section frames and its mesh contacts are detected again. A blade can also
use `Topology(system).cut(point, normal, index=strand)`. The default
opening depends on contact clearance. Self-contacting tube cuts require
a positive opening. The clearance test runs before graph replacement.
For a positive gap, each free half translates. On a supported half,
the translation falls linearly in reference arc length from the new tip
to the nearest clamp, then vanishes. Tip displacements are balanced by
the mass weighted by these profiles. The cut retains elastic strain, center of mass and total
linear and angular momentum. Each strand retains the mean velocity
obtained by interpolating its section velocities and weighting by its new
masses. The kinetic energy can change. Opening
directly at a pinned section or reversing a clamped segment raises an
error. See the [section momentum balance](math/cosserat.md#cut-momentum).
The CPU-only `rod.cut` returns detached pieces and leaves any existing
GPU system unchanged. For bundles with at most 32 sections per strand,
`mixed_precision=True` uses float in the short block tridiagonal solve.
The default remains double precision.

## Editing a coupled solid world

Use a single `Topology` object for the lifetime of the bundle. In
`CudaRod(rod, dt, mesh=mesh, mpm_skin=(m, points, faces))`, the mesh
may be a shell or a tet solid. Use `(m, None, None)` for plastic MPM
particle contacts. Edit the owning bundle between accepted steps.
Reacquire `system.simulation.world` after a committed event.

```python
from enjade import Topology

editor = Topology(system)
change = editor.cut(point, normal, radius=radius, gap=gap, material="fem")
if change is not None:
    print(editor.events[-1].material)
system.step()
system.download()
```

| Target | Selector | Supported operations |
|---|---|---|
| Cosserat strand | `material="rod"`, `index` selects the strand | Blade and tensile fracture |
| Independent shell or tet mesh | `material="fem"`, `index=0` | Blade and fracture, plus directional tearing on shells |
| MPM solid | `material="mpm"`, `index=0` | Blade and fracture, including ligament failure on particle contacts |

A blade call addresses one material. The default target in a rod bundle
is the strand. The standalone simulation default selects FEM when present.
The event counts describe strands, independent FEM vertices or connected
MPM fragments. `tear` defaults to the independent shell. The common
editor records accepted changes only. A miss returns `None`.

For mixed closed skins, use a through cut and a positive opening with
self-contact. A swept disk requires particle contacts on the MPM side.
The [mixed topology tests](../tests/test_solid_events.py) exercise all
three selectors in `test_mixed_bundle_material_sequence`. See
[the contact contract](contracts/mpm-fem-contact.md#contact-state-across-a-topology-event)
for history and field assignment.

## Paper interfaces and fracture

The [solid examples](../examples/solid_materials.py) save trajectories
in a new output directory. The carton uses a fiber-reinforced shell.
The beam cases compare elastic and J2 plastic responses under the same load.

```sh
python examples/solid_materials.py results/solids rope crush tear elastic j2 tetj2 clay snow
```

`Topology(sim).tear(fracture_energy=(longitudinal, transverse))` takes
line energies in J/m and tests the recoverable axial energy along mesh
edges. Each call can advance one increment. Repeat after accepted steps.
With rigid obstacles, a committed mesh cut migrates the current rigid
pose, velocity, target, external force and joint controls. Reacquire the
world and the model after a remesh. The new rest mesh defines the reset
topology. The initial rigid configuration still comes from the body
definitions. Each pre-cut connected piece balances its own mass, opening and spin.
The [shared transfer](contracts/mpm-fem-contact.md#fem-mass-and-momentum)
also preserves the inherited linear momentum of each disconnected child.
Repeated mesh cuts and saved models keep material coordinates separately
from the opened geometry. A rod or MPM rebuild carries plastic history
of an unchanged FEM mesh into the reset state.
A stress-initiated mesh fracture or tear is confined to the connected
component of the failed element. An explicit blade can cut several
components. A disconnected piece outside the cut keeps its position and
velocity.

For FEM, fiber shells and CUDA rods, external nodal forces stay on their
original material points. A cut between two nodes gives the new tips zero
point load. Copies of a node on the blade share its force in proportion to
their new masses. The same rule applies to rod couples. For a nodal
interpolation matrix A, the new load satisfies Aᵀ f_new = f_old. This
preserves virtual work for every interpolated displacement. A nonzero
opening can move the force application point and thus change its moment
about a fixed origin. Gravity continues to act on all mass. Recompute
distributed pressure or traction on the new faces when required.

On a partially clamped piece both the current pose and the target of each
clamp stay fixed during opening. One-sided clamping puts the entire gap
on the other half of a through cut. With grips on opposite sides,
a harmonic displacement field extends the lip motion to the clamps in
material space. This applies to triangle shells, fiber shells and tets.
An imposed gap still changes strain and can trigger plastic flow.
An energy-driven edge tear stops at a clamped vertex. A fully prescribed
component retains its prescribed-motion behavior, including the opening
in the new targets.

The event checks support planes and sweeps the opening against other
pre-cut mesh components, rigid triangles and MPM contact samples or skin.
With self-contact enabled, it also checks the opening against the same
mesh. Only disjoint vertex-triangle and edge-edge features can collide.
Duplicated crack lips start coincident. Their clearance requirement grows
from zero to the full contact thickness during the opening.

A direct blade edit raises `ValueError` before replacing the world if it
would split a pinned section, reverse a child or violate clearance.
Automatic mesh fracture and tearing consider supercritical candidates in
descending order of normalized load. A blocked candidate leaves the state
unchanged. The search advances to the next candidate with the requested
gap intact. A return value of `None` can mean all candidates were blocked.
Invalid input and solver failures propagate to the caller.

The conservative test can reject safe motion. It assumes fixed obstacles
and a linear opening between the interpolated pose and the stored endpoint.
It does not support analytic rigid primitives or simultaneous motion of the
blade and obstacles. After a successful edit the normal contact solver resumes.

For J2 tetrahedra, `Topology(sim).fracture(plastic_limit=...)` tests
accumulated equivalent plastic strain. Through fractures can specify
`minimum_span` in metres to limit refinement.

Use `FiberMaterial.box()` for all cartons. The FEM shell vertices carry
the displacement degrees of freedom. The two reinforcement directions
are part of the in-plane constitutive law. Creases use shell hinges.
The model does not resolve individual fibers or corrugations.

## Bonded shell layers

Use `BondedSheets.from_layers` for two or more ordinary or reinforced
FEM shells. Supply SI models from the negative to the positive side of
the surface normal, with matching face order, shared planes, contact and
plasticity settings. Give each ply its own material properties and pins.
The following flat example uses a normal in the positive z direction.

```python
import numpy as np
from enjade import (BondedSheets, CohesiveLaw, ShellMaterial,
                    Simulation, SimulationCfg, Topology)

q = np.array([[.2, .2, .22], [.28, .2, .22],
              [.2, .28, .22], [.28, .28, .22]])
tri = [[0, 1, 2], [1, 3, 2]]
material = ShellMaterial(thickness=.0003)
plies = [material.create_model(q + [0, 0, h], tri) for h in (0., .003)]
law = CohesiveLaw(stiffness=1.e5, strength=200., toughness=.75)
layer = BondedSheets.from_layers(plies, law=law)
sim = Simulation(layer.model, cfg=SimulationCfg(dt=.000125, gravity=(0, 0, 0)))
sim.enable_graph()
layer.step(sim)
editor = Topology(sim)
editor.cut([.237, .24, .22], [1, 0, .4], gap=.0015)
layer.rebind(sim)
print(layer.area @ law.damage(layer.peak).mean(axis=1))
layer.step(sim)
```

The printed integral is damage-weighted area in m². Use
`layer.step(system)` in place of a direct step, including when the system
is a `CudaRod` with `mesh=layer.model` and an optional MPM domain. Use
`layer.reset(system)` to clear damage on the current topology. A step or
reset rebinds automatically. The constructor `BondedSheets(material, q, tri,
gap=.003, law=law)` also builds a flat pair. Import both `BondedSheets` and
`CohesiveLaw` directly from `enjade`.

The built-in interface law evaluates traction and damage on CUDA. Rebuild
with `cmake --build build/cmake --target cohesion` in a configured checkout.
Use `layer.step(system, backend="cpu")` to compare the NumPy reference.
Custom laws use NumPy by default. The interface remains explicit in time
and the host owns one world's writable damage history. Check time step
sensitivity and include host synchronization when reporting timings.
See [equations and transfer limits](math/shell-cohesion.md) and the
[carton test](records/solid-status.md#分层壳与混合切割).

## Rope, carton and plasticity

For reinforced FEM shells, stress-based J2 plasticity
and runtime cuts, see the [material and fracture guide](records/solid-fracture.md).

```python
import numpy as np
from enjade import FiberMaterial, Plasticity, RodMaterial, Simulation

flow = Plasticity(yield_strain=0.01, yield_angle=0.04, rate=50)
rod = RodMaterial(radius=0.004, young=2e6, shear=2e5, density=750)
line = np.linspace([0, 0, 0.25], [0.2, 0, 0.25], 12)
rope = rod.create_model(line, pinned=[0], plasticity=flow)
paper = FiberMaterial(young=1e6, longitudinal=5e6, transverse=1e6,
                      bending_modulus=0.002)
carton = paper.box([0.15, 0.15, 0.12], origin=[0, 0, 0.03],
                   planes=[[0, 0, 1, 0]], plasticity=flow)
sim = Simulation(rope)
sim.enable_graph()
sim.step()
line = rod.centerline(sim.worlds[0].positions())
history = sim.worlds[0].reference_snapshot()
```

Each rod section has three vertices on a circle of the specified radius.
Parallel transport defines the initial frames. Axial fibers stretch
differentially in bending, and the skin carries shear in twist. The
section can deform. There is no independent twist coordinate. The line
mass is $\rho\pi r^2$ and the contact surface is the capped triangular
mesh. Pinning a section fixes all three vertices. Avoid repeated points,
sharp reversals and turns tighter than the radius.

For arbitrary sheets, use `paper.create_model(vertices, faces, direction=axis)`.
Supply one 3D vector or one per triangle with nonzero tangential projection.
The second axis is perpendicular in the rest plane. Each fiber adds
$Et(\|Fa\|^2-1)^2/8$ per rest area with extra modulus $E$ in Pa, thickness
$t$ and unit material direction $a$. Assembly uses its exact force and
a positive semidefinite Gauss–Newton tangent. Setting both moduli to zero
disables reinforcement. The carton shares vertices along all seams, with
vertical wall fibers and X-oriented base fibers. Use `closed=True` for a
lid. Specify plate rigidity separately to represent stiff paperboard.
Very soft panels may buckle and fold under their own weight.

Pass `plasticity=flow` to `Model.mesh` (including tets), shell, fiber or
rod construction. Omit the law for elasticity. Each accepted step relaxes
the excess of each absolute principal log stretch over `yield_strain`
by a fraction $1-\exp(-\mathrm{rate}\,dt)$. Hinge rest angles use the
same rule with wrapped signed differences and `yield_angle` in radians.
Omitting either threshold disables that mode. Flow can change rest
volume. Particle masses and shell integration areas stay fixed.
Tetrahedral assembly computes the integration volume from the current
inverse rest matrix, so volumetric plastic flow also changes that weight.

The live inverse rest matrices and angles belong to each world.
`sim.reset([0])` restores world zero. Model serialization stores the
initial model and law. Use `reference_snapshot()` for live history.
Independent meshes use the native Hybrid DAT path with unit coordinates.
Use native FEM without PD cloth or a fixed coarse basis for plasticity.
See [measurements and controls](records/solid-fracture.md#rod-paperboard-and-fem).

### Directional paper and cutting

```python
from enjade import FiberMaterial, Plasticity
from enjade import Topology

law = Plasticity(fiber_yield=(.02, .06), yield_angle=.12,
                 crease_softening=1.5, rate=80.)
paper = FiberMaterial(longitudinal=5e6, transverse=1e6,
                      bending_modulus=.002)
carton = paper.box([.15, .15, .12], plasticity=law)
```

`fiber_yield` sets longitudinal and transverse log strain limits. It
replaces the principal strain option. Each return rescales the two material
columns without changing their angle. A hinge's stiffness is multiplied
by `exp(-crease_softening * abs(plastic_angle_increment))`. Use
`scores=[(i, j, .4)]` when building a sheet to give an interior edge
40% of the initial bending and damping coefficients. The edge IDs refer to
the original vertices. Cut children inherit the current hinge coefficients.

Between accepted, synchronous steps call `Topology(sim).tear((.018, .05))` for
one local increment. The most overloaded material axis breaks, with the
crack tangent along the remaining deformed axis. The thresholds here are
elastic log strains. Under slow loading a threshold above the yield limit
may never be reached. For a prescribed blade use `Topology(sim).cut(point, normal)`.
For tetrahedra use `Plasticity(yield_stress=1000, hardening=3000)` in Pa
and `Topology(sim).fracture(critical_strain)`. These operations rebuild the mesh on the host.

## Cloth and shell materials

Declare cloth meshes, planes, and optional URDF robots inside `SceneCfg`. Meshes and materials can be reused across multiple cloth instances. Select pinned regions in local coordinates via `pin_where`.

```python
from enjade import ClothCfg, ClothGridCfg, ContactSettings, PlaneCfg, SceneCfg, ShellMaterial, Simulation

scene = SceneCfg(
    cloth={"cloth": ClothCfg(
        geometry=ClothGridCfg(size=0.37, vertices_per_side=41),
        position=(0.385, 0.005, 0.0005),
        material=ShellMaterial(
            young=1e6, poisson=0.25, thickness=0.0002, density=800,
            membrane_damping_time=0.001, bending_damping_time=0.01,
        ),
    )},
    planes={"ground": PlaneCfg()},
    contact=ContactSettings(radius=0.0005, margin=0.001),
)
simulation = Simulation(scene)
```

EnJade computes triangle masses, lumped vertex masses, membrane coefficients, bending stiffness, mesh-dependent edge weights, and material damping automatically—do not mutate `model.data` manually. By default, bending stiffness is derived from Young's modulus, thickness, and Poisson's ratio; to specify fabric bending independently, pass `bending_modulus` (N·m) explicitly without affecting membrane stiffness or mass. Damping is a physical material parameter and does not scale automatically with the iteration budget.

All inputs are interpreted in SI units; convert a model to centimeters with `scene.to_model().to_length_unit("cm")`. Here `density` is volumetric mass density. The geometry helper `rectangular_cloth_mesh` does not accept material or mass parameters.

Currently only native stable Neo-Hookean membrane and dihedral bending models are supported (`model="stvk"` raises an error rather than silently falling back). 3D rest vertices define the stress-free reference geometry without separate UV rest metrics. Contact uses the global `ContactSettings`; physical shell thickness does not implicitly alter the contact radius.

The canonical Franka cloth material configuration lives in `configs/franka/cloth.json`. Pass `--material path/to/config.json` to override it; run records store the full config, SHA-256 hash, and effective material inputs. The legacy relative `--bending-scale` flag was removed in favor of explicit `bending_modulus`.

```sh
.venv/bin/python examples/franka_cloth.py --material configs/franka/cloth.json --output results/franka-cloth
.venv/bin/python -m pytest tests/test_material_api.py
```

### Fixed-Parameter Mesh Refinement

In `examples/franka_fold.py`, `--grid 41` / `--grid 75` changes only mesh resolution while keeping `configs/franka/fold-cloth.json` material parameters, 37 cm geometry, contact radius, control, `dt`, and iteration budget unchanged. Mass is lumped by reference area, membrane energy is integrated over reference triangle areas, and bending weights scale by reference edge length and adjacent areas.

Full grasping behavior still depends on per-contact AL coefficients, collision geometry sampling, dihedral discretization anisotropy, and finite-iteration residuals; fixed iteration budgets do not imply resolution-independent error.

Area-scaled contact can be opted into with `ContactSettings(reference_area=25e-6)` (in m², automatically scaled on unit conversion). All resolutions share the same explicit `reference_area` rather than deriving it from vertex count (`0` keeps the default path). Currently supported for shell + rigid dual-state PCG; enable in the folding example via `--contact-reference-area 0.000025`.

## Affine Body Dynamics (ABD) Materials

Like `ShellMaterial`, ABD bodies are constructed from an `AffineMaterial`:

```python
from enjade.model.materials import AffineMaterial
from enjade import Simulation, SimulationCfg, SolverSettings

material = AffineMaterial(orthogonality_energy=1e5)  # J (matches default)
body = material.create_body(
    vertices,                 # m, local coordinates centered at COM
    faces,
    mass=0.1,                 # kg
    inertia=inertia_matrix,   # kg·m², 3x3 inertia about COM
    translation=(0, 0, 0.15),
    quaternion=(1, 0, 0, 0),  # w, x, y, z
    velocity=(0, 0, -1),      # m/s
    angular_velocity=(0, 0, 0),  # rad/s
    mode="dynamic",
    name="block",
)
model = model.with_bodies([body])
simulation = Simulation(model, cfg=SimulationCfg(solver=SolverSettings(affine_bodies=True)))
```

The orthogonality energy is $c \|A^\top A - I\|_F^2$, where `orthogonality_energy` is $c$. To convert from stiffness $\kappa$ (Pa) and reference volume $V$ (m³):

```python
material = AffineMaterial.from_stiffness(stiffness=2e9, volume=0.04**3)
config = material.to_dict()
material = AffineMaterial(**config)
```

Mass, inertia, and geometry are always specified per body (never inferred from surface meshes). Unit conversion to cm scales $c$ by $100^2$. Regression test: `.venv/bin/python -m pytest tests/test_affine.py`.
