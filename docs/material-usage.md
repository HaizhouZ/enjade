# Cloth, shell, solid, rod and ABD materials

## Creating a material scene

Pass a `SceneCfg` to `Simulation` to combine cloth, FEM, rods, MPM and water.
Follow the [build guide](build.md) to compile the CuTe kernels.

```python
import numpy as np
from enjade import (ClothCfg, ClothGridCfg, MPMCfg, MPMClay, MPMSettings,
                    RodCfg, SceneCfg, Simulation)

x = (np.indices((4, 2, 2)).reshape(3, -1).T - [1.5, .5, .5]) * .009 + .31
scene = SceneCfg(
    cloth={"sheet": ClothCfg(geometry=ClothGridCfg(size=.06, vertices_per_side=4),
                              position=(.2, .2, .22))},
    rods={"rope": RodCfg(centerline=np.linspace([.16, .31, .40], [.36, .31, .40], 13))},
    mpm={"clay": MPMCfg(positions=x, rest_volumes=.008**3, material=MPMClay(),
                        settings=MPMSettings(nodes=17, spacing=.04, dt=.001, sweeps=5))},
)
sim = Simulation(scene)
sim.step()
sim.topology.enable_fracture("mpm", fracture_energy=1.0)
sim.step()
print(sim.time, sim.mpm.fragment_count, sim.positions("rope")[0].shape)
```

Use `fem=model` or `fem=bonded_sheets` instead of `cloth` for a prepared SI
mesh. Read it as `sim.positions("fem")`. Named positions and velocities
include the environment axis. Rod samples are section centers, including
both descendants after a cut. MPM samples are material particles.
Use `sim.set_forces(array, material="rod")` for all sections or
`material="fem"` for independent FEM nodes. Use `sim.world.set_targets`
and `sim.world.set_kinematics` for FEM commands. Reacquire `sim.world` and
`sim.mpm` after edits. Reset keeps the current topology and event log.

```python
from enjade import STFLIPCfg, STFLIPSettings

water = STFLIPCfg(positions=[[.08, .08, .1]],
                  settings=STFLIPSettings(box=(.2, .2, .2), dt=.002,
                                          spacing=.008, particle_spacing=.004, radius=.001))
sim = Simulation(SceneCfg(fluids={"water": water}))
sim.step()
print(sim.positions("water")[0])
```

### Multiple environments

Compile the scene once to create independent copies with the same initial
layout. A model archive stores model inputs. Live frame counters, solver
history and topology event logs belong to the simulation.

```python
from enjade import Model

model = scene.to_model()  # the cloth, rope and clay example above
model.save("scene.npz")
sim = Simulation(Model.load("scene.npz"), num_envs=8)
sim.step()
sim.reset([1, 4])
assert [w.frames for w in sim.worlds] == [1, 0, 1, 1, 0, 1, 1, 1]
sim.set_forces(np.zeros((13, 3)), material="rod", env_ids=[1])
sim.topology.enable_fracture("mpm", env_id=1, fracture_energy=1.0)
print(sim.worlds[1].topology, sim.positions("clay", device="cuda").shape)
```

Use `sim.worlds[env_id]` to read an individual environment or issue commands.
The singular shortcuts `sim.world`, `sim.rod`, `sim.mpm`, `sim.flow` and
`sim.bonds` require one environment. Dense reads require matching sample counts. For different
topologies, use packed reads with CPU or CUDA storage. Reacquire edited
worlds before using their views.

```python
values, offsets = sim.positions("rope", packed=True)
rope_in_env_1 = values[offsets[1]:offsets[2]]
sim.set_forces(np.zeros_like(values), material="rod", packed=True)
```

Packed loads concatenate all sections or independent FEM vertices in
ascending selected environment order. Rod edits use `strand` within a
world.

Use `run = sim.capture_run(record=5)`, then
`run.launch([2] * sim.num_envs).result()` and inspect
`run.records[1].samples["rope"][2]`. Adaptive fluid coupling evaluates
the relative residual and Aitken relaxation in a CUDA graph loop. Conservative
correction is for an isolated fluid and solid with no external wall impulse.
Use `sim.execution_report()` to inspect concurrency and resource budgets.

Each world uses the same frame scheduler for ordinary steps and captured
runs, including worlds containing only fluid. MeshBudget divides GPU work
among concurrent worlds. At high concurrency the scheduler runs assembly
stages in sequence within each world to avoid nested stream forks.
The worker counts in the report are CUDA block budgets. Kernels loop over
the remaining rows, so reducing the budget preserves the full domain.
The MPM report includes `numeric_grid`, the number of blocks assembling
mixed sparse rows. It is zero for grid-only solves. Rod `assembly_workers`
and `workers` describe section assembly and PCR respectively. Small
concurrent mesh searches can use direct BVH traversal and a single
page size while retaining incremental contact caching.

Cooperative solves retain their required launch groups and shared-memory
limits. Single-block reductions and scans keep their synchronization
layout. A reset across worlds can use a device wave, while a checkpoint
during a coupled solve uses that world's share.

Rigid bodies, FEM, rods and MPM share the solid solve. The MPM material
product remains matrix-free and rods use section blocks. ST-FLIP advances
its own pressure grid and exchanges motion and reaction forces with
the solid solve through the fluid coupling stages.

In a rod scene without MPM, analytic shapes or moving bodies require
`SolverSettings.mesh_hybrid()` with unit coordinates. The section markers
must advance together, which requires the affine body and joint/point DAT
options. Simulation rejects incompatible settings before binding a world.
The standalone `CudaRod` constructor selects these options automatically.

### Fluid contact

ST-FLIP shares the mesh tree ordering, Morton groups and spatial hash with
the solid contact search. MeshBudget schedules queries over blocks of
4 × 4 × 4 MAC cells. The resulting cell lists serve transfer visibility,
pressure boundary conditions and particle advection. Cached lists include
a displacement allowance and are rebuilt when either wall pose exceeds it.

During advection the solver checks each CFL segment against the swept wall
triangles in its starting cell. Conservative advancement includes the
particle radius, with up to 32 distance evaluations per triangle. The
response projects the endpoint against the moving contact witness and
returns the normal impulse through its barycentric weights. Each segment
allows up to four contact corrections. Thin gaps, simultaneous contacts
and degenerate triangles can still leave unresolved overlaps.

#### Limitation of partitioned fluid–solid coupling

With the default `coupling_iterations=1`, Hybrid DAT accepts the solid
motion first. ST-FLIP uses that motion as a prescribed boundary and returns
pressure and contact impulses to solid velocities. These impulses cannot
revise the solid displacement already accepted for this step. For example,
a piston can advance too far into a sealed, liquid-filled chamber before
the pressure response slows it down.

Increasing `coupling_iterations` lets the solid predictor use the previous
trial's reaction within the same time step. Fluid particles still impose
no direct constraints on the solid DAT step. These iterations repeat the
same time interval and do not advance the fluid clock multiple times.

### Sharing a domain

Each environment owns one MPM grid and one ST-FLIP pressure grid when
configured. Supply named objects as separate entries of `mpm` or `fluids`.
Give MPM grid settings on one entry or repeat identical settings. Fluid
entries must share all transport and grid settings. Positions and velocities
are independent inputs, and the original particle ranges remain readable
after mixing. The configuration below uses a single MPM velocity field.

```python
from enjade import MPMSnow

scene.mpm["snow"] = MPMCfg(positions=x + [.045, 0, 0], rest_volumes=.008**3,
                           material=MPMSnow(young=7e4, density=300, hardening=4))
sim = Simulation(scene, num_envs=2)
sim.step()
print(sim.positions("snow").shape)
```

Each MPM material contributes its own mass, elastic moments and plastic
history. Object names do not create collision pairs or velocity fields.
Overlapping grid supports exchange momentum and can stick. Use distinct
fragment labels for surfaces that must separate. In a shared grid, a closed
skin and particle samples may coexist. Each named skin belongs to one field.
The solid search skips same-field pairs, including across object names.

ST-FLIP uses the shared swept triangle search. Planes span the fluid box.
Boxes and convex faces are triangulated, while rounded shapes use a
spacing-dependent tessellation. Exposed MPM particles use six vertices
and eight triangles each for fluid queries only. Each octahedron approximates
the contact radius and returns its summed impulse to the owning particle.
Setting `particle_radius_ratio=0` omits these octahedra and leaves the other
fluid boundaries intact. They add no solid contact features.
A closed skin generally needs fewer fluid triangles
for a dense volume. Neither representation guarantees a watertight seal
between individual grains. Fluid feedback is partitioned and does not add
fluid unknowns to the solid DAT solve.

For a closed MPM skin, ST-FLIP projects each impulse through the current
four-node solid embedding. Nodes with mass distribute the impulse to
particles in the same velocity field according to their local mass
contributions. The APIC spin carries the moment about each particle.
An impulse with no supported node raises ST-FLIP error 8. Exposed
particles receive their own boundary impulses directly.

For cuts with water
or bonded layers, set `STFLIPSettings(dynamic_topology=True)`. Coupling
retries restore the section frames, plastic state and interface history
before applying the next impulse estimate.

Reuse a compiled model when creating separate simulations. Directly
supplied single MPMAlgo and BondedSheets instances in a single-environment
SceneCfg are live runtime handles. The step and gravity must agree across domains.

### Ownership and topology

Use `sim.step()` and `sim.reset()` for the whole scene. The material
scheduler advances the solid graph, evaluates interface loads and exchanges
impulses with the MAC grid. The managed `sim.rod` and `sim.flow` objects expose
material state, loads and diagnostics. Use `sim.graph` for capture,
`sim.topology` for edits and the owning Simulation for stepping and resets.
The standalone `CudaRod` and `STFLIP` constructors retain their own stepping,
reset and editing methods.

`model.topology` reports independent FEM vertex, strand, MPM fragment,
body, joint and plane counts for components present in the model.
`sim.topology.counts(index=0)` includes bound fluid samples and also works
on a fluid-only scene. Use `sim.flow.droplets()` for connected liquid
components. Fluid connectivity changes during transport without a solid
mesh rebuild. Bodies, joints and planes are counted but have no blade
operation.

An edit uses the selected world's current state. Layout changes migrate
contact and material history through `Simulation.replace_world` and stage
the attached interfaces before publication. An unsuccessful bind leaves the
previous graph and event log usable. In-place MPM field changes retain the
existing capture. `sim.topology.events` is shared by editors on the same
simulation. Read the current `sim.world` again after each layout change.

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
system = CudaRod(rod, .004, ground=True, sweeps=8)
for _ in range(60):
    system.step()
system.download()
print(system.fit_error)
parts = system.fracture(0.1)
system.step()
system.download()
```

`set_load(forces=..., torques=..., gravity=...)` sets persistent rod loads.
A rejected load leaves the previous forces, torques and gravity in effect,
including after a cut. Advance the complete bundle through `CudaRod.step()`.
The underlying simulation alone cannot predict or commit the rod sections.

When using `STFLIP(..., rod=system)`, call `flow.step()` and `flow.reset()`
on the fluid binding. Each step replays the complete rod contact graph once.
If the rod advances independently, reset or rebind the fluid before continuing.
With editable walls, use `flow.fracture` for automatic rebinding.
After an independent solid edit, rebind the flow.

Use `mesh=sheet` with a deformable SI model or `obstacles=bodies` with
triangulated static bodies. For articulated bodies add `joints=joints` and
`ground=True`. With the low-level CudaRod constructor, the
mesh defaults to the MPM gravity if present, otherwise zero. Set
`mesh_gravity` to override it, subject to matching MPM. The strand's own
acceleration follows its load command. The tube prediction removes the
mesh gravity increment before the shared solver adds it back.
`contact=True` enables self-contact without a ground plane. Each strand has its own
radius, stiffness, density and plastic limits. Use `system.fracture(critical_strain)`
between accepted steps. The new graph remaps point loads, recomputes body
loads from mass and preserves unambiguous plane history. For mesh
contacts, the other strands, unaffected obstacles and independent
materials retain matching contacts. The split strand is fitted to new
section frames and its mesh contacts are detected again. With self-contact enabled the default
opening separates the tips by the tube contact clearance plus a rounding
margin. The clearance test runs before graph replacement.
For a positive gap, each free half translates. On a supported half,
the translation falls linearly in reference arc length from the new tip
to the nearest clamp, then vanishes. Tip displacements are balanced by
the mass weighted by these profiles. The cut retains elastic strain, center of mass and total
linear and angular momentum. Each strand retains the mean velocity
obtained by interpolating its section velocities and weighting by its new
masses. The kinetic energy can change. Opening
directly at a pinned section or reversing a clamped segment raises an
error. See the [section momentum balance](math/cosserat.md#cut-momentum).
In a scene or contact system, `sweeps` and `inner` control the
shared FEM outer iterations and PCG budget. A coupled `CudaRod` accepts
`iterations` as an alias for `sweeps`. Conflicting budgets raise an error.
Standalone free rods use `iterations` nonlinear updates with a direct PCR
solve. Set `mixed_precision=True` to run PCR in single precision for
either the direct solve or the coupled preconditioner. Section geometry
and tangent assembly retain double precision.

A whole-world `set_kinematics` write must preserve rigid rings and pins.
Use `material="fem"` to edit only the independent FEM vertices.

## Editing a coupled solid world

Use `sim.topology` for a scene or `Topology(system)` for a standalone bundle. In
`CudaRod(rod, dt, mesh=mesh, mpm_skin=(m, points, faces))`, the mesh
may be a shell or a tet solid. Use `(m, None, None)` for plastic MPM
particle contacts. Edit the owning bundle between accepted steps.
Reacquire `system.simulation.world` after a committed event.

```python
from enjade import Topology

editor = Topology(system)
change = editor.fracture(critical_strain=0.1, material="fem")
if change is not None:
    print(editor.events[-1].material)
system.step()
system.download()
```

| Target | Selector | Supported operations |
|---|---|---|
| Cosserat strand | `material="rod"`, `index` selects the strand | Tensile fracture |
| Independent shell or tet mesh | `material="fem"`, `index=0` | Fracture, plus directional tearing on shells |
| MPM solid | `material="mpm"`, `index=0` | Fracture, including ligament failure with exposed particles and closed skins |

A fracture call addresses one material. The default target in a rod bundle
is the strand. The standalone simulation default selects FEM when present.
The event counts describe strands, independent FEM vertices or connected
MPM fragments. `tear` defaults to the independent shell. The common
editor records accepted changes only. A miss returns `None`.

[MPM contact damage](mpm-lite-usage.md) supports exposed particles and closed
skins in a shared grid. Both accumulate work in material coordinates.
The [mixed topology tests](../tests/test_mixed_topology.py) exercise all
three selectors in `test_mixed_bundle_material_sequence`. See
[the contact contract](contracts/mpm-fem-contact.md#contact-state-across-a-topology-event)
for history and field assignment.

## Paper interfaces and fracture

The [solid examples](../examples/solid_materials.py) save trajectories
in a new output directory. The carton uses a `FibericFEM` shell.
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
component of the failed element. A disconnected piece outside the cut keeps its position and
velocity.

For FEM (including `FibericFEM`) and CUDA rods, external nodal forces stay on their
original material points. A cut between two nodes gives the new tips zero
point load. Copies of a node on the fracture surface share its force in proportion to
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
material space. This applies to ordinary and reinforced triangle shells and tets.
An imposed gap still changes strain and can trigger plastic flow.
An energy-driven edge tear stops at a clamped vertex. A fully prescribed
component retains its prescribed-motion behavior, including the opening
in the new targets.

The event checks support planes and sweeps the opening against other
pre-cut mesh components, rigid triangles and MPM contact samples or skin.
With self-contact enabled, it also checks the opening against the same
mesh. Only disjoint vertex-triangle and edge-edge features can collide.
A small initial offset separates coincident faces before the ordinary
continuous contact search runs. The offset includes the collision skin
on each side. With
default settings a zero-thickness mesh opens by 0.504 mm. A finite
automatic cut leaves prescribed edges welded. An explicit positive gap
still requires any split prescribed section to admit that motion.

Automatic mesh fracture and tearing consider supercritical candidates in
descending order of normalized load. A blocked candidate leaves the state
unchanged. The search advances to the next candidate with the requested
gap intact. A return value of `None` can mean all candidates were blocked.
Invalid input and solver failures propagate to the caller.

The public DAT search limits the remaining displacement at fixed obstacle
poses. A changing closest feature can require several advances. If the
whole opening cannot be certified, the edit fails. The initialization
offset itself is outside this check. See [relative motion during an
edit](contracts/mpm-fem-contact.md#relative-motion-during-an-edit).

**Accepted-step fracture (experimental)**

Register each deformable domain before stepping. The setting is local to a
world and persists through edits. The example uses SI units.

```python
damage = sim.topology.enable_fracture("fem", env_id=0, fracture_energy=1.0)
sim.step()
print(damage.work, damage.spent, sim.topology.events)
```

Volume FEM, shells with positive contact thickness, Cosserat rods and
MPM with separate fragment fields use the same registration. Closed MPM
surfaces and exposed particles use one material damage law. Rigid contacts contribute through their signed
loads on material samples. Tool tags, rigid face normals, blade positions
and prescribed fracture times do not enter the damage law. Use a dynamic
body to let contact change the tool trajectory. A kinematic target
prescribes motion even when material resists.

FEM and rod damage use a host pass after each accepted synchronous step to
remove best-fit rigid motion per component and compute deformation work.
MPM uses radial differences between material neighbours on the GPU.
For patches with positive net work, the material determines the opening normal.

- Tetrahedra rank internal face normals and shells rank interior edge co-normals by positive normal traction weighted by positive nodal work.
  Stress uses the current elastic reference and includes shell fibre stresses.
  With no interior facet, the dominant tensile direction is used.
  Under confined compression in a solid, the span of the loaded patch
  and its resultant force can define the opening plane. An isolated
  point or an isotropic stress alone cannot select this plane.
- MPM fits a local profile from the accepted contact patch and relative
  motion. It uses elastic stretch for a degenerate contact. See the
  [particle fracture contract](contracts/mpm-fem-contact.md#partial-particle-cuts).
- Rods require tension on part of a loaded section from stretch or bending.
  The section orientation follows the Cosserat directors.

For FEM, disconnected loaded patches are evaluated separately. Eligible work
accumulates in a rotating directional tensor. A linear weight that falls
to zero one sample spacing away from the proposed opening plane limits
the work available to that crack. Volume FEM splits existing facets in
the incident material elements. Surviving tetrahedra retain their J2 history.
Compression and friction can contribute work in a patch under tension. A blunt tool
can also cause fracture. Contact discretization affects the loads, and FEM
mesh orientation affects which planes are available. A crack can propagate
across the tool path.

In volume FEM, contact initiates a crack. Once a pair of open faces
shares a welded edge or vertex, internal loading can extend the crack
even after the tool leaves. The matching corners come from the material
reference, so a deformed opening does not need a proximity tolerance.
Damage on the two banks of a live crack is evaluated at its front.
Both banks still participate in ordinary contact.

The front uses a local energy estimate. Each incident tetrahedron contributes
a quarter of its reference volume. The tensile and shear traction terms
are weighted by the corresponding elastic compliances. For J2 solids the
estimate also includes accumulated plastic work weighted by the squared
ratio of current tensile traction to flow stress, clamped to [0, 1].
Plastic history alone cannot advance an unloaded crack. Dividing the
volume contribution by the element width across the crack estimates
the new area. This is a mesh-dependent damage criterion. It does not
compute a global energy release rate or add forces to the solver.

A patch can advance when its directional work reaches the specified
fracture energy (J/m²) times the estimated new area. The area uses local
element spacing, shell contact thickness, MPM neighbour support, or rod
cross section. Rods also contribute initial tensile energy and soften all
six stiffnesses as work accumulates. The calculation does not resolve
individual fibres or the shape of a partially severed cross section.

Each domain can publish one fracture event per step. MPM can release
multiple links while initiating another section. An overloaded tetrahedral
front takes priority over initiation. Independent contact patches still
accumulate work on that step. The existing
fracture transaction preserves material state and checks the opening.
A blocked edit retains work. A successful edit consumes the failed samples’ shares,
records the estimated cost in `spent`, and publishes a `fracture` event.
`work` includes only contact work. `peak` reports the largest
driving ratio capped at one, including blocked proposals. FEM and rod damage
require synchronous stepping and reset history on the current topology.
MPM damage supports `capture_run()` and GPU reset restores the registered
topology and contact proxies. See [MPM field capacity](mpm-lite-usage.md).

Run `python examples/contact_cut.py --output results --stroke drop` for
free fall or use `--stroke half` with and without `--radius-mm 3` for matched
travel. The example requires trimesh. Its material parameters are
illustrative and resolution dependent. Severe prescribed compression can
overload the contact solver. Check solver status before using a trajectory.

Run `python examples/contact_cut.py --compare --output results/comparison`
to check a 60 mm thick J2 block under a freely falling blade and a
prescribed downstroke with retraction. Both cases check for two equal
connected pieces, positive signed volumes and preserved plastic history.

The same command sweeps the radius of a 200 g blade dropped 35 mm onto a clamped J2 strip.
The strip is 6 mm thick with one layer of tetrahedral cells. The comparison
uses two fracture energies (180 and 200 J/m²), identical plasticity and
the same 50 ms grip ramp to 3% extension. Only the tool mesh and corresponding
inertia vary with radius. The examples check connected pieces and monotone
plastic history. Radius values below the element spacing are sensitive to
the discrete contact witnesses. Intermediate outcomes can change with time step.

The hanging paper comparison fixes only the top edge. It commands a
65 mm horizontal stroke at 0.25 and 3 m/s with the same sharp mesh.
The paper test checks displacement and connectivity. The blade follows
kinematic targets here. The free-fall strip test uses two-way dynamics.
These tests do not certify through-cutting of thick blocks.

For J2 tetrahedra, `Topology(sim).fracture(plastic_limit=...)` tests
accumulated equivalent plastic strain. Through fractures can specify
`minimum_span` in metres to limit refinement.

Use `FibericFEM().box(size)` for cartons. The FEM shell vertices carry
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
                    Simulation, SimulationCfg)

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

Use `CohesiveLaw` for bilinear traction and damage. The GPU retains history
across steps and publishes it on demand. In a managed scene, `layer.peak`
is a read-only snapshot. Assign a complete finite, nonnegative array with
`layer.peak = values` to replace the device history. Use `layer.response(x)` for a
double-precision CUDA query without committing damage.
See [equations and transfer limits](math/shell-cohesion.md).

## Rope, carton and plasticity

```python
import numpy as np
from enjade import FibericFEM, Plasticity, RodMaterial, Simulation

flow = Plasticity(yield_strain=0.01, yield_angle=0.04, rate=50)
rod = RodMaterial(radius=0.004, young=2e6, shear=2e5, density=750)
line = np.linspace([0, 0, 0.25], [0.2, 0, 0.25], 12)
rope = rod.create_model(line, pinned=[0], plasticity=flow)
paper = FibericFEM(young=1e6, longitudinal=5e6, transverse=1e6,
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
disables reinforcement. The solver selects a precompiled FEM kernel when
binding each material plan. If any triangle has a positive reinforcement
modulus, the kernel reads both moduli per triangle. Ordinary triangles
in the same plan keep zero reinforcement. After calling
`world.update_material()`, call `sim.reset()` to rebind the plan.

The carton shares vertices along all seams, with
vertical wall fibers and X-oriented base fibers. Use `closed=True` for a
lid. Specify plate rigidity separately to represent stiff paperboard.
Very soft panels may buckle and fold under their own weight.

Pass `plasticity=flow` to `Model.mesh` (including tets), shells (including
`FibericFEM`) or rods. Omit the law for elasticity. Each accepted step relaxes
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

For tetrahedra, `Plasticity(yield_stress=1000, hardening=3000)` selects
multiplicative J2 plasticity with linear isotropic hardening. The radial
return preserves the determinant of the plastic deformation. Inspect
`world.reference_snapshot()["equivalent_plastic_strain"]` for accumulated
strain. The parameters are illustrative.

### Directional paper and cutting

```python
from enjade import FibericFEM, Plasticity
from enjade import Topology

law = Plasticity(fiber_yield=(.02, .06), yield_angle=.12,
                 crease_softening=1.5, rate=80.)
paper = FibericFEM(longitudinal=5e6, transverse=1e6,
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
may never be reached.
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

### Tetrahedral solids

Use `SolidMaterial` for a homogeneous solid with density in kg/m³, Young's modulus in Pa and rest vertices in metres. Supply positively oriented tetrahedra with zero-based indices. The native preparation kernel assigns one quarter of each cell's rest mass to each incident vertex. Pinning a vertex keeps its mass. Every vertex must belong to at least one cell.

```python
from enjade import SceneCfg, SolidCfg, SolidMaterial

solid = SolidCfg(
    vertices=[[0, 0, 0], [0.06, 0, 0], [0, 0.06, 0], [0, 0, 0.06]],
    tets=[[0, 1, 2, 3]],
    material=SolidMaterial(density=500, young=1e4, poisson=0.3),
)
model = SceneCfg(solids={"object": solid}).to_model()
```

This tetrahedron weighs 18 g. Use `material.create_model(vertices, tets)` for a single mesh or `Model.mesh(..., mass=...)` for explicit nodal masses. Rebuild the native artifacts after updating an existing installation.

### Internal soft contact

By default, `ContactSettings(soft_self_contact=True)` permits surface
self-contact within each deformable mesh. For tetrahedral solids, only
boundary vertices, edges and faces participate. Vertex–triangle and
edge–edge pairs sharing a vertex are excluded. Set `soft_self_contact=False` for a solid
that should not collide with itself. EnJade identifies connected components
from triangle and tetrahedron connectivity when preparing the model.
Different components can still collide with each other and with rigid bodies.
Plane contact and particle motion flags are independent. Keep the global
`self_contact` switch enabled for mesh and body contacts.

The setting is stored with the model. Older files without the field use
the default. Rebuild the simulation after changing contact topology.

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
