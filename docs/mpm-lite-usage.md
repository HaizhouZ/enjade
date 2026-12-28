# MPM Lite Usage & Status

MPM material definitions live under `model/`. The CuTe particle transfers live in `solver/mpm_transfer.py`. The solver applies grid tangents directly and assembles sparse blocks for coupled FEM, rigid bodies and contact. Build matching AOT kernels before running (see [Developer Builds](build.md)).

Solids use Stable Neo-Hookean elasticity. Inverted trial
cells have finite stress. Particle history repair runs before transfer
and at commit. Sand skips plastic flow on a repaired step.

Use `MPMClay(yield_strain=0.04)` for a pressure-independent limit on the
norm of deviatoric principal log strain. The projection preserves elastic
volume. `MPMSnow(compression=0.025, tension=0.0075)` caps the principal
elastic stretches to [0.975, 1.0075]. It transfers the volume ratio to
`plastic_volume` so the product of elastic and plastic volume stays constant
through the return. These example limits are uncalibrated. Snow and sand support
`hardening=H`. The energy scale is exp(H (1 − Jp)) and defaults to one.
Sand also accepts a log compression cap and dilatancy. Clay supports
`pressure_slope`, `work_hardening` and a tensile log-stretch cap.
The tensile cap alone does not create a crack. Both laws require Stable Neo-Hookean and allow
either particle contacts or a closed contact surface. A repaired step skips
plastic flow. Import the material classes directly from `enjade`.

Named MPM objects in one environment share a grid. Set each object's
constitutive law through `MPMCfg.material`. Particle masses and plastic
returns use the local law. For a cell receiving different materials,
the transfer weights the elastic moments of B, J and J² by μ, 2μ + λ and
μ + λ respectively before summing. The grid solve retains one tangent
per active cell. Objects sharing a velocity field exchange momentum
through interpolation, including across named object boundaries.
Separate fields are reserved for explicit fragment labels and fractures.
See [shared domains](material-usage.md#sharing-a-domain).

All MPM materials use sparse transfer and a matrix-free CUDA operator on
occupied hexahedra. The block Jacobi solver supports `inner_rtol` and
residual forwarding. With forwarding enabled and `inner > 1`, one operator
product is reserved for the previous direction. History resets each frame
before grid compaction. Adaptive exit masks subsequent work on device,
including during graph replay. Leave `pcg_radius` at zero. Build the
`cute_kernels` target to refresh the CuTe kernels and their manifest.

MeshBudget chooses the particle transfer when binding a world. The GPU
counts distinct stencil origins per velocity field during initial particle
validation. Multiple materials in the same field share a bin. Binning is
used when there are at least four particles per occupied bin on average
and the full bin table needs at most four entries per particle. Smaller
or sparse workloads use direct atomic scatter. Both preserve particle IDs.
The decision stays fixed during graph replay. Remove `sorted_transfer`
from existing settings. Inspect `occupied_bins` and `sorted_transfer`
in `sim.execution_report()[i]["mpm"]` to see the initial count and choice.

Storage still includes
fixed-size grid arrays. In mixed scenes the sparse path builds contact
rows from active VT/EE responses and plane samples. Particle samples use
a local 27-bit grid neighbourhood plus independent FEM and rigid columns.
Explicit skins can span cells and keep a full column mask.
By default the active node budget is the smaller of the full field grids
and 27 nodes per particle. The two adjacent cell centres per axis share
a node, giving at most three distinct nodes per axis. Set
`active_node_capacity` to impose a tighter limit.
The grid reports status 512 if actual usage exceeds that
capacity. The coefficient pool still has a signed offset limit.

`Model.save()` records the reserved grid node count. `Model.load()` rejects
MPM archives with a missing or incompatible count. Rebuild these scenes
from their original inputs to regenerate the packed contact and FEM ranges.
Save or reuse the compiled model before enabling MPM fracture. The live
world owns the collision masks for reserved particle samples. Its model
cannot be saved or passed to another simulation after registration.
See [timings and limitations](records/solid-1224.md).

For supported MPM mesh contacts, leave `MPMSettings(local_dat=True)` and
`SolverSettings(hybrid_dat_coordinates="auto")` at their defaults. The solver
selects `"unit"` for these meshes. Explicit `"unit"` gives the same local
acceptance. Scalar coordinates (`None`) and grouped truncation
(`local_dat=False`) are rejected when the mesh needs independent nodal
motion. This check also applies when updating settings or replacing a world.
An isolated particle cloud or a plane alone does not require mesh DAT.

Eligible embedded surfaces use the same initial, incremental and final
contact searches as FEM. Enable `audit_contact_queues` to check the
scheduled candidates. Grid truncation still acts on the supporting nodes.

In particle mode the mesh search skips the masked grid prefix. Each VT
query compares the sample's swept interval with the current BVH root before
descent. Cached searches invalidate skipped rows so a moving obstacle can
reach an interior point on a later step. Spatial hash searches use the
overlap of swept boxes with the active bins and spill groups. Plane and
cross-field contact retain their independent limits.

**Conservative filtering.** Interior particles remain eligible for contact
with immersed obstacles and newly exposed faces after a cut. The search
keeps uncertain candidates for further testing. A large swept box can
therefore reduce the performance benefit. The number of rejected particles
depends on motion and geometry, even at a fixed particle count.

Each contact uses the embedded sample's four grid weights. Intermediate
passes and the final spatial LP truncate grid nodes, independent FEM points
and connected groups of moving bodies and recompute dependent motion.
The solver applies plane and cross-field limits first. A point contacting
a rotating rigid triangle can use a separating plane fixed to the body.
Static anchors do not link two independent moving branches. Analytic
shape proxies and rod sections are outside this route. Use
`sim.dat_report()` to verify the selected solver and
`record_dat_stats=True` to inspect the last acceptance. Inspect
`sim.execution_report()[i]["mpm"]` for resolved `dat_coordinates` and
`continuous_embedding`. See the [paired controls](records/solid-status.md).
Check both the embedded surface and
the material points for penetration. See [stable solid measurements](records/mpm-stable.md) and [earlier grid measurements](records/mpm-stable.md#早期网格对照).

MPM contact uses the shared physical-force complementarity law: `fb` by default, or `ContactSettings(normal_form="minmap")`.

Particle contact for sand, clay and snow uses a radius of half the cube
root of rest volume by default. ST-FLIP builds its particle boundaries from
the same radii. Opposing shell samples transfer their net impulse to the
particle velocity and their moment to the skew part of its APIC gradient.
The rotational inertia uses the same cell-center and corner weights as
particle-to-grid transfer. Setting `particle_radius_ratio=0` omits those fluid
boundaries while preserving planes, closed skins and other solids.
The default `continuous_embedding=None`
uses continuous tetrahedral interpolation for particle samples. Explicit
`False` is rejected for these samples. Elastic and plastic materials
can use either representation. Closed skins use face interpolation by default and allow explicit `True` for
continuous interpolation. When both representations share a grid, the
combined sample array uses continuous interpolation. The solid solver
filters mesh pairs in the same velocity field. Distinct fields can still
collide. Both 6D and 12D bodies use the compact resident solve.
Attach a component using `model.add_mpm(solid)`. Match SI units, step,
gravity and sweep settings. Use [ST-FLIP](records/stflip.md) for water.

Use `sim.topology.enable_fracture("mpm", fracture_energy=1.0)` for
[contact damage](material-usage.md) on exposed particles, closed skins
or both in one domain. The damage history lives on the material points.
Register before stepping. Initialization reserves particle slots, velocity
fields and the reference neighbour graph. The world frame runs damage on
the GPU after the accepted solve, including during graph replay. The first
broken connection disables the whole affected contact skin and enables its
particles. Other components retain their own contact representation.
Before the switch the swept solver guards the reserved particle radii so
that compaction cannot leave an invalid contact anchor. Only the proxy
receives the rigid contact force during this period.
No surface is cut or capped. A partial crack still carries forces across
intact links. For device-only stepping, register fracture before capturing
`run = sim.capture_run()` and submit the entire window with `run.launch(steps)`.
Calling `.result()` waits for completion. The GPU episode reset restores
the original contact masks, material labels, connections and damage history.
Read `m.fragment_count` and `m.ligament` for an explicit host snapshot.

## Known limitations of MPM fracture

The number of available velocity fields limits how many new crack sections
can form, independently of the material's fracture energy. This can affect
the outcome of repeated cuts even with identical tool motion.

One loaded patch per step can initiate a new section. The profile can
curve along the contact and further sections can intersect a partially
broken section. Each bond can fail independently. Fields still connected
by intact bonds count as one fragment. This approximates the crack as
a sequence of sections. A single section cannot turn back on itself.

Registration reserves at least two additional velocity fields or one per
reference component, whichever is larger. Increase `MPMSettings.field_capacity`
before registration to allow more. Each accepted section uses one slot
until reset. Read `damage.remaining_fields` to check the reserve on the host.
At zero reserve the solver continues to break existing links and accumulate
work but cannot start another section. It never resizes a captured grid.

Check the accepted tool pose and the number of connected pieces separately.
A constrained tool can stop short of its commanded depth even after all
links break. In particular, curved and repeated strokes can wedge between
particles. The positive local deformation work can then grow while the
tool is stationary. It is a damage estimate, not a measurement of actuator
work. Dense recontact under prescribed motion remains uncalibrated.

Switching contact geometry can change sampling, contact onset and cost.
An unlabelled low-level surface is one proxy. Use named objects to describe
independently replaceable proxies.

## Checking contact damage

Run `python examples/contact_cut.py --materials clay snow --mpm-skin --output results/skin`
and omit `--mpm-skin` for the same particles with exposed contacts.
The output includes per-frame connection counts (`links{i}`) and connected
pieces (`pieces{i}`). Use `--stroke air` for the no-contact control.

## Explicit topology edits

Explicit topology edits allocate independent velocity fields. Reserve `field_capacity`
to avoid recapture when no opening is needed. Each field costs a complete
grid allocation. Select `material="mpm"` when polling a strain limit in a mixed world.
A field reserve lets the solver retain its graph. When exhausted, a mixed
world is rebuilt with more fields. Reacquire world and MPM handles from
`sim.worlds[index]` after a rebuild. A larger grid prefix shifts the
collision feature IDs. The solver translates the two reduced keys,
both carrier features and all valid corner IDs by the prefix change.
Existing contacts keep their multipliers and stiffness. A nonzero
opening removes rows that reference displaced particles. The first
sweep builds the new vertex-to-contact index, even if every row
survives. See [contact state transfer](contracts/mpm-fem-contact.md#contact-state-across-a-topology-event).

The impulse pass skips empty cells and cells containing only the
querying field. The swept limiter handles each unordered pair once,
from the smaller field ID, and updates both supports. Cells store the
largest candidate field ID. Skip a cell when that ID is at most the
querying ID. Field zero still publishes its extent and queries other
fields, but it need not enter the candidate lists. Both passes use
one additional 32-bit integer per cell and one float per particle.
A query expands its own radius and maximum travel by the
largest such bound among possible neighbours. The limiter sums absolute
nodal contributions before taking a norm, so that partial acceptance of
opposing movements cannot escape the query.

For compressed particle samples the default `recover_overlap=True` requests
normal separation both in the particle predictor and on the four-node
grid supports. The [normal contact model](contracts/mpm-fem-contact.md#initial-overlap-between-particle-fields)
uses the original gap throughout a step. Setting it to false retains
inelastic approach impulses and unilateral limiting alone. The extra
scratch is one integer per particle and four 32-bit words per reserved
grid node, only with multiple fields and positive particle radius.

A partial crack retains [elastic links across the intact section](contracts/mpm-fem-contact.md#partial-particle-cuts).
New links and field layouts need a rebuild. Removing links without
changing the field layout preserves graph addresses. Reacquire the MPM
handle after each event. Install `pip install 'enjade[topology]'` for
particle link construction and component queries.

For load-driven fracture call
`event = sim.topology.fracture(material="mpm", ligament_strain=limit)` after an
accepted step. The limit is positive tensile log strain. A successful
event returns the broken particle pairs, their log strain and the
released elastic energy in joules.
The caller controls when to inspect the links. This event uses a host
readback and cannot run inside a captured device window.

`m.fields` is the grid capacity. The number of distinct particle labels
is the number of velocity fields in use. `m.fragment_count` counts
connected material pieces, which can span several fields. `m.ligament`
holds the reference pairs, rest lengths and stiffnesses when present.
Unselected fields retain their connectivity and position. The returned
side is zero there. A positive opening also checks swept spheres against
the uncut fields and rejects a crossing before changing the world.

Set `gap` in metres for an imposed opening between the two sides. This
is an event-time displacement. With particle contacts each old connected
piece distributes the opening by mass and resolves its own support-plane
clearance. A velocity correction keeps each child's linear momentum and
restores representable orbital angular momentum about the parent center.
Opening can change kinetic energy. For particle contacts, use `gap=0` to keep positions
and velocities unchanged at the cut. See [momentum transfer](contracts/mpm-fem-contact.md#particle-opening-and-momentum).
The solver checks the interpolation domain, relative sweeps between
different pieces and swept spheres against the stationary mesh. It rejects an obstructed or uncertifiable opening
before replacing the world. In a grid with both closed skins and exposed
particles, a through cut can split either representation independently.
The opening checks relative motion between the particles and the mesh.
Analytic obstacles use the same DAT search as mesh contacts. Positive openings require
rebinding even with reserved fields. The solver retains material,
FEM and rigid state and invalidates old mesh contact multipliers.
Contact fracture leaves particle positions, velocities and deformation
history unchanged at the switch. No opening displacement is prescribed.
The next solve admits particle contacts through ordinary collision detection
and DAT. Surviving ligaments use the same endpoint stencils as contacts.
A cut changes reset topology. For a fresh uncut world recreate the model.
`Topology(rod)` supports tensile fracture.
A new mesh or rod contact graph discards obsolete contact multipliers.

For a completed `examples/franka_sand_bag.py` run, reconstruct the sand
with `python scripts/reconstruct_sand_surface.py RUN_DIR` and render it
with `python scripts/render_franka_sand_bag.py RUN_DIR`. Use the same
`--stride` for both commands. The first writes `surfaces/sand-*.npz`
using SciPy, scikit-image and trimesh. The second requires Blender's
`bpy` and an OptiX device.

See the [MPM Lite Contract](contracts/mpm-lite.md), [MPM Lite Math](math/mpm-lite.md)
and [GPU experiments](records/materials-1224.md).
