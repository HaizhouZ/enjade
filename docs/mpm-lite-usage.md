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
and 64 nodes per particle. Set `active_node_capacity` to override it.
The grid reports status 512 if actual usage exceeds that
capacity. The coefficient pool still has a signed offset limit.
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
root of rest volume by default. The default `continuous_embedding=None`
uses continuous tetrahedral interpolation for particle samples. Explicit
`False` is rejected for these samples. Elastic bodies require closed skins,
which retain face interpolation by default and allow explicit `True` for
continuous interpolation.
Attach a component using `model.add_mpm(solid)`. Match SI units, step,
gravity and sweep settings. Use [ST-FLIP](records/stflip.md) for water.

Use `Topology(sim).cut(point, normal)` between committed steps. Through
cuts in standalone stable MPM allocate independent velocity fields.
For particle contact, reserve `field_capacity`
to avoid recapture on zero-opening cuts. Each reserved field costs a
complete grid allocation. In a mixed FEM/MPM world use
`Topology(sim).cut(point, normal, material="mpm")` for a zero-opening
through-cut on particle contacts. The default selects FEM when present.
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

A finite `radius` can cut one or several existing particle fields in a
mixed world. A disk covering a complete cross-section splits the field.
For an incomplete section the solver retains [elastic links across the
uncut part](contracts/mpm-fem-contact.md#partial-particle-cuts). Use
`gap=0` for a notch. Under load its lips can move independently while
the remaining material transmits traction. Another disk or plane can
sever surviving links. New links and new field layouts need a rebuild. Removing links without
changing the field layout preserves graph addresses. Reacquire the MPM
handle after each event.

```python
top = Topology(sim)
top.cut(edge_point, normal, radius=depth, gap=0, material="mpm")
sim.step()
top.cut(center, normal, gap=0, material="mpm")
```

Install the SciPy topology extra with `pip install 'enjade[topology]'`
for particle link construction and component queries. For a straight
blade stroke, supply the endpoint of the disk center in the cut plane.

```python
top.cut(start, normal, end=stop, radius=radius, material="mpm", gap=0)
```

The sweep tests the accepted pose between steps. It does not integrate
the blade and deforming material together over time. For a rod the
first intersection along the stroke is cut. Shell and tetrahedral FEM
use the existing edge splitting and rim snapping rules. Particle MPM
can cut new and surviving links. A nonzero stroke on MPM with an
explicit collision skin is unsupported.

For load-driven fracture call
`event = top.fracture(material="mpm", ligament_strain=limit)` after an
accepted step. The limit is positive tensile log strain. A successful
event returns the broken particle pairs, their log strain and the
released elastic energy in joules. No second blade is involved.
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
Opening can change kinetic energy. Use `gap=0` to keep particle positions
and velocities unchanged at the cut. See [momentum transfer](contracts/mpm-fem-contact.md#particle-opening-and-momentum).
The solver checks the interpolation domain, relative sweeps between
different pieces and swept spheres against the stationary mesh. It rejects an obstructed or uncertifiable opening
before replacing the world. Analytic body proxies and mixed closed MPM
skins currently lack this opening path. Positive openings require
rebinding even with reserved fields. The solver retains material,
FEM and rigid state and invalidates old mesh contact multipliers.
An imposed opening requires a complete separation. A self-contacting
FEM mesh requires positive clearance at duplicated lips. Omitting the
opening uses the default mesh clearance. The particle-contact path can
start with zero opening because it retains distinct particle centers.
A cut changes reset topology. For a fresh uncut world recreate the model.
`Topology(rod)` supports the same plane cut and tensile fracture API.
A new mesh or rod contact graph discards obsolete contact multipliers.

For a completed `examples/franka_sand_bag.py` run, reconstruct the sand
with `python scripts/reconstruct_sand_surface.py RUN_DIR` and render it
with `python scripts/render_franka_sand_bag.py RUN_DIR`. Use the same
`--stride` for both commands. The first writes `surfaces/sand-*.npz`
using SciPy, scikit-image and trimesh. The second requires Blender's
`bpy` and an OptiX device.

See the [MPM Lite Contract](contracts/mpm-lite.md), [MPM Lite Math](math/mpm-lite.md)
and [GPU experiments](records/materials-1224.md).
