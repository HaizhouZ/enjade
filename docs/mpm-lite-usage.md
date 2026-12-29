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
See [shared domains](material-usage.md#sharing-a-domain).

All MPM materials use sparse transfer and a matrix-free CUDA operator on
occupied hexahedra. The block Jacobi solver supports `inner_rtol` and
residual forwarding. With forwarding enabled and `inner > 1`, one operator
product is reserved for the previous direction. History resets each frame
before grid compaction. Adaptive exit masks subsequent work on device,
including during graph replay. Leave `pcg_radius` at zero. Build the
`cute_kernels` target to refresh the CuTe kernels and their manifest.

MeshBudget chooses the particle transfer when binding a world. The GPU
counts distinct stencil origins on the shared grid during initial particle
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
By default the active node budget is the smaller of the full grid
and 27 nodes per particle. The two adjacent cell centres per axis share
a node, giving at most three distinct nodes per axis. Set
`active_node_capacity` to impose a tighter limit.
The grid reports status 512 if actual usage exceeds that
capacity. The coefficient pool still has a signed offset limit.

`Model.save()` records the reserved grid node count. `Model.load()` rejects
MPM archives with a missing or incompatible count. Rebuild these scenes
from their original inputs to regenerate the packed contact and FEM ranges.

For supported MPM mesh contacts, leave `MPMSettings(local_dat=True)` and
`SolverSettings(hybrid_dat_coordinates="auto")` at their defaults. The solver
selects `"unit"` for these meshes. Explicit `"unit"` gives the same local
acceptance. Scalar coordinates (`None`) and grouped truncation
(`local_dat=False`) are rejected when the mesh needs independent nodal
motion. This check also applies when updating settings.
An isolated particle cloud or a plane alone does not require mesh DAT.

Eligible embedded surfaces use the same initial, incremental and final
contact searches as FEM. Enable `audit_contact_queues` to check the
scheduled candidates. Grid truncation still acts on the supporting nodes.

In particle mode the mesh search skips the masked grid prefix. Each VT
query compares the sample's swept interval with the current BVH root before
descent. Cached searches invalidate skipped rows so a moving obstacle can
reach an interior point on a later step. Spatial hash searches use the
overlap of swept boxes with the active bins and spill groups. Planes retain their independent limits.

**Conservative filtering.** Interior particles remain eligible for contact
with immersed obstacles. The search
keeps uncertain candidates for further testing. A large swept box can
therefore reduce the performance benefit. The number of rejected particles
depends on motion and geometry, even at a fixed particle count.

Each contact uses the embedded sample's four grid weights. Intermediate
passes and the final spatial LP truncate grid nodes, independent FEM points
and connected groups of moving bodies and recompute dependent motion.
The solver applies plane limits first. A point contacting
a rotating rigid triangle can use a separating plane fixed to the body.
Static anchors do not link two independent moving branches. Analytic
shape proxies and rod sections are outside this route. Use
`sim.dat_report()` to verify the selected solver and
`record_dat_stats=True` to inspect the last acceptance. Inspect
`sim.execution_report()[i]["mpm"]` for resolved `dat_coordinates` and
`continuous_embedding`.
Check both the embedded surface and
the material points for penetration.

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
skips internal MPM pairs. Both 6D and 12D bodies use the compact resident solve.
Attach a component using `model.add_mpm(solid)`. Match SI units, step,
gravity and sweep settings. Use [ST-FLIP](material-usage.md#fluid-contact) for water.

## Particle separation

Particle motion changes the grid support every step. Particles in one field
exchange momentum where their interpolation weights overlap. When they
move apart, the direct transfer between them ends. Each particle retains
its deformation and plastic history. No bond graph or fracture registration
is required. The solver does not track irreversible cracks. A later overlap
allows momentum exchange again.

Use particle contacts for material that can separate. An embedded closed
surface has fixed triangle connectivity and can bridge a gap between
particles. `sim.topology.counts()["mpm"]` reports the shared domain.

Run `python examples/solid_materials.py results/points clay snow`
to compare an impact at the same initial speed and resolution.
