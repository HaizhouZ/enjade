# MPM Lite Usage & Status

MPM material definitions live under `model/`. The CuTe particle transfers live in `domains/mpm/mpm_transfer.py`. The solver applies grid tangents directly and assembles sparse blocks for coupled FEM, rigid bodies and contact. Build matching AOT kernels before running (see [Developer Builds](build.md)).

Volumetric solids use Stable Neo-Hookean elasticity. Inverted trial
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
The tensile cap alone does not create a crack. Both laws require Stable
Neo-Hookean. A repaired step skips plastic flow. Import the material
classes directly from `enjade`.

Named MPM objects in one environment share a grid. Set each object's
constitutive law through `MPMCfg.material`. Particle masses and plastic
returns use the local law. For a cell receiving different bulk materials,
the transfer weights the elastic moments of B, J and J² by μ, 2μ + λ and
μ + λ respectively before summing. The grid solve retains one tangent
per active cell and velocity field. Snow and sand share the Particle MPM field.
Each named elastic solid, clay body, sheet or line owns a separate field.
Pass each independent field as a separate entry in `SceneCfg.mpm`.
Use one `MPMCfg` per name. Read live state through `sim.positions(name)` and `sim.velocities(name)`.
See [shared domains](material-usage.md#sharing-a-domain).

All MPM materials use sparse transfer and a matrix-free CUDA operator.
Bulk contributions use occupied hexahedra. Sheets and lines add section
terms to the same resident solve. The block Jacobi solver supports `inner_rtol` and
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
The decision stays fixed during graph replay. Inspect `occupied_bins` and `sorted_transfer`
in `sim.execution_report()[i]["mpm"]` to see the initial count and choice.

Storage still includes
fixed-size grid arrays. In mixed scenes the sparse path builds contact
rows from active VT/EE responses and plane samples. Particle samples use
a local 27-bit grid neighbourhood plus independent FEM and rigid columns.
By default the active node budget is the smaller of the combined field
capacity and 27 nodes per particle. The two adjacent cell centres per axis share
a node, giving at most three distinct nodes per axis. Set
`active_node_capacity` to impose a tighter limit.
The grid reports status 512 if actual usage exceeds that
capacity. The coefficient pool still has a signed offset limit.

For point contacts between particles, the default candidate capacity is
`min(N*(N-1)//2, 8*N)` for `N` particles. To increase it, set
`sim.world.model.contact.capacity` and call `sim.reset()`. The mesh and
particle buffers share the explicit limit. Each retains its own automatic
size when the setting is zero.

For full-world loads passed to `world.set_forces`, keep the transient grid
rows zero. The particle rows carry forces in newtons. Each step applies
their impulse before the contact sweep and APIC transfer. Reset clears the
loads.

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

Embedded particles use the same initial, incremental and final
contact searches as FEM. Enable `audit_contact_queues` to check the
scheduled candidates. Grid truncation still acts on the supporting nodes.

The mesh search skips the masked grid prefix. Each VT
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
`sim.execution_report()[i]["mpm"]` for the resolved `dat_coordinates`.

MPM contact uses the shared physical-force complementarity law: `fb` by default, or `ContactSettings(normal_form="minmap")`.

Particle contact for sand, clay and snow uses a radius of half the cube
root of rest volume by default. ST-FLIP builds its particle boundaries from
the same radii. Opposing shell samples transfer their net impulse to the
particle velocity and their moment to the skew part of its APIC gradient.
The rotational inertia uses the same cell-center and corner weights as
particle-to-grid transfer. Setting `particle_radius_ratio=0` omits those fluid
boundaries while preserving planes and other solids.
Each particle has one contact sample with continuous tetrahedral
interpolation. The grid handles internal MPM pairs. Both 6D and 12D
bodies use the compact resident solve.
Declare the particle object in `SceneCfg(mpm={"solid": solid})` using an `MPMCfg`. Match SI units, step,
gravity and sweep settings. Use [ST-FLIP](material-usage.md#fluid-contact) for water.

## Implicit grid contact

Snow and sand use APIC within their shared field. Bulk solids also use
APIC within each object. Neither adds Coulomb self-friction. A folded
line or sheet can split a node into two contributions when the reference
distance exceeds the diagonal of the 3h transfer stencil. Lines use
arclength. The same nonlocal pairs feed swept point limits and contact forces.
Unresolved folds can still exchange momentum. Point limits do not guarantee
separation between samples. Setting `ContactSettings.self_contact=False`
disables both these pairs and inter-field pairs. APIC transfer and fixed
plane contact remain active.

| Endpoints | Detection and motion | Response |
| --- | --- | --- |
| Snow and sand in one field | Shared APIC stencil | Material law and momentum transfer |
| One bulk entity | Shared APIC stencil | No additional self-friction |
| Folded sheet or line | Swept nonlocal particle pairs (PP), local grid limits | Local split and implicit response |
| Different MPM fields with point samples | Swept particle pairs (PP), local grid limits | Point response with implicit gap sampling and Coulomb friction |
| MPM and FEM or rigid triangles | Embedded VT | Point force and grid pressure |
| MPM and analytic rigid geometry | Embedded point and shape | Point force and grid pressure |
| MPM and fixed plane | Embedded plane | Plane contact |
| MPM and ST-FLIP | Fluid boundary | Partitioned impulse exchange |

For PP the GPU bins each initial centre once, bounds the entire swept
interval and tests the relative segment against the sum of the radii.
Each unordered pair has one record. Isolated incoming pairs predict equal
and opposite impulses. The resident PCG solve deducts these from the
residual and handles simultaneous contacts together. The DAT prepass
rechecks grid displacements and bounds the two four-node interpolation
stencils. No internal MPM pair enters the mesh BVH.

Each point probes a given opposing field at most once. A direct hit takes
priority. When swept points miss, nearby pairs can use a closer implicit
boundary on the same force row. Bulk distance is a local linearization of the
half-volume contour. A sheet uses its interpolated director and half
thickness. A rod uses transverse distance to the local axis and its
radius. The implicit estimate supplies no additional DAT inequality.
It cannot guarantee separation in an unresolved gap or detect a permanent
crack. Exceeding the point-pair budget fails the step with MPM status 8192.

## Grid pressure for particle contacts

Automatic mode (`MPMSettings.implicit_boundary=None`) enables gap
sampling for positive-radius point layouts. Set it to `False` to disable
supplementary gap sampling while keeping point contacts and inter-field
force recovery. Set `SceneCfg.contact.friction` for Coulomb friction.

Each particle retains one DAT point. DAT determines the accepted
position. Fields carrying grid pressure or inter-field contact impulses
gather velocity from accepted grid momenta. Other fields use the accepted
particle displacement divided by the timestep. Adding a distant entity
preserves the existing field layout and does not switch the velocity rule.
Analytic rigid shapes share local quadrature geometry with ST-FLIP.
The solver updates quadrature positions from rigid poses on the GPU.
These samples add no solid collision vertices, BVH leaves or DAT rows.
Planes retain their plane contact path.

Both scatter and binned P2G reuse the spare word of each uniform cell
for current volume, summing reference volume times det(F) and the plastic
volume ratio when present. The packed stable Neo-Hookean moments already
include material parameters and hardening. Project their accepted stress
onto the patch normal n and divide by current volume to recover the
compressive Cauchy traction p0 = −nᵀσn. The directional incremental modulus
M uses the same positive material tangent as the grid solve.

Sample the tool once at the start of the step. Each quadrature point
keeps its triangle coordinates, normal and trilinear grid weights for
all outer iterations. With current volume fraction u, the loaded area A
is the quadrature area times clamp(2u − 1, 0, 1). The centered difference
of adjacent cell volumes estimates alignment α of the material boundary
with the tool normal. It weights the constraint and generates no force
on its own.

Each outer iteration checks the assembled point-contact blocks on the
eight nodes. If any block coupling to the same body or triangle vertices
has a nonzero projection along n, the point path takes over and clears
the patch multiplier. This conservative test can suppress some grid
response for oblique contacts. A purely lateral block leaves the normal
free for the tool tip.

Let d = nᵀ(Δx_tool − Σ wᵢ Δxᵢ) measure relative normal advance since
the start of the step. Lump the grid compliance using the bulk diagonal
D and total projected loaded area S at each node. For an outward rigid
face, initialize λ = A max(0, p0) and apply the following outer update.

    C = Σᵢⱼ wᵢ |nⱼ| Sᵢⱼ / Dᵢⱼ
    k = α² A / C                 (zero when C vanishes)
    Z = A sqrt(density M) / dt
    λ ← max(0, λ + k d)
    reaction = max(0, λ + (k + Z) d)

For a two-sided sheet, start λ at zero and allow either sign. The linear
solve holds the updated multiplier fixed and uses the active tangent
k + Z. Tangential traction uses shear wave impedance with the common
Coulomb projection. Multipliers expire at step end. A stationary tool
can lose reaction as the material relaxes or moves through its support.
The gradient vanishes in a uniform interior and dispersed material can
fall below half coverage. Tiny impulses can have large relative momentum
errors. Only the particle return map commits plastic deformation. There
is no independent yield law or puncture criterion.

Use outward winding for rigid tool meshes. Deformable mesh elements accept loading from either side. The mesh and
eight grid nodes receive opposite loads. The resident PCG applies the
positive semidefinite normal tangent with quadrature weights, normals and
material coefficients held fixed for each linearization. Its temporary
rows use the configured contact capacity. Overflow marks the step invalid.
The grid term never enters the geometric contact history returned by
`contact_snapshot()`. Check the tool's impulse and material momentum.

HybridDAT retains the ordinary particle geometry and all original mesh
pairs. Motion inside grid support is allowed. A fast tool can cross the
support between evaluations, and the supplemental pressure does not
guarantee continuous collision detection against a density contour.
Separate pieces can exchange momentum while their APIC stencils overlap.

## Particle separation

Particle motion changes the grid support every step. Particles in one field
exchange momentum where their interpolation weights overlap. When they
move apart, the direct transfer between them ends. Each particle retains
its deformation and plastic history. No bond graph or fracture registration
is required. The solver does not track irreversible cracks. A later overlap
allows momentum exchange again.

`sim.topology.counts()["mpm"]` reports the shared domain.

Run `python examples/solid_materials.py results/points clay snow`
to compare an impact at the same initial speed and resolution.

## Experimental material lines

Use `MPMRod` for an elastic circular line on the MPM grid. The existing
`SceneCfg.rods` model still uses connected Cosserat sections. Both can
coexist with bulk MPM, sheets, rigid bodies, FEM and ST-FLIP.

```python
import numpy as np
import enjade as e

grid = e.MPMSettings(nodes=52, spacing=.003, dt=.001, sweeps=5, gravity=(0, 0, 0))
x = np.linspace([.045, .06, .06], [.105, .06, .06], 21)
line = e.MPMRod(radius=.001, young=3.e5).sample(x, settings=grid)
sim = e.Simulation(e.SceneCfg(mpm={"line": line}), cfg=e.SimulationCfg(
    dt=grid.dt, sweeps=grid.sweeps, gravity=grid.gravity, solver=e.SolverSettings(inner=10)))
run = sim.capture_run()
section = sim.world.mpm.sections[0]
torque = np.zeros_like(x, dtype="f")
torque[:4, 0], torque[-4:, 0] = 1.e-6, -1.e-6
section.torque.copy_(torque)
assert not run.launch(5).result()["error"]
```

Supply each line in arclength order. Initialization computes quadrature
volumes from half the length of each adjacent interval. The solver stores
a reference coordinate per sample, with no persistent edges. Positive
`particle_radius_ratio` enables the physical line radius at contact points.
A coarse pitch can leave gaps between points.

`mpm.sections` follows the order of lines and sheets in the material list.
Use `section.span` for particle indices. `load` and `torque` are per-sample
forces and moments in world coordinates. For a line, the columns of
`F` carry two orthonormal transverse axes and the deformed centreline
derivative. The six strain entries are two shear components, extension,
two bending curvatures and twist per unit length. Bending and twist
accumulate incremental rotations from the APIC displacement field.

Folded lines use [implicit grid contact](#implicit-grid-contact).
There is no damage variable or irreversible break criterion.

## Experimental implicit paper sheet

`MPMPaper` uses the standard MPMLite APIC transfer, active grid, particle
contact lift and Hybrid DAT. It is an experimental implicit surface law.
It adopts the unit director and angular inertia of
[Gao and Hyde (2026)](https://dabh.io/papers/mpm_shell.pdf). The director
can tilt relative to the surface normal. This implementation uses the
existing APIC field to represent rotations, without separate grid angular
unknowns, reference neighbours or additional stress points.

Supply non-collinear coplanar particles per sheet. Each sheet projects its
own directors even when several sheets share grid nodes. For a
regular sample pitch `dx`, set volume to `dx**2 * law.thickness` and start
with grid spacing `h = dx`. Holes and separated patches are allowed. Use
particle contacts. With positive `particle_radius_ratio`, the contact
radius is half the sheet thickness. Coarse samples can leave gaps.
Sheets use [implicit grid contact](#implicit-grid-contact).

The first two columns of `F` transport the material tangents. The third
stores a unit director `d`. The transverse APIC displacement gradient gives
a trial direction by normalizing `d + grad(u) d`. Its rotation relative to
`d` has two components independent of the change in the surface normal.
The solve includes transverse shear with modulus `E/(2*(1+nu))` and a
moment of inertia of `mass*thickness²/12`.
A Rodrigues rotation updates the director once per accepted step. There
is no longitudinal thickness spring. The grid still carries ordinary APIC
inertia and provides the spatial resolution for the rotation.

The shell projects directors onto active nodes and differentiates that
field to reconstruct curvature. The incremental bending Jacobian uses
the thin-sheet approximation with spatial derivatives of the APIC gradient
on the 27-node footprint. Non-affine motion is regularized in the APIC mass
metric at the bending scale. Particle positions follow the four-node
contact lift. The sheet accumulates the difference between that displacement
and the APIC mean on the GPU. The implicit solve penalizes the accumulated
drift at the shear scale and scatters the force with the transpose of the
weight difference. An affine grid motion adds no drift. This numerical
stabilization has no material yield or fracture threshold.
The resident PCG applies
the factors matrix-free with block Jacobi and a translation correction.

`snapshot()` exports `F`, `director`, `omega` (rad/s), `strain` and `plastic`. The latter two contain
the sum and difference of the axial log stretches, the tangent cosine,
the sum and difference of the diagonal curvatures and twice the mixed
curvature (inverse metres). The yield approximation scales elastic trial
strains to limit von Mises stress at both sheet faces. Set
`yield_stress=None` to bypass plasticity entirely.

There are no bonds, damage variables or fracture thresholds. Particles
can separate when their APIC footprints cease to overlap and can exchange
momentum again on recontact. The separation depends on grid resolution.
This does not model irreversible fracture or a calibrated fracture energy.

Use `section.load` for per-point forces in newtons and `section.torque`
for world-space moments in N m. Only moment components perpendicular
to the director contribute. For a point load `f`, the velocity predictor uses the fraction
`1 / (1 + (dt**2 * |f| / (mass*h))**2)` to bound its initial displacement.
The remaining load enters the implicit residual. The controls and material history return to initial values on reset.
