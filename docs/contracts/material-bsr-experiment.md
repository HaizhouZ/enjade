# Material BSR reuse experiment

Status: user-authorized experiment, 2026-10-08; not a production default.

At each frozen outer linearization, assemble the existing membrane, bending and
solid tangent into a topology-preplanned block sparse matrix. Reuse that operator
for one RF direction and four ordinary PCG directions (five actions total). Preserve initial RHS/preconditioner,
contact law, inertia, plane/body/joint action, AL and DAT. No cross-outer reuse.

Scene preparation constructs unique vertex-pair blocks and deterministic element
contributor lists, without sorting or building COO on the GPU each outer. Device
assembly shares the existing material decoding, geometry and PSD definitions.
Off-diagonal transpose symmetry is global; an individual 3x3 off-diagonal block
is not assumed symmetric. Fixed rows publish zero and fixed columns receive zero
solver directions. Empty/degenerate elements retain the existing law.

Compare full BSR row ownership against upper-block storage with transpose-aware
row gathers. Test packed coefficient/vector loads against coordinate/world SoA,
including all packing and merge traffic. Do not infer DRAM bytes from instruction
width. Single-load two-endpoint accumulation is a separate experiment, not implied
by upper storage. Deterministic reductions are required.

Only operation kinds and bounded hardware layouts are compile choices. All scene
and world extents are runtime. Export native artifacts before simulation tests;
no runtime compilation when changing world or vertex count.

Acceptance: random-direction action and symmetry checks against the retained
matrix-free implementation, fixed/zero directions, repeated deterministic output,
RF plus four-PCG results on the same frozen state. Profile assembly, apply and
complete local cost with Nsight Systems, including added launches and conversions.
Use identical replicated inputs for W1/2/4/8 throughput, report worlds/s and
vertex-actions/s and scale efficiency. Full scenario promotion additionally needs
unchanged physical budgets and trajectory/whole-step validation. No NCU replay.

## Mixed robot and assembly scheduling investigation

Compare fixed32-thread proxy-row blocks with the existing128-thread rows. Keep
every contact and plane contribution; no zero-response filtering. Rigid reduction
may assign each RHS/Hessian scalar to a separate thread, preserving each scalar's
original accumulation order before the existing inverse/publication. This is an
explicit experimental override, shared by FEM+robot scenes, with no scene-specific
compile. Verify complete RF solve and initialized body blocks before promotion.

A compact bending preparation may compute each hinge's12 gradient components and
one stiffness factor once per outer. Deterministic BSR block assembly gathers
these13 values instead of recomputing hinge geometry per block. Include preparation
and storage traffic in assembly and full-local comparisons; no cross-outer reuse.

## Shared material state preparation

Prepare current element geometry and existing tangent-correction quantities once
per outer in32 floats per element (13 hinge tangent quantities, angle/validity,
and12 initial-force gradient values; elastic geometry24 plus membrane normal3
and correction5). Hinge force gradients preserve the original streamed derivative
arithmetic order separately from action gradients. The same state serves
initial RHS/diagonal evaluation and subsequent matrix-free or merged-BSR actions.
Previous metrics, timestep, contact response, force signs and existing PSD formulas
remain unchanged. All consumers refresh on every outer; no lagged-state reuse.

The experiment's explicit prepared-material kernel choice uses its existing
material scratch argument as typed element-state storage instead of vertex
partials. Scene sizes remain runtime extents. It bypasses redundant corner-position
loads and geometry evaluation while retaining material decoding and deterministic
incidence accumulation. Existing prepared derivative macros define the numerical
law. Optional tangent input suppresses redundant membrane correction evaluation.
Storage is family-packed SoA: within each family, component, element and world
are the physical order. Active preparation overwrites each live component once;
disabled elastic elements explicitly clear their live state. Patch consumers keep
the center-position load needed by analytic-plane action even when material
geometry no longer needs corner positions. World tails must remain masked.
Compare full initialization and solve, including state production/read traffic.
Do not adopt a path merely because allocation or a single kernel improves.

The shared-state owner remains an explicitly installed experiment. Preserve
split material/contact initialization: the material prerequisite consumes prepared
state and publishes the original ordered per-worker partials; the original
contact/finish kernel consumes those partials with its own resource budget.
State and partial regions do not overlap. Retain the prerequisite dependency
and existing independent material-group streams. Retain the existing production paths
until each relevant layout has measured end-to-end benefit. The experimental
owner must not allocate unused BSR matrices or element-Hessian staging when only
cached matrix-free actions are requested.

2026-10-08 continuation: cover contiguous and strided world layouts, partial world
tiles, cloth/solid/mixed groups, split high-contact and fused initialization, and
FEM+robot ownership. Query actual native occupancy before choosing thread budgets
or prefetch. Extra buffering must fit measured register/memory cost. No
scene-specialized executable or numerical-budget reduction is permitted.

Compare selective hinge-state reuse for the contiguous layout against full-state
reuse. Uncached families execute their original arithmetic and position gathers;
cache preparation launches only selected families. This is a bounded material-law
choice shared across scenes, not an executable per scene or per world count.

For the contiguous action tile, test executing two adjacent eight-center groups
in one64-thread block. Preserve both original eight-center reduction slots and
their reduction order. Use a uniform maximum loop extent with inactive entries
masked by existing sentinels; each group consumes only its own incidences.
This targets the SM resident-block limit without introducing more state traffic.
