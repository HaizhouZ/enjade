# BSR + burst：用户已验收，恢复原实现

2026-10-11 用户明确批准 BSR + burst 数值验收并指定为最佳性能路径。以下保留原开发契约用于恢复核对，其中历史“experimental only / no production adoption / reject”状态不再作为拒绝恢复的理由。本次不改变其求解算法。

# Frozen-operator resident burst experiment

Experimental only, 2026-10-10. User authorizes a quick test of one world's
on-chip RF/PCG burst overlapping another world's native BVH/query kernels.
Production is unchanged. Franka45x45,dt1/120,20x5RF,frame144,outer5.

Extract the actual frozen full operator through native matrix actions. Use its
scalar sparse representation solely to test residency, synchronization and overlap;
this is not the production material-factor layout. Extraction/assembly is excluded
from solve timings and must be disclosed. Include initial loads, cross-block
exchange/reductions, and final stores in burst timings. Preserve block3/6 inverse,
RF seed and four projected PCG iterations. Compare actions and final displacement
against the native frozen solve; reject invalid numerical results.

Use one precompiled isolated CUDA cooperative kernel, runtime dimensions; use
supported grid synchronization and check cooperative occupancy before launching.
No oversubscribed spin barrier. A separate stream replays cloned native VT/EE
query inputs. Compare each alone, serial and concurrent under Nsight Systems.
Inspect overlap and joint makespan, not only summed kernel durations. Do not claim
whole-step speedup or production readiness from this frozen solve. Keep each GPU
process bounded to85s with4.5GB host-memory floor. No production changes.

## 2026-10-10 extension: preparation and query consumption
User authorizes extending this same isolated experiment. Compare actual material/
contact preparation plus RF/PCG, and native traversal with immediate candidate
filtering. Reuse original constitutive and contact formulas, candidate validity and
persistent cache semantics. No synthetic preassembled input may be reported as
geometric material/contact assembly. All remaining unfused stages must be named.

Query/filter fusion must produce the same unordered candidate keys and axes as
native query then filter. Preserve overflow reporting and retained-cache metadata;
no filtering based on an unsafe reduced radius. BVH bounds are fully updated
before query; do not combine asynchronous refit with reads of stale ancestors.
Report both whole tested path and local stages, with numerical/candidate oracles,
Nsight timing and actual traffic counters. Keep one generic offline artifact per
operation; scene dimensions stay runtime values. Rejected experiments remain
isolated and cannot become runtime fallbacks.

## 2026-10-10 corrected assembly scope
User: change the material/contact resident path; stop BVH work. BVH/query
experiments are out of scope. Reuse the existing material BSR producer and native
force macros, computing geometry once per element. An element-to-row handoff may
use global storage because rows span producer blocks; account for that traffic.
Merge coefficients directly into resident storage and retain them for all actions.
Do not repeat constitutive geometry per scalar row. Keep the same RF/PCG equations,
body preparation and frozen-contact inputs. Time every remaining producer and body
stage. No production adoption or full simulation claim from this isolated test.

### In-block producer handoff
Remove the expanded global element-block handoff from the tested fused path.
Within each resident row partition, process bounded chunks of incident elements:
reuse the offline TileLang-generated element computation, publish its coefficients
and force into block shared scratch, merge in deterministic incidence order, then
reuse scratch for the next chunk. Halo elements may be recomputed by neighboring
row owners; account for that work. No global element-Hessian/force stores in this
path. Scene topology/chunk lists are runtime data, not compilation choices. Keep
body preparation unchanged and report its remaining cross-kernel storage.

### Preplanned direct destinations
Partition static material contributions by producer chunk and destination block. Each worker owns a unique 3x3 destination within that chunk, consumes only its actual contributors, and writes directly to the resident matrix. Precompute destination offsets and contributor indices from fixed mesh topology; never scan all partition entries for every chunk. Contact numerical terms remain live. Do not hide dynamic contact planning in offline costs. Compare the original pure solver and native preparation separately in the same capture.

### Multiworld frozen throughput test
User requests checking throughput gains from reduced L2 traffic at 1/2/4/8/16 worlds. Clone all used device storages independently, preserving aliases within each world. Use identical frozen inputs and native equations. Each world has its own stream, matrices, RF vectors and scratch. Measure complete assembly + solve makespan, not the sum of overlapping kernels. Include native body preparation and CSR body conversion. Validate all worlds against the native frozen result. Report cooperative residency/serialization limitations and L2 sectors per world. Exclude replay reset copies from both timing and counters; no whole-timestep or BVH claim.

### Native material formulas to BSR, separate resident solve
User authorizes testing direct BSR output followed by resident RF/PCG, including 1/2/4/8/16 worlds and actual L2 traffic. Reuse native contact response and body preparation. Extend the material initialization output to full BSR using the native generated constitutive/force functions and deterministic per-row contribution ownership. Write complete 3x3 numerical blocks directly; no global expanded element-Hessian intermediate or CSR conversion. Retain the native RHS and 3/6-DOF preconditioner definitions. Body-to-soft blocks may read the transpose of the already assembled soft-to-body blocks; include this stage. BSR support is topology/contact symbolic data preplanned for this frozen test. The solver reads BSR once into shared, then performs the same RF seed and four PCG iterations. Assembly uses ordinary noncooperative blocks and releases its resources before the cooperative solver starts. Compilation is offline and scene extents remain runtime. The original unmodified native assembly does not already publish BSR; report all additional output-construction cost.

### CSR control after stopping BSR
The user stops the BSR experiment and requests the original CSR path. Keep native
initialization unchanged. The original fast CSR solver consumes a frozen matrix
extracted from native actions; native initialization does not publish that CSR.
A control may include identical native initialization before either solver, but
must explicitly exclude and disclose the unimplemented CSR numerical publication.
Do not label that control a complete geometry-to-CSR implementation.

In the isolated CSR solver, static runtime partitions may balance actual sparse
storage, row bounds may remain in thread registers, and soft 3x3 self-block values
may reside in registers rather than shared. Preserve every matrix coefficient.
A double-buffered inter-block reduction may use one grid barrier per reduction:
all blocks publish their partials into the current buffer, synchronize, then each
block reduces them in the same order into block-local scalars. The next reduction
writes the other buffer; its grid barrier must precede reuse of the first buffer.
This prevents overwrite while a slower block is still consuming prior partials.
Verify native displacement and RF history for every independent world. Native
assembly's approximately 50 us budget remains mandatory for an actual integrated
path; a frozen control alone does not satisfy it.

### Parallel reduction experiment
User authorizes speeding up the resident CSR reduction. Preserve matrix actions,
RF equations, iteration count, runtime partitioning, and double-buffer safety.
Reduce only the components required by each stage (4/2/1/3). Warp-parallel
block-partial and grid-partial sums may replace the serial thread-owned loops;
the floating-point summation tree may change but must remain deterministic.
Keep baseline and candidate in the same process for Nsight A/B timing at
1/2/4/8/16 worlds, checking every world's displacement and RF history.
Keep native initialization unchanged and the frozen CSR exclusion explicit.

#### Publication alongside reduction
A candidate may publish the new preconditioned residual before the already
required global residual reduction, replacing the separate direction-publication
barrier. With the fixed frozen linear operator, form the next direction image
from its new residual image and the retained previous direction/history images.
Keep zero-direction handling, curvature checks and RF projection unchanged.
This changes floating-point evaluation order; compare against native and the
direct direction-image implementation. Count all retained vectors/registers.

### Resource reduction experiment
User requests reducing PCG resources. Preserve FP32 and all numerical terms.
Test smaller compile-time thread blocks as offline generic artifacts with runtime
CSR partition extents; adjust warp reductions and scratch consistently. Bound
register allocation only if compiler/runtime evidence verifies spills and timing.
Report per-block and per-world reservations, occupancy, and whole-control
throughput. Do not claim that more blocks with less per-block storage reduce total
world storage. Baseline variants with incompatible partitions must not be launched
through the same argument list.

### Live numerical publication and complete throughput integration
User requests integrating the resource-reduced CSR burst into the complete test.
Replace oracle matrix/preconditioner inputs with per-outer geometry/contact/body
assembly outputs. Keep native equations and count numerical CSR publication and
all packing/copy costs. Validate matrix, RHS, displacement, RF history, and replay
repeatability before timing independent worlds. Distinguish a complete local
assembly/solve measurement from a complete 20-outer simulation frame including
prediction, contact lifecycle, DAT and commit. A fixed symbolic contact support
is only valid while every live pair is represented; reject unsupported pairs.
Frozen controls must not be reported as the integrated result. No production
default changes are authorized by this test.

### Direct CSR numerical publication refinement
After the complete-frame result, user requests resolving assembly throughput.
Reuse the same native element functions once per unique element, publishing only
compact factors/forces. Deterministic destination owners contract those factors
directly into the packed scalar CSR consumed by burst; soft diagonal 3x3 blocks
are written to their existing inverse-array slots. Contact rows add in native
order; one vertex group publishes RHS and its 3x3 inverse. Body coefficients retain
native partials/joint formulas. Count compact-factor staging and every kernel;
remove the full-CSR-to-packed-CSR copy rather than hiding it. Preserve a runtime
coverage guard and validate every world's complete frame before timing.

### Translation-invariant material action check
The live fixture uses meters, not centimeters. Frame coordinate errors must be
reported using model.units_per_meter. A 2.9 mm frame discrepancy is not accepted
as numerical equivalence. Test the algebraically equivalent material action
sum_j H_ij (p_j-p_i): material block-row sums vanish by translation invariance.
Keep the block-diagonal preconditioner unchanged. Build the remaining block-row
sum only from inertia, planes and contact; retain body action unchanged. This
separates small inertial/contact terms from cancelling large material terms,
without removing physical stiffness, changing RF, or altering iteration budget.
Validate against native actions and full-frame state before using its timings.

### Contact row accumulation locality
For the authorized assembly repair, retain each active soft contact row in block
shared storage while accumulating its incidences in the existing deterministic
order. Load and publish off-diagonal coefficients once per row, retaining the
original material/plane/inertia/preconditioner equations and coverage checks.
Size shared storage from runtime maximum structural row width, never from a
scene-specific compiled constant. Include these loads/stores and any occupancy
tradeoff in real publication and complete-frame measurements.

A second locality candidate computes eight incidences concurrently, one warp per
contact, in bounded shared scratch. Unique scalar-row owners consume those
contributions in incidence order. There are no floating-point atomics. Reject
structural rows exceeding the explicit generic 256-scalar workspace capacity.
Any multiply/add rounding change requires the same numerical gates; never relax
them to accept speed.

For material publication, test contracting each unique element pair once in
producer order, then deterministically gathering its nine coefficients by CSR
destination. Count the expanded intermediate storage and reject the variant if
its additional write/read or launch costs outweigh factor-load reuse.

### Independent preparation overlap
After native contact response is ready, body preparation may run on an independent
stream concurrently with material and soft-contact CSR publication. The main
stream must wait for body preparation before body CSR consumes partials/inverses.
Retain these dependencies in CUDA graphs and clone all event/stream state per
world. No reduced work, stale coefficients, or missing body updates are allowed.

### Full-frame fixed-candidate ablation
User authorizes temporarily suppressing candidate query and rebuild in the FULL
20-outer frame, not repeating an isolated frozen local solve. Reuse the single
existing frame-start canonical candidate cache and its indexing arrays. Do not
record/copy candidate history per outer. Keep per-outer motion computation,
geometric filtering, contact lifecycle/AL, DAT, material/body publication and
RF/PCG/state updates live. Bypass traversal, BVH refit/grow, candidate pair append,
commit/prefix/scatter. Native coverage publication must preserve its contact epoch
and counter side effects: substitute a small immutable zero dirty-reduction input
so it does not reset candidate count or request rebuild. Account for that kernel.
Check canonical/header/tile arrays and candidate count stay unchanged, and inspect
Nsight graph labels to verify skipped kernels are absent and retained stages still
run. Compare query-on/off for native and burst in one process at1/8/16 worlds.
This deliberately lacks collision coverage guarantees and is a performance-only
ablation. Report changed contact workload/trajectory; do not call it an equivalent
simulator or infer pure contention effects if the surviving workloads change.

### Symmetric BSR and stage fusion (2026-10-10)
User authorizes redesigning live assembly to BSR, exploiting symmetry, and fusing
extra kernels. Keep this numerical experiment isolated until existing validation
passes. Store each upper 3x3 block once globally, including body6x6 as3x3 subblocks;
row incidence carries a block index and transpose flag. Soft self blocks retain
native3x3 preconditioner storage. The resident solver loads oriented row blocks
and preserves native RF/four-PCG equations and deterministic reduction. No floating
point atomic assembly. Runtime topology and extents remain data.
Combine producer launches where justified. Diagonal material owners may finish
contact-free RHS/inverse and append contact-active vertices; append order may vary
but each vertex has one independent numerical owner. Fuse active contact finish
into its owning row kernel. Reset the active-list count in the preceding producer
kernel. Do not remove an inter-block dependency without a kernel/grid boundary.
Write final displacement, history and residual directly to downstream destinations
from burst epilogue, preserving all existing buffers needed for verification.
A/B compare the existing CSR path in the same process, checking complete frame,
operator/RHS and runtime coverage. Report retained kernels and any regressions.

Within a solver CTA, deduplicate canonical BSR blocks again and use local
transpose references; do not expand both orientations in shared. This saves shared
storage without scattering floating-point sums across CTAs. Fixed-body rows in
the original full operator are zero although their columns contain joint terms:
symmetry applies to the free-DOF operator. Verify fixed correction/history zero
and compare the projected operator, without asserting symmetry of that original
row-constrained full matrix.

For pose/point publication, retain the preceding native soft-state kernel and
fuse adjacent same-stream body state and body surface-point kernels. Each body
owns one CTA, uses the native body-state macro, synchronizes its threads, and
processes only its native BodyRanges interval with the native body-point macro.
Bodies/worlds/proxies remain runtime extents. Keep old and fused variants in the
same frame A/B, and preserve all other stream/event dependencies and DAT stages.

### Consumer-oriented factor layout (2026-10-10)
Authorized experiment: preserve BSR ownership, contribution order and numerical
formulation; change material-factor storage to fixed small AoSoA vector groups.
The existing preparation kernel writes the new layout directly without an extra
transpose launch or global pair-coefficient array. Preserve the existing force
layout and contact/body/solver code. Use runtime element counts and padded factor
allocation for incomplete groups; no scene-dependent kernel specialization.
Compare real incidence-address32B sector demand for candidate group sizes before
interpreting timings. Validate actual published matrix, inverse, RHS and complete
frame versus the existing BSR path. Profile full1/16world makespans and L2 demand,
including producer overhead/resources. Remain isolated while native full-frame
acceptance is unresolved; reject variants that increase complete-path cost.

### Fused neighborhood material preparation/assembly (2026-10-10)
User requests on-chip production and repeated local consumption. Partition unique
BSR destination owners into bounded topology neighborhoods, with runtime static
incidence metadata. Within each CTA, compute each incident element once into shared
factor/force scratch, then assemble all owned blocks in unchanged contributor order.
Do not publish material factors globally. Account all boundary-element recomputation.
Each BSR block, material RHS and self block has exactly one owner. Preserve native
material formulas, symmetry and force summation order; no floating-point atomic
assembly. Avoid race-prone reset of a global active list inside the fused grid.
Existing contact/body consumers may consume completed material RHS/self blocks
after a kernel boundary, without an element-force global intermediate.
Bound scratch with a fixed generic element capacity and runtime partitions, with
explicit overflow rejection. Record partition storage, extra work, registers,
shared, spills and theoretical CTA residency alongside complete1/16world timing
and L2 demand. Native-solver numerical gate remains independently applicable;
no experimental production promotion before that gate passes.

Final neighborhood experiment keeps contact row scheduling on the existing compact
active list. A one-warp counter reset precedes the fused material CTA grid; it
replaces the removed producer launch, so publication has the same launch count.
No global material-factor/force intermediate is consumed. Split shared storage
by element kind (32+9 membrane floats,13+12 hinge floats) inside a fixed16KiB
allocation; reject partitions exceeding the byte budget. Fold zero-contribution
owners into existing neighborhoods. Order owned tasks by diagonal/off-diagonal
and contributor count, retaining each owner's numerical summation order. Clone
all runtime plan buffers independently per world in the throughput comparison.

### Raw-input direct output ownership (2026-10-10)
User authorizes the cost-model candidate. Stage only raw geometry/material/prior
and unique vertex inputs within each bounded CTA ownership patch. Every output
owner computes its contributors and accumulates its final symmetric BSR block
and elastic RHS privately, in original order. No material-factor/force global
publication, cross-CTA partials, or floating-point assembly atomics. Private
per-contribution temporaries are allowed; do not exchange numerical factors
between output owners. Final BSR/self/RHS are written for the existing separate
solver. On-chip raw input/metadata staging and block barriers are included.
Use unchanged generated constitutive/force expressions. Specialize address binding,
requested force corner and requested hinge gradient endpoints only; preserve arithmetic and native branch semantics.
Runtime plans carry bounded local indices; compilation never depends on scene or
world count. Reject capacity violations explicitly. Native separate arrays may be
loaded directly into shared without an extra global packing pass; include these
real accesses rather than claiming the modeled compact global-record traffic.
Preserve contact/body publication, AL, DAT, RF and iteration budget. Validate
against the current BSR path and profile1/16world full-frame query-on/off with
independent buffers. Existing native-vs-BSR discrepancy remains a separate gate;
do not promote experiment automatically.

Final completed off-diagonal blocks may be staged solely for coalesced publication.
A warp publishes only outputs computed by its own lanes after a warp barrier;
there is no cross-warp completed-output dependency or numerical merge. The CTA
barrier for raw-input loading remains required. Include completed-output staging
in the fixed scratch budget and preserve incomplete-warp bounds.

Output-selective hinge evaluation must preserve native expressions for the two
requested block endpoints and requested force corner. Skip force-only angle
work when no force is requested. Keep unused private entries initialized and
require bitwise matrix/RHS/RF and complete captured-frame equivalence for the
retained implementation. No approximation of divisions or material laws.

### Independent direct owners and input lookahead (2026-10-10)
User authorizes removing artificial synchronization/serialization. A direct owner
may read native immutable inputs through hardware on-chip caches instead of a
cooperatively populated shared tile. Such a path requires neither a material CTA
barrier nor a warp publication barrier: one thread owns and writes each completed
block/RHS, preserving contribution and arithmetic order. No numerical intermediate
exchange, floating atomics or new global factor buffers. The prior shared-tile
path remains an experimental comparator, not a mandatory implementation.
Inputs for later contributions may be read ahead; inactive/tail entries must never
be read speculatively out of bounds. Keep static plans/runtime dimensions generic;
no per-frame packing or scene-dependent compilation. Account increased requests,
cache misses, registers and publication traffic instead of assuming cache reuse.
Compare bitwise outputs and complete captures before performance acceptance.

An independent owner may own a fixed bounded group of up to four final blocks sharing a row. A static ordered
union of their element incidence evaluates common inputs once privately; each
block receives exactly its original ordered contributions. No factor exchange
between threads or partial global output is allowed. The diagonal, if present,
is the first output and owns its force accumulation. Validate union recovery,
unique destination ownership and tail bounds before upload. Requested hinge
endpoints may be a mask selecting the union; keep each expression unchanged.

### Static index expansion and bounded ownership ordering (2026-10-10)
User authorizes these two scheduling experiments. Expand immutable native element
record indices into a warp-field contributor plan at setup only. Store each
owner's original ordered membrane/hinge streams, with explicit per-lane lengths
and per-warp offsets; padded/inactive entries must not be consumed. Read positions,
parameters and history from their authoritative runtime arrays. No numeric
intermediate publication, frame-time packing, approximation or scene-dependent
compilation. Validate decoded native records exactly, including unused/tail slots.
Account actual duplicated/padded metadata and source sectors.

Retain pair membership and each output's accumulation order while permuting whole
owners. Form bounded neighborhoods from existing topology-neighborhood rank, then
group similar diagonal/membrane/hinge work locally. Compare actual unique vertex
footprints and gather sectors rather than assuming adjacent CTAs share L1.
Use independent index-only, ordering-only and combined comparisons; preserve
unchanged control outputs, DAT/AL/RF/PCG budget and full-frame stream dependencies.
This remains the isolated BSR experiment, not production numerical acceptance.

Local ordering may use complete existing warps as its indivisible scheduling unit.
Preserve lane membership/order in full warps and keep the partial final warp last;
order full warps by median topology-neighborhood rank, grouping four per CTA.
This preserves exact per-warp contribution counts and request sectors while
improving the measured CTA working set. No assumption of inter-CTA L1 sharing.

The complete-warp scheduling experiment may launch one warp per CTA, using the
same precompiled device instructions and runtime dimensions, to test CTA resource
lifetime effects. No additional threads, contributors, records or synchronization;
report the launch/resource change separately from index/layout effects. Compare
index-only and index+locality at the same block size before acceptance.

### Direct material register lifetime reduction (2026-10-10)
User authorizes reducing peak live registers in the isolated direct owner kernel.
Reorder independent constitutive evaluation phases and shorten temporary lifetimes
without changing expressions, per-output contribution order or ownership. Fixed
occupancy targets may guide compilation, independent of scene/world count; record
actual register allocation, local traffic/spills and resident block capacity. No
new shared exchange, barriers or numerical intermediate publication. Accept by
bitwise operator/frame checks and whole1/16world replay performance, not register
count alone. Production formulation/defaults remain unchanged.

Owner-private accumulator scratch may reside in component-major shared storage,
with the owning thread as its only writer/reader and no added barriers or cross-
thread numerical exchange. Include shared instructions/capacity in acceptance.
Immutable per-world native pointers may be bound as value kernel parameters at
setup; coefficients/positions remain live device reads. Do not introduce per-frame
host synchronization or scene/world specialization.

A fixed pair of material entry points may distinguish owners with an elastic RHS
from off-diagonal-only owners, so off-diagonal work does not reserve force-path
registers. This is output-kind specialization only, independent of scene/world
count. Validate the existing contiguous owner boundary and preserve contributor
streams including unaligned warp tails. Account the additional launch per outer
in full-frame measurements. No duplicated material evaluations or new merging.

Nonlocal optimization may pass existing thread-local candidate IDs and statically
known VT/EE kind directly to reference-geometry macros, avoiding a global write/read
dependency. Preserve the candidate table for later consumers and identical geometry
arithmetic, including FP64 rigid geometry and repair. Validate full-frame outputs
against the unchanged assembly/PCG baseline before adopting an experimental variant.
