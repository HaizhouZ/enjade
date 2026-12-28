# Mesh Hybrid DAT and global CCD execution

Simulation binds the mesh scheduler for Hybrid DAT and global CCD. Pure cloth and dynamic affine bodies use the same implementation. Simulation owns the world streams and device clocks. SolverSettings owns numerical budgets and diagnostics. Selection never reads a previous run, scene name, robot type or benchmark result.

## Building and running

Rebuild the native runtime, CuTe and PCG exports together in the configured checkout. The normal install includes all three components.

```sh
cmake --build build/cmake --target cute_kernels runtime_support hybrid_dat_kernels -j 3
```

Use [device windows](refill.md) for repeated steps. For synchronous callers, enable_graph() captures one frame and step() replays it. Uncaptured step() supports probes, uses the same mesh bindings and traverses the BVH directly where a device branch needs a graph. The outer speed test automatically enables graph capture for step().

The default keeps both iteration budgets. A fixed-budget first fold can be measured with the supported controller.

```sh
python experiments/contact/run_franka_gpu.py --tilted-fold --first-fold-only \
  --frame-timing --worlds 8 --execution concurrent --output NEW
```

Use a fresh directory per run. Record the solver, input and loaded build. Check the completed frame count, errors, lift and relative drift. Report world steps per second separately from wall time. For a single world use one world and serial execution. Follow the contact test order in the [experiment guide](../../experiments/contact/README.md).

## Global ACCD comparison

The optional global CCD solver uses the same mesh anchor search and incremental coverage checks as Hybrid DAT. It consumes the VT and EE queues after each correction. It has no terminal spatial LP or terminal search. The early-exit options for Hybrid DAT remain unavailable with this solver. With audit_contact_queues enabled, check anchor_keys and incremental_keys in execution_report(). Exclude these runs from throughput measurements.

Build the optional libuipc module and the CuTe inventory in the same checkout. See [the supported contact commands](../../experiments/contact/README.md) for the controller and validation settings.

```sh
cmake --build build/cmake --target enjade_libuipc_accd cute_kernels hybrid_dat_kernels -j 3
```

The narrow phase interleaves whole 64-thread VT and EE blocks in one launch. The two queues retain separate positive FP32 minima per world. Each candidate reads its own queue's incumbent atomically. A later decrease by another block only makes the old cutoff less selective. The libuipc step accumulator is monotone outside its tiny-step backtracking range. The cutoff stays above that range, and the first candidate still uses 1.1. The reported minimum is rounded down exactly as before. Plane sweeps use a grid sized to the vertex count and are skipped when there are no planes.

## Scheduling rules

* Bound contact work by mesh incidence (vertices, three entries per face, two per edge) and the device resident thread budget divided among concurrent worlds. Grid-stride kernels cover the full queue. Reduction launch sizes retain the original numerical ordering.
* Mesh contact geometry, response evaluation, publication, multiplier recovery and sparse contact emission share a grid limit at graph binding. The scheduler takes the smaller of the world contact grid and two 128-thread blocks per device multiprocessor. The second bound is an empirical launch target, not a residency requirement. The world grid already includes the concurrent-world share. Publication and birth/finish additionally use at most one block per four incidence blocks. Queue capacity and grid-stride loops still cover all live entries. Non-mesh paths retain their separate launch rules.
* Capture builds a conservative candidate table for identical topology, masks, capacity and slack. The shared table is limited by the size of one world's query and tree buffers. When the shared table exceeds that budget, eligible grids bind directly to live leaves. Smaller trees fall back to traversal. Empty tables, unsupported tree layouts and zero slack use traversal. All mutable caches, queues, controller state and failure words belong to individual worlds.
* Each forced search checks the actual envelope and live padding on device. A hit still refits bounds and filters candidates. On a miss, the bound schedule searches current leaf groups, repairs local query rows or traverses the BVH. The next forced pass starts with the last failing tile of 256 vertices. A miss there immediately selects the live route. A hit requires the entire circular scan, including the wrapped prefix, to pass. Each phase in each world has its own cursor. The first_tile_rejects counter measures early rejections on multi-tile inputs. All routes consider vertex–triangle and edge–edge pairs. The anchor allocates pages. Intermediate rounds refresh invalidated coverage. The terminal spatial solve writes its own queue sizes and never publishes a replacement anchor page table.
* Analytic collision, MPM and refinement use separate paths. Global CCD shares the anchor and incremental searches and does not run the terminal LP. Running out of a live contact or cache buffer remains an error.

## Grouped leaf search

Grid routes require both query sets to fit the world capacity and have at least four queries per SM. The guarded-grid route checks the shared table. The live-grid route handles a shared table overflow by skipping that table for both primitive types. Each pass refits the live leaves. Where a table cannot be used, compact frontiers use Morton-ordered groups of 32 leaves. Larger frontiers use spatial bins and retain the groups for coverage. Each target goes into a single center bin or a spill group. A bin holds 64 entries. Oversized targets and entries that do not fit go into the spill groups. A narrow query visits the intersecting bins expanded by half a cell and the spill groups. A wide query scans the complete groups exactly once. Leaf tests, collision exclusions and queue limits still apply.

The grid_queries report gives bin count, cell width and warps per query for vertex–triangle and edge–edge tests. Zero bins selects grouped traversal and ignores cell width. MeshBudget computes the per-world launch budget from device thread limits and concurrency. The query grid selects one, two, four or eight warps per query by rounding the available warps per query down to a power of two within those limits. Compact sparse frontiers use one warp and sparse hash searches use at most two. Sparse here means at most one page of shared pairs per query on average.

For mesh queries, a single world launches one block per four query warps so the GPU can balance uneven bucket loads. Concurrent worlds cap the launch at each world's share and cover the remaining queries by grid stride. Each warp packs its bins into a single sequence using prefix sums and visits up to 32 entries at a time. Spill groups are still traversed separately.

MPM Lite uses the same `MeshBudget` at world binding. The contact work estimate excludes the masked MPM grid prefix, so reserving more solver rows does not increase the estimated collision frontier. Mesh response, history, recovery and the local DAT row pass use the response budget. The local row estimate counts four endpoints per sample plus the independent columns. One-block Jacobi also requires space for both column vectors in device shared memory. The support and mixed PCG product kernels use the per-world warp budget. The particle transfer policy uses the occupied stencil count at initialization and the cost of scanning all reserved fields. The active node reservation does not affect that choice. No decision depends on a scene name or a material label.

These widths limit the workers in grid-stride kernels. They do not limit queue lengths, reduce contact coverage or change the PCG iteration count. Direct one-thread-per-item launches must still cover the entire array. Sharing a budget does not enable the incremental mesh cache or early exit for MPM. Its embedded trajectories still require swept queries.

Inspect `sim.execution_report()[i]["mpm"]` for the bound share, concurrency, response width and, where applicable, support and product widths, sorted transfer, local row width and shared relaxation. The top-level `grid` is the contact width. After a topology replacement the new binding reports its own widths. Unchanged worlds retain their bindings.

Cell sizing evaluates the median, 75th percentile, 95th percentile and maximum Cartesian span plus four times the cache slack. At capture, the host hashes actual centers from one pose in Morton order with the device hash and slot cap. The estimate counts spill groups plus the minimum eight neighboring cells times the size-biased mean occupied bucket length. It ignores future deformation, swept motion and query correlations. Both sizing and warp choices are performance heuristics. The actual live search rebuilds spill groups on each pass. The template owns the immutable order. Serial passes share scratch within each world. A hash bin has 64 slots. Its zero-based leaf indices use 16 bits through 65,536 leaves and 32 bits above that. Counts and BVH node IDs stay full width. Each query distributes cells round-robin across its warps. Each lane probes a different cell, up to 32 cells per warp per round. A ballot identifies occupied bins and the whole warp reads each selected bin in consecutive groups of up to 32 slots. Excess entries remain in the overflow groups.

Each query distributes whole Morton groups across its warps before loading their bounds. For forced EE searches, an eligible target must have a greater BVH node ID than the query. The packed edge item uses the unused third vertex field for the first group whose prefix maximum can exceed that ID. This skip applies only to the complete ordered list. Overflow groups have no guaranteed order. The final candidate test uses the original leaf bounds and paired lower and upper DOP values. The edge search reuses both loaded leaf boxes in the directional tests, swapping their roles along with the pair when only the higher node moved. The edge filter accepts either orientation. It skips the reverse test only when the first orientation already passed.

In incremental grid searches, growth marks every edge incident to a changed vertex. Only marked edges issue EE queries. When both edges are marked the lower node owns the pair. When only one is marked it searches in both directions, including earlier Morton groups. The kernel restores lower-node-first order before ownership filters, floating-point interval tests and queue writes. For VT queries the grid builder records up to 32 changed Morton groups and a mask of changed triangles in each. Unchanged vertices search only this list when it fits. The 33rd group forces a complete grid search with the original dirty checks. Changed vertices always do a complete search. The list adds 256 bytes per world in the shared grid workspace.

## Large working sets

Search queues, contact inputs, temporary sort and assembly storage, and simplex scratch retain their declared capacities. Large buffers with sparse access use managed memory where concurrent managed access is supported. The runtime prefetches at most 128 KiB per allocation before replay. The device can still back every page under high load. Size for the worst case when choosing concurrency. Unsupported devices keep the ordinary CUDA allocations.

A pure soft mesh has at most four 3-vector nodes per contact. Its sparse matrix bound accounts for their full 4 by 4 block product, row growth and static material support. Rigid and MPM scenes keep their generalized bound. The encoded coefficient limit is checked after sizing.

For BSR arenas of at least 2²⁰ blocks, a full square capacity is an upper
bound only. The prefix kernel appends rows from the beginning of the arena,
reserving at least 32 slots and rounding twice the requested width up to a
multiple of eight. Rows keep their slots until they outgrow them. If the
append would exceed the pool, the kernel repacks all live rows at exact
widths before publishing matrix entries. This keeps sparse accesses together
without moving the underlying CUDA allocations or changing the graph.
Smaller full square matrices keep their fixed row strides.

## Assembly and intermediate acceptance

### Analytic spheres and capsules

The 6D and 12D transition kernels share the body update and surface
publication schedule. For an analytic affine scene without soft vertices,
the fused path requires at most 256 threads after rounding the vertex
range to a warp, adding the body count and rounding up to a power of two.
Larger or mixed affine scenes keep separate body and surface passes.
Affine commit has no surface pass and stays on the parallel kernel.

For compact affine Joint DAT with dynamic primitive pairs, one block per
world computes the trial minus anchor increment once for both the sweep
and the maximal path. A block barrier precedes the surface update.
After the solve, a second launch applies the accepted fractions, updates
the surface points and binds the new anchor. Intermediate and terminal
solvers each supply their own fractions. This changes launch boundaries
only. The distance certificate and the joint constraints remain unchanged.

Concurrent 6D and 12D affine bodies share the scalar DAT page cache for
rigid-only sphere and capsule scenes. The scheduler can reuse the matrix
pattern when both the search and the previous contact history are empty.
Plane contacts remain active. Single-world search provides an uncached
reference. Rigid Joint DAT uses the same candidate search for sphere and
capsule pairs. With a live self-contact route, Hybrid Joint DAT uses one
motion fraction per moving body in the coupled final LP. Its diagnostic
report identifies this as `final_motion="body_fraction"`. The default
plane-only G1 path retains seven motion variables per body.

The rigid page cache stores the current capsule endpoints and swept
radius separately from the BVH bounds. A sphere has coincident endpoints.
The page filter checks a separating axis for the current swept segments
without the cache slack. It keeps the larger contact margin, the motion
bound and the numerical padding. A failed separation test always falls
through to the original distance solver. The additional storage costs
seven FP32 values per vertex in a cached rigid world.

Within one response pass the persistent kernel runs before the queue.
For two primitives, the queue can reuse a positive-distance packet
when the first hash slot already holds that exact pair from the same
anchor. Collisions in the hash table, mixed mesh contacts and overlapping
pairs follow the ordinary distance path. This lookup never reuses
a DAT witness after motion. The affine response shares each point
Jacobian across the normal and both tangent directions.

### Rigid Joint DAT scheduling

The binding step selects one rigid schedule from topology, concurrent
world count, contact capacity and solver settings. The policy lives in
`solver/_schedule/policy.py`. The single-world, mixed, unsupported and
low-concurrency cases keep the general schedule. Mesh scheduling has
its own coverage and audit requirements.

For fixed-budget batches of at least eight concurrent affine worlds
with sphere or capsule proxies, plane-only and compact pair scenes share
short-loop inlining and eligible Hybrid DAT assembly parallelism. The
plane-only path retains its original matrix, contact recovery and LP.
Adaptive plane-only batches retain the general assembly order. PCG
packing still checks thread limits, memory and SM demand separately.

Trial line search keeps the same rigid scheduling and contact cache.
The conditional empty-contact branch can still skip assembly work.
When line search is active, only assembly runs inside that branch.
The common solve then scales the PCG direction before mesh and plane
multiplier recovery. Without line search, the branch may fuse the
solve and mesh recovery and skip recovery on empty contact lists.

With at least eight concurrent worlds, the cached Joint DAT path can use
a flat list for two to forty sphere or capsule proxies. Each world must
own one vertex-triangle tree of proxy faces and have room for all
`n * (n - 1) / 2` unordered pairs. Mixed geometry, larger sets and
smaller capacities keep the normal BVH path.

On a coverage miss one block rebuilds the list in the existing query
buffer from the saved swept bounds. Each pair must pass the ownership,
body exclusion and separation tests. Both hits and misses check the
live swept segments. The distance kernel remains separate. Coverage
resets both the integration counter and the packed Joint DAT count.
Each accepted row updates the latter before any downstream reader runs.

The graph records up to four fixed intermediate sweeps inline. Adaptive
and longer loops retain their device control flow. Compact worlds use
the full assembly schedule on every sweep, including empty generations.
One block initializes the contact history and processes previous contacts.
After the separate geometry pass, one block publishes matches, retires
stale slots and allocates births in order. Block barriers separate these
stages. All row loops keep their stride and the original error checks.

For a timeline comparison, replay the same prefix before starting the
profiler, then capture an equal window with CUDA graph node tracing.
Compare per-world dependent work with the union of active kernel intervals
on the GPU. The sum of kernel durations across worlds double-counts overlap.
Use separate unprofiled long runs for throughput.

Measure both the default plane-only control and `--g1-scalar-final` on
the same frozen input when comparing self-contact costs. The second
control keeps the final LP parameterization the same. Use identical
time steps, iteration settings, joint targets and frame counts. A
24-frame 6D candidate-search window cannot measure sustained ABD contact.

The page cache derives a response grid from the collision topology and
the device share of each world. Cached rigid worlds use the same limit as
mesh worlds for candidate geometry and contact force recovery. Both kernels
advance by the grid width until they exhaust the live rows. The limit changes
the number of blocks launched and leaves the pair and history capacities
unchanged.

For an affine map with linear part A, transform the capsule endpoints by A
and expand the ball radius by an upper bound on the largest singular value,
`sqrt(||A^T A||_inf)`. Bound the motion of a point within distance R of the
body origin by `||delta t|| + R ||delta A||_F`. These bounds feed the same
coverage check and invalidation rules as the 6D rotational sweep. Both
search paths account for the expansion of the offset between a proxy and
the shape. The page filter already includes the rest extent E, so add
`max(0, sqrt(||A^T A||_inf) - 1) E` to the motion bound used by that filter.

For two affine primitives, try up to 16 shifted-axis steps before projected
gradient. Accept only a strictly separated pair with a support lower bound
above the zero threshold and a certificate gap at most one quarter of the
usual tolerance. Keep the full projected iteration and its final 16 axis
attempts for unresolved pairs. Each attempt evaluates feasible points on the
full affine shapes and the original support bound. The distance tolerance and
failure status are unchanged. To measure cache reuse, read the two counts
in `execution_report()` after replay and compare contact snapshots against
the single-world reference outside timed runs.

Intermediate mesh DAT uses the per-world contact grid for page commits, scatter and filtering. Each 128-thread block corresponds to four single-warp geometry scan blocks, subject to the geometry kernel's row limit. All passes retain grid-stride loops. The coverage pass packs the current position and motion bound into four floats per vertex. The filter reuses the decoded indices for the radius and projection. Analytic contacts still use the shape-aware radius. A half warp processes the occupied entries of one 16-row page, loading primary coordinates directly. This lets half warps finish without waiting for the entire block at each page.

For concurrent mesh worlds the combined incremental queue reuses the coverage decision in the graph. A rebuild commits and scatters with the original grid. On reuse the GPU resets both output heads, skips scatter and filters all cached pages. Up to one page per primary on average uses half the topology block estimate rounded up. A denser cache uses the full estimate. Both are capped by the same per-world thread budget. When both sizes reach this limit the scheduler keeps a single grid and the ordinary coverage branch. The cutoff and the two grid sizes are empirical. The page_grids report gives the two block counts and dense_reuse counts the full-size reuse decisions. The difference between cache[0] and dense_reuse gives light reuse on this combined path. Broad-only, serial and uncaptured paths retain their normal launches. Worlds run independently without cross-stream load sampling.

The scalar mesh DAT graph tests the number of limiting pairs during refinement initialization. When every world in the launch has zero limiting pairs, the graph skips incidence construction, its prefix scan and all refinement sweeps. Initialization still publishes the candidate count, resets empty offsets and copies the current caps into the previous iterate. Motion publication runs in both cases. A plane can limit motion even with no limiting mesh pairs. Joint propagation retains its own constraints.

Refinement scans incidence counts in vertex order. One 512-thread block per world processes tiles of 2,048 owners. Each warp scans four contiguous 32-owner strips and exchanges one sum through shared memory. The carry advances only after all 16 warp sums have been read. Partial tiles contribute zeros beyond the owner count.

Each DAT gather assigns eight lanes to an owner. The lanes traverse the complete incidence list in strips of eight and reduce a minimum within that subgroup. A clean owner still saves its previous iterate. Only dirty owners write a new cap and clear their flag.

Contact incidence counts and PCG partition weights use the same ordered strip scan. The scan reads four 32-item strips per warp and exchanges one total per warp. Contact counting handles 4,096 vertices per tile. Partitioning uses one 1,024-thread block for 4,096 units per tile. Row growth and pool repacking scan 1,024 rows per tile in the same block. For an all-soft system the raw partition boundaries are monotone. Subtracting 96 times the partition index reduces the upper step limit to a prefix minimum, with a constant lower limit in the shifted coordinates. Mixed systems keep their whole-body alignment checks.

For matrices with 33 to 1,024 bitmap words per row, one extra word records which groups of 32 words contain any soft-row columns. A rebuilt soft row writes the mask and only its occupied groups. Column generation consumes those groups in ascending order. An absent group can contain stale data. Rigid rows and matrices outside this range use the full bitmap. Both paths skip prefix work on all-zero groups. The order pass sorts contact keys once. When the old span plus births fits in a warp, the warp reads the entire row before writing its replacement. Deletion alone preserves the surviving order. Longer rows use the full merge.

Column generation, reference updates and numerical contact assembly each launch four warps per block. The sort uses up to four warps, reducing that count when private bitsets would exceed the 48 KiB shared memory budget. Each warp owns a row, including any tail beyond 32 entries. Every merge pass uses a stride of 32 and synchronizes only the owning warp. Adjacent rows can have different merge depths or no work at all.

Each evaluated mesh slot publishes a four-bit mask of soft corners with nonzero weight and a nonzero contact response or curvature. The reference pass selects these corners from the ordered source list in 32-entry tiles. Its output preserves order across tile boundaries and supplies the count even when the last contribution disappears. This replaces the atomic numeric queue and the second sort. Rebuild the contact and assembly kernels together with the matching Python bindings.

Each numerical contact row keeps its diagonal block in warp-local shared memory until the plane contribution is complete. Rows with no numerical contributions start with the material diagonal. The warp then reuses the contact tile for material forces. Up to 32 incident elements load in parallel and the three component owners sum them in incidence order.

The line-search launch grid is fixed when the solver is bound. Concurrent
endpoint replay assigns one contact worker per 32 geometry vertices, rounded
up and bounded by the per-world share and 128 logical tiles. Vector and
plane work keep their own launch slots. Workers traverse logical jobs with
a grid stride. The live row count determines only how many contact tiles
are valid, with one tile through 16 rows, then powers of two up to 128.
Each tile keeps the existing row assignment and reduction order. Both
evaluation and the final reduction read the same live count, so rows left
over from a longer previous step are ignored. No contact-count graph
switch or host readback is needed for line search. Eager, serial and
quadrature evaluations keep the full logical layout.

For endpoint line search on a soft mesh, the launch budget can split the nine step lengths into three groups of three. Each group reads the same contact row and writes disjoint scores. Vector blocks still supply the initial slope. The grouping preserves the original reduction order for each step length. It applies when the per-world share can cover three copies of the 128-block mesh contact grid. Worlds with a smaller share, mixed systems and integral line search keep the single evaluation of each row for all step lengths. Rebuild solver_soft_linesearch with its Python binding when changing this specialization.

Publication assigns eight lanes to the first sixteen entries of each prescribed row. The entire block shares remaining entries. The lower endpoint clears a fixed/fixed pair and the prescribed endpoint clears a mixed pair. This keeps one writer per packed block.

Material rows and joint support use fixed topology. The solver refreshes dynamic contact support and numerical coefficients at each assembly. For mesh assembly, the geometry stage first caches witnesses on the accepted state. The solver binds the trial positions, then overlaps publication of the contact history and incidence with material evaluation. Publication uses the cached geometry and the frame's old positions. Element factors read the aligned trial positions. Both branches finish before contact response reads the bulk diagonal. A refinement snapshot includes all incidence updates and keeps its own material schedule.

When the body reduction does not require a separate initialization step, mesh contact response can overlap row allocation. Allocation reads the degrees and contact count. Numeric reference updates wait for both the new layout and the response masks. After the prefix resets the active list, fixed material pairs can be written alongside sparse column and transpose generation. When body contact assembly already overlaps the layout pass, both finish before body reduction and material assembly begin. A final pair of branches writes the upper triangles of the soft and body rows. The soft rows own all cross terms. Publication waits for both. Consecutive forks preserve all outstanding predecessors with an empty CUDA graph node at the join. Uncaptured calls run sequentially.

The fused outer finish is limited to blocks of 512 threads or fewer. Larger meshes use split recovery and state updates.

For maximal Jacobi with a single-world binding, an even positive sweep budget and a compatible device, a cooperative grid handles intermediate joint propagation. One block propagates joint bounds and participates in certification. An empty point list needs only this block and skips the grid selector. For nonempty lists, up to eight additional blocks handle point work. Concurrent graphs choose a grid from the live active pair count and the appended joint row count. The smallest grid covers the soft points in one wave when the device budget permits. Larger grids double the number of workers up to the budget. Single-world replay uses all assigned workers without a graph branch. Grid-stride loops always cover the remaining work. Paired sweeps preserve the alternating buffers and the existing stop decision. Each row lane keeps its classification and fixed pair limit in registers. All lanes share the reverse index. Other configurations use the split launches.

Point projection follows the last refinement gather or joint commit. Its incidence links reuse the completed refinement entries or joint row workspace, and only clipped points need links. Every projection clears its heads and rebuilds reachable links. The next solve rewrites the live workspace before reading it. Large active and refinement buffers use the same demand-paged allocation policy as candidate geometry. The final spatial LP retains its own admission, solve and certification.

### Joint graphs and empty contact rows

Joint DAT keeps the logical shape `(worlds, columns, rows)` in `row_shape`.
The FP32 `Local` and `Raw` arrays store two 32-row spans per tile regardless of body count.
The physical index is `[world, row // 32, endpoint * 32 + row % 32]`.
The owner ID at that endpoint identifies the motion column.
Only the final tile can contain padding. The exact length of `Bound` limits
row publication and the scalar joint append uses the same logical capacity.
The final LP still uses the flat arena after local propagation completes.
Rebuild native AOT artifacts together with the Python bindings when changing
this layout, including the analytic rigid row packer.

### Joint DAT scheduling

Plain and Hybrid maximal Jacobi share the propagation scheduler. A resident
grid owns one world and alternates buffers in pairs. Odd pass counts, primal
simplex and batches with multiple worlds per grid keep separate offer and
commit launches. Hybrid binding selects the intermediate schedule after
applying its pass budget. Terminal LP storage remains independent.

* With no soft points, the resident block uses 128, 256, 512 or 1024 threads.
  A plane-only analytic world uses its capacity bound directly. Concurrent
  captured worlds with dynamic pairs or mesh rows select the width from the
  live row count. The maximum is capped by the logical capacity. The 1024
  variant retains the tiled overflow path.
* Soft points require separate workers. Their resident grid still scales by
  point count, active pairs and joint rows. The split path uses the existing
  point-worker schedule.
* Analytic plane and sphere/capsule pair constraints share a launch. Each
  warp appends its own rows. The terminal packer restores deterministic
  source order before pivot selection.

The dynamic solver stores one motion column per moving body. Each joint contributes rows indexed by its two endpoints. The incidence list, matrix assembly and both DAT passes use every edge, including closures and joints that share a child. A static body has no motion column. The publication kernel reads the same column map as the motion kernel. No traversal order is required. The existing limit of 2 to 30 bodies for joint DAT still applies.

The scalar final LP stores a seven-entry span per endpoint. Short motion vectors use zero caps and zero objective weights for padding, and only the physical entries are published. The spatial LP already stores seven modes per body. Its primitive motion bounds require floating bodies on horizontal ground. For prescribed controls, tree forward kinematics and subtree gravity compensation have separate assumptions. For a dynamic loop, use explicit joint endpoints with `Model.with_joints`.

The last contact offset stores the total incidence count. With zero entries, the same assembly kernel skips peer discovery and cross-contact accumulation. Joint and diagonal terms are still assembled. The runtime schedule and PCG remain independent of the joint graph topology.

### Reusing fixed contact and matrix support

Geometry preparation identifies unused analytic sample slots. A device scan retains the union of mesh vertices, plane samples and ordinary geometry in vertex order. Preparation reads one count per distinct input template to size the arrays. Replicas share the immutable index map. A group with different maps uses the full index range. Plane evaluation and rigid contact assembly read the same list. Affine reduction uses its compact offsets. Six-coordinate coefficient readers keep the original geometry indices and the unused entries stay zero.

When mesh contacts cannot add matrix entries, binding constructs the sparse columns and transpose references once. Each solve still checks status, resets the active list and recomputes numerical coefficients. Dynamic contact graphs retain the full incidence refresh.

### Resident PCG partitions

The material topology selects the cache policy. Surface and rigid systems
keep the same partition boundaries and cache cutoffs to preserve FP32
reduction order. Tetrahedral systems size the cache in warp multiples
after reserving static shared memory. They may add partitions within the
same resident wave to cover static BSR entries. Packing is evaluated
after that expansion.

Surface assembly writes contiguous components across elements and sums
each vertex in incidence order. Volume assembly writes contiguous fields
within each element and splits high-valence diagonal rows across eight
lanes. Both expose the same logical element and field indices. Force-only
refinement uses one local row per thread.

Packed PCG and the six-column specialization store block indices in the
cache and convert them to scalar offsets on read. Wider cooperative solves
store scalar offsets directly and omit zero-inverse rigid rows. All
widths omit zero-inverse prescribed vertices. These choices are fixed
at compile time and do not depend on the robot or task.

The FP32 block-Jacobi solver can place two or three logical 288-thread
partitions in one CUDA block. It keeps the partition boundaries, reduction
order, history and iteration budget. A block barrier and shared memory then
suffice for crossing partition boundaries. Both schedules read entries
beyond the cache directly in row order.

Admission checks the device thread limit, shared memory and aggregate
cache target at maximum residency. Normally the matrix support bound
must fit this target. Rigid-only batches may use the fixed matrix work
for this check when the number of concurrent worlds is at least the
partition count and the unpacked grid across those worlds has at most
one block per SM. This lets small batches share the packed schedule
even when contact reserves a dense matrix. The full support bound still
controls cache sizing. Larger dynamic batches retain the cooperative
grid when the reserve exceeds the target. No matrix entries are dropped.

The G1 production impact runner records PCG launch sizes and the final
partition entry counts of the first world in `run.json`. The counts are
read after timing and do not represent peak occupancy.

## Final Hybrid DAT spatial LP

The full solver for ordered rigid body fractions uses the same schedule
with and without dynamic pairs. For up to 40 padded columns and capacity
below 4096, a failed upper-corner check on at most 1024 live rows leads
straight to full preparation. This avoids speculative subset retries.
The component solve and final certificate still run. Concurrent captured
worlds can price up to 256 retained rows in one block with both inverse
banks in shared memory. More retained rows use cooperative pricing.
Only the ordered packer guarantees at most two coefficients per row.
Seven-mode spatial rows, folded models and mixed meshes keep their
general admission and certification logic.

For a reserve of 1025–4095 rows the same graph can run compact full
preparation or Direct depending on the live count. Direct retains its
own pricing and retry policy. Capacities of 4096 or more keep the large
admission graph. The counters below only track Direct attempts.

The direct solver uses one CUDA Graph loop per world. Subset and full passes share the same parallel component solve, pricing kernels, row numbering and scratch storage. A pass runs once per attempt. A world never races a speculative solution against a full solve. The small upper-corner screen and the large working-set policy keep their own admission rules.

* An empty LP returns its upper bounds after checking finite nonnegative costs and bounds. For up to 1,024 rows and 4,096 points the existing upper-corner test still runs before the working-set path. At 4,096 or more rows the existing batch screen, component measurement and large working set remain available.
* For other inputs below 4,096 rows the GPU evaluates every original row at the actual upper bounds. It counts violated rows and distinct positive columns with room to retreat. A subset requires fewer than one quarter of the rows and either at most 32 such columns with at most 1,024 rows, or more than the 64 columns of a resident basis. Other cases start with full closure. These cutoffs are performance heuristics. The feasibility test is independent of them.
* With a nonnegative objective, any column that occurs only with nonpositive coefficients in the retained rows can stay at its upper bound. Increasing it never hurts feasibility or objective. Dropping rows gives an upper bound on the original optimum, so a subset optimum that passes all original constraints is also optimal up to solver tolerances.
* Each attempt checks the actual FP32 candidate against all original inequalities and bounds. Omitted rows also get a normalized FP64 check. On a miss the solver adds violating rows and considers constraints that can tighten when their positive columns retreat. This expansion runs once at most, only when the selected and missed rows together are fewer than half the input. A solver error, a dense retry or another miss goes to full closure from a clean workspace. Full-solve failures propagate through the normal error flag. Only a certified solution updates the output.
* With record_dat_stats enabled, final_direct_passes reports cumulative per-world attempts. The keys subset and full count initial decisions, expand counts enlarged subsets and fallback counts full retries. The latter two overlap with subset. Screened corners and large working sets do not contribute to these counters.

### Analytic motion bounds

For floating spheres and capsules on horizontal ground, a sign change in the motion field produces a cycle of inequalities between scale variables. The differences sum to zero and each is nonpositive, so every scale in this cycle must be equal. All such cycles for one body contain its seventh mode. A zero translation does not join the cycle. Packing takes the union per body, including across shapes.

The unit-bound LP substitutes the seventh mode for every tied column and adds the corresponding unit objective weights. It keeps the original column slots to preserve row indexing. The final pass expands the FP32 solution and checks the original FP64 rows at the original tolerance. A failed solve or failed certificate triggers a cold solve of the original problem. The two sequential solves share a simplex bank. This reduction applies only to analytic primitive motion bounds. Mesh contact and per-vertex limits retain their existing LP.

### LP workspace lifetime

The graph binds only routes reachable under the row and column capacities. A world that captures admission as part of its step creates a standalone LP executable only on explicit standalone replay. Sibling conditional nodes reuse streams. Simultaneously open bodies and independent worlds own separate streams.

The iterative working set can start only for 4,096 to 100,000 live rows. Its basis, prediction and selection buffers may use coefficient storage past the maximum live prefix for this route. The original row index map needs only 100,000 entries at most. PDHG weights, nomination keys and pair indices use the same storage in successive kernels. Full and direct solves do not bind the working-set cache. This lets a large full solve or fallback reclaim the entire coefficient buffer for its own live rows and spill area. Never keep working-set data across a fallback or a new admission.

For small capacities the arena reserves two square simplex banks and a row table sized by the maximum input dimensions. The native limit and spill behavior remain in force for larger problems. Rebuild both hybrid_dat_kernels and cute_kernels together when changing the workspace layout or the AOT argument schema.

## Local broad-phase reuse

On the local BVH route each world maintains a list of potential leaf pairs per query vertex or edge. The anchor and terminal passes run in sequence and can reuse the same rows. They always refit the current bounds and run their own intersection tests, filters and queue publication. No solver state or contact force is cached in these rows. Intermediate DAT iterations use separate rows because their swept bounds grow between refits. They retain the original dirty-vertex and page updates. Both the cached and rebuilt paths test current geometry before emitting a pair, and emit only when the query or target is dirty. Rebuilds store eligible pairs even when both sides are clean so a later change on either side can find them.

Let s denote the physical cache slack. When building a row the search expands the live broad-phase padding by 3s. Each endpoint of a query bounding interval may move by s from the build position. Each target endpoint can move between opposite sides of its reference interval, for a total of 2s. These bounds apply to swept boxes, so changes in both the start and end positions count. The geometric tolerance of the live test stays unchanged.

A row is rebuilt when the query leaves its interval or the current padding exceeds the stored padding. When a target leaves its interval, the GPU recenters its reference and invalidates queries that overlap the new reference with the stored padding plus 2s. That extra margin covers future motion of both sides until the next invalidation. Bounding the changed targets in contiguous groups may invalidate additional rows. The old location cannot create new pairs and every candidate is retested against live geometry. The local list holds up to 64 pairs for intermediate edge queries and 32 for all other queries. The world's queue capacity divided by query count also limits each list. A traversal that exceeds this limit still emits all passing pairs and marks only that row uncached. The usual global queue capacity checks still apply.

The `anchor_local` and `terminal_local` reports list VT and EE counts in that order. Each counts reused and rebuilt rows on shared-table misses only. The separate `incremental_local` counters cover the intermediate queries. Overflow counts are included in rebuilt rows. The separate `cache` counters record intermediate rounds with no changes and rounds with at least one change. A change does not imply a full-tree rebuild.

## Diagnostics and numerical options

Call sim.execution_report() after run.result(). Each world reports its grid, capture route, incremental cache counts and, when a candidate table exists, checks and misses by phase. Counters accumulate during the solver lifetime. With SolverSettings(audit_contact_queues=True), each forced search also traverses the same state and compares both sets of pair keys, including duplicates. For cached intermediate queries, `incremental_keys` compares raw leaf pairs against the original dirty traversal before the narrow phase. Read the report to raise on mismatches. The Franka flag is --audit-queues. Exclude audit runs from timings.

The following settings change the solve and are disabled by default.

* inner_rtol compares the residual norm with a fraction of the initial norm in resident RF-PCG. Its update count excludes the history seed.
* outer_speed enables a test after at least two solves when the budget exceeds two. For more than 1,024 soft components up to 256 blocks reduce the absolute maxima before the final block checks the exit condition. Nonfinite components force continuation until the budget is spent or the state becomes finite. The maximum raw soft component and an affine displacement bound must be below outer_speed times dt. The affine bound uses twice the larger of the maximum translation component and the largest linear component times the maximum rest-point L1 radius. The selected direction still goes through terminal acceptance, multiplier recovery and the final spatial solve once. The test does not certify force equilibrium.
* For an explicit early-exit comparison use --inner-rtol 1e-4 --outer-speed .01. Compare trajectories at identical settings. Keep the fixed-budget reference separate.
