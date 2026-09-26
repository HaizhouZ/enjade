# Ordered coloring and local color fusion

Experimental design requested2026-09-25; not the default runtime. Preserve native material/contact laws, one local update per vertex, original color order and per-color DAT. TileLang owns numerical work; layouts/threads remain compiler-inferred. No strong-local iteration, frozen material tangent or cross-platform execution claim.

## Topology and storage plan

1. Keep persistent external vertex/primitive IDs separate from physical storage slots. First preserve existing color membership/order. Construct connected-body and spatial Morton keys from rest geometry, then physically order vertices by `(color, body, spatial key, stable ID)`. Merely sorting an index list does not satisfy this design.
2. Apply one bijection to positions, displacement, mass/flags, velocity, inertial/prior/reference state, targets and all vertex references. Keep triangle/tet corner order, orientation, stable primitive identities and contact history keys. Map external forces, viewer selection, targets and exports through the bijection. Worlds own independent permutations.
3. Store each color as contiguous intervals. Within an interval, process spatially neighboring logical vertex tiles. Optionally cluster material records by spatial key; remap incidence addresses while preserving each vertex's original incidence/reduction order. Regenerating CSR in physical element order can change summation and is a separate numerical check.
4. Build plans only at construction/topology replacement; maintain stable external IDs through tearing and invalidate affected colors, incidence maps, candidate ownership and captured dispatch plans. Material coefficient changes do not alter membership or silently omit previously zero terms. Plastic rest updates refresh invariants; spatial order remains valid for correctness and may later be rebuilt for locality, outside sweeps.
5. Recoloring candidate: visit highest saturation first, break ties by degree and body/spatial rank, choose the lowest legal color; then move a vertex to a less populated legal color only when this strictly decreases the sum of squared color loads. Balance repair terminates without increasing color count. Compare both the full material conflict graph and the triangle/tet conflict graph with explicitly versioned same-color bending reads. The latter follows the existing snapshot treatment of opposite hinge vertices; it does not permit raceful writes. Select using color count, balance and neighborhood traffic jointly. Changing membership/order changes finite-budget VBD behavior and requires separate convergence/motion checks. Do not increase color count merely to make original same-color bending reads safe: the versioned read rule below already handles them.

## One color: ownership and read versions

At a sweep reference reset let `r` be the position snapshot, `d=0`. Let `B` be the union of **all current DAT candidate endpoints**, including candidates that currently produce no truncation. The set is fixed throughout the color interval and rebuilt on candidate refresh.

For a vertex outside B, colors before its own color cannot move it. At entry to its own color its position is exactly r. Maintain two compact position/displacement banks for B, with one immutable color-entry bank and a distinct next-color bank. Preserve stored d as well as Q; do not recover d by subtracting rounded positions.

Every current-position read in material, contact and inertia evaluation uses:

```
read_position(j, current_color):
    if j in B: return endpoint_position_previous[j]
    if color[j] == current_color: return r[j]
    return Q[j]
```

This also preserves Jacobi-style reads between native same-color bending/contact neighbors. Do not silently use live Q for such neighbors.

Independent workgroup ownership within one color dispatch:

- Ordinary vertex tiles own current-color vertices outside B. Read neighbors through the accessor; evaluate original membrane/bending/tet/contact contributions, accumulate local force/Hessian and solve in local storage. Write final d and `Q=r+d` in place. No global material contribution, matrix or force buffer; no factor reset/apply traffic for vertices whose factor is identically one.
- A DAT component workgroup owns one connected component of the candidate-endpoint hypergraph. Initialize local proposed displacements from the immutable endpoint bank. Compute original local updates only for its current-color vertices, retaining non-color endpoint displacement and prescribed-vertex rules. A workgroup barrier publishes all proposals. Evaluate every owned candidate with the original endpoint-specific factors and min-reduce into component-owned factors. A second workgroup barrier precedes applying every endpoint and publishing Q/d plus the next endpoint bank.
- Every candidate belongs wholly to one component; components have disjoint endpoint writers. Material/contact reads may cross components, but read immutable color-entry versions. Ordinary writes cannot corrupt those reads because current-color non-endpoints are read from r. No inter-workgroup barrier, global numeric atomic reduction, CPU wait or spin loop is required inside this dispatch.

The next color starts after dispatch completion and swaps endpoint banks. Preserve reference-only DAT geometry preparation, all remote endpoint updates, original dummy/parallel branches and directed candidates. Do not skip a candidate or non-current endpoint merely because its vertices were not locally solved this color.

GPU implementation refinement: a component workgroup may keep proposals and factors in its exclusively owned entries of the existing global D/factor arrays, with workgroup publication barriers. Other workgroups never read those entries for DAT; all cross-component force reads use immutable endpoint positions. Consequently only endpoint Q needs double banking, and D need not be reconstructed or double-buffered. Allocate banks to the topology's vertex capacity to support arbitrary changing candidate membership without host resize/readback; read/write only actual endpoints and report allocated bytes separately from traffic. Stream all vertices/candidates of a component through logical tiles rather than capping its size. This supports large components correctly but can serialize expensive endpoint work; measure that cost explicitly. A bounded set of component workers processes the device-counted component list; it does not prescribe hardware thread count.

Dynamic component construction must be device-side, costed within collision refresh, with no host count readback. Reuse a component plan only while candidate identities/connectivity are unchanged and that fact is established by the existing invalidation machinery. Candidate insertion across components requires a new plan before use. The CPU prototype is an audit, not the runtime construction algorithm.

Component size is an explicit plan constraint. Streaming candidate evaluations does not remove the need to own all mutable endpoint proposals/factors. For an oversized component, design an explicit two-dispatch representation: first publish all endpoint proposals in an immutable compact buffer while committing ordinary vertices; then let endpoint tasks gather all their candidate contributions and apply from that immutable buffer. This may recompute candidate geometry across endpoints, but has no D read/write race. Select/cost a supported execution plan before dispatch; never truncate, silently serialize a whole world, or fake a global barrier. No automatic performance threshold is established yet.

## Sequential dependencies

Required edges are neighbor-version publication before a local force read, current endpoint proposals before a candidate factor, and all incident factors before an endpoint apply. Same-color reads must also finish or use an immutable version before overwrite. None requires unrelated regions/worlds to wait **inside** the fused color operator. The split local/DAT/apply boundaries are therefore not mathematically mandatory.

The one-color design retains color-to-color dispatch order. Merging colors without a grid barrier requires more than concatenating loops. A separate temporal-tile experiment can read an immutable interval-entry snapshot, simulate two colors locally over the complete backward material/contact/DAT dependency closure, and publish only uniquely owned interior vertices. Halo vertex work may be duplicated; halos never publish. Preserve all candidate endpoint versions at both colors and original local visit order. Closure, halo work, position snapshot traffic and workgroup resources are charged to cost. Fixed color-independent force/dual/reference data may be reused; current nonlinear material responses may not be frozen.

Do not cross sweep search/history/dual boundaries in that experiment. Longer intervals are accepted only if the full versioned closure and resource bounds are verified; no speedup is inferred from fewer dispatches. A dependency DAG can permit region-local progress, but a portable implementation cannot substitute unsupported cross-workgroup signaling for dispatch dependencies.

## Verification before implementation adoption

User follow-up2026-09-25: stop CPU validation. Subsequent implementation evidence must come from actual TileLang GPU execution; do not extend CPU trace replay, topology/address proxies or CPU numerical prototypes as acceptance gates or performance results.

On GPU, compare reordered/fused and original paths from identical native56/110/156 inputs, mapping results back to stable IDs. Check per-color positions/displacements, DAT factors, force/branch behavior and contact identities, including same-color bending and remote DAT writes. Exercise zero/dense/no DAT, multiple and oversized components, prescribed endpoints, topology/material edits and independent worlds through the GPU path. Historical CPU design checks do not establish GPU implementation correctness or speed.

Then compare complete50-sweep1/8world latency, issued work, resource use and actual memory counters with all plan preparation included; retain physical motion/contact/hold checks. Default adoption requires measured benefit and numerical validation. No performance claim follows solely from this design.

## Explicit two-dispatch variant

Also implement `inplace_split` as an explicit comparison, without runtime heuristic selection. First dispatch computes every current-color local update in parallel. For a DAT endpoint, leave Q unchanged and publish only its displacement proposal. Ordinary vertices publish Q directly. Its read accessor returns live Q for DAT endpoints (unchanged throughout this dispatch), reference r for current-color ordinary vertices, and completed Q otherwise. Thus neither endpoint banks nor connected-component construction are required.

Reset DAT endpoint factors to one in the first dispatch, with disjoint factor ownership; local assembly never reads factors. Second dispatch uses one workgroup per world to stream all DAT candidates, min-reduce original endpoint factors, barrier, and apply all endpoints. Reuse reference geometry after color zero. This explicitly serializes DAT candidate tiles per world, but not expensive endpoint material updates. It supports all candidate counts up to the declared capacity without truncation; measure dense candidate behavior. It is an existing DAT/apply ownership pattern restricted to endpoints, not a full-world material serialization or a hidden fallback. Keep this choice explicit and charge all membership/preparation work.

For physical color ordering, use direct interval vertex IDs in the local update, and determine same-color membership by interval bounds instead of fetching a particle-color tag for each neighbor. Bounds come from each world's own offsets; this requires physical ordering, not merely a sorted work list. Keep the endpoint predicate and original per-world incidence/reduction order.
