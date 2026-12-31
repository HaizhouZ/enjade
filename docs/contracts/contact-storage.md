# Contact Identity, History, and Publication

Plane contact uses direct vertex state; mesh and analytic contact use a unified closest-feature identity and stable storage slots. Identity determines uniqueness and history; a slot represents only a storage location. Each outer iteration refreshes complementarity contact rows and DAT constraints separately, while DAT retains complete coverage. PCG, contact force laws, RF, DAT coverage, and iteration budgets keep their respective component definitions.

## Ordered Pipeline and Ownership

On the host side, `ContactSlots` centrally owns the bindings for slot tensors, history refresh, geometry production, and response publication. DAT borrows the same owner without creating mirror objects or a second response entry point; the BSR owner directly provides retirement and support-refresh operations. This organization preserves the device stages and synchronization boundaries below:

1. Recompute current closest features from the geometric supports of the previous outer's live contacts; search producers generate identities and canonical geometry in the same namespace from current candidates.
2. Merge identical identities in the single current-identity index and select the continuing history source. Each identity publishes only one geometry record; duplicate producers must not form candidate linked lists.
3. After the existing production/publication boundary, continuing contacts read history once, update the same slot, and publish the frozen response; new contacts only register birth requests.
4. Unselected old slots retire and invalidate their old adjacency entries; birth slots are then allocated, their history initialized, and their responses published.
5. Existing adjacency boundaries complete support publication, sorting, and area handling. At the endpoint, update the same slot history with recovered physical forces; the next outer continues with the same identity rules.

There is no floating-point response matching, legacy primitive-identity lookup, second history index, separate history compaction, or repacking stage. Geometric support is the input to the next closest-point evaluation and does not participate in another identity lookup. For the detailed nonlocal sequence, see [the nonlocal pipeline](dual-state-local-pcg.md).

## Identity and Continuing Contacts

An identity consists of two non-negative 32-bit feature IDs; vertices, edges, triangles, and analytic shapes occupy disjoint static ID ranges. Symmetric pairs are canonically ordered by feature ID; shape-mesh pairs keep the shape first. The full 64-bit value is the identity; hashes are used only for addressing and never substitute for exact equality. Static triangle-edge IDs are built and capacity-checked during model preparation.

Only exact zero weights may reduce feature dimensionality. Canonical corners and geometric operations must be determined solely by the identity so that different VT/EE or shape-mesh producers yield bitwise-identical geometry; first-arrival order must never decide physical results. Production reuses intermediates from closest-feature evaluation and constructs the final distance, normal, and analytic witness point once. Publication does not recompute closest points.

Continuing contacts retain their full geometric support so that recomputation on reduced point/edge features does not miss migration back onto the original triangle. When the refreshed identity is unchanged, the slot and support are retained in place; when the identity changes, existing history is transferred from that continuing support. When multiple old contacts merge into the same new identity, an old contact whose old identity already equals the new identity takes priority; otherwise a unique history is selected by lexicographical order of full support and old identity. Histories are never summed. This rule is part of contact-lifetime definition and must not be patched with legacy primitive lookups.

Only brand-new identities with no continuing source cold-start. A new identity's support is determined by lexicographical order over all new producers' full supports. When corner orientation flips, both the old multiplier and old normal are transformed; the existing normal-alignment (`> 0.5`), tangential-projection, and Coulomb-clamping rules then apply. The first outer performs history transport once; prediction does not advance persistent history. Production updates with `force_decay=False` retain the transported normal and tangential physical forces when actively loaded, without frame-start force decay; `True` preserves legacy behavior for automated comparisons. Both keep the existing tangential penalty-stiffness history update and zero-force episode/retirement behavior; FB and min-map use the current geometric gap, with zero legacy depth offset for mesh and plane contacts. The default is FB with `force_decay=False`. For the shared interface, see [normal complementarity](contact-complementarity.md).

Search margin defines only new-candidate coverage. Inside the default response horizon, a new contact activates when its closest geometric distance at the current DAT-accepted anchor does not exceed the contact radius plus the sum of `|weight_i| * collision_half_thickness_i` across corners. At the first outer of each timestep, previous-frame contacts are re-evaluated against the same radius rather than kept alive across frames by positive historical force or episode. Valid contacts already activated within the current step continue recomputing geometry and participating in the solve through subsequent outers even after leaving the activation radius or search margin, until the end of the step, with no extra exit tolerance. Retained solve rows do not pin historical force or shift the gap zero; unloading is determined by the current complementarity response and recovery. New candidates cannot use this rule to activate early. Identity retirement and merge rules are unchanged, and DAT search and coverage remain independent. New contacts initialize `episode = 1`; existing contacts reset `episode = 1` only when the endpoint normal-projected force is non-zero, otherwise decaying by the existing factor (re-detection alone does not reset it). Supports are recomputed from the anchor each outer. When geometry degenerates to zero distance, only that identity's existing valid normal/weights may be reused; new singular contacts obey the existing distance/status exclusion rules and must not borrow history from other identities.

## Unique Index and Storage

Each current identity has a single entry in the open-addressing table: full identity and unique continuing history source. The first successful inserter appends an occupied-slot index and writes canonical geometry; duplicate producers participate only in required source/support selection and do not store raw candidate lists. Producers never read unfinished geometry; existing kernel boundaries guarantee publication visibility without lock-waiting, cross-block spin-sync, or extra global barriers.

The table is initialized empty at allocation. Continuing entries reset their last-used key, owner, and carrier sentinels after unique publication, and newly born entries reset theirs after birth publication; no producer probes the table during publication, and unique entries do not read one another. Geometry payloads remain in place and are overwritten on the next outer. Birth publication simultaneously zeros the consumed occupied count (its work loop reads only the independent birth count); the next outer's clear resets only the existing vertex workspace and other counts without scanning the occupied table, and limits block count to what is needed to cover vertices. Existing kernel boundaries guarantee resets complete before the next outer starts. There are no cooperative kernels, cross-block syncs, extra round indices, or staging buffers. Exhausting the bounded probe count or overflowing contact/index capacity fails the step; truncation or silent continuation is forbidden.

The 32-byte history record for a slot uniquely owns `lambda3`, `k1`, `normal3`, and `episode1`. Refresh and endpoint read/write it directly with aligned 16-byte accesses; no AoS/SoA mirrors are kept. Current geometry caches and BSR frozen inputs are consumer views, not a second writable history. Unchanged continuing supports are not written back redundantly. Birth initializes full history before computing the response. Birth allocation reads the unique identity directly from the known source position, eliminating pending-key staging; its index entry is still reset after birth publication finishes.

Ordinary current geometry is an aligned 12-float record, and analytic geometry is 24 floats: 4 weights, 3 normal components, 1 distance, full 64-bit birth-support reference, and analytic witness point / padding. The index holds the unique current identity; the geometry record does not mirror it. The occupied-position list is traversed only by unique publication and is not a second identity map.

Reset and explicit model reload cold-start history for that input. Graph capture saves and restores all persistent and necessary scratch state, including the index, occupied positions, allocator, and adjacency. The external `World.contact_snapshot()` exports by unified identity without writing back to the simulation.

## Episode and Response

`episode` starts at `1`. When the endpoint-recovered normal force is positive, it resets to `1`; otherwise it is multiplied by `0.9`. Re-detected contacts within the step retain this value. `episode` scales both the affine force and the full symmetric tangent. A zero normal intercept may still retain non-zero curvature. Contact lifetime and physical-force history are independent of numerical assembly filtering.

## Response Publication and Support Ordering

Each outer first publishes geometry, support, and transported physical history, then updates areas and the contactless bulk diagonal at trial. The response stage reads the same geometry and computes forces and tangents using area-scaled normal/tangential compliance. Each contact writes its final result once into the 80-byte BSR input. See [the complementarity interface](contact-complementarity.md).

BSR contact support is published directly from current live contacts without going through scalar CSR matrix conversion. Existing corner adjacency provides the offsets/indices required by RHS, body, and area consumers, not input to BSR matrix construction. Every valid corner is retained, including valid zero-weight / zero-force corners; reduced invalid corners are explicitly `-1`/`0`.

All adjacency lists are ordered lexicographically by unified `(feature_a, feature_b, corner)`, never by slot or atomic arrival order. Under identical physical input, GPU, and build environment, repeated runs must produce bitwise-identical positions, velocities, and identity-keyed histories. Replacing legacy approximate matching with unified identity may change legacy contact sets and summation order; bitwise invariance against pre-migration trajectories is not claimed.

BSR corner adjacency uses stable row intervals: starts stay in existing `contact_offsets`, and actual ends are stored in row metadata. Valid entries per row are contiguous and sorted by unified ID; within capacity only changed rows are updated, while unchanged rows are neither copied nor re-ranked. Births are staged in existing integer workspaces; changed rows sort new corners, stably compact old corners, and merge them into the row inside the existing order block. Retirements and re-keys invalidate by old rank before slot reuse.

Existing reset saves old row intervals across contiguous threads and overwrites rigid static support word-by-word without launching a dedicated CTA per vertex; `counts` publishes new lengths and allocates intervals only for rows exceeding capacity; `emit` writes newly added corners and rigid support; `order` writes changed rows and soft support. Preparation divides half of the existing arena evenly across rows as power-of-two capacities within budget (reserving nothing if below 8 entries); empty rows retain their capacity for in-place reuse and grow only when exceeded. Capacities round up to powers of two; a bounded buddy free tree is exclusively maintained by a single warp in `counts`, with no cross-block locks or new barriers, reclaiming old intervals whose previous-outer reads have finished. The corner arena is `8 * cap` integers; the existing scratch buffer still serves sorting and no second persistent adjacency is stored. All allocator state participates in snapshot/reset. Allocation failure from pool exhaustion or fragmentation sets the existing capacity diagnostic and blocks downstream consumption; truncation, global rebuild, or silent fallback is forbidden. Finite capacity and rounding overhead must be explicitly accounted for in verification.

Soft and rigid BSR share the same identity/history publisher. Prediction maintains only DAT coverage and membership and does not generate a second physical history. BSR support indices are maintained as required by consumers.

### Soft Numerical Work Filtering

History adjacency is independent of numerical contribution. Final response publication registers contact slots that have non-zero force or non-zero curvature and at least one non-zero-weight soft corner. Area weighting is completed at final publication. The existing assembly-index stage traverses only registered loaded contacts, compactly writing corners and counts into the per-vertex temporary intervals already allocated by history maintenance, without a prefix sum or separate interval starts. It reuses birth and sort workspaces whose lifetimes have ended, recovering unified-ID order via existing history-adjacency positions without re-reading identity keys for comparison. There are no per-history-contact flags or extra kernels; contacts with both zero force and zero curvature are skipped.

Numerical assembly reads only the compact corner intervals; zero-contribution contacts do not read indices, forces/geometry/stiffness, or participate in contact Gram computation. Non-zero entries preserve the original floating-point summation order. Zeroing stale matrix entries is an independent responsibility: a contact loaded on the previous outer and zero-force on the current outer must still overwrite stale contact coefficients rather than leaving stale stiffness behind. Both rigid and soft paths retain zero-force non-zero-curvature terms; history lifetime, BSR topology, and DAT support are unchanged. All added device workspaces are included in capture/reset; reactivating a zero-force contact requires neither re-birth nor topology rebuild. Rows whose numerical corner count is zero skip contact-block traversal entirely while preserving the original row-end numerical completion site so diagonal inversion is not moved in a way that alters compiler floating-point codegen. Clearing stale contact coefficients is owned by the existing BSR reference-publication stage (see the PCG contract); this decision does not remove history adjacency or symbolic support and does not read zero-force contact payloads.

Local BSR support: after `order` obtains a soft row's complete sorted adjacency, it decides whether to rebuild based on added-corner count or length change, as well as on the first epoch. Unchanged rows keep their bitmaps and degrees; rigid generalized rows keep their existing reset/emit update. Changed rows merge support in shared memory within the same block; numerical responses are refreshed every outer, and structural reuse must never be mistaken for numerical reuse.

## Scene-Sized Capacity and Collision Membership

`contact_capacity = 0` selects an allocation plan during scene preparation, while positive values remain explicit upper bounds. The plan counts 3 DOFs per collidable soft vertex and 6 DOFs per body, with body surface sampling providing a lower bound on geometric workload. Slot / current-contact capacity is a power of two `>= max(1024, 8 * count)`; default search cache is a power of two `>= max(32768, 32 * count)`. This estimate is not a completeness proof; overflow still fails and is never resized inside a captured step.

Interior tetrahedral vertices are derived by subtracting explicit surface triangle/edge endpoints from volume support; they still participate in material, inertia, and linear solves, but do not enter VT queries or analytic planes. Existing collision masks intersect with topology masks; isolated particle and shell vertices still participate. Reordering must remap both masks and query IDs together; runtime scene counts must not select different executables.

## Source Organization Constraints

Contact implementation uses shared geometry, identity, history, search, and cache components; the same mathematical operation is not duplicated per consumer. Repeated parameter groups are passed via named structs that exist only during host preparation or compile-time expansion, introducing no device pointer chasing, data movement, extra synchronization, or new kernels. Refactoring preserves existing floating-point evaluation order, state transitions, and memory layouts; device interfaces declare only parameters actually used by consumers, removing unused inputs and branches fixed off in production while updating bindings and tests in lockstep; compile-time variations remain expanded inside existing kernels. Contact source code stays within the 3,000-line budget without evading it by moving contact-specific logic elsewhere or compressing formatting.

Only BSR consumes contact history and support indices; no color masks, native CSR, or per-color contact assembly are retained.

### Empty Mesh Publication

When there are no mesh contact pairs, keep the allocated corner row starts and overwrite actual ends to equal the starts, yielding zero valid entries. Never zero only the starts while leaving stale ends, and never traverse reserved capacity. Reuse the existing empty-publication kernel and graph state without adding a cleanup stage.

2026-10-28 allocator-tree fix: free nodes store the maximum allocatable power-of-two block order; the root of an empty pool is `log2(pool / unit)`, and occupied prefixes must not count as free. Initialization runs once on GPU and must match an integer reference node-for-node, including partially occupied and full pools. Initialization and updates maintain the same allocator-tree invariant.

Contact and DAT share mesh geometry preparation (corner loading, adjacent-feature exclusion, existing distance pre-filtering) while preserving their own canonical features, detection radii, prediction, and publication rules. Shared interfaces expand at compile time without adding GPU intermediates, stages, or round-trips. Query and cache layouts are declared by component schemas, keeping parameter order and world views consistent.

## Friction Saturation Response

The production response always accounts for saturation of the Coulomb disk.
At the current outer, retain the same projected force and normal response.
Scale the tangential quadratic response by the ratio of the disk radius to the
unprojected tangent-force magnitude, capped at one; use zero when the radius is
zero. Freeze this response for assembly, line-search linear recovery, and final
linear force recovery, followed by the existing physical projection. Mesh,
soft-plane, and rigid-plane paths share this calculation. Episode and area scale
force and response together. There is no feature switch or additional parameter.
Normal AL law, damping, history, initial state, and DAT remain unchanged.

## Collision Thickness

Model mesh data stores one non-negative collision half-thickness per vertex in
model length units. Shell vertices require strictly positive half-thickness;
`ClothCfg` always uses half the thickness of its `ShellMaterial`. `MeshCfg(collision_thickness=..., positions=...)` accepts an explicit
scalar or vertex array for shells. Creation, validation, and loading reject missing
or zero shell thickness instead of silently using an infinitely thin shell.
Legacy shell files must be explicitly migrated from known physical material
thickness; membrane/bending coefficients are not sufficient to infer it.
Solid boundary and rigid geometry retain zero added shell thickness by default. Model composition, body append (zero added radius), serialization, and
unit conversion preserve it. Runtime preparation packs it once. Search padding
is conservatively enlarged by twice the maximum radius, while each physical row
adds its barycentrically interpolated pair thickness to its activation radius.

## Contact Continuity During Complementarity Iteration

The default search horizon (the larger of 1 mm and the contact radius
plus twice the maximum half-thickness) is an open bound on new rows.
Inside it, both the requested search margin and the interpolated contact
radius include equality. Changing only the search margin cannot change
the boundary convention or the force at first touch. Increasing `rest_exclusion` invalidates the mesh
contact history so the next search applies the new eligibility rule.

Once activated within a timestep, retain the row and its physical history through subsequent outers, including anchor or trial separation beyond search margin. At the next timestep's first outer, reassess physical-radius admission. Trial gap alone does not retire a row or reset its history. The selected complementarity law determines its force and response during the coupled solve; separated zero force is a converged condition, not a separate publication switch. New candidates still require physical-radius admission; there is no episode-based cross-timestep retention. DAT coverage is independent, and DAT acceptance does not rewrite recovered force.

For plane row admission, round the plane offset plus vertex thickness outward by one FP32 spacing before testing the signed gap. Force evaluation uses the physical plane offset.
