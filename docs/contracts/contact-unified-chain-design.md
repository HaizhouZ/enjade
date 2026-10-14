# Unified contact identity: complete replacement design

Design requested and implementation authorized 2026-10-13 (“做干净”).
Production replacement authorized by “完成清单中所有任务”. Validation uses an isolated package before adoption; the previous fast package is an offline reference only. Scope is unified identity and compact history.
No CUB active-set sort/scan port and no new contact-assembly scheme.

## Ownership and ordered workflow

One physical contact key owns uniqueness, history, ordering and diagnostics.
A slot is a storage address, never a second physical identity. Parent VT/EE query IDs do not own physical history, a physical lookup table or
source ordering. A contact also needs geometric support for its next closest-point
evaluation: a reduced point/edge feature alone cannot detect migration into a
parent face. Store that geometry as two references in the same static feature
namespace, in the former cached-normal fields; these references are geometry
inputs only, never historical identity. A retained contact whose refreshed physical key is unchanged keeps its geometric
support; uniqueness of old keys guarantees one such producer. For a new key, select
the lexicographically smallest support among producers. Append order cannot choose
future refresh geometry.

1. Classify physical candidates using their existing closest-feature result.
   Emit an exact canonical feature-pair key and current geometry. No second
   geometry certification against a template and no response-tolerance grouping.
2. At the existing geometry-publication boundary, resolve uniqueness and retained
   history using that same key and one current-record index. Only a unique current
   contact reads/transports historical state and publishes its response.
3. Reuse the elected retained carrier’s slot; otherwise initialize a birth.
   Retire unclaimed old slots before allocation, using the existing boundaries.
4. Publish support and existing packed BSR inputs. Sort corner sources by the
   unified key and canonical corner number; retain the fast survivor/birth merge,
   unchanged-membership reuse and stable row intervals. Reuse unchanged soft-row BSR support under the contact-storage contract; rigid rows keep their existing update without a new change-detection pass. Keep stable row intervals and local growth under the storage contract.
5. Endpoint AL update writes necessary history back to that slot. The next
   refresh repeats with the same key rules. Reset/graph snapshots own all state.

## Key definition

Use exact topology features: vertex, edge, triangle, analytic shape, each with a
unique model-time feature number. The physical key is an ordered pair of32-bit
feature numbers (64bits), with feature kinds encoded in disjoint number ranges.
Validate the combined feature count fits32bits; never truncate or use a hash as
identity. Symmetric pairs have a fixed endpoint order. Point-edge and point-face
retain canonical roles; endpoints and triangle vertices use fixed model order.
Shape-mesh keys include the actual shape and mesh vertex/edge/face, not merely a
body proxy. Shape pairs use both shapes. Existing one-witness convex/SDF pairs
require a deterministic tie rule on nonunique witnesses, derived from the common
feature, independent of the originating triangle or append order.

Model-time edge numbering should reuse existing surface-edge IDs. Mapping a
triangle's edge feature to its edge ID may require static triangle-edge topology
metadata (3 integers/triangle if not already present); this is a real additional
read and storage cost, not a free64-bit encoding. No per-contact translation table
between old and new identity is allowed. Static metadata must fit the model ABI.

Canonical geometry uses the same arithmetic and orientation for every instance
of a key. Classification cannot drop tiny nonzero weights just to fit a key.
No second exact/approximate geometric-key namespace and no original-primitive
fallback history owner. Singular normals use only that same key's valid prior
normal and the defined geometric fallback, never another parent's arbitrary state.

## Unique record construction and lifecycle

The authorized complete replacement builds one current record per64-bit physical
key in an open-addressed table. This table resolves identity, not a linked list
of candidate rows. Producers atomically claim the exact key; only its first
insertion reserves an output row and writes canonical geometry. Other producers
never read partially written geometry. The existing producer/publication kernel
boundary makes every field visible before use. There are no locks, waiting on a
producer flag, or additional global synchronization. Full-table exhaustion fails
explicitly; the finite table probe cannot silently drop a candidate.

The table contains key, one retained-history owner, and one compact list of
occupied table positions. Fresh duplicates atomically minimize their geometric
support reference, using full32-bit references. This is geometric input, not a
second identity table. Retained producers precede fresh discovery at the existing
boundary. They offer their old slot with a compare-and-swap selection using
immutable previous support/key fields: unchanged physical key wins; otherwise
minimum support and previous key wins. CAS retries resolve update contention;
no thread holds a lock while waiting for another thread to progress.

Only the final unique record publishes force, history and BSR inputs. The chosen
retained slot is reused, including at a closest-feature transition. Orientation
changes transform old normal/multiplier together before the existing transport
law. No unchanged support is written back. Truly dead slots retire before new
record allocation; source ordering is invalidated only on key/corner changes.
Current key and the slot's physical key share one namespace. A slot is a storage
address, not a separate identity. The allocator and BSR corner adjacency are
necessary storage/consumer state; no primitive-ID lookup is retained for them.

Canonical geometry is identical for duplicate producers. Generation must derive
it once with consistent closest-feature branch arithmetic and orientation. A
first-insertion geometry write is accepted only after bitwise duplicate tests;
otherwise this design must be corrected, not protected by a race or a tolerance.
Singular retained contacts preserve their prior key and valid geometry; singular
fresh contacts remain excluded under the existing rule.

## Data replacement, not additional packing

The new physical key replaces SlotKeys(kind,left,right), output physical keys,
source ordering comparisons and all physical find_slot calls. Remove old primitive lookup from publication and remove the response
predicate/support hash/permutation. The previous table builder has no active
body-BSR consumer and is to be removed in the complete-replacement cleanup.
No separate parent-key history lookup or ordering table survives on this path.
Geometric support resolves competing retained carriers within the one current-key record; it is not a second indexed identity.

There is no linked candidate array. Each occupied key has one aligned current geometry record and one retained owner. An occupied-position list drives publication. Capacity storage and alignment padding are counted explicitly; only unique geometry is written, without a separate repacking pass. Canonical corner IDs are decoded from static feature topology when publishing, replacing scratch ID loads with topology loads; account for both.

Keep the existing four-corner consumer ABI: lower-dimensional features have
canonical active corners and explicit invalid/zero padding. BSR+burst, force law,
DAT candidate coverage and iteration counts retain their owners. This changes
source identity/order and can change active support compared with parent-based
zero corners; test every consumer rather than assuming an ABI match proves physics.

Necessary history is32bytes: normal3,multiplier3,stiffness1,episode1. Use a
32-byte-aligned record at the same slot, directly read/written by refresh and
endpoint update. Remove its previous homes as authoritative history; do not keep
an AoS mirror requiring packing. Current assembly inputs remain their already
required frozen view and receive values from producer registers, without rereading
history. Do not conflate current geometry/cache fields with removable history.
Keep FP32. No shared staging is introduced merely to compact history.

## Resource accounting and adverse cases

SoA scattered slot gathers can touch8 separate32-byte sectors for the8 history
words (256bytes of distinct sector footprint/contact in the no-sharing extreme).
An aligned32-byte record fits one sector. This is a footprint bound, not an8x
L2 transaction guarantee: separate load instructions, caching, vectorization,
warp coalescing and writes affect actual traffic. Sequential SoA gathers already
approach32 useful bytes/contact. Kernels reading only episode or stiffness may
regress with AoS; include those kernels and all history writers in the accounting.
Two vector16-byte instructions can still request the same sector twice if it is
not retained in L1. Do not promise a single transaction simply from alignment.

The32-byte history still requires8 FP32 registers when all values are live.
Layout alone saves no registers. Shorten old-history lifetimes before force/K
expansion; remove comparison arrays and probe temporaries. Packed64-bit keys use
two32-bit registers versus the old three-word primitive key, but this alone does
not establish kernel-wide register savings. Vector prefetch can increase live
ranges and spills. Shared allocation is unchanged by global layout; there is no
production shared history cache here to delete. Do not introduce one.

CUDA sector model reference:
https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory

## Semantic boundary and speed-first acceptance

This design replaces physical identity, rather than emulating the old
response predicate. Approximate pairwise response matching is nontransitive, so
no per-record exact key can reproduce it for every candidate subset. Feature-owned
history also survives a parent-triangle change, while the old rule can reset it.
Key ordering changes floating summation order. These differences must be explicit;
no promise of bitwise equality to all old trajectories and no silent adoption as
an algebraically equivalent optimization. The user authorized this replacement. Transitions: a surviving exact key uses
the existing alignment>0.5 normal transport, Coulomb tangent clamp, first-outer
warmstart and minimum stiffness. A genuinely new contact (no retained carrier offered to that key) starts with
zero multiplier, minimum stiffness and episode=1. A closest-feature transition
on a retained carrier transports its existing history instead of cold-starting.
Detection renews episode and endpoint update retains the existing gap/force
renewal and decay. Retention refreshes the geometric support and classifies the current closest
feature; a changed physical feature is a new key with the retained history
continuity described above. Geometric support is not a separate lookup owner. The previous proposal of refreshing only a reduced
feature is superseded: it can retain a compressive corner constraint after the
closest feature moves into a face. When several producers emit a singular candidate, prior geometry may
only come from that same key; new singular keys remain excluded by the existing
distance/status guard. Plane history and force/friction laws are unchanged.

Implementation validation order: small identity/lifecycle/coverage checks first,
then the same sparse/dense frozen timing fixture with counts and unchanged work
reported. Measure producer+resolution+birth/retire+index+history update together,
full-frame event time, L2 sectors, registers/spills and static shared bytes.
Reject regressions before long trajectory tests. Performance improvements caused
by omitted contacts, changed work or reduced iteration budgets are invalid.
Only a faster eligible candidate proceeds to full physical scenario validation.
No whole-frame7ms promise follows from this design.

### Authoritative current-record layout

The identity index is the only current-key lookup structure. A compact occupied-position list drives publication. Birth requests retain their existing source position until allocation. Allocation reads the unique key directly at that position, before its final-use reset; no pending key copy or second lookup is used. Geometry uses aligned rows of12 floats (24 with analytical witness points): weights4, normal3, distance1, an atomic64-bit carrier reference, and alignment padding/analytical points. Only the first insertion writes geometry; duplicates can only offer a retained owner or minimum carrier reference. The carrier reference is not copied to retained state when unchanged. There is no raw candidate array or per-candidate key mirror; births consume the unique record directly. Each unique record resets its index and carrier atomics after its final use: retained publication or birth publication. The next clear boundary resets only the existing vertex workspace and counters. Geometry and32-byte history packets use16-byte loads/stores with guaranteed alignment; generated instructions must be checked because a vectorized source loop alone is not sufficient evidence.

### Supported caller integration

Soft-only and rigid BSR callers use the same identity and publication owner. The native vertex solver also uses it: combine its two physical discovery launches into one mixed producer, retain DAT output in its own existing buffer, and use the existing freed launch boundary for unique publication. No additional physical discovery/publication boundary is introduced. Native prediction builds DAT coverage and membership only; physical history exists only in the authoritative contact record. Delete its legacy history buffers, lookup, and response initialization. BSR solver/assembly and native vertex solver retain their respective numerical consumers; identity ownership does not select a second solver backend.

The key table is initialized empty when state is allocated. Retained publication and birth publication reset their own unique key, owner and carrier after final use, reusing the entry address already loaded. No producer runs concurrently with publication and no publisher probes another entry. Payload remains available until consumed and is overwritten by the next producer. Birth publication also resets the consumed occupied counter; its loops read the separate immutable birth count. This reset is independent of other blocks and works for native prepared refreshes that skip clear. The next clear traverses only existing vertex workspace, not occupied contacts, and its launch is capped to the blocks covering those vertices. Existing kernel boundaries order retirement before birth and completed publication before the next producer. No cooperative kernel, cross-block synchronization, extra pass/list or epoch lookup is added. All free-slot corner ranks are already invalid from initialization or retirement; birth does not clear them again. Failed capacity runs remain invalid and cannot silently continue.

### Canonical mesh evaluation

For mesh contacts, the nearest-feature branch produces weights and an unnormalized separation. Classify the key there, then calculate/normalize the canonical final separation once. Point/edge features use canonical point-segment arithmetic, independent of the original parent triangle/edge query. Retained full carriers use the same operation. Publication performs no mesh closest-point evaluation. DAT retains its original full-carrier vertex tuple even when physical geometry reduces to fewer vertices. The physical distance guard uses the resulting canonical distance; threshold-adjacent rounding differences must be tested rather than described as bitwise equivalence to the previous two-evaluation path.

### Canonical analytical evaluation

Physical analytical evaluation chooses its closest mesh feature before the common gap/normal and body-local witness construction. It reuses loaded shape axes and the first witness to classify that feature; a reduced mesh point/edge uses its canonical point/segment witness arithmetic. Shape pairs are ordered before evaluation. This removes the second complete primitive distance call, body transform and SDF/normal construction from publication staging. DAT's geometry-only callers retain their existing interface and evaluation. Singular/status handling and retained history remain unchanged. Validate shape-point, shape-edge, shape-face and shape-shape cases against the earlier canonical result before acceptance.

Last-use reset writes each complete64-bit key and carrier reference with aligned64-bit stores; it does not clear the two words independently. Each entry has exactly one final consumer. Birth resets the entry even on allocation failure, while preserving the overflow failure diagnostic.
