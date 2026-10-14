# BSR + burst：唯一 PCG 后端

当前生产只保留动态接触 BSR 装配和压缩系数 burst 求解，遵循 [local solve](local-only-pcg.md)。原冻结 CSR/BSR、indexed owner、prepared assembly 和打包布局实验不再提供构建或运行入口；历史证据归档到结果目录，不是生产分支。

构建只生成普通和解析接触装配，以及共用的 burst 求解器。保留现有数值公式、身份/列累加顺序、RF预算、错误锁存和同步边界；清理不重新选择求解方案或改变物理参数。

## Live topology publication (authorized 2026-10-12)

The existing local owner may assemble the current outer operator once and reuse its BSR coefficients for the unchanged RF/PCG budget. Material topology and DOF partitions may be prepared on CPU; contact adjacency is emitted from current complete live physical contacts on device before numeric assembly. Future trajectory recordings are not symbolic input. Current zero-force episode rows remain operator contributors. All lookup and storage-capacity failures are explicit failures, never ignored coefficients or truncated contacts. Static preparation, symbolic publication, numeric assembly and cooperative solve have ordered publication boundaries. Full LHS/RHS, dynamic births/deaths, body coupling and complete trajectory tests precede promotion.

## Direct contact block contributors (2026-10-13)

Current contact support is emitted directly from live slots into BSR adjacency
bits in the existing refresh publication. Ordered corner sources independently
serve diagonal/RHS/body/area consumers. No scalar CSR matrix or CSR-to-BSR
conversion is constructed. Existing transpose and material-destination phases
publish the same BSR references; there is no global block-contributor table.

Final contact-response producers directly publish the fixed80-byte assembly input
record for each current live slot: four IDs, four weights, three force components,
and six entries of K=alpha I+beta n n^T, with alignment padding. Without area
partitioning, response evaluation writes the record using its final local response.
With area partitioning, the existing area stage writes it using the scaled response;
the earlier response stage does not publish an unscaled assembly view. Preserve
FP32 rounding of the local response before forming K. Both soft and rigid BSR
assembly consume this same force/tangent record. Area-disabled fused publication
omits the duplicate five-channel response and six-channel normal-product stores;
area/native consumers retain their required scratch. Persistent slot geometry
and history retain their existing ownership.

The slot owner allocates this transient numeric view; BSR aliases it. Slot numbers
address records directly, without a new index table. There is no separate packing
traversal in column publication, no added kernel or synchronization boundary. Every
producer of a ready response must publish the matching assembly view; synthetic
fixtures that bypass response evaluation must seed the packed force/tangent before
any soft or rigid assembly. Snapshot/reset ownership
includes this buffer. No stale-data fallback or deferred repacking is permitted.
Analytic body point data remain in the canonical slot store.

Within the numeric CTA, the original corner-loading lane vector-loads one record
into its existing shared tile. Reuse the six K entries across soft/rigid Gram
expressions. Preserve each destination's nine private accumulators and original
identity-ordered sums. Shared integer masks route contributions to unique owners;
there is no runtime contact hash/dedup, floating atomic assembly or extra barrier.
Arbitrary corner/column spans use the existing bounded tiles. Body-body/joint,
diagonal, plane, RHS and preconditioner formulas remain unchanged. The input view
is transient numeric storage included in graph snapshots/reset, not an additional
history or a globally single-read/contact ownership claim.

### Compressed assembled BSR (authorized2026-10-13)

Rows retain stable reserved intervals with separate active ends under local-only-pcg.md. Existing column and reference integers
share one aligned int2 allocation; views alias it, without duplicate index storage.
A reference directly encodes coefficient offset, symmetric-six-entry format and
transpose. No per-block format/offset table or further indirect lookup is allowed.
Only contact-exclusive soft-soft blocks use six entries. Material and all rigid
blocks retain nine; global operator symmetry alone does not imply an internally
symmetric off-diagonal block. Numeric upper blocks are published once; lower-row
references point to the transposed upper block as before.

Assign fixed six-entry addresses at column publication. Existing unique material
pair tasks assign their full-record addresses before the transpose-reference
phase; this reorders existing stages and adds none. Full rigid addresses are fixed.
Material blocks initialize all nine scalars. Contact-only and soft-to-body owners
start from exact zero locally, eliminating preliminary zero stores and rereads.
Body publication initializes remaining full rigid blocks. Address bounds must fit
the encoded integer range; missing symbolic support/overflow remains fatal.

The cooperative burst vector-loads the compressed records and expands them only
in shared memory, retaining oriented coefficients across the existing RF/PCG actions.
Bound cache capacity at setup by partition extents and cooperative residency;
reduce the cache reservation if necessary, down to zero. Uncached entries use the
same direct reference decoder; never truncate the operator. Reuse the existing
single scalar input for cache capacity. There is no expanded global matrix,
additional global index array, contact-factor action or extra solver barrier.
All RF equations, output order, fixed-row masking and diagnostics remain unchanged.

Dynamic row storage preserves coefficient formats and accumulation order. Block-cache publication derives a compact local prefix from effective row lengths and gathers direct global row addresses; reserved holes are never solver work.
