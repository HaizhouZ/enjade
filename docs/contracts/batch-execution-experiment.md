# Independent batch execution experiment

Status: experiment authorized by the 2026-10-05 request to compare and approach Newton MJWarp throughput, with FEM applicability. Not a production default or a replacement for the solver-layout contract.

Input is a fully constructed Simulation whose RuntimeBatch objects own disjoint mutable state. Output is the same complete timestep as serial batch execution, including every physical substep, outer, RF/PCG action, contact search, AL update, DAT acceptance and final publication. Controls and previous state are ready on the caller stream. No batch consumes another batch's state. Shared executable kernels and immutable topology are permitted; mutable scratch must remain batch-owned.

The experiment assigns complete batches to a bounded number of CUDA streams. All streams wait for the caller before execution; each executes its assigned batches in order, and the caller joins every stream before health inspection or next-step input updates. Internal material streams join their owning batch stream as before. No host synchronization, thread-level cross-block spin barrier or world mixing is introduced. A single stream uses the original advance exactly.

Measure concurrency choices against serial on identical captured input trajectories. Include fork/join costs in complete graph timing. Preserve per-world numerical outputs, diagnostic failures and current-stream semantics. Test mixed FEM–rigid worlds with distinct inputs, W1/W8 unchanged, and W>8. A gain on rigid-only scenes does not justify enabling the choice for FEM. Large allocations and eight-world kernel packing remain separate scaling limitations; this experiment does not claim to solve them.

## Horizontal stage execution (archived candidate)

This candidate is not eligible for production selection. Its implementation is retained only with the experiment artifacts; see the task record for evidence. The independent-stream experiment above remains unchanged.

An explicit experimental installer may plan equivalent complete-step instruction sequences for homogeneous RuntimeBatch groups and execute each stage in one device grid across those groups. Existing group-local buffer layouts, arithmetic, reductions and synchronization remain unchanged. Add an independent group coordinate to the grid; every original tensor parameter resolves to that group's allocation, and scalar parameters remain equal across fused calls. Do not concatenate unrelated world reductions. Incompatible instruction sequences or unsupported operations must fail during planning, never silently omit work.

Planning runs before graph capture, records launches without advancing physical state, and retains strong references to every argument allocation. It must account for non-kernel mutations (fills/copies) as explicit instructions and preserve their order. No data-dependent host read is permitted. Existing within-group producer streams may be serialized in the experimental instruction sequence; all original dependent operations remain ordered. Production and uninstalled W1/W8 execution stay unchanged. The captured program includes all nonlocal phases and diagnostics, not only local solve. Rebuilding invalidates the plan and requires reinstallation. Validate transformed kernels independently, full trajectories, distinct-world isolation, and complete graph timing before adoption.

Address selection may use a device pointer descriptor or explicit typed kernel parameters for the independent groups. Both must select the same original allocations, preserve their lifetimes and keep the original grid/thread loop nest intact for collective lowering. Addressing strategy is a measured implementation choice; it must not alter allocation contents, numerical formulas or phase ordering.

Horizontal batching may be tiled into equal, disjoint sets of runtime groups, with complete set programs overlapped on bounded CUDA streams. The caller must fork/join all sets, and every world must belong to exactly one set. This limits the simultaneously active stage working set without changing within-world phase order. A larger horizontal grid is not assumed faster; measure whole-program time including joins. Unsupported non-divisible sets fail planning.

## Contiguous allocation experiment (archived candidate)

This candidate is not eligible for production selection. Allocation planning discovers storage lifetimes before reserving group slices, so setup-only temporary buffers are not replicated.

For homogeneous repeated runtime groups, a setup-only allocator may reserve equal, aligned slices in a shared allocation for corresponding tensors. Every group is initialized independently with the existing construction routines; view aliases remain views, and only genuinely new device allocations receive a slice. Allocation signatures/order must match across groups, otherwise construction fails. Combine the resulting groups under the normal Simulation step interface before graph capture. No allocation interception is active during simulation. Group slices are disjoint; alignment matches the device allocator; unused setup temporaries may be released after construction.

A lifted kernel may consume the first slice plus fixed byte strides instead of a pointer table. All corresponding tensor arguments must share the same underlying allocation and consistent offsets/strides. Violations fail planning. This path is explicit and experimental; rebuilding requires reconstructing the allocation plan. It preserves group-local layouts and numerical work while making cross-group addressing affine. Validate both original-kernel execution on the arena layout and lifted execution against the original allocation path.
