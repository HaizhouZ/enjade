# Device windows

Call `sim.capture_run()` once before advancing. The controller specifies the dependency between worlds.

For large batches, set `ENJADE_POOL_CAPTURE_STREAMS=1` before constructing the simulation
to reuse CUDA streams while recording conditional graph bodies. Each graph capture
borrows one stream per active nesting level. Sibling branches can reuse a stream
after the previous body closes. World execution streams and clocks remain independent.
The default allocates dedicated capture streams. Compare replay throughput on the
target workload before enabling pooling, since the memory savings can come with
a small throughput cost.

For an autonomous interval, upload known control targets before capture and call `run.launch(frames)` once. Multiple launches can also be queued without reading the clocks. The GPU latches the first failure and stops the affected clock. Call `run.result()` when the host needs the completed frame count or must choose the next command. It waits for the launch stream and reads all clocks together. Only the recorded prefix through each clock's completed frame is valid.

Use `sim.step()` for synchronous callers that require an immediate exception. It reads one status batch per frame. Its `advance_seconds` includes that transfer. Optional warnings, viewer updates and explicit reports can request additional data.

On CUDA illegal address (700) or launch failure (719), restart the worker.
The first reporting call can be a later asynchronous copy. A guarded
operation records the first error on its shared stream order and sets
`sim.failed`. Reusing a world, replaying the owned graph or resetting it
then raises before further submission. A failed solver status still follows
the reset protocol below. The guard is local to the simulation and handles
sharing that order. It cannot recover a CUDA context, intercept a native
process crash or invalidate unrelated users of the same device.

The graph keeps the storage reached through EnJade tensor copies, tensor
addresses and bound CuTe arguments during capture. These references end
with the graph, including when a caller keeps an invalidated graph alive.
Code passing prepacked raw C addresses must also keep their backing
allocations alive. A canceled capture discards its temporary references.

A saved step, device window or rod graph checks its live owner before CUDA submission. Replacing a world, recapturing a window or cutting a rod can replace its graph. Always fetch the current handle after these operations. A detached step graph can be reattached to its original simulation while the solver generation, material revisions and controls still match. Use `sim.step()` and `run.launch()` for clock and status handling.

Contact owns its world group. The search data uses a non-owning back-reference to the world, and each page builder retains its own trees for the full lifetime of its launch table. Anchor and terminal builders have distinct tree scratch. Keep the solver alive when using its internal launch bindings. On a rebind, reacquire them from the new owner. The [lifetime test](../../tests/test_runtime_ownership.py) checks that a warmed tetrahedral solver and its replacement release their graph, world, status and BSR active storage when the last external references go away, with automatic cycle collection disabled for the measurement.

A rod and its contact simulation share one stream order. Loads, stepping, status checks, reset and cut migration follow the previous writer across CUDA streams. A standalone rod tracks its own stream. A coupled ST-FLIP instance requires rebinding if a strand cut replaces the solid simulation. Old bindings reject stepping, status reads and reset before writing to the new strand.

* With multiple concurrent worlds, no controller or a controller implementing bind_world(simulation, index, clock) gives each world its own GPU clock. Each loop runs to the end of its requested window or its first failure. Streams join once per window.
* With a single world, serial execution, or a controller implementing only bind(simulation, clock), the run uses one clock. The controller can depend on every world at that frame. A controller implementing both interfaces is bound by world.

```python
run = sim.capture_run(record=64)
status = run.launch(16).result()
if status["error"]:
    raise RuntimeError(status)
if run.independent:
    counts = [8] + [0] * (len(run.records) - 1)
    status = run.launch(counts).result()
    if status["error"]:
        raise RuntimeError(status)
    for i, world in enumerate(status["worlds"]):
        positions = run.records[i].positions[:world["completed"] + 1]
```

A positive integer advances all clocks. Independent runs also accept one nonnegative int32 length per world. Zero parks that world. A contiguous CUDA int32 enjade tensor can supply the lengths directly. Order its producer on the launch stream and keep the source alive through the copy.

Each controller binding returns capture-safe operations. At frame entry clock[1] counts completed frames. Provide controls through the requested window end. A world binding may only write its own world. Recording capacity is cumulative per world within an episode, with an additional initial sample. A selected reset restarts that world at sample zero. Set record=0 to skip recording.

The common completed count is the minimum clock. For independent runs inspect status["worlds"] for each clock's remaining, completed, error and failed_frame. For shared runs these four fields are in status itself. A failed window does not roll back state. Save valid prefixes before resetting. Use `run.reset(env_ids=[i])` on an independent run to restart one world in place, or `run.reset()` for all clocks. Change budgets between successful windows through run.set_iteration_budget(outer=..., inner=...). A topology change requires world replacement. Rebuild with `sim.reset()` after material edits. See [batch control](../sphinx/batch.rst) for graph lifetime.

See [mesh execution](throughput.md) for solver options and diagnostics.
