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
