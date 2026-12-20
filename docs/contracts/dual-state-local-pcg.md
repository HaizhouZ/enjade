# Dual state with PCG

The production step keeps an **anchor** for contact geometry and a **trial** for
the dynamics iterate. Both advance within one call to `Simulation.step()`.
The same order applies to eager and captured stepping.

1. Start the anchor and material prior at the previously accepted state. Start
   the trial at the inertial prediction. Apply prescribed targets through the
   kinematic state transitions and reset the PCG residual history.
2. For Hybrid DAT or global CCD, search the motion from anchor to trial before
   the first dynamics update and keep the anchor at its starting state. The
   ordinary DAT path also accepts an initial portion of the inertial trial.
3. Refresh contact geometry at the anchor and assemble material, joint and
   contact response terms for the trial. Warm-start contact response on the
   first outer iteration. The [PCG solve](local-only-pcg.md) advances the trial,
   using the [line search](trial-linesearch.md) when enabled.
4. Recover the contact force from the frozen linear response evaluated with the
   applied displacement. Project the recovered normal and tangential forces
   according to the [contact law](contact-complementarity.md). Advance the
   anchor with the configured [geometric acceptance](dual-state-dat-acceptance.md).
   Keep the dynamics trial intact through geometric acceptance.
5. After the configured outer iterations, commit the anchor and compute velocity
   from the accepted displacement over the time step. Retain physical contact
   history for the next step.

For articulated bodies, the [joint component](robot-articulation.md) owns the
joint frames, constraints and drive states. Collision proxy positions follow
their body pose. A failed solve or acceptance reports a device status and
rejects the step.

## Scheduling and ownership

[Solver construction](../../src/enjade/solver/_schedule/build.py) binds one
[AssemblyPlan](../../src/enjade/solver/_schedule/assembly.py) per world.
With `hybrid_dat_coordinates="auto"`, each world selects its own contact
route. Changing world order preserves the choice for each model. An explicit
coordinate setting applies to the whole batch.

Refresh stages publish contact identities and bind the trial. Numeric
stages finish the matrix before PCG. Publication and material preparation may
overlap because they read different states. Matrix references wait for the
contact response masks, and both row writers finish before matrix publication.

[OuterSchedule](../../src/enjade/solver/_schedule/outer.py) owns iteration
counts and graph branches. Fixed and adaptive capture share a device loop.
All schedules call the same
[direction solve and acceptance steps](../../src/enjade/solver/dual_state_step.py).
With outer early exit, the device tests the solved direction before line search
and multiplier recovery. The terminal step consumes that direction once.
Budgets of one or two use the fixed schedule. Refinement saves or restores
topology before numeric assembly. For a fixed captured loop, a distinct
first response runs once before the regular loop. When both responses are
identical, the loop reuses the numeric assembly for every iteration. A
different first search requires only the initial refresh outside the loop.
The countdown schedules the next refresh only when another solve follows.

[Device replay](../../src/enjade/solver/device_run.py) can recapture the graph
after a supported budget or acceptance change. Those changes keep the assembly
plan and world state. Each solver owns its acceptance callbacks and matching
diagnostics. A failed switch restores them together across all worlds.

A successful `replace_world` invalidates the previous capture and rebuilds
only the specified world. Its peers keep their solver, rigid poses, joint
state, contact history and iteration counters. The contact history records
which sparse rows have already been built, so it must stay paired with the
same matrix storage. Binding releases unused compact material plans and rigid
geometry. Replacement collects pending clocks and errors before handing
off to synchronous stepping. Independent clocks must agree at handoff.
A rejected handoff keeps the run available to finish shorter windows.

A selected episode reset keeps the solver generation and capture. The
[reset plan](../../src/enjade/solver/episode.py) describes per-world
device writes. It clears the selected history, counters and independent
clocks without changing the other worlds. A no-argument `sim.reset()`
rebuilds all worlds and invalidates the capture.

A failed build during replacement or full reset preserves the prior world
handles, solver bindings and capture. The particle system receives its new
surface view after all requested bindings succeed.

## Runtime state contracts

Every participant in a binding transaction satisfies
[`ManagedState[Snapshot]`](../../src/enjade/common/state.py). The type checker
requires `save_bindings()` to produce the type consumed by `restore_bindings()`
and requires `validate_bindings()`. Implementations can use independent
snapshot types. A single transaction shares a snapshot type.

The solver stores bindings as host references. Rebuilds stage new device
storage and keep old allocations alive until validation succeeds. Rollback
restores references in reverse order. It cannot undo a write to a shared GPU
allocation, so defer those writes until the commit boundary. In particular,
particle embedding views bind after all worlds have built successfully.

| Lifetime | Owner | Rebinding rule |
|---|---|---|
| World | World inputs and persistent history | Retain controls across settings edits. A full rebuild or replacement creates fresh inputs. Episode resets restore values in place. |
| Solver | Per-world solver and its views | Rebuild for new settings or geometry. Keep untouched peers on partial replacement. |
| Capture | Frame loops and recording buffers | Recapture after a supported live edit. Replacing the solver generation invalidates replay. |

A storage record declares its lifetime and fields. Conditional fields belong
to specific solver variants. Construction checks the active layouts before
publication. Explicit host snapshots and live edits join the same CUDA stream
order as launches. Direct tensor access remains the caller's responsibility.
The snapshot and schema checks run at binding boundaries, outside the device
frame loop.

Run `python -m mypy --config-file tests/typing/mypy.ini` to check the binding
entry points. The negative examples in `tests/typing/state_contract.py` use
`warn_unused_ignores` so accepting an invalid implementation fails the check.
The CPU contract tests run with
`python -m pytest --noconftest tests/test_state_contract.py`.

## Optional refinement

`SolverSettings(refinement=True)` enables the refinement schedule for
joint-free mesh FEM scenes, including joint-free ABD rigid bodies. It uses
scalar DAT. For a 20-outer schedule it refreshes force-contact geometry and
the bulk tangent on corrections 1, 5, 9, 13 and 17. Intervening corrections
reuse those quantities and recompute the loads and contact response. Each
acceptance still checks swept VT/EE coverage. See the solver settings for
supported combinations.
