# Workspace Rules & Reusable Workflows

Existing uncommitted edits may span multiple tasks: do not reset or clean them.

## Reusable Guides & Architecture References

Consult these maintained documents instead of re-deriving conventions or workflows:

- **Engineering index**: `docs/README.md` (links all production contracts in `docs/contracts/` and math definitions in `docs/math/`)
- **Build & AOT kernels**: `docs/build.md` (native CUDA/CuTe AOT build, wheel packaging, and artifact verification)
- **Contact investigation & production defaults**: `docs/records/contact-vibration-handoff.md` (read before contact-vibration or solver-tuning work)
- **Scheduler, Hybrid DAT & global CCD**: `docs/records/throughput.md` (mesh scheduler execution, early-stop semantics, and throughput measurement)
- **CUDA graph capture & device windows**: `docs/records/refill.md` (`sim.capture_run()`, refill windows, and concurrent execution)
- **Benchmark allowlist**: `experiments/contact/README.md` (canonical `./benchmark` and contact-investigation entry points)
- **Modeling & usage guides**: `docs/material-usage.md` (cloth & ABD materials), `docs/robot-usage.md` (URDF & joint control), `docs/mpm-lite-usage.md` (MPM Lite)
- **Release & known issues**: `docs/release.md`, `docs/release-checklist.md`, `docs/sphinx/known_issues.rst`

## Architecture changes

Follow [ownership and extension contracts](docs/contracts/architecture.md).
Run the CPU workflow in .github/workflows/runtime-state.yml when changing an
owner or planner. Use CrossHair for deterministic integer bounds and Hypothesis
for generated operation sequences. Use `python -m pytest -q tests/contracts` on GPU. Extend the shared
scene inputs for new domains. Keep behavioral instrumentation in tests. Treat manual observations as leads. Before fixing a bug, reproduce it with an
automated check on the affected path. Prefer an existing contract or generated
property. Retain a minimized failing input when needed. Rerun the same check
after the fix and report the failing and passing evidence. If reproduction
is blocked, report the gap explicitly. Preserve full queue
coverage and bidirectional reactions when changing schedules or operators.

## Test and AOT Selection

- Keep iteration fast. Reproduce each failure with a focused check, rebuild
  only affected AOT modules and run the relevant cases while editing. Batch
  related changes before testing. Reserve broad regression runs for the
  integrated result. After a failure, rerun the failed cases and affected
  dependencies instead of repeatedly running the whole suite. Keep heavy
  benchmarks opt-in.

- Current contact-investigation executable allowlist is in `experiments/contact/README.md`.
  Only its listed entry points may be used for that investigation. Do not execute
  archived scripts or recreate old result-folder launchers.
- Use `build/native/artifacts` and `build/native/pcg_artifacts` for current checks.
  Historical AOT builds were retired. Do not restore them as implicit fallbacks.
- Keep each run in a fresh output directory. Record actual model, initial state,
  solver settings and loaded AOT. A completed run is not a physical acceptance.
- Do not run the full regression suite for small experimental changes. Other
  unit tests remain available after checking relevance and current interfaces.
- A new experiment must state its intervention and prove its disabled control
  matches native. Keep complete VT/EE coverage. Do not change the baseline or
  iteration budget to obtain a passing result.
- Do not run Franka acceptance before the sandwich cases pass. Do not treat
  old point-only or feature-addback results as a complete-contact solution.

These rules do not prevent a user from explicitly requesting a different test.
