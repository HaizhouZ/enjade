# AGENTS.md — kCuteDSL Downstream Governance

This repository uses **kCuteDSL** (strong-typed, OOP-first, Design-by-Contract framework for NVIDIA CUTLASS CuTe DSL).

## 1. Trust Boundary & Core Rules
- **Trust Boundary**: `kCuteDSL` governs business OOP architecture, ownership/permissions, module boundaries, and AOT/CUDA-Graph hygiene — **not** CuTe DSL hardware internals. Call `TiledCopy`, `TiledMma`, `Swizzle`, TMA, WGMMA, `tcgen05`, `SmemAllocator`, and `@cute.extern` directly inside `CuteKernel` / `KernelComponent`.
- **Module Classification (Decide Before Writing Code)**:
  - **Operator sources**: Edit and track `kernel.py.in`. CMake runs `python scripts/generate_kernels.py` before checking and compiling the expanded `kernel.py`. For standalone checks, regenerate first. See [operator declarations](docs/build.md#operator-declarations).
  - **New GPU operator**: MUST run `uv run kcutedsl new-op <name> --dest src --register` (or create canonical `spec/workspace/components/kernel.py` + register in `[tool.kcutedsl].enforced_modules`). Convert the scaffold to a tracked template before building. Standard Spec/AOT/Hypothesis tests run automatically via the `pytest11` plugin — no boilerplate test files needed.
  - **Shared low-level GPU primitive**: MUST live in `common.py` inside a sealed module and be decorated with `@common_kernel` + `@cute.kernel`/`@cute.jit`.
  - **Host orchestration / multi-domain glue**: lives outside `enforced_modules` with zero `@cute.kernel`/`@cute.jit` (`KA403`), calling operators only through public `tach.toml` interfaces.
- **Canonical OOP Layers** (inside every sealed operator module):
  1. `spec.py`: `@dataclass(frozen=True)` `KernelSpec` with real `validate(self)`.
  2. `workspace.py`: `MoveOnly` `KernelWorkspace` / `SmemWorkspace` owning private `self._*` buffers and exposing only `@public_access` typed views (`GMemRead[F32]`, etc.); zero loops.
  3. `components.py`: `NonAssignable` `KernelComponent` holding borrowed views and derived CuTe atoms (auto-frozen after `__init__`, no `object.__setattr__`).
  4. `kernel.py`: `@aot_kernel` `CuteKernel` importing `cute`/`cutlass` from `kCuteDSL.dsl`, explicit `stream: CuteStreamLike`, zero host-device communication/sync (`KC401` — avoid `allow_host_comm` whenever possible; only as a last resort outside CUDA Graph capture, use `with allow_host_comm(reason="..."):`), and 1:1 `aot_signature()` ↔ `launch()` capability views.
  5. `model.py` (optional): pure-Python `IndexModel` & `@symbolic_verified` contracts.
- **Design by Contract & Module Boundaries**:
  - **User-Owned Domain Architecture**: Domain abstractions, public `[[interfaces]]` in `tach.toml`, core data contracts, and allowed cross-module inputs/outputs MUST be decided by the user — agents MUST NOT invent bypass data containers, god-interfaces, or unapproved public exports. Whenever the user decides or revises a domain architecture rule, persist it under **Section 2 (Domain Architecture Rules)** below and enforce it in `tach.toml` (plus architecture-invariant tests in `tests/` when applicable).
  - Enforce module dependencies and public interfaces with `tach.toml` (`tach check`). Auto-generate module dependency diagrams with `uv run tach show --mermaid -o -` — NEVER hand-draw them in docs.
  - Use `kCuteDSL.contracts` (`ContractBase`, `@require`, `@ensure`, `@invariant`, `@host_contract`) on host interfaces/specs/models ONLY — NEVER on `@cute.kernel`/`@cute.jit`.
  - Seal kCuteDSL directories under `[tool.kcutedsl].enforced_modules` with `strict_ci = true`.
- **Zero Fallback Policy**: NEVER write `try/except` fake `cute`/`cutlass` fallbacks, `except ImportError: pass` returning `None`/raw handles, CPU fallback paths inside GPU operators, fake CPU mocks, silent full-step (`alpha=1.0`) acceptance when a line search rejects a step, silently discarded strategy parameters (`_ = arg`), or fail-open checks — always fail closed and fix the root cause.
- **Non-Intrusive Testing Policy (Ask Before Bypassing User APIs)**: End-to-end and benchmark tests MUST exercise the public user API by default (never silently bypass top-level entrypoints to call lower-level internals or swap in test-only solver fallbacks). When an **intrusive unit test** genuinely needs to call internal/lower-level APIs directly, ask the user for explicit confirmation first and label it as a unit test — never report its timing as an end-to-end benchmark.
- **Rule Lookup (Single Source of Truth)**: Run `uv run kcutedsl explain --all` or `uv run kcutedsl explain <CODE>` for exact remediation recipes for all `KC101`–`KC508` and `KA101`–`KA405` rules.

## 2. Domain Architecture Rules (User-Decided)
- Keep the public modeling entry at `SceneCfg`, including MJCF and URDF. A Model is an internal compiled result or a validated archive.
- Only the API composes owners. A World is resident. Bindings change only when the actual layout changes. Keep reset and history local to each environment.
- Rigid, FEM (including Cosserat rods), MPM and ST-FLIP own their material state. Particle, bulk, sheet and rod MPM use the MPM domain. Domains do not own another domain, the scheduler or a solver.
- Contact, joint and fluid-solid interactions own coupling state. Preserve two-way reactions. Keep the outer schedule in charge of resident PCG and HybridDAT. MeshBudget owns capacities and launch budgets.
- Keep topology fixed and damage disabled. Do not restore experimental cutting or world replacement.
- Enforce the approved [ownership contract](docs/contracts/architecture.md) with [Tach](tach.toml), including type-only imports and visibility of typed AOT groups. Backend owns AOT loading and graph execution. Only the cooperative grid barrier may use a native CUDA kernel.
- Use the pinned kCuteDSL dependency without modifying its source, installed package, or rules. Read its skills from the upstream checkout at the pinned revision.

## 3. Unified Verification Gate (Never Bypass CI or `--no-verify`)
```bash
uv run python scripts/generate_kernels.py
# Fast incremental loop (auto-format + stop on first failure + next_command):
uv run kcutedsl check --changed --fix --stop-on-fail --format json
# Full pre-commit / CI gate:
uv run kcutedsl check --strict-ci
```

## 4. `kCuteDSL` Installation & Skills (Do NOT Copy `skills/` Into This Repo)
- Install `kCuteDSL` as a dependency (e.g. `uv add kcutedsl` or `uv add --editable <path>`); **do NOT copy `skills/` into downstream repositories**.
- Look up rules directly from the installed package via `uv run kcutedsl explain --all` or `uv run kcutedsl explain <CODE>`.
- On-demand skills live inside the **upstream `kCuteDSL` package** (read there, do not vendor here):

| Upstream Skill Path | When to Read |
|---|---|
| `skills/kcutedsl-arch/SKILL.md` | Module/interface boundaries (`tach.toml`), `icontract`, `@host_contract` |
| `skills/kcutedsl-authoring/SKILL.md` | Authoring `Spec`/`Workspace`/`KernelComponent`/`CuteKernel` & `KC*` fixes |
| `skills/kcutedsl-aot-graph/SKILL.md` | `AotSpec`, `@variants`, CMake/`--emit-stubs`, `CudaStream`/`CudaEvent`/`CudaGraphRunner` |
| `skills/kcutedsl-testing/SKILL.md` | Hypothesis PBT, `RuleBasedStateMachine`, GPU differential/Graph & CrossHair |
| `skills/kcutedsl-verify/SKILL.md` | Unified `kcutedsl check` triage loop & sealed-module CI (`KA*`) |

## 5. EnJade workspace rules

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

## Public API review

Review user-facing behavior from the top-level exports in `enjade.__all__`
and documented operations on their results. Start reproductions with
`SceneCfg` (including MJCF and URDF) or `Model.load`. Require a reachable
public call sequence and an observable failure before reporting an issue.
Direct construction of solver internals or private state mutation alone
does not establish a user-facing defect.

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
