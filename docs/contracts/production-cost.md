# Production mechanisms and complete cost ledger

Baseline revision: `1bbf9a2`. Updated 2026-10-26. The user requires the mechanisms
added since this revision to enter the native production pipeline and requires
ongoing whole-frame cost accounting. Experimental kernel times are not admission
criteria. No failed experiment is automatically enabled by this instruction.

## Inventory

| Mechanism | Native integration | Remaining acceptance boundary |
| --- | --- | --- |
| Sparse rigid/joint BSR support | Default assembly; no dense all-body adjacency | Existing rigid/mixed operator tests and whole-frame timings |
| PCG work-balanced partitions | Default support maintenance and PCG | Existing balance/operator tests; include repartition maintenance cost |
| Primitive geometry validation/support and preparation fixes | Default model/preparation | Primitive inputs/operator regression |
| Force/history persistence with zero-force curvature excluded | Default contact publication/assembly; no zero-force curvature | Keep policy explicit when comparing videos/timings; never label this “history disabled” |
| Unified trial line search | Native `linesearch=True`; soft/mixed two launches, supported rigid one launch | Frozen soft/mixed merit differs from finite-SE3 rigid merit; supported-domain checks remain explicit |
| Change-driven finite-pass DAT | Sole native ordinary acceptor for all `dat_max_passes`; first pass fused with geometry | Charge incidence indexing, cached bounds, affected-owner reduction and publication; compare to identical pass budgets and old two-pass cost |
| BVH8 + leaf 18-DOP | Default native search; GPU topology, diagonal support updates fused into refit/grow; root queries | Swept coverage, dirty history, multiworld/reset and full-run regression; charge bound update, query and pair filter separately |
| Joint-block multipass DAT | Native `affine_bodies=True, joint_dat=True`, basis warm start, change gates, FP32; every outer | Jointed mesh/FEM and supported analytic plane domain; include all preparation, propagation, certification and publication |

Ordinary DAT uses zero-start finite propagation; articulated acceptance remains
explicitly selected with `joint_dat` within its supported domain.

Minimal-coordinate, PDHG, single-common-scale and abandoned Riccati/AL
experiments are evidence, not extra production alternatives to enable. ABD is a
production body representation selected by `affine_bodies=True`.

## Maintained measurement

Entry point: `tests/performance/production_cost.py`. It records:

- source revision plus content digest (including untracked source), native artifact
  manifest digest, input model/motion digest, device and solver configuration;
- preparation/capture separately, one complete warmup, three complete measured
  runs, raw per-chunk times and every run's error/completed-frame status;
- first fold 1–600, second fold 601–1260, dense release 1081–1260 and full run;
- launch attribution from the real captured production graph, without executing
  a diagnostic shadow implementation in the timed path.

All Franka modes must use identical inputs. Different acceptance rules can change
the contact trajectory: whole-frame timing is the workload's total cost, not a
causal kernel-overhead subtraction. Same-state stage measurements are separate.
Recording must use a separate invocation. A failed frame invalidates timing;
completion alone does not prove grasp correctness or absence of cloth oscillation.
G1 model fixtures can be supplied with `--model`, with input SHA recorded.

GPU hot path contains no CPU presolve, component packing, readback-based pivot or
Python numerical iteration. Host loops construct the captured fixed pipeline;
replay is device-owned. Preparation, component/index maintenance, solve, rounding,
certification and publication all count. A cost claim that excludes any of these
must explicitly say kernel-only and must not replace the full-frame ledger.

The latest performance target is the old relative DAT, with identical line search,
outer and PCG settings. The removed graph solver is not a production alternative.
Report sparse first fold, dense second fold and dense release independently;
an acceptable full-run mean cannot hide a material dense-phase regression.

## Integrated comparison configuration

The maintained full Franka entry uses `--dat-max-passes 8`:
20 outer iterations, 5 PCG iterations, residual forwarding and unified line search.
This exercises the optimized native DAT and its basis reuse together with the
production search path, without test-kernel substitution. Both sides use these
same numerical settings. `affine_bodies=True, joint_dat=True` selects the sole articulated implementation: unsupported
articulated/primitive combinations must fail at preparation, not silently fall
back. General solver API defaults are not changed by a search optimization.

For attribution, restore the same complete frame-entry state and profile each
real captured graph over repeated identical-state frames. Report per-node median
kernel duration sums separately from full-run wall-clock times. Report hardware
L2 sector reads and writes, not candidate counts as a proxy for traffic. Profiler
cache policy and instrumented timings must be stated. A reduction in query-output
candidates does not imply the same reduction in persistent cache rows, physical
contacts or downstream narrowphase work.

## Retired implementations (2026-10-26)

The production owner exposes one articulated block solve. The independent IPM,
mass-metric projection and reduced-frequency acceptance schedule are removed.
No string algorithm modes or experimental resident/consensus adapters are kept.
Scalar DAT remains the required non-articulated subsystem, with the existing
user-controlled pass budget. Line-search and articulated-acceptance enable flags
retain their supported-domain validation and defaults; cleanup does not enable
unsupported features on existing callers. The maintained cost entry enables
ABD and line search, plus joint-block acceptance when the supplied model has joints.
Historical reports remain evidence, not executable production modes.
