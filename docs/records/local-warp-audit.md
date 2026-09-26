# Local resource audit — 2026-09-25

Scope: unchanged default `local`, native frame110, original color-entry states,
RTX4060 Laptop (24 SMs). Five restored warmups; prior colors use original
local/DAT/apply. Nsight Compute hardware counters and source/SASS correlation;
no CPU solver validation, numerical changes or thread/layout tuning.

## Measured resource use

Colors below are zero-based. Durations are profiled single-kernel execution,
with clock/cache control disabled; not captured-graph or complete-step latency.

|Worlds/color|Duration µs|Registers/thread|Occupancy ceiling / achieved|Resident / eligible warps per scheduler|Issue-active cycles|Effective lanes /32|
|---|---:|---:|---:|---:|---:|---:|
|1/0|24.416|80|50.00% /22.23%|1.90 /0.16|13.46%|24.63|
|8/0|90.624|92|41.67% /40.53%|4.11 /0.30|20.45%|24.42|
|8/1|64.032|92|41.67% /35.17%|3.89 /0.37|25.12%|19.64|
|8/7|92.608|92|41.67% /36.59%|3.48 /0.21|15.86%|20.54|

In the three eight-world samples, schedulers have no eligible warp for75–84%
of cycles. The main loss is waiting warps, with additional lane waste in some
stages. These percentages are not a universal GPU utilization or speedup bound.

Eight-world color0 uses440 blocks of128 threads. Registers limit residency to
5blocks/SM (20/48 warps); achieved occupancy is close to that ceiling.
All four reports record zero local-memory load/store sectors: no measured spill
traffic. Barrier/memory-barrier stall counters are zero. Long-scoreboard waiting
accounts for approximately64% of warp issue-cycle accounting in color0 and75%
in color7. Register pressure limits latency hiding; simply adding worlds does
not remove the per-warp dependency chain.

Color0 DRAM throughput is70.59% of peak, SM throughput23.34%. Global-load useful
bytes average6.93 per32-byte sector. NCU source coalescing estimates1,936,319
global sectors versus676,451 ideal:1,259,868 excessive (65.1%). This is **not** a
measurement of wasted DRAM bytes; caches and reuse intervene. The evidence
supports inefficient scattered traffic and load dependencies together.

## Where local wastes resources

Eight-world color0 source-correlated counts:

|Logical stage|Executed warp instructions|Effective lanes /32|Long-scoreboard PC samples|
|---|---:|---:|---:|
|Membrane|19.1%|30.3|24.5%|
|Bending|36.1%|29.8|30.8%|
|Tet|5.8%|21.6|5.9%|
|Contact|14.2%|6.6|15.5%|
|Inertia/solve/store|7.7%|7.8|6.9%|

Other instructions belong to setup, reductions and helpers. These instruction
and sample shares are **not stage times**. Source lines can include compiler
hoisting; individual PC attribution is not an exact logical-stage partition.

1. **Material gathers stall otherwise populated warps.** Membrane+bending use
   about55% of instructions and55% of long-scoreboard samples. The generated
   bending position gather at line286 reads four vertices per incidence;
   its336,615 sectors versus144,672 ideal give191,943 excessive sectors.
   Bending corner-ID reads at line282 add92,120 excessive sectors; membrane
   rest-matrix reads at line150 add78,512. These concretely locate the
   incidence→element→corner→position/static-data access problem.
2. **Contact and solve inherit an over-wide incidence mapping.** Contact
   averages6.4–6.7 effective lanes/32 across the eight-world samples. The final
   solve explicitly gates on `threadIdx.x % 8 == 0` at line786: only4/32 lanes
   perform the core solve. The larger group average includes surrounding work.
   Materials also vary by color: membrane averages16.3 lanes in color1 versus
   30.3 in color0. A single fixed logical mapping leaves substantial holes.
3. **Reduction state is replicated.** Twelve material components are all-reduced
   across eight incidence lanes, retained across contact work, then consumed by
   the gated solve. This is a plausible contributor to register lifetimes;
   this audit does not isolate its register count or potential speedup.

## Concrete next targets

First reorganize local's incidence inputs: pre-expand reusable corner IDs/static
data, reduce dependent pointer reads, and arrange records for the actual
consumer tile, prioritizing membrane/bending. Mutable positions still require
current-color reads. Topology/material changes must invalidate prepared records
per world; preparation/storage/update cost must count in complete-step timing.

Then use stage-appropriate logical tiles for sparse contacts and dense vertex
solves, and shorten replicated material-result lifetimes. TileLang infers fragment
layouts; omitted thread counts use its fixed128 default, not an occupancy-based
choice. Do not change the whole material evaluator to serial
one-lane-per-vertex or cap registers without measuring resulting costs.

Acceptance: unchanged GPU per-color outputs, lower local latency across colors
and1/8worlds, improved eligible-warp/sector/lane metrics, and lower complete
50-sweep step time including preparation. No speedup or1ms feasibility is
established by this diagnosis; RT4/RT5/RT7/RT8/RT9 remain open.

## Reproduction

- Capture: `scripts/profile_local_warps.sh` (profiler privileges required).
- Analyze existing reports: `.venv/bin/python scripts/analyze_local_warps.py`.
- Compact counters/source hashes: [local-warp-audit.json](local-warp-audit.json).
- Raw reports, generated CUDA, CSV and logs: `results/local-warp-audit/`.
- Full PC/line/opcode analysis: `results/local-warp-source-analysis.json`.

The compiler temporary CUDA path was removed before NCU could embed it. Exact
generated CUDA was exported separately; analysis checks stage boundary markers
and records source hashes. The viewer was paused during capture and resumed.

## Explanation of the reported160µs — 2026-09-25

User requests an explanation of local's latency relative to Cholesky. Read-only diagnosis against the existing local/per-color implementation and profiler evidence; no new numerical validation or implementation change.

- [x] Identify timing scope: `sweep-kernel-times.json` records161.8688µs per sweep for1world, summing8local launches over6603vertices, averaged over50sweeps. This excludes DAT/apply/search and host launch gaps. It is not one3×3 solve or one color's duration.
- [x] Locate demonstrated losses: dependent incidence→element→corner→position loads, inefficient sectors, insufficient eligible warps, and an8-lane incidence mapping retained into sparse contacts/single-lane vertex solves. At1world/color0, issue-active is13.46% with0.16 eligible warps/scheduler;8world samples remain15.86–25.12%. Register-limited residency and long-scoreboard stalls support a latency-hiding failure. These overlapping metrics cannot be added into a microsecond budget.
- [x] Explain the Cholesky distinction: pinned MJWarp `smooth.py:3578` gathers a matrix block into shared storage and fuses factorization with solve without reloading the factor. Its dependencies operate on reused local data. Local's dependent indirect loads impose memory latency even without explicit barriers. No matched-size/same-device Cholesky comparison was measured, so an exact performance ratio is not established.

The final3×3 algebra is only part of the inertia/solve/store group (7.7% of executed warp instructions in8world/color0); this is not a time fraction. Material groups account for about61% of instructions including tets. No measured barrier or local-memory spill traffic explains the current losses. The implementation is not demonstrated to be near an algorithmic lower bound. Existing incidence preprocessing reduced some traffic but failed to improve complete-step latency consistently, so scattered traffic alone is not an adequate causal model. Performance tickets remain open.

## Latency-hiding design proposal — 2026-09-25

User requests a concrete100%-occupancy latency-hiding plan. Proposal only; no production/contract/math change, backend migration or performance claim.

- [x] Compute the resource conditions from Ada's48warps/SM,64K32-bit registers/SM and100KiB shared/SM ([NVIDIA guide](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html)). For128threads/block,12resident blocks give48warps. Allocated40registers/thread require61,440registers/SM. An explicit shared-memory target≤7KiB/block leaves room for the documented1KiB/block system reservation:12×8KiB=96KiB. Actual occupancy must be checked on the compiled kernel with the chosen shared/L1 configuration. These are design ceilings, not measured attainable code resources.
- [x] Distinguish resource ceiling from available work and achieved issue rate. Current8world/color0 has440blocks, enough for a288block resident wave on24SMs, but with a tail. One world has55blocks and cannot fill that same machine-wide capacity with this mapping. Do not manufacture empty work or violate color dependencies to claim100%.
- [x] Specify a bounded candidate: retain batched world/color vertex tiles and a fused local output, but replace each incidence lane's full scalar material evaluator with cooperative geometry/component evaluation. Distribute the12force/Hessian components over the8vertex lanes; give each component its original8incidence partial sums and original reduction order, rather than giving each lane every large material temporary. Shared scratch holds reusable geometry and nonreplicated vertex totals. This is a proposed algebra scheduling transformation; compiled register pressure, extra shuffles/barriers, changed expression scheduling and GPU equivalence require verification. It may fail the40register budget.
- [x] Specify memory overlap: topology-versioned GPU descriptors carry direct corner IDs; numeric material data remain per element to avoid the failed full-duplication footprint. Prefetch bounded next-incidence address metadata before current arithmetic ends. Refresh current positions at each original color entry; do not cache live geometry across colors/sweeps. Use double buffering only if total register/shared budgets permit, counting any shared/L1 tradeoff. Arbitrary position gathers do not become coalesced merely by using an async copy.
- [x] Specify acceptance: compiled resource/occupancy report and no forced-register spill; NCU eligible warps, issue rate, lane efficiency, load stalls and actual traffic; GPU native56/110/156 and independent8world per-color proposal/DAT comparisons; matched captured full50sweep latency with descriptor preparation/refresh counted. Preserve materials, timestep, colors, per-color DAT and contact laws. No CPU numerical validation.100% theoretical occupancy alone is not success; lower total time decides between full-residency and lower-residency candidates.

This plan changes work distribution inside a local block, not into independently dispatched material/Hessian tasks. It also does not propose a global persistent-grid barrier: that would require separate residency/correctness analysis and can deadlock when oversubscribed. The prior staged material's94registers/thread is evidence that merely removing contact/solve is insufficient. Performance tickets remain open; implementation is not claimed.
