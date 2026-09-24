# TileLang per-color experiment

2026-09-24. User requests direct TileLang implementation of the fused solve/DAT inner loop in a separate `Documents/vertex_lab` folder, with Git. Preserve per-color DAT; focus on reducing per-color communication and high-frequency single-step latency.

- [x] Create independent Git repository and isolated environment directory.
- [x] Verify TileLang cooperative synchronization on the current GPU/backend.
- [x] Implement original local solve, contact and DAT; shared split/fused computations.
- [x] Validate components and real-state color/sweep outputs against the native oracle.
- [x] Measure realistic split/fused single-call latency and document limitations.

Authority: [contract](../contracts/per-color.md), [math](../math/per-color.md), [terms](../contracts/vocabulary.md). Newton/Moto source repositories are read-only inputs for this experiment. Earlier Warp latency is not a bound on this implementation.

Environment setup: initial dependency resolution attempted to download another Torch despite the reusable host installation; stopped before proceeding, then install TileLang with explicitly selected dependencies. No shared environment modifications.

Compiler/numerical checks: TileLang 0.1.14 + TVM FFI 0.1.12; cooperative cross-block read/write smoke passes. CUDA inline functions retain the original numerical expressions; TileLang defines all stage/color loops and barriers. Three native inputs: frames56/110/156, 6603 vertices, 8 colors, complete DAT candidates. Native component forces/Hessians and DAT functions serve as separate oracles.

Failures retained in ignored raw results: an initial extern call used raw pointers without write annotations; corrected to explicit read/write access pointers. Disabling FMA caused a contact approach-sign difference and ~10µm final position error at frame156; matching the native FMA setting reduced the error to ≤30nm. No damping, thresholds or material values were changed. Initial multi-lane reduction included inactive prescribed-vertex lanes in a shuffle mask and stalled; process terminated, mask corrected to the participating vertex subgroup and revalidated before timing.

Final configuration: 24 blocks × 256 threads, 8 lanes per vertex. All 24 native color comparisons pass; final positions differ by <0.1µm, contact multipliers by <10µN. Split/fused outputs, including dual state, are bitwise identical for all three full sweeps. Nine DAT oracle cases include seven with actual truncation; maximum factor error is 1.09e-6 and truncated-vertex membership agrees exactly. Six external simulation source hashes remain unchanged.

501 interleaved single-sweep measurements per method/state; resets, setup and compilation excluded. GPU latency in µs:

| Frame | Split Graph p50 | Fused Graph p50 | Reduction | Split Graph p99 | Fused Graph p99 |
|---|---:|---:|---:|---:|---:|
| 56 | 159.744 | 157.696 | 1.28% | 220.160 | 227.328 |
| 110 | 160.768 | 158.720 | 1.27% | 228.352 | 223.040 |
| 156 | 172.768 | 169.696 | 1.78% | 232.448 | 225.536 |

Host submission without Graph shows ~9–10% median benefit from fusion, but Graph already removes most of that difference. The larger improvement from one to eight lanes per vertex comes from work mapping, not color fusion. Both compared paths already fuse local force/Hessian assembly with the vertex solve. Therefore these results support only a small incremental across-color fusion benefit; p99 does not improve consistently. Fused Graph host-completion p50 is 167–179µs and p99 is 445–456µs on this unlocked desktop environment; these are sample statistics, not deadlines.

Resource check: split local solve uses 128 registers/thread, zero local bytes and permits 2 blocks/SM; fused uses 162 registers/thread, 48 local bytes and permits 1 block/SM. The 24-block cooperative grid fits the measured 24-SM capacity. ptxas reports no spill loads/stores, but a 48-byte stack frame. No bandwidth counters were collected; resource usage alone does not identify the limiting cost.

Scope ends at one prepared sweep with original per-color DAT and final dual update. Collision refresh, prediction, contact/history preparation and transfers remain external and unmeasured. Full dynamic/high-frequency grasp behavior is untested. Reproduction commands are in [README](../../README.md); detailed checks, latency percentiles, resource queries and source hashes are in [results.json](results.json).

2026-09-24 follow-up: user emphasizes ultimate throughput, resource efficiency, TileLang scheduling responsibility and communication latency despite preserved dependencies.

- [x] Inspect source and generated CUDA to distinguish explicit work mapping from compiler lowering. Grid/thread counts, 8-lane vertex groups, candidate indexing and three barriers/color are manually specified; no TileLang autotuner or dynamic work queue is used.
- [x] Identify what current fusion changes. It removes kernel boundaries, but generated CUDA still publishes/reloads Q/D/Ts through global addresses. No shared-memory allocation or explicit cross-color state residency was implemented. Kernel boundaries do not imply a full DRAM round trip; the 2.72–3.19 MB packed working set versus 32 MiB L2 suggests cache reuse is plausible, not measured.
- [x] State evidence limits and next measurements. Existing 501-sample tests restore/synchronize outside each timed sweep and measure isolated warm latency, not sustained evolving-state or multi-scene throughput. A 1–2% net gain cannot separate saved communication from increased resource/wait costs, nor bound a redesigned fusion's potential. Need phase timing, cache/traffic/stall counters and sustained execution at fixed physics budget. Independent-scene batching is a separate workload assumption; consecutive steps of one scene remain dependent.

Observed layout inefficiency: each color has 796–875 vertices versus 768 vertex groups/grid pass, leaving a sparse second pass. DAT has 188–608 candidates, assigned to only 1–3 blocks while the cooperative grid has 24. These facts motivate measuring alternatives; neither active-thread fraction nor occupancy alone determines throughput. No kernel, contract or mathematical changes were made for this analysis. References: [TileLang autotuning](https://www.tilelang.com/programming_guides/autotuning.html), [CUDA cooperative groups](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html), [CUDA memory hierarchy](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html).

2026-09-24 authorized throughput experiments (same contract/math, no production adoption):

- [x] Measure stage costs and obtain hardware counters where accessible.
- [x] Compare explicit work layouts, fusion scope and reduced per-color state traffic, preserving the original map.
- [x] Validate candidates against the original split core and native real-state oracles before timing.
- [x] Measure sustained prepared-workload throughput and single-sweep latency; distinguish from evolving physical simulation.
- [x] Record measured tradeoffs, unresolved limits and reproduction commands.

Selected experiment: **24 × 320 threads, 8 lanes/vertex, warp-interleaved groups, original three grid barriers/color**. Each color fits in one grid pass rather than two. Vertex-slot use rises from 53.7% to 86.0% (a mapping count, not measured GPU utilization). Per-warp vertex groups remain intact, preserving local reduction order. Merely spreading DAT candidates or sparsely applying the current-color/endpoint union did not improve throughput; several 4-lane/128-thread alternatives were slower.

Final unprofiled measurements interleave eight variants. Each batch graph executes 96 device-restored prepared inputs (three real states × 32), with 201 samples/variant. Restores are included; collision/preparation/transfers are not. All final variants are bitwise identical on the three states. The proposed layout also passes 24 native color comparisons; sparse/owned apply passes 72 perturbed cases, 56 with truncation; GPU endpoint construction passes 15 shrinking/growing/empty membership cases.

| Variant | Amortized µs/prepared sweep | Prepared sweeps/s | Grid barriers/sweep |
|---|---:|---:|---:|
| Initial split Graph | 185.56 | 5,389 | kernel boundaries |
| Initial fused Graph | 183.82 | 5,440 | 24 |
| Interleaved 320-thread split Graph | 140.91 | 7,097 | kernel boundaries |
| Interleaved 320-thread fused Graph | 140.22 | 7,131 | 24 |
| Interleaved two-barrier ownership | 138.36 | 7,228 | 16 |
| Same, with endpoint rebuild every item | 140.69 | 7,108 | 16 |

The selected three-barrier layout improves throughput 31.09% and reduces amortized cost 23.72% against initial fusion. Separately, 301 samples/state/variant exclude restores from single-sweep latency: initial fusion p50 is 157.50/158.40/169.98µs; selected fusion is 119.49/118.14/132.22µs (frames56/110/156). Do not interchange these latency and sustained-throughput measurements.

Two-barrier ownership assigns all candidate reads and endpoint writes to one block, separated by a block barrier. Non-candidate current-color vertices can be updated concurrently because DAT never reads them. Final grid synchronization publishes all positions. It saves ~5µs on the smaller candidate states, but the larger state costs 137.86µs versus 132.22µs for three-barrier fusion, before endpoint rebuild. The original scene refreshes candidates every sweep (`particle_collision_detection_interval=1`); its GPU membership rebuild adds ~2.34µs/item in the mixed throughput test. The builder uses one 256-thread block, 20 registers/thread and 26,412 dynamic shared bytes. No adaptive candidate-count threshold is adopted from only these states.

Nsight Systems' separate instrumented split trace attributes roughly 75% of summed kernel time to local solves, 14% to DAT and 10% to apply. Its ~202µs summed median is perturbed and not a replacement for unprofiled timing. Initial counter access was denied; user-authorized administrator profiling succeeded without changing driver policy. Warm Nsight Compute sampling reports achieved occupancy 16.65% → 20.82%, registers/thread 162 → 155 and eligible warps/scheduler 0.158 → 0.217 for initial versus selected fusion. The selected sample has ~89% L2 hit rate, ~12% DRAM utilization and ~14% compute throughput. Barrier stalls remain ~46% of average warp issue latency; this is not 46% of wall time or a promised speedup. There is substantial latency/parallelism inefficiency, but no defensible multiplier to the theoretical optimum yet.

Failures/limitations: the first indirect sparse-update expression stalled a TileLang IR hoisting pass; it was interrupted and replaced with an inline helper. Resource inspection initially omitted dynamic shared memory for the new builder; the corrected occupancy query includes its actual 26,412-byte launch allocation. Raw failed attempts and counter reports are retained outside Git. All six external source hashes remain unchanged. No new dynamic simulation/grasp result is claimed. Reproduction is in [README](../../README.md); verified details and source hashes are in [throughput-results.json](throughput-results.json).
