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

2026-09-24 user requests trying tile-level expression, after questioning manual warp/lane mapping. Scope follows the tile extension in the experiment contract; the preserved mathematical map is unchanged.

- [x] Port local assembly/reduction/update to TileLang without an opaque CUDA local solver.
- [x] Check components, native color entries, contact branches and complete prepared sweeps.
- [x] Compare compiler-inferred layouts and bounded tile configurations against the existing core at matched budgets.
- [x] Record generated resources, timings, failed attempts and practical limitations; commit the experiment.

The pure TileLang path uses a logical vertex × adjacency tile with 12 force/Hessian entries per point, `T.Parallel`, register fragments and `T.reduce_sum`. All membrane, bending, tet, contact and 3×3 solve arithmetic is expressed in TileLang. There are no local CUDA helper calls, thread IDs, warp shuffles or explicit layout hints in that path. Six tile/thread configurations were searched explicitly; this is not automatic tuning. DAT/dual are unchanged baseline kernels, so the experiment isolates local computation, not a new cross-color fusion.

Verification: 32 native component checks, 144 tile/native color-entry checks and 18 tile prepared sweeps pass the original tolerances. Maximum local displacement discrepancy is 0.432 nm; completed positions differ by at most 29.8 nm and dual by 2.98e-6 N. Exact depth/friction-clamp/activation/approach branch comparisons agree for all 98,728 contact rows across 24 color entries. DAT truncation membership agrees exactly. These are captured-state tests, not a dynamic grasp validation.

Final unprofiled, interleaved comparison uses 201 samples/variant and 96 device-restored inputs/batch. Best sustained tile is 8 vertices × 8 adjacency partitions with 64 threads; 16 × 8 with 128 threads is nearly tied. Source hashes, all configurations, GPU/host p50/p95/p99 and correctness checks are in [tile-results.json](tile-results.json).

| Variant | Single GPU p50 µs: frame56 / 110 / 156 | Amortized µs/prepared sweep |
|---|---|---:|
| Existing optimized split | 138.94 / 141.31 / 158.62 | 142.81 |
| Existing optimized fusion | 119.46 / 118.78 / 133.12 | 141.34 |
| Best tile, same split DAT/dual | 155.65 / 153.60 / 173.92 | 184.43 |

The tile path costs 29.1% more per restored work item than matched split and 30.5% more than fusion. Color-3 local kernel p50 is 16.1–17.3 µs versus 12.3–13.3 µs. Single-sweep tile p99 is 197.6–223.1 µs; clocks were not locked, and these observed percentiles are not latency bounds. The baseline recommendation remains unchanged.

Generated best-tile resources: 110 ordinary blocks × 64 threads, 147 registers/thread, zero local/shared bytes, up to 6 resident blocks/SM by the occupancy API. Matched CUDA local solve uses 24 × 320, 128 registers/thread and zero local/shared bytes. The compiler infers 8-thread adjacency reductions. Tile local kernels use warp reductions and no block/grid barriers; a full split sweep still has 25 ordered kernel nodes (three/color plus dual). It creates no explicit cross-color state residency. These resource/code facts do not isolate a single cause of slowdown or establish a TileLang performance ceiling; new tile hardware counters were not collected.

Compiler failures were resolved: local tile operations inside parallel loops and inconsistent fragment indexing required scalar initialization and uniform fragment accesses. Automatic safe-memory legalization stalled on nested CSR indices; the experiment disables that pass, validates input indices on the host and retains explicit tile/CSR masks. Static small-loop expansion and constant-index tet row selection remove an initial 40-byte local stack, without a material timing gain. Cold complete-kernel compilation takes roughly 7–8 s; cached construction 0.08–0.14 s, outside timings. Six external simulation source hashes remain unchanged. No production adoption or mathematical-law change was made.

2026-09-24 authorized follow-up: test actual cross-color tile residency, rather than inferring its value from isolated local-tile kernels. Keep original per-color DAT, color order and material/contact laws. References: experiment contract, preserved per-color math, vocabulary.

- [x] Construct a spatial ownership partition and quantify color load, intra-tile reads and published boundary state.
- [x] Implement a fused TileLang sweep with persistent owned position/displacement tiles and explicit cross-tile/DAT publication.
- [x] Validate native color entries, DAT membership and complete sweeps, including dynamic visibility metadata.
- [x] Compare matched uncached/cached fusion and current baseline, including metadata update cost; report latency, resources, traffic counts and limitations.

Implemented actual cross-color residency in `resident.py`: each block owns a spatial tile spanning all eight colors, keeps its positions/displacements/reference in shared memory, reads remote vertices through global boundary positions, and uses original DAT/dual helpers. All local numerical math remains TileLang. The sparse variant publishes every DAT endpoint before DAT and boundary positions after DAT, then flushes all outputs before dual. The full-publication ablation retains the same owned cache but publishes complete state each color. Color labels, force laws and incidence order are unchanged. No production default changes.

Three fixed partitions were compared: spatial24, balanced24, balanced48. Spatial24 keeps 91–92% of logical endpoint requests owned, but its most populated block/color has 137 vertices. Balancing color quotas reduces that maximum to 37 for 24 blocks while owned requests fall to 66–67%; 48 balanced blocks have maximum19 and 59–60% owned requests. These are logical endpoint counts, not hardware traffic. Static partition creation is 2.8 ms / 536 ms / 544 ms on the measured host; the latter two use an offline SciPy assignment, not a proposed per-step construction. The frame56 permutation is reused for all captures.

All 48 recorded checks pass original tolerances: nine instrumented sweeps cover 72 native color states; fast resident/uncached and original/permuted CUDA outputs are also checked. Position max error is 29.8 nm; dual max error 2.98e-6 N; per-color factor max error 3.34e-6. Truncated membership is exact. Resident versus matched uncached positions differ by at most 14.9 nm; they are not bitwise identical. Twenty-seven visibility checks cover dirty initial masks, empty contacts/candidates and restored sets. Inputs never extend beyond one original collision-refresh interval.

Final interleaved timings use 201 samples/variant and 96 device-restored inputs/batch. GPU single-sweep times below exclude restores. Metadata refresh is two GPU kernels; its standalone p50 is 6.1–6.2 µs. Its continuous-workload increment is smaller and is measured directly, not substituted with isolated latency.

| Variant | Single GPU p50 µs: frame56 / 110 / 156 | Amortized µs/prepared sweep |
|---|---|---:|
| Existing optimized original fusion | 142.05 / 141.98 / 161.06 | 141.55 |
| Same CUDA fusion, balanced24 permutation | 151.20 / 150.24 / 162.50 | 152.44 |
| Tile fusion, balanced24, uncached | 180.19 / 171.74 / 185.34 | 204.26 |
| Same, resident with full publication | 175.17 / 168.64 / 180.96 | 202.04 |
| Same, boundary/endpoint publication | 176.86 / 169.76 / 184.03 | 204.42 |
| Same, metadata refreshed each work item | 177.15 / 172.74 / 186.37 | 206.94 |

Full-publication residency saves only 1.1% amortized time against matched uncached in this run. Spatial24 full/sparse is 293/295 µs; balanced48 full/sparse is 309/309 µs. No resident variant beats the existing CUDA-helper fusion. Single GPU p99 for balanced24 full is 215–238 µs; uncontrolled clocks and desktop activity prevent interpreting these as real-time bounds. Full distributions and host-completion times are in [resident-results.json](resident-results.json).

Hardware counters confirm real traffic reduction: balanced24 sparse reduces L1/TEX global-load sectors from 3,421,439 to 3,031,740 (11.4%) and global-store sectors from 76,160 to 32,559 (57.3%) versus matched uncached. These are sector requests through the global-memory path, not DRAM traffic or a wall-time attribution. Full publication reduces reads 10.8% and leaves writes effectively unchanged. Shared loads and bank conflicts are introduced; the sparse sample records 13,574 bank conflicts. All versions retain 24 grid barriers/sweep; residency adds nine explicit block barriers, while intra-tile reductions use compiler-generated warp shuffles.

Balanced24 full/sparse use 9,936/12,144 dynamic shared bytes per block, 168 registers/thread and a 240-byte local stack; ptxas reports real register spills. Matched uncached uses 168 registers and a 312-byte stack. All fit one block/SM. Balanced48 removes the stack at 238–245 registers/thread and two blocks/SM, but runs slower. Thus reduced global requests are established, while aggregate speed remains limited by this implementation's allocation, scheduling, branching and preserved dependencies; these measurements do not isolate their causal shares or bound a better tile implementation.

Implementation/measurement issues resolved: the vectorization planner could not rebind an indirect loop bound until the vertex ID was materialized. Automatic shared-storage synchronization could not prove indirect owned writes disjoint; it is disabled, with explicit initialization/publication barriers and unique owned jobs establishing the required ordering. Every local update writes only its vertex's displacement, and no shared position changes until the apply stage. Cached JIT objects omit device IR, so resource inspection now reads actual dynamic shared size from their saved launch wrapper. Unsuccessful attempts are retained in ignored results. No unverified compiler warning is used as evidence of correctness; source inspection and native/transition checks support the ownership argument. A race sanitizer is unavailable. Six external source hashes remain unchanged. No dynamic grasp or physical-timestep throughput claim is made.

2026-09-24 follow-up: explain why residency does not reach the optimized baseline; evidence review only, with the same contract/math.

- [x] Separate measured regressions from proposed causes using existing matched timings and compiler reports.

The measured ladder is 141.55 µs original → 152.44 µs permuted CUDA → 204.26 µs owned-tile uncached → 202.04 µs full residency. Most regression therefore precedes enabling residency. The 51.82 µs middle increment jointly changes local code generation and owned-job scheduling; their individual contributions remain unresolved. Baseline `kernel-4.log` reports 155 registers, 48-byte stack and zero spills; balanced24 uncached reports 168 registers, 312-byte stack and 376/540-byte spill stores/loads; full residency reports 168 registers, 240-byte stack and 304/416-byte spills. These are static compiler statistics, not per-sweep byte totals. Both baseline and balanced24 remain one block/SM, so reduced occupancy is not established. Spills are a concrete inefficiency, not a complete explanation: balanced48 has no spills yet is slower. The common 24 grid barriers cannot alone explain the regression. A proposed next isolation is matched work mapping/local code generation before adding residency; no further implementation is authorized by this explanation request.

2026-09-24 user request: study DeepSeek official open-source kernel code and its coding style. Evidence study only; use the existing experiment contract, math and vocabulary.

- [x] Read representative official TileLang kernels and supporting CUDA scheduling examples at pinned revisions.
- [x] Identify concrete applicable practices and architectural limits; compare against our implementation without changing numerical code.

Read-only clones are under `/tmp/vertex-lab-deepseek-study`. Pinned revisions: TileKernels `36d9e45d38e204ebb87e6f6e833821eee0482fe5`, DeepGEMM `78b69000794d0937b47ae3387eff7663410264d1`, FlashMLA `ba89a3466e9470ad08ab39738d4e7bb66989e1e7`. TileKernels is the direct TileLang reference; the inspected DeepGEMM/FlashMLA implementations are CUDA/CuTe, not TileLang examples. Their README performance claims were not independently tested here.

| Read source | Concrete practice | Application to this experiment (proposal only) |
|---|---|---|
| [per-token cast](https://github.com/deepseek-ai/TileKernels/blob/36d9e45d38e204ebb87e6f6e833821eee0482fe5/tile_kernels/quant/per_token_cast_kernel.py#L27-L85) | Sets elements/thread and vector width, then gives a fragment layout while retaining tile copy/reduction operations. | Treat tile dimensions and mapping as resource choices; compiler inference alone is not a performance guarantee. |
| [cast + transpose](https://github.com/deepseek-ai/TileKernels/blob/36d9e45d38e204ebb87e6f6e833821eee0482fe5/tile_kernels/quant/per_channel_cast_and_transpose_kernel.py#L38-L80) | Padded/swizzled shared storage; four output stages explicitly reduce register pressure. | Audit live intermediates around `resident.py:120-123,144-184`; shrink/reuse temporary fragments before enlarging residency. Source allocations alone do not prove physical simultaneous liveness or attribute spills. |
| [multilayer recompute](https://github.com/deepseek-ai/TileKernels/blob/36d9e45d38e204ebb87e6f6e833821eee0482fe5/tile_kernels/mhc/multilayer_recompute_kernel.py#L67-L153) | Keeps a residual fragment across layers; double-buffers incoming operands and waits by phase; explicitly reproduces BF16 rounding between layers. | Separate persistent state from transient inputs; preserve every color's numerical state. Its tokens are independent, unlike our coupled vertices, so it does not remove our grid dependencies. |
| [Engram forward](https://github.com/deepseek-ai/TileKernels/blob/36d9e45d38e204ebb87e6f6e833821eee0482fe5/tile_kernels/engram/engram_gate_kernel.py#L31-L180) | Chooses persistent-block count from a shared-memory estimate and register-pressure cap; caches reused x and streams k/v through two banks, prefetching into freed storage. | Residency and prefetch should follow reuse/lifetime and an explicit resource budget. Its heuristic is shape-specific, not an occupancy proof for our kernel. |
| [mHC fusion](https://github.com/deepseek-ai/TileKernels/blob/36d9e45d38e204ebb87e6f6e833821eee0482fe5/tile_kernels/mhc/pre_big_fuse_kernel.py#L41-L129) | 96 threads, first warp handles small reductions/Sinkhorn and other warps handle a pipelined wide mix. | Selective thread-role control coexists with tile expressions. Any analogous VBD role split still needs dependency analysis and measurement. |
| [DeepGEMM scheduler](https://github.com/deepseek-ai/DeepGEMM/blob/78b69000794d0937b47ae3387eff7663410264d1/deep_gemm/include/deep_gemm/scheduler/gemm.cuh#L111-L146) and [SM90 kernel](https://github.com/deepseek-ai/DeepGEMM/blob/78b69000794d0937b47ae3387eff7663410264d1/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh#L150-L240) | Separates scheduling, math and storage; cache-aware tile order, explicit producer/consumer barriers and register budgets. | Keep work scheduling independently testable from local arithmetic and residency; GEMM tiles do not model VBD dependency edges. |

Coding-style lessons: named tensor arguments with explicit shapes/strides, compile-time options distinct from runtime extents, resource configuration before the kernel body, visible load/compute/store stages, comments explaining hardware constraints, generated-source inspection, separate reference/correctness and benchmark paths. Our packed `I/F` offsets obscure data dependencies and should be given named compile-time accessors or views in a future refactor; changing call signatures by itself promises no speedup. The direct tile examples explicitly use thread IDs/layout hints when useful; avoiding all such control was an unnecessarily narrow interpretation of tile programming.

Architecture boundary: TileKernels lists SM90/SM100 support. Our SM89 can explore ordinary asynchronous global-to-shared copies, but not Hopper TMA or its warpgroup/cluster-specific schedule ([NVIDIA copy support table](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)). VBD's indirect gathers and short color work require separate benefit/cost measurements. FlashMLA's [schedule analysis](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250422-new-kernel-deep-dive.md) explicitly considers memory latency even for compute-bound work; cache hit rate alone does not make latency irrelevant.

Validation of this study: inspected source and existing local compiler/timing evidence; reviewed the multilayer test's per-layer equality checks. No external code executed, no GPU benchmark rerun, no numerical/kernel/contract changes. Proposed optimization order remains a matched uncached tile baseline with controlled layout and intermediate lifetimes, followed by separately measured residency/prefetch. No speedup is inferred from DeepSeek's unrelated workloads.

User supplied the exact reference: [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/main).

- [x] Read its bundled inference kernels and call sites; distinguish this reference implementation from the separately inspected optimized libraries.

Exact HF snapshot: `dba1be0a40aa45a94ad051997016db3960a90277`; six text files fetched under `/tmp/vertex-lab-deepseek-study/DeepSeek-V4.1-Flash`, no weights or external execution. Its [inference README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/dba1be0a40aa45a94ad051997016db3960a90277/inference/README.md) calls it a readable reference, not a production serving engine; the self-test checks shapes/plumbing, not numerics. Requirements pin TileLang 0.1.8. `model.py:12-19,181-205,780,948-955` calls the bundled TileLang kernels; do not attribute the separately studied CUDA library schedules to this code.

The direct [kernel reference](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/dba1be0a40aa45a94ad051997016db3960a90277/inference/kernel.py) demonstrates:

- Lines 9-12 disable automatic warp specialization and TMA lowering. The kernels still set thread counts/tile shapes, pipeline stages and GEMM policies; most elementwise/reduction mapping is expressed through tile primitives, without explicit lane indexing.
- Lines 327-387: sparse attention loads q once; gathers a block of 64 indexed KV rows into shared memory inside `T.Pipelined`; reuses that tile for both score and output products across heads. Running output/max/sum fragments persist across blocks. This is a concrete irregular-gather tile pattern; its benefit depends on high-dimensional reuse and is not proof that our short 3D gathers will pay off. Pipeline overlap requires generated-code/profiling evidence, not merely the presence of `T.Pipelined`.
- Lines 407-460: Sinkhorn retains a small matrix fragment across serial row/column normalization iterations and writes it once. This supports tile-expressed recurrence, but each block is independent; our cross-color graph dependencies remain.
- Lines 219-272: GEMM declares shapes/stages up front, uses explicit tile copies, keeps accumulation in fragments, and applies block-order swizzling for L2 locality. `T.use_swizzle` is block scheduling, not shared-memory bank swizzling. Names/shapes and load/compute/store stages expose the dataflow directly.

Implication for our code: `resident.py:143-184` drives per-vertex CSR macros with local arrays and then packs/reduces fragments; `tile_math.py:64-75` gathers positions inside numerical evaluation. Current shared-owned positions do provide reuse, but there is no analogous explicit staged input tile/prefetch loop. Proposed study target is to separate named topology/material inputs, legal input gathering, short-lived force/Hessian accumulation, local solve and per-color publication. Prefetching mutable next-color positions before DAT completion would be invalid; only immutable inputs or states whose producing dependency has completed are eligible. Preserve original arithmetic/contact branches and use matched measurements before claiming any improvement. `SharedAttentionRuntime` in model.py is Python-held tensor reuse across layers, not cross-layer shared-memory residency.

2026-09-24 user authorizes implementing the studied tile dataflow. References: per-color contract/math/vocabulary and pinned V4.1 inference source.

- [x] Preserve original striped work ownership and express short-lived assembly/reduction stages with named input fields.
- [x] Add explicit gathered position tiles and compare matched direct, reload and cross-color reuse paths.
- [x] Verify components, native color states and contact/DAT branches before timing; account for preparation and resources.
- [x] Measure local/single-sweep latency and restored-workload throughput, record limitations and commit.

Implemented the isolated staged path in `tile_sweep.py`, with compile-time named ABI fields and separate material/contact stages reusing one partial fragment. Striped jobs and all original color/DAT/dual laws remain. A compact union of each block's required positions supports direct/reload/retain ablations; retained state refreshes every current-color and candidate-endpoint member after the third grid barrier. Optional signed-16-bit shared lookup is separately measured. This is explicit gather/compute staging, not a claim of asynchronous overlap. Auto storage synchronization remains enabled. All fused paths execute 24 grid barriers; reload/retain add eight block barriers, shared lookup one more. Generated code confirms these counts. A preliminary inferred-layout ablation generated byte-identical CUDA to the explicit adjacency layout, so that hint did not improve this path.

Verification passes original tolerances: 15 instrumented sweeps cover 120 native color states; 15 fast sweeps, three original sweeps, three tile split sweeps, 24 direct local color checks and three cached local checks also pass. Maximum completed-position discrepancy is 29.8 nm, dual 2.98e-6 N and per-color DAT factor 3.34e-6; truncation membership is exact. There are 144 component/branch cases, including 42,297 active contact-incidence branch rows with zero disagreements. Max raw component force/Hessian errors are 4.74e-6 N / 0.03125 N/m, under the original absolute+relative gates. AST comparison confirms 11 numerical helper bodies unchanged after normalizing field names and lookup plumbing. Legacy tile local checks pass all eight colors. All six external source hashes remain unchanged.

Final interleaved 201-sample measurements use the three original states. Batch figures include device restoration for 96 inputs; single-sweep figures exclude it. Full GPU/host p50/p95/p99, source hashes and resource reports are in [staged-results.json](staged-results.json).

| Variant | Single GPU p50 µs: frame56 / 110 / 156 | Amortized µs/prepared sweep |
|---|---|---:|
| Original optimized fusion | 119.52 / 117.98 / 132.42 | 143.56 |
| Original split | 121.60 / 120.51 / 134.14 | 145.45 |
| Staged tile local + original split DAT/dual | 153.60 / 151.55 / 174.08 | 188.25 |
| Staged tile fused, direct reads | 178.98 / 174.08 / 194.24 | 214.81 |
| Gathered tile reloaded each color | 256.67 / 251.58 / 275.46 | 305.03 |
| Gathered tile retained across colors | 295.94 / 293.89 / 317.44 | 362.12 |
| Reload with shared index map | 257.28 / 253.95 / 274.43 | 312.47 |
| Retain with shared index map | 301.31 / 299.01 / 320.22 | 366.46 |

The local direct tile costs 15.36–17.41 µs versus original 11.65–12.99 µs; adding the shared-map cache raises local time to 23.55–24.26 µs. Both local variants have 144 registers and zero spills. Fusion uses 168 registers, with a 320-byte stack for direct and 752–760 bytes for gathered variants, all with real register spills. Shared allocation is 27,708 bytes for positions or 40,928 bytes including lookup. Every configuration still fits one block/SM. Register-usage level 10 is recorded and reproduced in resource compilation. These observations establish local-compute regression, additional fusion cost and cache overhead, but do not isolate their instruction-level causal shares.

Retaining positions reduces explicit gather vector loads by 74.1–75.2% versus reloading the same union each color (logical counts, not measured hardware traffic), yet costs more. Each block's union spans 2,056–2,309 vertices, so reuse carries nontrivial indexing, scanning and state costs. CPU plan construction costs 23.10–23.68 ms/state, with ~0.855 MB of metadata; upload plus diagnostic-scratch allocation costs 0.195–0.690 ms. Plans reject changed contact topology and must be rebuilt before use; no GPU metadata builder or dynamic simulation integration is claimed. The prototype is unsuitable for per-sweep high-frequency use even apart from slower kernel time.

Resolved implementation failures: inconsistent fragment indexing initially blocked layout inference and was replaced by uniform component indexing; sliced lookup BufferRegion was not subscriptable and was replaced by an explicit row-indexed buffer. An initial missing block-row argument caused an illegal-address failure; corrected block lookup passes all full/native/component checks. An early shared-map timing label omitted the flag on the fast kernel (trace did use it); only the corrected final run is used above. Failed/preliminary runs remain ignored under results. No race sanitizer or new hardware-counter profiling was available/performed. The experiment is verified but does not meet the acceleration goal; the optimized baseline remains the recommendation. No production adoption or mathematical-law change.

2026-09-24 user authorizes instruction-level isolation of the no-spill local regression, followed by single-change tests. References: existing experiment contract/math/vocabulary; no production adoption or arithmetic change.

- [x] Compare matched final instructions; distinguish static counts from executed work.
- [x] Test individual expression changes and validate native color entries before timing.
- [x] Measure local and complete-sweep consequences; verify components and contact branches.
- [x] Reduce the former 8.3% complete-sweep gap to approximately parity; see the follow-up below. A robust performance lead remains open.

Identified and adopted in the experimental tile path: four incidence loads now use `T.alloc_var("int32", init=...)`. A plain `e = I[...]` was expanded into downstream addresses; the generated source repeatedly decoded the same incidence and widened embedded arithmetic. Explicit materialization causes the element/order decode to remain local 32-bit values. This changes no visit order, force expression, thread mapping, cache, or synchronization. It is a TileLang expression/lowering deficiency that can be worked around inside TileLang, not evidence of an intrinsic backend ceiling.

Controlled local ablation: static global-load instructions fall 330→271, address `LEA` instructions 232→ 148, and branches 186→ 149; shuffle count stays 72. Registers fall 144→ 103 with zero spills in both cases. These are static counts, not executed traffic or additive time attribution. The manual local reference has 220 loads and 128 registers. Initial matched color-3 runs improved 16–20%; isolated local latency is sensitive to measurement schedule, so complete sweeps below are the performance conclusion.

One independent vertex-ID materialization did not materially improve latency. A subsequent per-lane CSR trip-count variant reduced branches another eight but provided small/inconsistent benefit and is not adopted. Its first form hit a compiler range-remapping assertion; explicitly materializing the lane resolved compilation and all native checks passed. Preliminary evidence remains in `results/local-isolate-1`, `local-isolate-2` (failed compilation), and `local-isolate-2b`.

Final 301-sample interleaved run, original frames56/110/156:

| Variant | Single GPU p50 µs: frame56 / 110 / 156 | Amortized µs/prepared sweep |
|---|---|---:|
| Manual CUDA fusion | 119.07 / 117.60 / 132.10 | 141.22 |
| Prior tile fusion | 177.31 / 173.86 / 194.24 | 209.75 |
| Materialized-incidence tile fusion | 129.73 / 128.00 / 141.38 | 152.87 |
| Manual CUDA split | 120.61 / 119.52 / 133.12 | 142.70 |
| Prior tile split | 153.60 / 151.39 / 173.79 | 184.26 |
| Materialized-incidence tile split | 131.01 / 130.05 / 143.10 | 154.59 |

The change cuts fused amortized cost 27.1%, removing 83.0% of the prior excess over manual fusion; 8.3% remains. Fusion registers fall 168→ 140, stack 320→0 bytes and ptxas spill stores/loads 376/476→0/0. All variants remain one resident block/SM at the measured 24×320 launch; there is no occupancy increase. Original 24 grid barriers remain, with no new shared memory or runtime preparation. Isolated local measurements alone do not prove full-sweep parity.

Verification: 72 local native comparisons (three methods ×24 entries), 30 sweep checks including 48 traced color states, 48 component cases and 14,099 contact-incidence branch rows pass. Maximum local displacement error is 0.432nm, completed position 29.8nm, dual 2.98e-6N and DAT factor 3.40e-6; truncation and contact branch membership are exact. Eleven mathematical helper ASTs remain unchanged; adopted experiment AST equals the measured variant. All six external source hashes are unchanged. Component force/Hessian maximum errors 4.78e-6N /0.03125N/m pass the existing absolute+relative gates. No dynamic grasp claim or new hardware-counter attribution. No sanitizer is available.

[Compact results](local-codegen-results.json) include resources, instruction groups, local timings and GPU/host p50/p95/p99. Single GPU times exclude restoration; amortized results include 96 restored prepared inputs, excluding collision/preparation/upload. Unlocked desktop clocks and occasional tail outliers remain limitations. Reproduction is in README. The regression is substantially reduced, not fully resolved; the manual backend remains the recommendation.

2026-09-24 user requests continuing toward parity. Same experimental contract/math, manual backend retained.

- [x] Isolate avoidable address/metadata overhead with matched one-change variants; reduction shuffle count is unchanged.
- [x] Validate native states and measure complete-sweep latency/throughput against current tile and manual baselines.
- [x] Adopt verified dataflow improvements in this independent experiment; record remaining gap and resources.

User steers target to exceeding the manual backend. Vertex metadata reuse reduces the prepared-sweep gap to 1.3% in the first matched run. Continue with bounded launch-layout comparisons; preserve native per-color arithmetic and validate cooperative residency before launching grids larger than 24 blocks.

User adds Metal/WebGPU as required backends and asks to minimize low-level thread control. Continue dataflow optimizations; no further launch-shape search. Check inferred metadata layouts and component-contiguous application independently of DAT width tuning. Metal/WebGPU execution remains unverified.

Adopted `apply-inferred`: preserve scalar bindings during guarded-statement lowering, compute vertex identity/active status once per color in one-dimensional fragments, and apply DAT to a parallel contiguous component tile. Fragment layouts are compiler-inferred; no lane-zero guard or new thread/block tuning. Existing CUDA launch dimensions and adjacency partition remain, so this is not yet a portable whole solver. Material/contact expressions, original DAT candidate assignment, dual law and 24 grid barriers are unchanged. No new runtime preparation or allocations.

Matched final 301-sample run (frames56/110/156):

| Variant | Single GPU p50 µs | Amortized µs/prepared sweep |
|---|---|---:|
| Manual CUDA fused | 119.81 / 118.78 / 133.12 | 146.34 |
| Previous incidence-materialized tile | 130.05 / 129.02 / 142.02 | 160.38 |
| Inferred metadata + component apply | 118.78 / 117.70 / 131.81 | 145.69 |

The adopted path improves its previous median sweep latency 7.2–8.8%, and is 0.85–0.99% below manual single-sweep medians. Its amortized median is 0.44% below manual here, but was 0.65% above manual in the earlier matched repeat: interpret throughput as parity. Final single p99 is 179.20/150.21/172.77 µs versus manual 153.60/149.50/167.87; no tail-latency win. Unlocked desktop clocks limit small differences. Full GPU/host p50/p95/p99 and all color-local timings are in [parity-results.json](parity-results.json).

Local static global loads drop 271→230, LEA 148→ 135, branches149→ 138; shuffles stay72. Local registers stay103; fused registers fall140→ 128 with zero local storage/spills, zero shared bytes, one resident block/SM. These are static code counts, not measured traffic or additive causal timing. Metadata reuse and contiguous application improve the dataflow; synchronization frequency is unchanged.

Verification: 72 native local comparisons, 30 sweep comparisons including48 traced color states, 48 component cases and 14,099 contact-incidence branch rows pass. Max completed-position error 29.8 nm, local displacement0.432nm, dual 2.98e-6 N, per-color DAT factor3.40e-6; truncation membership and contact branches exact. Component force/Hessian max4.78e-6N/0.03125N/m satisfy existing absolute+relative gates. Eleven math-helper ASTs and all six external source hashes are unchanged. Adopted driver AST matches measured variant after import/docstring normalization. The adopted source also passes the direct/reload/retain/shared-map regression sweep checks; its 3-sample timing is not used as performance evidence. No evolving simulation or grasp claim; no new counters/sanitizer.

Other ablations remain diagnostic only: endpoint binding, CSR bounds, additional scalar binding and delayed reduction did not establish gains. Broad scalar binding stalled compilation and was interrupted; a corrected form remains unmeasured. The48-block experiment regressed. Narrow DAT assignment slightly helped both manual and tile paths, but is not adopted. The earlier explicit-layout + narrow-DAT + component-apply variant beat manual medians by1–3%; it is not the selected implementation under the user's portability constraint. Inferred one-dimensional metadata retains the useful optimization without its explicit lane mapping. Raw failed and exploratory runs remain under ignored `results/`.

Portability checks use the installed TileLang0.1.14 and backend-specific language imports. The component-apply expression generates Metal and WGSL source. Both a minimal fragment reduction and the actual local solver fail lowering with “no reduce implementation is registered” for Metal and WebGPU. Earlier probe failures due to a missing target context were fixed before drawing this conclusion. Source generation is not device compilation/execution; neither target was run. [Official backend table](https://github.com/tile-ai/tilelang#platform-and-backend-support) lists Metal supported and WebGPU experimental, which does not establish support for this operator in this wheel. DAT/dual still need their CUDA helper dependencies removed. [WGSL synchronization](https://www.w3.org/TR/WGSL/#synchronization-builtin-functions) is workgroup-scoped; the current cooperative whole-sweep launch cannot be assumed portable. A portable scheduler needs dispatch boundaries for these global dependencies; command submission need not wait on the CPU after every color.

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| parity-tail | medium | No stable throughput or tail-latency lead | Two matched repeats; compact results | Further algorithm-preserving dataflow work and controlled latency measurements | open | |
| portable-reduce | high | Local solve cannot currently lower on required targets | `scripts/check_targets.py`; `results/target-features` minimal and actual-local failures | Resolve target reduction lowering; preserve reduction semantics and validate on devices | open | |
| portable-sweep | high | Cooperative runtime remains CUDA-specific; numerical helpers replaced below | `tile_backend.py`, `tile_contact.py` | Adapt runtime/global synchronization when cross-platform execution is requested | open | Source replacement only; no cross-platform tests |

2026-09-24 user narrows migration to replacing CUDA-specific source, without cross-platform tests. Apply existing math/contract; no physics change or production adoption.

- [x] Replace DAT/dual CUDA helpers and named CUDA math externs with TileLang expressions.
- [x] Isolate backend-only compilation/global synchronization and provide TileLang split stages.
- [x] Validate against native/current CUDA oracles and measure current-GPU latency; record initial and final performance.

Implemented common TileLang DAT geometry, candidate factor reduction and dual update in `tile_contact.py`; `tile_contact_stages.py` exposes split DAT/apply/dual. The active staged path no longer imports CUDA source or calls `vl::*`. Original `numerics.cuh`/manual kernels remain explicit comparison oracles. Named `copysignf`/`atan2f` externs become language intrinsics. Compensated edge products retain separate rounding plus two IEEE FMAs through `T.ieee_fmaf`; an initial generic `tirx.fma` lowering failure was resolved without weakening this arithmetic. CUDA compiler options and cooperative synchronization are confined to `tile_backend.py`. Existing launch configuration and 24 grid barriers are unchanged; no new thread/warp tuning or cross-platform testing.

First translation regressed about 11%, using 168 registers and 80 local bytes. Materializing DAT/dual indices and scalar intermediates prevents repeated expression expansion and removes spills. Final fusion uses 148 registers, zero local/shared bytes and one resident block/SM; previous tile used 128 registers. This is source replacement with approximately retained performance, not a resource reduction.

| Matched 201-sample run | Single GPU p50 µs:56 /110 /156 | Amortized µs/prepared sweep |
|---|---|---:|
| Previous tile + CUDA helpers | 118.72 /117.41 /132.03 | 140.65 |
| All-TileLang numerical path, fused | 118.56 /116.99 /131.07 | 140.17 |
| All-TileLang numerical path, split | 128.00 /129.86 /144.29 | 153.04 |
| Manual CUDA fused oracle | 119.78 /117.95 /133.12 | 140.86 |

Single differences are below 1%; do not interpret as a robust speedup. The split path uses language-default threads and separate dispatches; it is not a controlled attribution of synchronization overhead. Full GPU/host p50/p95/p99, resources and absolute errors are in [contact-tiles-results.json](contact-tiles-results.json). Scope remains frozen prepared sweeps, excluding collision/preparation and dynamic grasp; desktop clocks are unlocked.

Validation: 24 independent color-entry local/DAT/apply checks, 9 native DAT displacement cases, 3 isolated dual checks, 12 full-sweep checks and 24 traced native color states pass. Existing 48 material/contact component cases and 14,099 branch rows pass; mathematical helper AST comparison permits only the two equivalent math-intrinsic substitutions. Another 218 synthetic VT/EE cases × 4 displacement scales cover closest-point regions, coincident/parallel/degenerate edges and random geometry; max factor error 3.58e-7, exact truncation membership. Final full/native position error stays 29.8 nm and dual 2.98e-6 N. Generated active sources contain no imported `vl` code; all six external source hashes are unchanged. The direct/gathered/shared-map regression adds 60 sweep checks, including traced states, without using its 3-sample timings as performance evidence. Tests run on the existing CUDA GPU only. Cross-platform runtime/reduction tickets remain outside this narrowed task.

2026-09-24 user clarifies resource priority is throughput with multiple worlds running together.

- [x] Add an independent-world stage-batched experiment reusing current numerical macros.
- [x] Validate disjoint state and heterogeneous worlds against native states, including a partial final group.
- [x] Measure scaling versus per-world fusion and identify the observed throughput peak/decline; causal attribution of the decline remains unverified.

Implemented separate batched local/DAT/apply/dual dispatches, with disjoint mutable buffers per world and the existing numerical macros unchanged from `438318d`. Per-world cooperative fusion is measured both serially and with independent streams. Stage batching uses 25 dispatches per batch; grouping uses 25 per group, completing all colors before the next independent group. Every method is captured in one graph and waits on the CPU only at the batch boundary. Same 8 colors and one sweep/dual per world; no physics/budget changes or thread/warp tuning.

Final 151-sample interleaved comparison, reset included, world-sweeps/s:

| Worlds | Independent-stream fusion | All-world stage batch | Stage batch in groups of 8 |
|---:|---:|---:|---:|
| 8 | 8,710 | 13,043 | 13,046 |
| 16 | 7,697 | 9,095 | 10,239 |
| 32 | 6,129 | 7,733 | 9,338 |
| 64 | 6,118 | 7,167 | 8,664 |

Groups of 8 improve throughput 49.8% at 8 worlds and 41.6% at 64 versus independent-stream fusion. At 64 worlds the complete reset-inclusive group batch takes 7.387 ms; its 115.4 µs/world amortization is not individual-world completion latency. Independent-stream fusion remains close to serial fusion: adding streams does not solve the resource bottleneck. The earlier all-world sweep, repeated in reverse order with equal-work warmup, peaks around 8 worlds and falls above 16; grouping recovers part of this loss, not all of it.

Resource capacity from compiled stage kernels: local 103 registers/320 threads → 1 block/SM; DAT 72/128 → 7; apply 22/128 → 12; dual 46/128 → 10. All have zero shared/local storage and zero spills. These are upper bounds, not achieved occupancy. The original fused kernel 148/320 permits 1 block/SM and launches 24 blocks over 24 SMs. DAT now launches only the logical candidate tiles for each world, avoiding reservation of a full 24-block grid while that world's sparse phase runs. The local phase retains its prior per-block resource limitation. No hardware counters or precise causal time decomposition were collected.

Each independent world currently stores 3,265,664 bytes of inputs/state, plus 168,852 bytes of reset copies. Fixed 3,422,448-byte unused fused-ABI scratch is shared only because these arguments are dead in the non-traced kernel. Topology/material inputs are separate per world and read-only during these captured sweeps, not assumed immutable over a simulation. Inputs/state total 24.92 MiB at 8 worlds and 49.83 MiB at 16, against 32 MiB device L2; this correlation and the grouping benefit support investigating locality, but do not establish cache misses as the sole cause. More worlds are not automatically more throughput. No automatic group-size policy or universal optimal batch size is claimed.

Validation covers heterogeneous frames156/110/56, all 24 native color states, separate-stream and serial outputs, and 2+1-world group-tail execution. Every world at each measured count matches native position/displacement/DAT/dual gates; maximum position error 29.8 nm, dual 2.98e-6 N and exact truncation membership. Scaling uses separate mutable copies of state110 to hold physical workload constant. Captured inputs, local math and all six external source files are unchanged by this experiment. Initial `match_buffer` aliases lost world offsets during lowering; validation failed before timing. Explicit buffer views corrected that issue; input pointers use read/write access annotations solely to avoid a compiler const-pointer conversion error, without writing inputs. Failed runs are retained under ignored results.

[Compact evidence](world-throughput-results.json) includes batch/core/reset-inclusive GPU and host p50/p95/p99, memory, checks and repeat results. Host preparation/compilation, collision detection/refresh and dynamic simulation are excluded. Clocks are unlocked; final repeats add warmup, but neither hardware utilization nor full physical-timestep throughput is claimed. Future throughput work should measure memory behavior while allowing independent topology/material evolution; cross-world input sharing is only an optional optimization for data known to remain identical. The cause of large-batch degradation remains open.

2026-09-24 user correction: the same scene may develop different per-world topology through tearing and independent material state through plastic deformation.

- [x] Correct the simulation-wide immutability/shared-topology assumption in the throughput interpretation and README; no solver or scheduler changes.

Read-only access within a sweep does not establish lifetime immutability. Plastic deformation need not change connectivity, but its internal variables and any evolving reference/material data belong to each world. Tearing can change connectivity and counts; adjacency, coloring validity, packed offsets/capacities and captured dispatches must then be checked and updated where affected. Optional sharing requires identical data and correct separation on modification, never merely the same initial scene. The measured throughput gains already use separate per-world inputs and therefore do not depend on sharing; dynamic topology updates, plasticity updates and their scheduling/rebuild costs remain unimplemented/unmeasured in this benchmark. Verification: documentation diff only, existing measurement scope retained.
