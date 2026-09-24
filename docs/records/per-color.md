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
