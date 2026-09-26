# World-pack local implementation — 2026-09-25

Experimental; split remains default. [Contract](../contracts/world-pack-experiment.md), [raw compact evidence](world-pack-results.json). No CPU numerical validation, physics change or parameter search.

Native storage is `[world_pack, flattened field/component, world_lane]`, pack32. A4vertex×32world TileLang tile owns complete outputs. Shared adjacency is sorted within original colors. Coordinates use9KiB double buffering; next numeric inputs are loaded into fixed fragments. Generated steady state contains `cp_async_wait<1>`; no shuffle or spin barrier. Per-color DAT/apply, dual and physical-prior preparation consume native storage without color-boundary transposes. This is a prepared-color harness, not a dynamic runtime integration.

## Accepted bounded evidence before the failed profile

|1024 worlds, native110 fixed incoming Q|Original|Packed|
|---|---:|---:|
|Eight local colors, median of5 event samples|75.796ms|31.058ms|
|Registers/thread|92|124|
|Dynamic shared/block|0|9216B|
|Local memory/thread|0|0|
|Resident128-thread blocks/SM|5|4|
|Core/plan tensor allocation|3,958,341,632B|3,960,424,768B|

Local speedup2.44×. Fixed Q, no DAT/apply/search/integration in these timings; not50-sweep substep throughput. Sequential variant order, unlocked clocks; only bounded evidence, not a thermal-controlled campaign. Reused existing compact bending/tet algebra as well as the new layout/ownership/pipeline, so the speedup is not an isolated layout ablation. Cold prior-preparation timings include first-call effects and do not establish steady preparation cost.

33 independent worlds cyclically using native56/110/156 passed all8 local→DAT→apply GPU comparisons, including a partial pack. Max proposal difference3.39e-9m, position2.98e-8m, DAT factor2.98e-7. Dual difference3.35e-7 was recorded but had no acceptance assertion. Determinant/contact branch equality and dynamic lifecycle are not yet verified. Post-incident topology/offset input checks and empty-material descriptor-shape fix passed static checks only; no new GPU check was launched.

The64–80register design target is missed:124 registers permit16/48 resident warps (33.3%), not50–58%. The33-world masked variant uses157 registers and3blocks/SM. No register cap/spill was introduced. Resource gate remains incomplete; do not adopt or claim full runtime completion.

## Profiling incident and recovery

The1024-world NCU kernel-replay run requested16 kernels, each5 passes. NCU warned that device backup used host memory. Continuing that collection with only a timeout guard was a mistake. Kernel journal attributes repeated `pin_user_pages`/NVIDIA allocation failures to target PID698050; global OOM at18:33:56 killed ChatGPT PID7413, then at18:34:08 killed Chrome PID680554. User reported desktop unresponsiveness and forced reset. No profiler/test process survived the reset; the old viewer also exited. No GPU numerical workload was relaunched during recovery.

All16 counter rows could be imported, but the capture is **not accepted as clean performance evidence**. Preserved diagnostic indicators: global-load sectors1.772B→0.360B; DRAM reads12.20→5.53GB; active threads per warp instruction roughly20–25→32. These are not guaranteed useful-lane FLOPs. Registers remain high; reported memory-dependency stalls remain46–57% and barrier stalls9–16% for packed kernels. Replayed times/clocks are contaminated and must not support speedup or peak-FLOPs claims. Hardware limits are not demonstrated.

Recovery changes: profiler rejects batches>64, multiple variants or unspecified colors; new launcher samples one kernel with application replay and file buffering inside a3GiB memory-limited cgroup, swap disabled. Guard reserves6GiB host memory in addition to execution deadlines. Verified cgroup settings (`memory.max=3221225472`, `memory.swap.max=0`), preflight memory rejection, timeout termination, invalid1024-world profile rejection, shell syntax, Ruff and whitespace. The new GPU profiler launch itself remains untested. Large-batch ordinary timing is separate from counter sampling.

Recovery observation: host memory remained about21GiB used/9.4GiB available after experiment processes exited. Global `nr_foll_pin_acquired=12295783`, `nr_foll_pin_released=7794730`; these system-wide cumulative counters do not establish ownership or prove this profiler leaked every outstanding pin. Do not claim complete memory recovery. No driver reset, desktop restart or unrelated-process termination was attempted.

## Open work

- Register lifetime/input traffic reduction; resource gate remains open.
- Physical branch/dual assertions and material/contact/topology transition verification on GPU.
- Runtime consumers for evolving detection/history/prediction/integration; no production adoption.
- Shared immutable storage and capacity/regroup handling: current core alone is3.69GiB at1024worlds.
- Matched complete50-sweep substeps including preparation/detection; original throughput target unresolved.

## Continued256-world analysis

User explicitly requested256worlds instead of rebooting. Full JIT and a separated device-source lowering attempt both hit the6GiB host-memory reserve and were stopped; no simulation ran in those attempts. To obtain the requested measurements with low host memory, moved topology-only planning into `world_pack_plan.py` and added a diagnostic driver harness that loads hash-checked existing TileLang cubins. The complete-pack kernel body has identical32-world strides and no total-world-dependent operations; grid.y changes32→8. Launch dimensions come from compiled metadata, not a new hardware mapping. This is a diagnostic adapter, not a simulator/backend rewrite.

256world tensors/plan occupy991,668,544B. Five ordinary event samples give9.472ms median for8local colors, including host dispatch gaps. A single color0 NCU application-replay capture (6passes, one launch/pass) completed under3GiB cgroup/zero-swap/6GiB reserve limits. No new OOM was observed; acquired-minus-released page-pin counters stayed4,501,053 before/after. This does not mean historical pinned memory was recovered.

|Color0,256worlds, existing packed kernel|Measured|
|---|---:|
|Kernel duration|1.02384ms|
|Registers/thread; achieved occupancy|124;32.32%|
|Issue-active; eligible warps/scheduler|47.20%;0.78|
|Long-scoreboard / barrier stall share per active warp|38.52% /7.84%|
|DRAM read / write|202,285,696B /21,817,344B|
|Executed FADD + FMUL +2FFMA|1,593,061,632 operations|
|Derived executed basic-FP rate / arithmetic intensity|1.556TFLOP/s /7.109FLOP per DRAM byte|
|Derived DRAM rate|218.885GB/s|

These are executed SASS basic FP operations, including compiler/library work, not a count of useful physical arithmetic. Stall fractions are not additive wall-time budgets. Sampling uses replicated native110 state; diverse contacts, other colors and complete substeps are not established. GPU clocks/caches remain uncontrolled and desktop graphics share the device.

One cache-locality probe compared color-major dispatch with completing all8colors per32world pack. Both retain each world's color order. Without graphs medians9.083→9.795ms; with warmed CUDA graphs9.016→8.551ms. Five-sample ranges overlap, so no stable speedup/adoption claim. All accumulated-displacement bytes after5traversals hash identically (`8644160e…033bdf`). The graph comparison matters because the pack-major version has64dispatches instead of8. DAT/apply were absent; this remains a fixed-input local probe.

Static topology/read counting identifies one concrete redundant input: the membrane producer loads3other corners although only2are consumed (36,052padded slots ×12B ×256worlds =110,751,744 logical bytes across8colors). This is not a DRAM-saving measurement; invalid/stiffness-disabled incidences introduce additional potential waste. Reordering alone does not remove these reads.

Offline cubin liveness locates the peak112live GPR near bending sqrt calls (allocated124; library calls need additional registers). Added an explicit `stream_geometry=False` option that ends triangle edge-vector uses before angle evaluation, preserving expressions and final degeneracy gate. The original path remains default. Added a GPU-only geometry comparator for native56/110/156, all4corners and degenerate inputs; it has not run because changed-code compilation remains unverified. No new kernel speedup is claimed. Next acceptance must verify codegen/resources, exact geometry/branch behavior and original prepared-color comparisons before timing the change.

Commitment audit requested by user: world-contiguous material/Q layout, one complete vertex/world output per lane, and actual double-buffered coordinate pipelining are implemented and measured in the experimental local. Efficient latency hiding/resource budget and evolving-runtime adoption are not delivered. Using the capture's reported24SM and1.89GHz device clock with128FP32cores/SM and2operations/FMA gives a nominal11.612TFLOP/s ceiling; measured1.556TFLOP/s is13.4% of that estimate. This is not a clock-normalized measured peak-utilization counter, nor whole-sweep/useful-physics FLOPs. Architectural basis: [NVIDIA Ada whitepaper](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf). Issue-active47.2% and occupancy32.32% must never be substituted for this FP-operation rate.

## Combined locality implementation — bounded GPU local comparison

User authorized both locality axes and the preceding resource reductions. Added `compact_plan.py` and `world_pack_compact.py`, opt-in `PackedColors(compact=True)`, physical payload permutation, and inverse-mapped GPU comparison. Same-color grouping favors equal work counts then shared neighbors. Exact window-local uint8 indices reference at most16distinct coordinates; up to4incidence packets share each window. Generated code confirms16-byte conditional async copies,12KiB double-buffered coordinates and steady `cp_async_wait<1>`. Numeric input has one static12-slot fragment with only11/6/12meaningful material fields and no next-input fragment. The shorter bending lifetime schedule is enabled in this isolated path. No hand-written numerical CUDA, thread tuning, quantization, changed colors or changed incidence order.

Native110 topology bookkeeping (`scripts/analyze_compact_plan.py`) passes exact endpoint inversion and ordered incidence/neighbor reconstruction. Current logical neighbor-coordinate loads377,448→225,871 (40.2% reduction including removal of unused/padded loads;32.5% against valid-only reads). Padded entry slots125,816→125,860 (+0.035%); descriptor storage2,083,136→2,140,108B. One host construction measurement: grouping1.600s, payload permutation1.32ms, descriptors1.081s; GPU upload/packing excluded. This setup is unsuitable for per-sweep rebuild; incremental topology repair remains unimplemented. No CPU physics validation or measured DRAM/speedup follows from these counts.

The first compile was stopped during imports by the agent-chosen6GiB host reserve, which left only about0.6GiB usable; this was not a256-world6GiB allocation. Corrected compilation-only limits to a2GiB hard cgroup/zero swap/4GiB reserve, keeping GPU diagnostics under3GiB/6GiB/20s guards. Source lowering and device compilation then completed separately. Fixed a symbolic fragment extent and flattened coordinate staging to a2D tile for valid inferred layout; explicit pipeline stages were necessary because automatic scheduling emitted immediate waits. No backend or mathematical change.

`check_compact_cached.py` loads generated TileLang cubins without Torch/JIT and compares on GPU. Matched compiler settings (`sm_89`, fmad=true, lineinfo, ptxas register-usage-level10): all8fixed-Q native110 local proposals have zero maximum absolute difference after inverse permutation. Five interleaved graph samples give old6.8137ms versus compact7.4260ms medians (+9.0%). Both256-world states plus descriptors/comparator total1,983,420,476B (1.85GiB device allocation), roughly0.92GiB per variant. New kernel uses130registers/thread versus124; no local memory/spill,128compiler-selected threads. The register target remains missed and this version is not adopted. Clocks were unlocked; this is bounded local-only evidence, not complete sweeps/substeps or a measured DRAM/FLOPs claim. An earlier run used default ptxas level5; its7.44→7.89ms result is superseded by the matched-settings run, not pooled with it.

Raw accepted evidence: `results/world-pack-compact-local-256.json`; source/cubin hashes included. GPU process completed under the existing6GiB reserve; no profiler, CPU physics validation, or unrelated process termination. Final system-wide acquired-minus-released pin count remained4,501,053. Prepared full-color DAT/dual assertions, heterogeneous states, live topology/material lifecycle, incremental plan repair and shared immutable numerical materials remain open. Full-comparison timing entry rejects stale/missing checks; the bounded fixed-local diagnostic does not satisfy production acceptance.

Regression audit requested by user: driver occupancy query on the actual binaries confirms4→3resident blocks/SM,16→12resident warps (`results/world-pack-compact-residency.json`), caused by crossing register capacity at130registers/128threads; this is a residency ceiling, not measured achieved occupancy. Generated code also confirms a scheduling regression: previous local loaded next material parameters before waiting/consuming the current incidence, while compact local loads current parameters after the coordinate wait inside its serial window loop. Removing the next-parameter fragment did not reduce total allocated registers. Coordinate consumption additionally depends on global `Slots` loads before shared reads; original coordinate shared addresses were direct. These are confirmed mechanisms for worse latency hiding; their individual shares of the9% slowdown are not measured. The40.2% estimate covers logical coordinate reads only, not total DRAM traffic; no new counters establish actual bandwidth savings. Windows16,514versus old incidence packets31,454 reduce coordinate staging frequency, so do not attribute the regression to increased synchronization count without dynamic evidence. Static disassembly inventory is diagnostic code size only, not dynamic instruction counts. No new numerical run or optimization was made for this audit; resource-query process was limited to512MiB/4GiB host reserve and launched no kernel.

## Layout-only isolation — 2026-09-25

User requested retaining only the two locality axes. `check_locality_cached.py` compares the existing world-contiguous layout with same-color neighborhood grouping plus physical permutation. Both launch the **same loaded function handle**, source SHA `beeb19bcc0d13d3185b09f2318032ed45d43daab86f3316393bcc4d1119e9211`,128threads,124registers and9216B dynamic shared. No compact slots/windows, material-schedule change, prefetch change, new compilation or profiler. New `topology_plan(..., preserve_order=True)` prevents a subsequent degree sort from undoing the intended grouping. Checked that the cached leading descriptor count is not embedded in device bounds/strides; all other compiled dimensions match.

256replicated native110 worlds, all8fixed-Q local proposals: inverse-mapped GPU maximum errors all zero. Five interleaved graph samples in ms: original `[8.2555,8.3466,8.6589,7.7844,8.5494]`; reordered `[8.2586,8.9252,8.5787,9.1146,8.5788]`. Medians8.3466→8.5788ms (+2.78%); ranges overlap, so there is **no demonstrated benefit**, not a robust2.78% regression estimate. Compare only these contemporaneous samples, not earlier unlocked-clock runs. Scope excludes DAT/apply/search/integration and does not establish physical throughput or cache-counter changes.

Ordinary padded incidence slots125,816→126,540 (+0.575%); descriptors2,083,136→2,094,720B. Grouping/permutation/descriptor construction2.151s, upload excluded; combined device allocation1,983,375,088B. Host runner completed under1GiB cgroup/zero swap/4GiB reserve and20s execution guard, with no CPU physics validation. Evidence: `results/world-pack-locality-local-256.json`. Original layout remains default; this grouping/permutation is not adopted. General locality opportunities are not disproved by this one ordering and fixed state; evolving topology, heterogeneous states and full-runtime gates remain open. The rejected compact execution path stays separate for reproduction only.

## Locality cache counters — 2026-09-25

User requested cache-miss evidence. Same cached kernel,256replicated native110 worlds, color0 after8local-color warmup, one layout per process. NCU application replay used4passes/layout, file buffering, cache-control none and unlocked clocks. No JIT/kernel-state backup;2GiB host cap/4GiB reserve. Both runs completed; global outstanding-pin difference remains4,501,053. Metric names/descriptions were checked against the installed Nsight catalog.

|Color0 counter|Original|Reordered|
|---|---:|---:|
|L1 global-load requested sectors|14,439,664|14,463,280|
|L1 global-load missed sectors|9,108,317|9,057,192|
|L1 miss/request|63.078%|62.622%|
|L2 TEX-read requested sectors|9,108,317|9,057,192|
|L2 TEX-read missed sectors|6,310,008|6,285,916|
|L2 miss/request|69.277%|69.402%|
|DRAM read bytes|203,848,448|204,211,072|
|DRAM write bytes|22,752,896|22,242,688|
|Executed warp instructions|85,967,080|86,038,440|
|Long-scoreboard stall share|42.98%|43.17%|
|Profiled duration|1.126624ms|1.126400ms|

L1 absolute misses decrease0.56%, but DRAM reads increase0.18% and duration is essentially unchanged. No material cache benefit is demonstrated. These are matching read populations at each level; L1 misses feed L2 and must not be added to L2 misses. L2 hit+miss differs from requests by+0.163%/−0.039% across replay counters, so the tiny L2 rate change cannot establish a real regression/improvement. Counts are sectors, not unique vertices or missed instructions. This single color/state does not explain every color or establish dynamic-cache behavior; the earlier40.2% compact-coordinate estimate is unrelated to this layout-only measured DRAM traffic. Full inputs/raw counts/closure checks are in `world-pack-results.json:layout_only_cache`; reports and CSVs under `results/world-pack-cache-{previous,locality}.*`.

## Half-peak diagnosis — 2026-09-25

Latest request: identify current bottlenecks and necessary changes for50%FP32 peak. One unchanged original cached local,256replicated native110 worlds/color0, after8fixed-Q local colors. `scripts/profile_world_pack_roofline.sh`: five application replay passes, no JIT/kernel backup,2GiB host cap/4GiB reserve/watchdog. No solver/default change or CPU physics validation. Raw `.ncu-rep/.csv/.json`: `results/world-pack-roofline-256-c0`; derived record `world-pack-results.json:half_peak_diagnosis`. Reproduce scalar accounting with `PYTHONPATH=src .venv/bin/python scripts/summarize_world_pack_roofline.py`. Outstanding pin difference stayed4,501,053. Diagnostic scripts pass Ruff/shell syntax checks.

|Quantity|Measured/derived|
|---|---:|
|Local duration|953.632µs|
|FADD / FMUL / FFMA active-thread instructions|134,157,568 /294,896,128 /582,003,968|
|Basic FP work: FADD+FMUL+2FFMA|1,593,061,632 operations|
|Executed basic-FP rate|1.671TFLOP/s|
|Observed SM clock|2.38454GHz|
|FP32 FMA peak at observed clock|14.651TFLOP/s|
|Rate / observed-clock peak|11.40%|
|DRAM reads / writes|214.106 /8.821MB|
|Total DRAM bytes / bandwidth|222.927MB /233.767GB/s|
|NCU DRAM peak / throughput utilization|255.768GB/s /91.40%|
|Executed / issued warp instructions|85,967,080 /85,991,425|
|Issue-active / eligible warps per scheduler|44.82% /0.68|
|Achieved occupancy|32.26%|
|Long-scoreboard / barrier stall share|34.42% /7.82%|

The previous11.612TFLOP/s reference used device-reported1.89GHz; this capture boosts above that. Its measured1.671TFLOP/s equals14.39% of that older nominal reference. Do not interpret changed unlocked-clock profile durations as an optimization. Application replay combines passes; traffic (including writeback timing) and clocks vary, so the rooflines are diagnostic estimates, not exact promises. Stall shares are sampled warp states, not additive wall-time fractions. FP counts include compiled math-library arithmetic and exclude non-basic operations; they are not a count of unique useful physical work.

**Two independent necessary limits:**

1. Current intensity is7.146FLOP/DRAM byte. Keeping traffic unchanged, even full255.768GB/s gives only1.828TFLOP/s. Occupancy/wait tuning alone has little memory-roof headroom here. At observed clock, half peak requires7.325TFLOP/s,217.474µs for the same work, and at most55.623MB DRAM traffic: **at least75.05% less traffic**. Even targeting half the older nominal peak requires≤70.177MB,68.52% less. These use ideal bandwidth; real targets need margin.
2. Device attributes confirm24SM×4schedulers×1issued warp instruction/cycle. Current work per issued warp instruction is18.53FP operations, versus64 for full-lane FFMA. Even perfect issue with the unchanged instruction mix caps basic FP rate at**28.95% of FP32 peak**. Half peak needs≤49.783million warp instructions,**42.11% fewer**, at100%issue; at80%issue it needs≤39.827million,**53.69% fewer**. This is an optimistic issue bound; pipeline limits and dependencies can lower it further. Integer635.27million, memory190.67million, control237.44million and misc301.90million active-thread instruction counts show substantial non-FP work; those categories are not all address arithmetic, nor do active-thread counts directly equal warp issue slots.

If an optimization also eliminates FP arithmetic, recompute these budgets with its new work count. Added arithmetic to inflate TFLOP/s is not progress; retain equal physical work and total latency as acceptance criteria.

**Source accounting and proposed priority, not adoption:**

`world_pack.py:load_numeric` issues169.046MB of logical parameter/prior reads for color0/256worlds. The rest/material subset is124.936MB (membrane50.528, bending50.323, tet24.084). The coordinate staging loop schedules191.545MB including unused membrane third neighbors and padding. These are logical input bytes, not a measured DRAM breakdown; their sum must not be subtracted from measured DRAM traffic. They exclude extra tet prior/contact/input reads.

1. User clarification: numerical rest/material/contact/state values remain independent for every world and vertex; cross-world numerical sharing is excluded from the proposed optimization. The125MB logical rest/material input is therefore not a cross-world deduplication opportunity. Preserve contiguous cross-world loads of distinct values. Investigate reuse of the same value within its own world and unchanged state version, elimination of unused/padded loads, and bounded coordinate working sets. Shared topology descriptors already exist and require actual topology/version agreement. Prior preparation is already partly implemented; it is not a newly available blanket saving. Actual per-input DRAM attribution and the irreducible independent-input footprint must be established before claiming the75% reduction is feasible.
2. Make the numerical inner loop consume directly addressed input tiles: topology-change preparation supplies element/corner roles and neighbor offsets; combine substep-fixed prior preparation with compact, directly addressed numeric records. Hoist repeated address/role construction and scalar temporaries, and inspect generated load widths/moves. Avoid the rejected global-slot→shared-coordinate extra indirection and avoid a per-color packing pass. Coordinate reuse must reduce actual DRAM bytes, not just logical loads. The prior grouping's<1%miss reduction did not achieve this. Static plan/preparation/storage costs belong in total throughput, including topology changes.
3. Shorten bending temporary lifetimes while retaining parameter prefetch; verify actual register allocation rather than imposing a spilling cap. Current124registers (128allocated) permit16resident warps/SM;64–80allocated registers could admit24–32warps with the existing9KiB buffer, subject to actual codegen/shared allocation. This supports issue utilization after bytes/instructions fall; it cannot alone meet either bound. No broad tuning, extra damping, altered materials or approximate geometry proposed.

The next implementation must demonstrate lower DRAM bytes **and** lower dynamic instruction count on the same fixture, preserve GPU proposals/branches, then pass heterogeneous/evolving/full-runtime checks. Half peak remains unachieved; this diagnosis does not establish that these opportunities suffice. Exact DRAM attribution per input class and dynamic instruction attribution per source operation remain open.

Instruction clarification: total issued instructions include physics FP arithmetic, address/index integer arithmetic, loads/stores, moves and control. The proposed instruction reduction targets overhead, without requiring reduced constitutive work. Reusing an input can remove both a load and its address/dependency chain; directly addressed records can remove indexing but increase descriptor bytes, so the tradeoff must be measured. Wider/cooperative loads may reduce instruction count without reducing bytes; prefetch can hide latency without removing dependencies or bytes. Compiler optimizations may already eliminate source-level repetition. The aggregate635million integer-thread count does not establish how much is removable; source/SASS attribution is required. Half-peak byte/instruction budgets remain necessary conditions at the original FP work, not demonstrated achievable savings. No new implementation or GPU test followed this clarification.

Hardware/model sources: [Ada whitepaper](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf?ncid=no-ncid) (128FP32 lanes/SM), [Ada tuning guide](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html) (register/warp resources), [Nsight profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) (issue metrics, replay, rooflines). Device-specific scheduler count/IPC, clocks, bandwidth ceiling and counters are in the raw capture.

## 指令与输入对应 — 2026-09-25

用户要求把开销对应到源码；禁止跨world数值共享。仅诊断，未改内核。`profile_world_pack_source.sh` 在相同256world/color0原二进制上完成**一次application replay pass**，采集每PC的执行次数、有效线程次数、访问宽度和理论合并sector请求；2GiB主机上限、4GiB余量、执行看门狗。未使用插桩时间作性能比较，未做CPU物理验证。pin差值仍4,501,053。`attribute_world_pack_source.py` 按固定源码SHA解析，Ruff及shell语法检查通过。

三项闭合检查全部通过：85,967,080条warp指令；1,593,061,632次基本浮点操作；读取14,439,664个sector，与前次硬件L1读取总量一致。每PC的理论sector数均等于该PC的ideal计数，**本固定输入没有发现额外的warp内访存离散开销**；真实异构接触不由此保证。每输入的sector归因不是L2 miss或DRAM归因，不能把462.069MB请求按比例分摊为222.927MB DRAM。

|生成源码区域|动态warp指令|占比|
|---|---:|---:|
|膜材料，含其装载/寻址|26,881,144|31.27%|
|弯曲，含其装载/寻址|46,430,224|54.01%|
|四面体，含其装载/寻址|5,551,040|6.46%|
|接触|1,948,704|2.27%|
|惯性合并、3×3求解及输出|764,376|0.89%|
|独立除法特殊情况处理函数|3,169,848|3.69%|
|初始化/未分配到材料的copy helper|1,221,744|1.42%|

这是指令占比，不是耗时占比。源码行可能被编译器重排；独立除法函数的lineinfo错误继承末尾行，已按函数PC范围单独分类，未算入3×3求解。弯曲两处`atan2f`展开另含4,066,144条指令（4.73%，已包含在弯曲行）；其中控制/位操作/特殊函数不是普通寻址垃圾。

|读取来源|合并后的请求量（MB，非DRAM）|对应实现|
|---|---:|---|
|材料邻点坐标|191.545|`world_pack.py` 坐标staging循环|
|材料/rest/prior数值预取|169.046|`load_numeric`: 膜69.476、弯曲75.485、tet24.084|
|拓扑描述|34.438|Jobs/Ranges/Entries/Neighbors与corner ID重建|
|接触输入及CSR|27.325|原contact宏，包括关联到接触指针建立行的提前加载|
|dt反复读取|21.004|各材料内dt及末尾invdt2；world各自独立|
|额外tet prior|7.979|体积、当前corner的rest梯度；本状态阻尼metric读次数为零|
|中心坐标、flags/mass、惯性、D读|10.732|初始化与末尾合并|

写请求另有Factors重置6.761MB、D写2.685MB。拓扑表的每线程逻辑读为137.751MB，但warp内广播后请求只有34.438MB；不能把线程读量当总线流量。来源、每条PC、opcode和源码行完整保存在`results/world-pack-source-instructions.csv/.json`；汇总及原始NCU报告为`results/world-pack-source-attribution.json`、`results/world-pack-source-256-c0.ncu-rep`，记录副本在`world-pack-results.json:source_attribution`。

独立地址核算（仅索引计数，不按数值相等合并）：材料数值169.046MB中，**151.794MB是不同地址的数据，17.252MB是同world内重复**，重复来自本色弯曲同一element的多个corner。151.794MB是当前预取表示的地址集合，不宣称是数学最小必读量；关闭的材料/阻尼分支可能允许少读。材料坐标191.545MB请求中，22.358MB是padding或膜的多余第三邻点，均指向vertex0；真正引用的4092个不同邻点在256个独立world中合计12.571MB。后两者之差是逻辑重读机会，不能称为可节省的DRAM；vertex0和dt尤其容易命中缓存。

**具体辅助指令已定位：**

- 坐标copy源行合计7,692,608条（8.95%），其中4,936,704条为LEA/IMAD/IADD3等地址相关整数算术。生成的`cp_async_gs<4>`逐分量复制；坐标LDGSTS本身1,496,448条。若编译器能对同一直接寻址布局生成16B协作复制，复制指令数理想可降至约1/4，但只此一项少约112万条（总指令的1.31%），不能宣称四倍整体加速，也不会自动少读字节。
- `world_pack.py` 的corner/position重建关联6,865,824条（7.99%）：约201万move/register-read、181万shared-load、172万位/谓词操作、102万整数算术，其余为索引读取和控制。这是需要输出数据的重建工作，不能整块删除；可研究让producer布局直接符合consumer，避免额外slot查表，并保留目标坐标复用。
- dt有164,096条warp加载，仅占总指令0.19%；可以研究每输出保留一次，但不是主要收益，且新增常驻寄存器有成本。
- 总体LEA/IMAD/IADD3仅13,170,896条（15.32%），还包括非地址运算；全部假想删除也不足此前42%的必要削减。`numbers/current_numeric`等源码临时数组并未变成逐表达式全局重读：数值预取的实际字节数正好等于11/6/12字段计数。`tet_indices`的无用读取也已被编译器消除。不要优化已不存在的流量。

|id|severity|finding|evidence|suggested action|done-status|user-action|
|---|---|---|---|---|---|---|
|WP-A1|medium|直接坐标copy仍为4B，带较多地址算术|生成源码190/200/756/766/1326/1336；每PC计数|仅改变producer复制粒度/直接地址表达，保持预取；先查codegen与寄存器|open||
|WP-A2|medium|consumer反复重建corner布局|`world_pack.py:249`及逐PC范围，686.6万条|producer/consumer布局共同设计，核算新增字节与查表，不能再引入失败compact的slot链|open||
|WP-A3|medium|padding/多余膜邻点实际仍被加载|描述符零值断言与22.358MB请求核算|排除未使用输入，分别量指令收益与真实DRAM收益|open||

半峰值可行性修正：151.8MB仅是当前展开表示的不同地址量，**不是不可压缩输入的下界**；见下文材料值去重，不能据此推断独立world必然需要这么多参数流量。单靠寻址优化也没有42%指令可删的证据。除紧凑表示外，可研究**同world、不变版本数据跨sweep的缓存复用**及完整消费者调度，保持各world原有local→DAT→apply顺序，不冻结当前几何；未实现或授权采用。逐输入真实DRAM miss、一般异构状态、完整runtime吞吐与半峰值目标仍未闭合。

## 数据规模与运行时展开 — 2026-09-25

用户询问是否像重复加载152MB模型，以及能否压缩后在运行时展开。仅核对源代码和索引/字段尺寸，无GPU运行或CPU物理验证。

6603×256=**1,690,368个顶点**，不是120万。全部当前坐标的FP32 xyz为20.284MB。材料还按单元存储：每world有11,976个三角形、18,112条弯曲记录、4,096个tet；因此不能用顶点数×xyz代表整个输入。前述169.046MB为color0材料数值读取请求，约4226万个FP32读取；151.794MB为其中不同地址数据，约3795万个FP32，平均每个总顶点89.8B。它既不是整个模型分配容量，也不是所有值的数学最小表示；部分字段是派生缓存。

|color0不同地址数据组成|MB|
|---|---:|
|材料系数（膜3项、弯曲2项、tet3项）|44.380|
|rest几何（膜逆矩阵/面积、弯曲长度/角度、tet逆矩阵）|69.054|
|substep prior（膜metric3项、弯曲旧角度和有效标志）|38.359|
|合计|151.794|

可研究的具体紧凑表示，均不依赖不同world值相等：

- **tet派生梯度不重复存储。** 已加载的9项rest逆矩阵P，同时在`prior_tet_state`中展开为4corner×3项梯度；后三个corner就是P的行，第一个是三行之和取负（`world_pack.py:105`、`tile_math.py:524`）。直接从现有P选择/相加可少存12floats/tet：全256world容量50.332MB；本次color0实际梯度读取5.984MB。这些梯度属于前述额外tet prior，**不在151.794MB预取池中**。需要检查浮点一致性、选择指令和寄存器成本；未实现/测时。
- **布尔字段按布尔大小存。** 弯曲prior有效标志目前是FP32的0/1（`world_pack.py:637`）。改uint8表示保留信息，其在上述color0不同地址池内的9.705MB可降到2.426MB，少7.279MB；这是表示容量估计，不能直接称为DRAM节省。更细bit packing会增加解码/写入归并成本。
- 重建其它派生量要单独比较成本。比如旧弯曲角度依赖几何和atan2，每sweep重算未必划算；当前prior已用于避免这种重算。一般独立FP32材料参数不能保证无损压缩比例；FP16或块量化改变精度，不在此次分析中实施。

运行时展开应发生在local读取后、片上即时使用，不应每sweep先把整个输入解压回显存。缩小表示和同world跨sweep缓存复用可互补；数据生命周期必须区分rest/材料更新、每substep prior和动态接触。以上只确认表示冗余与算术关系，未证明能把152MB降至此前56MB预算，未改变内核或契约。

## 材料系数值去重纠正 — 2026-09-25

用户指出44.4MB材料系数明显重复。此前只统计不同地址，未检查值的重复率，把“可独立修改”误当成“需要独立展开存储”，据此对压缩空间的判断不成立。

本次对native110的实际使用系数组合按FP32 **bit pattern**去重，包含关闭材料的零记录；不合并近似相等值，不在world之间共享数值：

|材料记录|每world总记录|本色记录|全场/本色不同组合数|
|---|---:|---:|---:|
|膜3系数|11976|6168|2 /2|
|弯曲2系数|18112|9478|34 /34|
|tet3系数|4096|1960|1 /1|

每world独立字典共308B；256份合计78,848B。即使所有单元都保留独立uint8 ID，本色地址表示可由44,380,160B降为4,585,984B（ID4,507,136B+全部world字典78,848B），约少89.7%。全部单元的这几类系数存储86,466,560B可表示为8,829,952B。**这是准确的表示容量估算，不是GPU流量或加速测量。** 当前34种弯曲系数中存在非常小的浮点差异，全部保留。未来某world超过256种组合，ID宽度/存储策略必须正确扩展，不能量化或限制材料多样性。

建议优先研究每world独立材料表+每单元material ID；单独编辑单元应重定向其ID或添加记录，不能修改共享条目而误改其它单元。查表会增加一层依赖，但每world表仅308B，必须通过生成代码/缓存/动态GPU检查评估，而不是预设查表一定快。此分析不授权修改生产材料接口或内核。原始位模式去重统计：`results/world-pack-material-values.json`；持久副本`world-pack-results.json:material_value_cardinality`。仅主机元数据计数，无CPU物理验证/GPU运行。

## Independent material tables and compressed storage — 2026-09-25

Implemented in `storage_plan.py` / `world_pack_storage.py`, isolated from the default runtime. Same original jobs, next-input prefetch and per-color local→DAT→apply. Each world owns exact FP32 material tables; IDs widen8/16/32bits without truncation. Metadata checks cover bit reconstruction, heterogeneous/independent edits, empty fields and ID-width boundaries; these are not CPU physics tests. Setup must explicitly rebuild changed dictionaries/specs before reuse; dynamic lifecycle integration is still open.

GPU experiment:256worlds, native110 geometry/contact, material coefficients independently multiplied by `1+w/1024`. The fixture contains2membrane/34bending/1tet tuples perworld. Matched FP32 storage control changes only table access, uint8 validity flags and removal of12redundant tet-gradient cache values. FP16 additionally stores scaled rest data and centered prior metrics/angles, decoded inside local. FP32 volume/current state/contact/accumulation/solve remain unchanged.

| Quantity | Original | FP32 compact control | FP16 storage |
|---|---:|---:|---:|
| Material bytes, all256worlds |86.467MB|8.830MB|8.830MB|
| Rest geometry |136.159MB|136.159MB|68.080MB|
| Derived state |153.575MB|89.334MB|49.082MB|
| These three groups combined |376.201MB|234.323MB|125.992MB|
| Registers/thread; spills |124;0|142;0|142;0|
| Eight fixed-Q locals, five interleaved samples, median |8.345ms|9.150ms|9.685ms|
| Maximum proposal error |reference|0|1.938µm|
| Maximum position error after one local/DAT/apply sweep |reference|0|4.899µm|
| Maximum DAT factor error across colors |reference|0|0.003327|

FP32 control matches every tested color exactly. FP16 has no observed nonfinite proposals/positions, but fails unchanged0.1µm position/proposal and2e-5factor bounds. Zero/nonzero output masks match; this is **not** an audit of every internal determinant/contact/degeneracy branch. No long dynamics, grasp or full-substep throughput claim. Timing variability was substantial (original7.35–9.57ms); FP16 was slower in every paired repetition. The experiment is implemented, **not adopted**.

Color0 Nsight, same heterogeneous input/warmup, application replay/file buffer:

| Counter | Original | FP16 |
|---|---:|---:|
| Duration |1.101ms|1.327ms|
| DRAM read |202.303MB|101.969MB|
| DRAM write |25.394MB|20.202MB|
| Warp instructions |85.967M|90.661M|
| Active warp occupancy |32.18%|24.39%|
| Long-scoreboard stall fraction |54.27%|52.49%|
| Aggregate L1/TEX hit rate |36.68%|59.77%|
| Aggregate L2 hit rate |32.34%|42.32%|

Thus actual DRAM reads fell49.6%, total DRAM bytes46.3%; this was real compression/cache benefit, not just a capacity estimate. Yet local time increased: dictionary-ID→coefficient load adds a dependent lookup, decoding adds instructions, and142registers reduce residency from4to3blocks/SM. Counters support a latency/residency limitation after compression; they do not isolate the exact share of each cause. The aggregate cache rates have their own request populations and must not be interpreted as material-only misses or added across levels. Increasing compression alone is not a demonstrated speedup.

One setup measurement including heterogeneous input/table construction was3.53s. GPU cold preparation2.84ms; FP16 rest encoding0.981ms at setup/edit, prior encoding0.797ms per substep. FP32 control encoding1.229/0.940ms respectively. These one-shot costs are not a steady-state/end-to-end benchmark. Encoding is an explicit extra pass; no per-sweep full decompression. The GPU diagnostic allocated1.438GB **including retained original AllF/oracle data**: the table above counts replacement fields, not a measured reduction of whole-simulator allocation. All-unique heterogeneous materials may make dictionaries larger than direct storage.

Evidence: `results/storage-check-256.json`, `storage-summary.json`, `storage-{original,fp16}-256-c0.ncu-rep/.csv`; reproducible source-only builds via `scripts/build_storage.sh`, bounded GPU checks via `check_storage_cached.py`. The initial sum diagnostic replicated an atomic reduction; corrected to a one-element TileLang output tile and provisioned reduction shared memory before final results. Max errors/local kernels were unchanged. No broad search, CPU solver or default switch. Remaining work: lower dictionary/decode live state and load dependency before claiming throughput; improve/select low-precision fields only with unchanged quality gates; decoded extreme-range, branch and dynamic lifecycle tests remain open.


|id|severity|finding|evidence|suggested action|done-status|user-action|
|---|---|---|---|---|---|---|
|WP-S1|high|FP16 storage changes proposals and DAT beyond existing bounds|GPU one-sweep4.899µm /0.003327factor|Retain as rejected-quality diagnostic; identify sensitive fields before any selective encoding change|open||
|WP-S2|high|Direct variant improves local but misses96/80register and half-peak targets|Paired GPU timing and NCU, direct-summary.json|Reduce remaining issued instructions/dependent loads; preserve numerical order|open||
|WP-S3|medium|Dictionary edits require explicit whole-plan rebuild; no runtime invalidation hook or extreme-range/internal-branch validation|Isolated builder/harness only|Integrate validated lifecycle and targeted GPU checks only after local resource/quality gates improve|open||

## 压缩后的瓶颈重估 — 2026-09-25

只分析未改变的FP16实验内核。新采样为256world、color0、相同异构材料输入；7次application replay/file buffering、单launch，无JIT/solver修改。时钟未锁定，因此新1.128ms不与上次1.327ms作加速对比。引用 `results/storage-pipeline-256-c0.ncu-rep/.csv` 与 `storage-pipeline-analysis.json`。

|本次指标|结果|含义|
|---|---:|---|
|DRAM读＋写/带宽|127.99MB /113.46GB/s|本次峰值223.80GB/s的50.7%，目前未饱和|
|基本FP32操作/吞吐|1.625GFLOP /1.440TFLOP/s|按实测2.459GHz峰值15.110TFLOP/s计，为9.53%|
|每调度器active /eligible warps|2.927 /0.485|驻留任务大部分尚不能执行下一条指令|
|发射活跃周期|36.17%|约64%周期没有发射；不是FP管线算满|
|long-scoreboard /wait|51.13% /18.40%|访存结果依赖、执行等待是主要warp状态|
|barrier /short-scoreboard|5.87% /2.10%|同步/片上依赖存在，但没有占主导|
|math-pipe /LG /MIO throttle|1.46% /0.49% /1.00%|本次没有显示执行/加载发射队列饱和|
|not-selected|4.22%|就绪warp过剩并非主要情况|

这些stall比例是warp状态统计，不能相加后当成可独立删去的墙钟耗时。long-scoreboard涵盖L1TEX数据依赖，不能全部归因于DRAM miss或材料字典。[Nsight定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)。

**当前限制：依赖延迟没有被充分隐藏，叠加较低的有效FP指令比例。** 三项源码/资源证据：

1. `storage-local-fp16.cu:168–179,212–226`的访问链为entry→element→material ID→table value，同时FP16几何加载后立即转换/缩放。容量压缩并未消除寻址依赖；其中多少等待来自表、坐标或其它字段尚未由逐PC采样隔离。
2. `world_pack_storage.py:157–189`仍保留当前/下一条FP32 numeric fragments。低精度只缩小显存表示，提前展开并未缩小这部分寄存器存活量。编译结果142registers、无spill；每SM仅3block/12warp，硬件上限48warp。不能把源码声明逐项相加当作精确物理寄存器归因。
3. 当前已发射90.684M warp instructions，平均17.914basic FLOP/warp instruction；满宽FMA为64。保持此指令构成，即使理想发射也只有28.0%峰值。非FP指令包含必要控制/地址/搬运/数学辅助，不能全部算作可删除浪费。

256world已产生1752blocks，平均73blocks/SM排队，远多于每SM3个驻留block；继续增加world并不能突破寄存器驻留限制。按当前128thread/9KiB block模型，寄存器降至128/96/80/64对应至多4/5/6/8blocks（16/20/24/32warps），实际收益仍取决于eligible/issue而非occupancy数字。[Ada资源限制](https://docs.nvidia.com/cuda/ada-tuning-guide/)。

优先建议（本次未实施）：先把后续输入保持压缩状态放在片上tile中，消费时才展开；让更远一条的ID/地址读取、下一条数值读取、当前计算分阶段重叠，检查不增加FP32临时量。合并可共址的缓冲区/缩短地址与几何中间量生命期，先跨过128register门槛，同时保留原坐标预取。之后再减少已定位的重复corner重建、地址与搬运指令；不以单纯加深unroll或每通道同时持有更多world状态增加寄存器。保持world数值独立、原累加顺序及FP32算术。

**当前不被带宽卡满，不等于半峰值目标已摆脱带宽。** 保持本次流量，带宽上界约2.84TFLOP/s（18.8%峰值）；只补发射空闲会再次碰到它。半峰值的必要预算：同一工作量约0.215ms、DRAM≤48.12MB（当前127.99MB，至少再少62.4%）、理想发射下warp指令≤50.77M（当前90.68M，至少再少44.0%）。这是乐观必要条件，不是已可实现的优化比例。指令/流量改变时必须重算，不能通过增加无用算术刷FLOP。

WP-S2保持open：当前瓶颈方向已收窄，尚未通过单因素改动证明具体查表/解码/寄存器因素各占多少。FP16精度门槛仍失败，不因性能分析被放宽。

## 整体延迟隐藏流水线建议 — 2026-09-25

用户询问是否应整体设计streamline。以下是设计目标；后续授权后的材料阶段实现与验证见本节末。目标是提高就绪warp与有效指令比例，同时保持每world独立数值和原顶点累加次序。

**生命周期与输出边界。** 拓扑/材料变化时重建受影响的描述符、字典与版本；每substep只准备一次prior，可直接写目标缓存格式以去掉展开缓存后的转换pass（保留编码所需原始rest权威数据）。每色读入该色入口Q，local拥有顶点force/Hessian，完成材料→接触→惯性/3×3solve后写D一次。之后保留local→DAT→apply完成边界，下一色才能读取更新后的Q；dual/接触刷新仍沿用原边界。不同world的无关任务可并行，但不通过猜测下一色Q跨越真实依赖。

**local的逻辑稳态。** `i`表示原顺序中的一条incidence；阶段均在同一local内，不是新增三个kernel：

|阶段|正在准备/处理|存放与释放|
|---|---|---|
|索引|i+2的entry、corner、邻点、每world material ID|小型定深元数据队列，消费后复用|
|搬运|i+1的坐标、系数、压缩rest/prior|坐标保留双缓冲；数值保持原表示，进入紧凑片上缓冲|
|消费|i的参数展开、材料公式、原顺序force/H累加|只持有当前输入的FP32工作集，中间量使用完立即结束生命期|
|收尾|接触、惯性、原3×3solve、D写回|复用已释放的材料暂存区，不把各阶段容量相加保留|

初始化先填队列，稳态按上述阶段交叠，最后排空。不能把T.Pipelined等同于实际重叠；必须检查生成代码中的load-use间距、等待位置和live range。ID必须先返回才可查表，这是串行依赖；提前其读取，用其它incidence的计算覆盖它，而不是宣称依赖被消除。

**单紧凑数值缓冲的约束。** 当前记录必须先被消费到当前工作集，才能覆盖其buffer准备下一条。若编译器不能在该顺序下重叠搬运，必须把新增缓冲容量和occupancy代价重新计入，不能隐含使用两套完整FP32参数。raw→FP32解码保持现有编码和FP32算术，不增加未校验的数学近似。

**资源账。** 以现有逻辑4vertex×32world tile估算（不是手工线程布局）：坐标双缓冲9KiB；最重tet数值记录含FP32材料3项、体积1项，FP16 rest9项、prior6项，共46B/更新，按48B对齐后单buffer6KiB；再加ID/描述符约0.25–1KiB以上，材料阶段约15–17KiB，须计入ID宽度、尾部和编译器临时空间。不能只算12项现有prefetch而漏掉volume/阻尼prior。FP32对照的buffer会更大。首个寄存器门槛≤128且无spill，进一步目标96–80；16KiB/block时shared上界约6block/SM，与80register目标大致匹配。这些是设计预算，不是测量结果；更大接触arena会降低整个local的驻留数。

**接触纳入同一流水原则。** 每world独立CSR/身份/dual，不共享数值。不整包缓存一条接触的所有四端点新旧坐标及参数；端点分段预取，按原j顺序积累x/old，之后读取/消费接触参数并复用暂存区。所有有效接触都处理，不截断数量。若用跨tile共享缓冲/屏障，先在GPU上得到该tile工作长度，使用统一有界循环和每通道有效mask；禁止在每通道长度不同的循环内放全tile屏障。mask与padding的成本、contact阶段最大shared/live set必须纳入local总预算，不能为了contact的小占比拖慢材料主体。首尾缺项不发越界读取，未完成的producer buffer不复用。

**TileLang表达与验收。** 使用T.copy、T.Pipelined、T.Parallel表达输入tile/阶段和所有权，保留跨world连续布局；源码层不钉死warp角色/寄存器上限，不用自旋全局屏障。先检查编译产物的实际搬运粒度、同步和资源，再做一次256world原GPU对照及同预算计时；FP32先过一致性，低精度精度门槛单独判定。阶段收益看eligible/issue、指令总量、DRAM及完整local时间联合变化；只升occupancy不算完成。继续到完整substep前，先确认局部收益没有被编码/更新/屏障费用吃掉。半峰值仍受上一节指令与流量预算约束，不由此设计直接承诺。

### Streamline material-stage result — 2026-09-25

Implemented metadata→raw payload→current decode/compute inside one local kernel. FP16 pairs move as raw words; each world retains its own values. Numerical macros, incidence order, contact and local→DAT→apply boundaries are unchanged. TileLang generates actual async payload copies with steady-state `wait<1>`; payload groups include16B copies. It also duplicates payload buffers. No explicit thread/warp mapping, register cap or spin synchronization.

256worlds, native110 geometry/contact with independent material coefficients; five interleaved CUDA-graph samples of8fixed-Q local colors:

|Variant|Median ms|Registers|Shared/block|Resident CTA upper bound|
|---|---:|---:|---:|---:|
|Original FP32|7.625|124|9KiB|4|
|Prior compressed FP32|8.805|142|9KiB|3|
|Prior compressed FP16|9.379|142|9KiB|3|
|Pipeline FP32|9.713|126|29KiB|3|
|Pipeline FP16|9.591|137|21.5KiB|3|

Pipeline versus same-encoding old kernels: proposal, per-color DAT factor and updated position maximum errors all0 in one complete8color local/DAT/apply sweep. FP32 control also matches original. Existing FP16 versus original errors remain1.938µm proposal/4.899µm position/0.003327factor; no precision acceptance or default adoption. Native110 has zero tet damping; positive-damping prepared-record consumption and full dynamics remain unverified. Total diagnostic GPU allocation1.532GB retains oracle buffers. Prior preparation remains unchanged: cold2.056ms prepare plus0.704ms FP16 conversion, not a measured end-to-end pipeline saving.

One bounded application-replay/file-buffer color0 counter collection (7passes, no kernel-state backup) versus previous compressed FP16 capture:

|Counter|Prior|Pipeline|
|---|---:|---:|
|Long scoreboard %|51.13|35.08|
|Barrier %|5.87|10.68|
|Eligible warps/scheduler|0.485|0.517|
|Issue active %|36.17|37.73|
|Issued warp instructions|90.68M|97.49M|
|DRAM bytes|127.99MB|130.60MB|
|Basic FP throughput|1.440TF/s|1.463TF/s|

Pipeline measured9.68%of observed-clock FP32 peak. Stall categories describe warp states, not additive wall time; captures are separate/unlocked and do not establish paired speedup. The overlap reduced long-scoreboard exposure, but added instruction/synchronization work while residency stayed unchanged. Eight-color paired timing shows no gain. This does not establish that all future pipeline designs must fail.

Two generated-code follow-ups were rejected before GPU execution: (1) consume current numeric/coordinate buffers before next copy: shared11.25KiB, but163registers and40B stack; current inputs now live across producer address work; (2) put material IDs in per-channel fragments: TileLang rejects nonzero/versioned fragment index inside `T.Parallel`. The GPU-verified buffered factory was restored. Saved source/TIR/logs in `results/streamline-{buffered,single-buffer,fragment-id}*` keep the evidence reproducible.

WP-S2 remains open: material pipeline has no measured throughput benefit and misses the resource goal. Contact buffer reuse and direct compact-prior preparation are not implemented. Their extension is held at the documented material gate; a full streamline or full-substep speedup is not claimed. Remaining design problem is joint instruction count, synchronization and live-state scheduling, rather than treating earlier loads alone as sufficient. `scripts/check_storage_cached.py --streamline` reproduces the GPU comparison; `scripts/profile_storage_pipeline.sh stream-fp16` collects the bounded counter case; `scripts/analyze_streamline.py` checks source hashes and writes the summary to the existing JSON record.

### Hardware/computation model for the next design — 2026-09-25

Analysis proposal only; no new numerical kernel/GPU run. With F=1.6192GFLOP, I=97.494Missued warp instructions and B=130.596MB for the latest color0 capture, `t >= max(F/P, I/Q_issue, B/BW)` before dependency/synchronization limits. Observed-clock P=15.1099TF/s, ideal issue Q=236.092Gwarp-inst/s, this capture's bandwidth peak255.771GB/s. Current issue/bandwidth floors are0.413/0.511ms. Half-P requires0.214ms,≤50.600Mwarp-inst at full issue (≤40.480M at80%) and≤54.818MB DRAM. Earlier223.8GB/s was a different capture. These are necessary conditions for unchanged useful work, not achievable speed promises; reducing redundant arithmetic must be judged by updates/s, not an inflated FLOP count.

Next design prioritizes eliminating repeated work and live state: (1) extend already existing topology descriptors with pack-relative32-bit offsets/corner metadata when bounds permit; (2) prepare material-only FP32 expressions per independent dictionary/update epoch, with original guards; (3) pack jointly consumed fields to reduce remaining scalar loads/address instructions without silently adding padding traffic; (4) use shared only for actual reuse or a measured net async benefit, keep single-consumer live sets bounded; (5) finish bending edge projections before sqrt/atan2 long-lived calls and contract tet temporaries as soon as their last use permits. Keep original contribution order, numerical laws and color-entry geometry. Metadata preparation does not remove ID→table dependence, material caches invalidate on edits, dynamic Q cannot be cached across colors, and existing16B copies are not new savings.

For the existing TileLang-default128-thread block,≤96registers and≤14KiB user shared permit5CTAs/20warps perSM;≤80registers permits6CTAs/24warps with that shared budget, including Ada's1KiB/block reserve. Lowering determines actual registers/layout; no forced cap or hardware role mapping. Final acceptance remains same-work time, actual instructions/bytes and GPU correctness. Avoid exporting per-incidence messages: this fixture's124760incidences/world ×256 ×9FP32numbers ×write/read is2.300GB logical traffic/sweep even with symmetric H, before inputs. World/vertex parallelism and final per-vertex write preserve fusion without that cost. DAT/apply still separates dependent colors.

References: [Ada resource limits](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html), [CUDA best practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html), [TileLang copy semantics](https://github.com/tile-ai/tilelang/blob/main/docs/programming_guides/instructions.md). Source proposal, not a production contract or a verified performance improvement.

### Direct material consumption — 2026-09-25

Isolated variant; default runtime unchanged. Prepare exact material-only invariants per independent-world dictionary, expand checked topology offsets once, consume material payloads directly without shared staging, shorten geometry temporaries. Same-precision GPU proposals, per-color DAT and positions all match exactly for native110 and a separate positive-tet-damping branch input. The latter is a correctness fixture only, not modified simulation damping.

Five alternating eight-color fixed-Q local medians (256worlds): original8.051ms; compressed FP32/FP16 8.902/9.473ms; direct FP32/FP16 6.866/6.481ms. Direct FP32 reduces time14.7%versus original. Scalar-material direct control6.858ms: vector coefficient loads alone show no timing benefit. These are local-only times, not full sweeps or50-sweep substeps.

|Direct precision|Registers|Shared/barriers/spills|Color0 TF/s|Observed peak|Issued warp instructions|DRAM|Long scoreboard|
|---|---:|---|---:|---:|---:|---:|---:|
|FP32|118|0|1.980|13.11%|67.99M|158.79MB|56.31%|
|FP16|113|0|2.025|13.41%|69.36M|108.03MB|47.89%|

Separate application-replay captures with unlocked clocks/cache; paired timings establish speed. Compared with prior same-encoding FP16, issued instructions fall23.5%and DRAM bytes15.6%. Both variants permit four resident blocks, as does original; coefficient vectorization and occupancy alone do not explain the combined gain. All still miss96/80register and half-peak targets. TileLang defaults to128threads when omitted; earlier “inferred128” wording was inaccurate.

Descriptors5.033MB, build/upload0.667s; independent prepared materials0.303MB, cold GPU preparation0.0256ms. Rebuild on topology/material edits remains caller-explicit. FP16 original-quality failure, automated lifecycle, degenerate branch coverage and full dynamics remain open. Evidence and binary hashes: `results/direct-summary.json`, `direct-check-256.json`, `direct-positive-damping-check-256.json`; reproduction `scripts/analyze_direct.py`. No causal attribution among the combined descriptor/preparation/direct-load/lifetime changes.

### Worlds per block — 2026-09-25

Fixed256worlds, FP32, unchanged32-world storage packs;32×4/16×8/8×16logical world×vertex tiles all own128updates. Default runtime unchanged. All8 GPU proposals/per-color positions/DAT factors match exactly. Five alternating graph samples:

|Worlds/block|Vertices/block|8local median ms|Color0 TF/s|Observed-clock peak|Issued warp inst|Long scoreboard|
|---|---:|---:|---:|---:|---:|---:|
|32|4|7.206|1.579|13.60%|67.99M|51.36%|
|16|8|7.257|1.734|11.48%|69.62M|59.86%|
|8|16|10.206|1.363|11.74%|70.42M|77.66%|

All118registers, no shared/barriers/spills; four resident128-thread blocks. Block counts1752/1760/1760per color. Valid incidence slots123576unchanged; total slots125816/128112/131024, descriptor bytes5.033/5.124/5.241MB. Smaller world tiles split a warp across2/4vertices; generated code has more address streams and potential branch differences, not more resident warps.16worlds shows no paired-time gain;8worlds is41.6%slower. This is not a pure world-count change: same-color grouping/padding changes too. No causal percentage is assigned to each factor.

Counters are separate captures with unlocked clocks (32/8about1.89GHz,16about2.46GHz); absolute TF/s cannot establish a16worlds speedup. Normalize to observed peak and use paired timings. Existing32world arrangement retained. No complete-sweep/50-sweep simulation claim. Source, cubin hashes and counters: `results/world-tiles-summary.json`, `scripts/analyze_world_tiles.py`.

### Total worlds × threads — 2026-09-25

FP32,32worlds per vertex,2/4/8vertices for64/128/256threads. Active total64/128/256worlds selects2/4/8packs from the same256-world allocation; this is not a memory-capacity measurement. Five alternating samples per cell, eight fixed-Q local colors only:

|Active worlds|64threads ms|128threads ms|256threads ms|
|---|---:|---:|---:|
|64|1.666|2.396|2.057|
|128|3.996|4.042|4.399|
|256|7.366|6.874|7.409|

Normalized aggregate world-local-sweeps/s (64/128/256threads):64worlds38.41k/26.71k/31.11k;128worlds32.04k/31.67k/29.10k;256worlds34.76k/37.24k/34.55k. These omit DAT/apply/search/dual/integration timing and cannot be called complete-substep throughput. Sample spreads are substantial (e.g.256world128threads6.35–8.61ms); exploratory medians do not establish a stable universal optimum.

Registers113/118/115, no shared/barriers/spills. Allocated registers round to120/thread, permitting8/4/2blocks respectively, all16resident warps/SM. Thus block resizing does not raise the register-limited warp ceiling. Valid topology incidence slots123576unchanged; padded slots124892/125816/128112and metadata4.996/5.033/5.124MB. Active grid block counts scale with total world count, and vertex grouping changes padding.

All nine cases have exactly matching GPU proposals, per-color positions and DAT factors versus same-precision control (itself matches original). No CPU numerical validation, default adoption or dynamics extension. Successful64world64thread color0 capture:0.303584ms,0.391578GFLOP,1.290TF/s,11.11%observed-clock peak;17.133Missued instructions,51.409MB DRAM,0.468eligible warps/scheduler,58.19%long scoreboard. Earlier256world128thread capture1.579TF/s/13.60%peak is a separate workload/capture, not a paired thread-count comparison.

The64world128thread application replay was stopped after pass2by the4GiB host-memory floor while another compile was active; no partial counters accepted or retry performed. All nine timing/quality cases completed before this, so the missing profile does not invalidate them. Historical pin-count difference remains4,501,053. Evidence/hashes/samples: `results/thread-tiles-summary.json`; reproduction `scripts/analyze_thread_tiles.py`. Baseline thread policy remains unchanged; half-peak target remains open.

### Address arithmetic and grouped topology loads — 2026-09-25

Two isolated instruction-reduction experiments; original direct solver remains the control. No numerical-law/order changes or cross-world value sharing.

|Variant|Registers|Actual color0 issued instructions|Paired eight-local median, control→candidate|
|---|---:|---:|---:|
|Signed pack-relative addresses|101|71.912M (+5.77%)|7.633→7.296ms; overlapping/noisy samples|
|Grouped topology fields|113|66.972M (−1.50%)|6.962→6.510ms (−6.50%;4/5pairs faster)|

Control:118registers,67.990Missued. All128threads, zero shared/barriers/spills, four resident blocks/SM. Both final candidates have exact GPU agreement for proposals and every color’s DAT factors/positions. Times cover eight fixed-Q local calls across256worlds only; no complete-sweep/substep or dynamics claim. Clocks/cache were unlocked; modest timing differences require caution.

Address investigation found automatic wide-index promotion when loaded index bounds are unknown. Explicit pack-base views, validated bounds and separately expanded material macros preserve signed32bit local arithmetic; final pointers remain64bit. Reducing registers did not reduce issued instructions. An unsigned-view diagnostic also matches GPU outputs but expands static address-operation sites327→825; rejected. Neither address variant is adopted. Wide multiply instructions can already be efficient fused address formation: replacing them is not inherently instruction removal.

Topology-only layout changes from `[entry,10,vertex]` to `[entry,vertex,12]`: ten identical int32 fields plus two alignment fields. Generated loads include128/64bit topology transactions; static global-load sites172→153, but other instructions offset much of that reduction. Metadata5.033→6.039MB (+20%), prepared on topology changes; per-world numerical buffers and per-sweep work boundaries unchanged. Extra packing time was not separately measured. No automatic runtime invalidation/integration added.

Grouped-load color0: same1.566313216GFLOP,1.909TF/s,12.64%observed-clock peak,0.525eligible warps/scheduler,54.44%long-scoreboard samples. DRAM173.413MB versus167.979MB in the earlier baseline capture; no bandwidth saving claimed. The baseline binary/input match, but counter captures have different clocks/cache states. The1.5%instruction reduction falls far short of the necessary28%ideal-issue reduction previously derived for half-peak. WP-S2 stays open.

Three bounded GPU controls and two four-pass application-replay captures; no kernel-state backup or CPU numerical validation. Two source-lowering attempts were stopped by the4GiB host reserve, then resumed after memory recovered. Historical pinned-count difference unchanged4,501,053. Candidate remains experimental; no main runtime switch. Evidence/hashes/full samples: `results/instruction-reduction-summary.json`, generated `storage-direct{address,records}-fp32.*`, `scripts/analyze_instruction_reduction.py`.


### Local PC bottleneck attribution — 2026-09-25

Diagnosis only: unchanged grouped-record FP32 binary, native110×256worlds, color0. Reuse existing per-PC instruction counts; one new native sampling capture, three application passes (two sampling aggregate passes). No compile, parameter scan or numerical change.

66.947M executed warp instructions: basic FP46.56%, integer arithmetic including addresses11.39%, control12.33%, global loads/stores6.38%, other23.34%. Basic-FP active lanes99.69%(FLOP-weighted99.80%): large idle-lane loss during arithmetic is not supported. Source-correlated instruction shares: bending55.96%, membrane28.84%, tet5.78%, contact/setup2.96%, inertia/solve/output1.16%, setup0.84%, out-of-line math helpers4.45%. These are instruction shares, not stage timings.

Of24,034samples taken when the scheduler did not issue:69.94%long scoreboard,18.25%fixed-latency wait,5.63%branch resolution,0.79%math-pipe throttle, zero barrier. Reviewed direct load dependencies at the hottest consumers:

|Blocked consumer group|Producer → consumer offsets|Share of not-issued long-scoreboard samples|
|---|---|---:|
|Material ID → coefficient-table address|0x830→0x920;0x24a0→0x24b0;0x41b0→0x41d0|29.16%|
|Prior bending Valid → conversion|0x2840→0x28d0|16.04%|
|Topology descriptor → active-entry gate|0x6b0→0x6f0;0x2390→0x23e0;0x40b0→0x40f0|13.49%|
|Membrane neighbor Q → edge difference|0xa60/0xab0→0xc50|13.22%|

Together71.90%of not-issued long-scoreboard samples. Bending material ID is loaded immediately before its address consumer; there is no independent instruction between them. An IMAD at the blocked PC does not mean integer multiplication is expensive: it is waiting for an input load. Valid is the previous bending-geometry validity flag, not contact validity. Remaining long-scoreboard PCs are retained in the full export, not assigned to these groups. Scoreboard barriers can group outstanding loads; direct register edges identify relevant producers, not unique per-load latency. Long scoreboard does not establish which cache level missed. Sampling percentages are not additive wall-time shares or predicted savings.

Interpretation: exposed serial descriptor/ID/state dependencies leave too little ready work. Existing counters show0.525eligible of3.823active warps/scheduler and34.94%issue.113registers(round120)limit residency to16warps/SM; no claim that increasing occupancy alone solves it. Current instruction mix also caps basic-FP throughput at about36.54%of FMA peak even with ideal issue, before changing arithmetic/instruction work. Neither simple address arithmetic nor bandwidth alone explains the result.

Targeted next proposal: overlap bounded next-incidence descriptor/ID/Valid reads with current arithmetic, preserving per-world values and accumulation order; evaluate disappearance of these exact hot PCs before considering a wider redesign. This is not implemented or assigned a speedup. Half-peak/full-runtime gates stay open. Generated-source/cubin hashes, complete per-PC joins and all counts: `results/records-pc-attribution.json/.csv`; reproduce with `scripts/attribute_records_pc.py`. No default switch.


### Direct cache/DRAM cause — 2026-09-26

Hardware-only diagnostic of verified grouped-record FP32 native110×256worlds,color0; source/cubin/input hashes match the previous control. Six application-replay passes, file buffering, unlocked clock/cache. No solver changes or CPU physics.

|Measured quantity|Result|
|---|---:|
|L1 global-load sector miss rate|35.67%|
|L2 TEX-read sector miss rate|69.61%|
|DRAM read/write|151.538/21.098MB|
|Kernel duration|0.902784ms|
|DRAM throughput|191.226GB/s;74.77%reported peak|
|L1/L2 throughput|20.86%/18.03%|
|Load-issue queue throttle|0.080%warp-state metric|

L2 receives the downstream traffic; these miss rates have different denominators. L1 counts close exactly; L2 hits+misses differ from requests by−0.30%across passes. Individual ID loads are not assigned a cache level or latency by these aggregate counters.

Current color0 topology references68.889MBof FP32 rest fields alone across enabled vertices/worlds; L2 capacity is32MiB. The footprint is not a measured issued-load set. Large input footprint plus observed downstream misses means substantial DRAM traffic; cache capacity/conflict/compulsory effects are not separately isolated. Numerical values remain independent across worlds.

At nominal256.032GB/s, the measured172.636MBtraffic alone requires at least0.674ms versus0.903msmeasured. With identical bytes, perfect scheduling therefore permits at most about1.34×speedup from this measurement, not an order of magnitude. This is a throughput lower bound, not a serialized load-time measurement or predicted optimized time. Changing scheduling may change traffic and thus the bound. The prior blanket exclusion of bandwidth does not apply to this FP32 direct control; reducing actual DRAM bytes is required for a large gain alongside latency/instruction work. No claim about all-FP16, full sweeps or dynamic runtime.

Reproduce with `scripts/profile_records_cache.sh` and `scripts/analyze_records_cache.py`; raw report/counters and hashes in `results/direct-records-cache-*`. Host-memory safeguards unchanged; historical pinned-page difference4,501,053unchanged.


### Cache reuse and FP16 estimate — 2026-09-26

仅地址核算及复用已有GPU报告，无CPU物理、新GPU测试或内核修改。口径：native110、256个独立world、当前direct字段；下表是color0源码所引用的地址容量，并非实测DRAM归因。

| 字段 | FP32唯一地址载荷 | 同色逻辑重复载荷 | FP16唯一载荷 |
|---|---:|---:|---:|
| Rest geometry |68.889MB|5.751MB|34.444MB|
| 实际开启阻尼的prior |27.555MB|2.868MB|13.777MB|
| 邻居Q |12.568MB|156.362MB|保持FP32|

膜/tet单元在本色均只由一个启用顶点消费；同色rest/prior重复来自弯曲。弯曲12274次消费对应9466单元；1742对跨block重复的block索引间距中位数9、最大187。这不是实际GPU执行/复用距离。Q的巨大逻辑重复不能直接算成显存浪费，缓存已经吸收其中一部分。

Rest/prior跨8色的唯一载荷之和613.769MB，整轮地址并集185.377MB，差428.392MB是跨色重复引用机会，不是已证明可省的DRAM。每色先遍历全部256world，使不同world的独立数据参与竞争；color0所需96.443MB超过32MiB L2，FP16后48.222MB仍超过。按32world计算，全部颜色的rest/prior分配容量27.083→13.541MB；这提示有界world组跨色复用的空间，但需计入Q、接触、输出及拓扑。旧pack-major已有64vs8dispatch探测，样本重叠，不能当新发现或已有加速。

**FP16估算。** 全部rest/prior浮点存储216.662→108.331MB；不含继续保留FP32的材料表、Q/接触/体积/累加与输出，以及整数索引。若color0每个唯一rest/prior字段各从DRAM读一次，压缩可省48.222MB：当前读151.538→103.316MB，总流量172.636→124.414MB，约少27.9%。这是条件模型，不是当前grouped-record FP16实测。对应名义带宽下限0.674→0.486ms/单色，仅是流量下限。

已有同输入的旧ungrouped-direct实测：FP32→FP16读148.830→100.560MB（−32.4%），总158.790→108.028MB（−32.0%）；读取减少48.270MB与上述字段模型接近，但不足以逐字段归因。八色local五次配对计时中位数6.866→6.481ms（−5.6%，仅3/5对更快、样本重叠）；issued指令+2.01%，不能把三成流量改善写成三成加速。FP16一轮位置误差4.899µm、DATfactor误差0.003327仍未通过原门槛。

复现：`scripts/analyze_direct_reuse.py`；结果`results/direct-reuse-fp16-analysis.json`。原报告二进制/源码及输入哈希核对、incidence与当前plan逐项核对、Ruff通过。尚不能将聚合miss精确拆成各字段的首次读取/容量/冲突miss；吞吐、精度、完整运行接入均保持open。


### Ideal-cache throughput ceiling — 2026-09-26

按用户假设做乐观上限：L2/shared供数、依赖、同步均不额外限速，不沿用当前172.6MB流量作为优化后的约束。24SM、已观测2.458879GHz，FP32FMA峰值15.107TF/s，理想调度容量236.052Gwarp-instructions/s。

用color0分阶段PC计数，分别按全8色的膜/弯曲/tet incidence比例5.783/5.758/8.180外推；setup×8，惯性/接触暂按active顶点比例7.506，数学helper按材料指令加权。估算每world每轮local36.493MFLOP、1.570Mwarp-instructions；不是全8色或动态50轮的实测计数，接触和材料分支会改变成本。

|乐观条件|基本FP32吞吐|50轮local折算的合计world-substeps/s|
|---|---:|---:|
|纯FMA硬件上限，忽略所有其它指令|15.1TF/s|约8300|
|达到纯FMA峰值一半|7.55TF/s|约4100|
|保留当前估算指令构成、每个scheduler每cycle均发出指令|5.49TF/s|约3000|

完整子步还需DAT/apply/dual/检测/prior/积分，实际L2/shared带宽、复用及单world关键路径也未定量完成；上表是local-only乐观上限，不是完整仿真预测或单world延迟。改变指令量需重算，不把36%混合指令上限当作算法不可突破的极限。全部数值随持续时钟缩放。证据`results/ideal-cache-throughput-estimate.json`，本次无GPU运行或CPU物理验证。


### Capacity and hit-efficiency correction — 2026-09-26

上一节8300/3000是计算roof，尚未证明L2/shared能支撑。以完整核心状态/接触数组加当前启用incidence引用的rest/prior做容量估算：共享拓扑6.109MB，每world1.881MBFP32；仅rest/prior用FP16后1.519MB/world。

|world组|FP32核心工作集|FP16 rest/prior工作集|
|---|---:|---:|
|8|21.159MB|18.262MB|
|16|36.208MB|30.415MB|
|32|66.306MB|54.720MB|

L2为32MiB=33.554MB。这里只是字段载荷包络：部分数组按全量计，未含全部其它阶段workspace、sector浪费、替换/冲突及桌面争用；容量不是命中率。8world具备较多容量余量；16FP32不能预设常驻，16FP16余量也小。Shared按SM/block分配，不能当成额外统一L2；当前direct没有shared，未来复用会改变请求量和资源成本。

用当前color0L2请求/FLOP比例外推，q≈246.543MB/world/50轮local；不是全子步实测。令h为L1过滤后L2读请求的命中率，w为每substep最终DRAM写回，则R≤min(Rissue,BW2read/q,BWdram/((1−h)q+w))。乐观假定dirty核心状态只最终写回一次，w≈0.2745MB。

|local-only吞吐目标|所需有效L2读带宽至少|所需L2读命中率至少|
|---|---:|---:|
|约3000world-substeps/s|0.74TB/s|66%|
|约8300world-substeps/s|2.04TB/s|88%|

L2读带宽必须是扣除其它读写争用后的有效供数能力；并未测得。8300还要求突破当前指令roof。若L1/shared复用让q减半（纯敏感性假设），两行带宽分别0.37/1.02TB/s，命中率分别31%/75%；不能把该减半当已有优化。固定q时，h=30/50/70/90%的DRAM+指令条件上限约1480/2070/3000/3000；还须受L2带宽、DAT等其它阶段和关键路径约束。

复现`scripts/analyze_cache_capacity_roof.py`，结果`results/cache-capacity-roof.json`；Ruff通过，无新GPU/CPU物理执行。不能用聚合L2throughput百分比和read字节反推未测得的L2峰值。当前完整吞吐仍无可兑现的单一预测值。


### Vertex-count model scope — 2026-09-26

用户要求以顶点数作为规模变量；前述8/16world容量结论及3000/8300吞吐均限于native110估算，不作为通用设计参数。新分析口径是固定每顶点工作类别/预算后，用N预测规模：每次顶点更新的f FLOP、i指令、q2 L2请求字节、qD实际DRAM字节，以及每常驻顶点b字节（包括关联单元、接触及邻域数据）。这些常数必须独立定义/验证，不能直接拿本场景总量除顶点数充当通用参数。

顶点更新吞吐V≤min(P/f,Qissue/i,BW2/q2,BWD/qD)；50轮local的合计world-substeps/s≤V/(50N)。L2常驻顶点预算K≤floor((eta*C2−Mfixed)/b)，前提是边界/邻域数据已纳入预算；容量利用率eta不是命中率。world批量由N和K派生，block形状单独选择。拓扑相同可省元数据，但不假定跨world数值共享。

任意邻接度、材料和接触数量下，N不能唯一决定工作量和命中率；固定工作预算是适用范围，不能通过截断物理贡献强行满足。L2命中还取决于访问顺序/复用距离。完整子步的其它阶段及颜色依赖另计，不能把local线性式直接称完整仿真预测。此处仅模型方向，预算系数、通用数值曲线和实现均未完成。


### Eight-world direct cache test — 2026-09-26

实际8active worlds，复用已验证direct-w8 FP32：16vertex×8world/block，128threads，grid55×1，118registers，0shared/spill。底层仍是32world存储stride。GPU对照8色D全部完全一致，包括未启用world的零D；不做CPU物理。张量分配166.790MB含oracle/prepare，并非活跃缓存容量。

|指标|结果|
|---|---:|
|普通graph计时：8world、50轮八色local中位数|40.593ms|
|每轮local / 合计50轮local子步等效吞吐|0.8119ms /197.1world-substeps/s|
|连续50轮range计数：L2读命中 /未命中|65.45% /34.74%|
|每轮DRAM读 /写|20.951MB /0.890MB|
|range DRAM带宽 /峰值占比|31.68GB/s /13.32%|
|issue-active /eligible warp每scheduler|17.36% /0.202|
|基本FP32吞吐 /观测时钟峰值占比|0.406TF/s /3.07%|

**没有验证出“8world基本不访问显存”。** 前述有效字节模型漏掉32world stride：8个FP32值使用128B行中的32B。Rest/prior的源码引用行包络23.172MB，加Q/D/factors/拓扑即34.368MB，尚未计接触等，已经超过32MiB。缓存行按128B、sector按32B，依据[NVIDIA定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#quantities)。这是布局容量推算，不能逐项归因所有miss；部分字段可能受编译/材料分支过滤。紧凑8world布局尚未测试，不能混同本次32world stride。

算量外推较接近：完整8色实测35.007MFLOP/world/sweep，先前估计36.493高4.24%；满速执行假设没有成立。55blocks不足以同时提供24SM×4resident blocks，计数也显示低eligible/issue；不能据此量化单一原因占时。完整DAT/检测/dual/积分未计入。

先做一次未profile GPU检查及五个50轮计时样本；首次7pass分色capture出现超出本轮store的DRAM写回，cache/timing弃用，仅保留kernel归属FP/instruction计数。随后5pass application-range capture测连续400节点，避免逐节点采样间隙；不保存/恢复设备状态。范围issued与逐节点sum×50差<0.0001%，L2计数闭合差0.187%。桌面共享GPU、时钟未锁，range34.472ms不替代普通计时中位数。支持机制见[NVIDIA application-range文档](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#application-range-replay)。

复现`probe_direct8_cached.py`、`profile_direct8_cache.sh graph`、`analyze_direct8_cache.py`；结果`results/direct8-cache-analysis.json`及原始report。Ruff/脚本语法通过，无JIT/CPU物理/默认切换。


### Dense8 storage — 2026-09-26

按用户要求将direct及配套准备/编码/DAT/apply实际改为8world存储间距。FP32每字段行距128→32B，Q顶点间距384→96B；每world独立数值，逻辑16vertex×8world/block不变，无每轮重排。参数`storage_pack=8`，独立构建`build_storage.sh directw8 fp32 8 8`，已有调用默认32。

|指标|旧32间距、8活跃world|实际8间距|
|---|---:|---:|
|per-world缓冲分配（不等于L2工作集）|153.026MB|38.257MB|
|每线程寄存器 / spill|118 / 0|103 / 0|
|普通配对计时：每轮八色local|0.7000ms|0.4334ms|
|L1全局读命中率|40.46%|52.23%|
|L2读命中率|65.45%|99.17%|
|每轮L2读请求|54.540MB|43.693MB|
|每轮DRAM读 / 写|20.951 / 0.890MB|1.780 / 0.0695MB|
|issue-active / long-scoreboard|17.36% / 64.90%|26.88% / 43.03%|

五次交替计时全部改善，中位数快1.615倍、耗时减少38.08%。GPU逐色对比proposal、DATfactor、位置，8色全部最大绝对差0。物理表达式和贡献数未改；range指令数仅减少0.054%。资源限制驻留仍4blocks/SM，grid仍55blocks，不能归因于更高驻留率。

计时为固定Q、50轮local图；每个variant先独立预热。缓存用独立连续400节点range采集对照上次stride32报告，时钟2.151→1.790GHz，桌面争用未锁定，不能把计数采样百分比当墙钟时间分解。L2hit/miss闭合误差+0.187→−0.0073%；DRAM还含其它客户端/写回，不应与L2读miss直接等同。此次支持紧凑8world布局下较高L2复用，但没有证明动态全流程同样驻留。

50轮local等效合计228.6→369.1world-substeps/s，**不是完整物理子步吞吐**。完整运行默认未切换；dual8仅参数化、未GPU验证。吞吐目标仍未达到。复现`probe_direct8_storage.py`、`profile_direct8_storage.sh pack8`、`analyze_direct8_storage.py`，证据`results/direct8-storage-analysis.json`。只做一次GPU对照/配对计时及一次5passrange，无CPU物理或额外扫描。


### Read-latency accounting — 2026-09-26

已有dense8range计数：1.790GHz，activewarp/scheduler=1.8734，issued/activecycle=0.2688。两者比值约6.97warp-cycles/指令；乘43.03%longscoreboard得到约3.00cycles=1.68ns/指令的摊销等待。**不是单次L2读取延迟**，也不是可从总耗时直接扣除的部分；计数平均权重/多pass差异使其为近似量。单次读取起止及在途请求积分未测，原始L2延迟仍未知。

当前register资源上限4warp/scheduler，实测1.87；Ada硬件上限12。若保持当前单warp推进间隔，均衡交错执行约需7warp才能平均每cycle执行一条指令。4不足、1.87更不足；这个条件模型不能预测加并发后的cache/拥塞或承诺速度。

另有独立指令成本：以实测dense8issued计数和本机96scheduler×1inst/cycle，理想issue-only下限0.0752ms/local-sweep，实际profile0.4821ms。沿用旧版相同工作FP计数，理想issue也仅约33.9%纯FP32峰值，因此**只消除等待仍不能承诺半峰值**。当前约5.28%由实际range指令容量利用15.59%乘上述等效33.9%解释；这不是访存/指令开销的因果时间拆分。

未证明已经达到硬件吞吐上限；也没有从99%L2hit推出某个未经测量的ns/load。分析只复用现有report，见`results/direct8-latency-analysis.json`，脚本`analyze_direct8_latency.py`。硬件依据[NVIDIA Ada guide](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html)，等待口径依据[Nsight guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)。


### Independent work before hot reads — 2026-09-26

对当前dense8原二进制做一次8色nativePC采样（3applicationpasses，无kernel改写），并逐条检查SASS。以下“间隔”是生产load到消费指令之间的静态指令数，不是周期；其中其它读取本身也可能等待。

|实际依赖|消费PC|间隔指令|其中基本FP|无指令执行时的long-scoreboard样本占比|
|---|---|---:|---:|---:|
|弯曲单元ID→有效性判断|0x22b0|0|0|9.31%|
|弯曲descriptor→材料ID地址|0x2350|7（全为其它LDG）|0|9.46%|
|弯曲材料ID→材料表地址|0x23a0|0|0|5.76%|
|弯曲系数→阻尼分支|0x2400|2|0|1.47%|
|膜几何→变形计算|0xc40|10|6 FADD|3.91%|
|弯曲邻点Q→边向量|0x28f0|13|0|9.02%|

前四项合计26.00%（该采样总体104,765），不是26%墙钟耗时。机器码确认多个关键依赖前几乎没有算术可覆盖读取；膜几何也确实有6条FADD重叠机会，不能说所有读取都完全串行。

但当前项后面的计算并不只有几条：膜/弯曲主代码段分别有240/179条基本FP静态指令，期间无LDG；包含分支的静态计数不等于实际每项执行量。两个累加尾段各12条连续FP指令，期间也无load，之后才推进step、读取下一项descriptor。TileLang源码187..310的`T.serial`循环与此一致：**当前项取数→当前项材料计算→下一项取数，没有跨项预取。** 现有较长算术段没有覆盖下一项的读取延迟。

因此“等待前独立计算太少”已得到具体证据；“所有计算4周期做完”“算法没有算量可隐藏延迟”不成立。能否通过跨项重叠获益还受寄存器/资源与既有失败结果约束，本次没有实现或宣称速度提升。原始ns/load仍未测。逐色profile间隙会影响缓存，样本占比不用于替代上次连续range的43%或L2命中率。

复现`profile_direct8_pc.sh`、`analyze_direct8_pc.py`；SASS用安装的`nvdisasm -g results/storage-pack8-directw8-fp32.cubin`生成。结果`results/direct8-pc-analysis.json`。无CPU物理、参数扫描、CUDA源码编辑或默认切换。


### Small matrix versus input lifetimes — 2026-09-26

最终累加器只有3维力+完整3×3Hessian=12FP32=48B。每关联单元仍需输入：启用阻尼时膜项约76B、弯曲56B+1valid字节、四面体120B数值字段，另计拓扑/ID等。这里只数源码启用字段（中心位置已保留），不是显存流量或同时存活量。

对当前cubin做`nvdisasm -lrm count`：103GPR分配，静态活跃峰值94出现在四面体坐标装载0x4640；此时几何/历史量已加载，邻点坐标和地址临时量集中存活。弯曲计算入口60、累加尾部37。寄存器包含整数地址、控制、输入和派生量，不能等同矩阵元素；静态分析不是动态占用率，也不能将103−94直接当可删空间。

当前已经逐关联单元累加，未保存全部邻居的矩阵。问题位于**单项输入集中读取后才消费**，以及当前项计算时未启动下一项读取。`acc/next/ff`源码声明不能直接相加：机器码尾部更新同一组R19..R30累加器。可研究先消费并释放坐标/几何，推迟历史/阻尼量，再评估极小的下一项索引预取；不能直接额外双缓冲整个输入包。本次仅查证，没有实现或宣称收益。

证据`results/direct8-live-analysis.json`及`direct8-storage-live.txt`；脚本`analyze_direct8_live.py`。无新GPU执行、CPU物理或数值改变。


### Contact Gram precomputation scope — 2026-09-26

用户明确指接触Jacobian的Gram。固定接触权重时，向量间隙的Jacobian为A=[w_i I]；转到正交接触系Q后J=QᵀA，因此JᵀJ=AᵀA，其块为w_iw_j I。只保留法向时则是w_iw_j nnᵀ，世界坐标块随法向旋转；不能把JJᵀ的标量不变性当成JᵀJ不变。

当前`tile_math.contact`的正局部块可代数化简为a w_i²{t kn I+[(1−t)kn+b kd/dt]nnᵀ}：a为原dot(fc,n)>0分支，t为mu>0，b为ns<0。有摩擦的激活接触，其基础刚度kn nnᵀ+kn(I−nnᵀ)=kn I；法向阻尼另保留秩一项。这是当前solver块的结构，不是声称真实Coulomb切线总是各向同性。

可按接触/子步epoch缓存w_i²、旧位置加权和与slipoffset的组合；当前kn、dual、激活/阻尼分支仍更新。存标量和方向即可，不必缓存一般3×3或全局Gram。几何权重/法向刷新、接触身份替换和物理prior更新分别使相关缓存失效。代数消去可能改变FP舍入，需后续GPU分支/更新验证；本次仅数学检查，未改代码。它不直接解决此前四面体输入的94GPR峰值。
