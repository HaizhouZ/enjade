# Solver execution cost model

This is a performance model, not a modification of the physical objective, iteration budget, contact law, or numerical acceptance rules. It is a hypothesis to calibrate against measurements. No speedup is certified by the model alone.

## Work and dependencies

Let W be the number of independent worlds, N the number of free soft vertices, B the number of rigid bodies, J the number of joints, M_k the ordered vertex–element incidences of material kind k, C the actual contact rows consumed by the action, D the actual DAT candidate pairs, and d_v/d_b the distributions of per-vertex/per-body contact incidences. Reserved capacities are different variables and must never substitute for C or D.

For a physical step with O outer iterations and A local actions per outer (one RF action plus A−1 ordinary PCG actions), partition each outer into refresh/assembly, local solve, dual update and geometric acceptance. At fixed operator and contacts, RF and ordinary action have the same matrix action work; RF additionally projects against its retained direction. Prediction and final commit occur outside the outer loop.

Represent producers, consumers and global synchronization boundaries as a directed acyclic graph G. Elapsed time is the length of its scheduled critical path; the sum of kernel durations is valid only for non-overlapping execution. Concurrent world work shares resources, so per-world durations cannot simply be divided by W.

## One kernel is a sequence of resource phases

The material, contact, reduction and publication phases of a fused kernel can use different subsets of its threads. A single occupancy percentage cannot describe that kernel. For phase p, define:

- I_p: issued warp instructions, including address arithmetic and predicated instructions;
- U_p: useful scalar operations, distinguished from issued instructions;
- eta_p: average useful lanes per issued instruction divided by 32;
- Q_{p,l}: transferred bytes/sectors at cache/memory level l, after transactions, reuse and amplification;
- R_p, S_p: register and shared-memory resource demand;
- B_p: barrier waiting, including waiting for sibling warps executing another phase;
- E_p: exposed dependency latency not hidden by eligible warps.

A fitted phase estimate is

$$t_p \simeq \max\left(I_p/P_{issue},\; Q_{p,L1}/BW_{L1},\;Q_{p,L2}/BW_{L2},\;Q_{p,DRAM}/BW_{DRAM},\; U_{p,SFU}/P_{SFU}\right)+E_p+B_p.$$

Effective issue and transfer rates depend on occupancy, eligible warps, grid tail and instruction mix. They must be calibrated at the relevant clocks/resource configuration. This expression is a model, not an assertion that all terms overlap completely. Barrier sampling percentages must not be added directly to wall time or interpreted as achievable speedup.

For a sequential-phase kernel,

$$\hat t_K=L_K+\sum_p\hat t_p+T_{tail},$$

where L_K is its measured scheduling cost. A launch count times one universal latency is not sufficient: CUDA Graph gaps, memory serialization and device scheduling also depend on preceding work.

Requested source bytes, cache sectors and DRAM bytes are distinct. In particular, a gather can have high cache hit rate but still pay address-generation and dependency latency. Conversely, a low DRAM throughput does not establish a DRAM bandwidth bottleneck.

## Contact evaluation and reuse

For a row with support size s_c, direct gathering repeats its relative-direction and K action at each consuming soft/body owner. Per-row staging evaluates it once, writes three action components and makes consumers gather the result. Compare:

$$\hat T_{direct}=\sum_c r_c\hat t_{eval,c}+\hat T_{gather,direct},$$
$$\hat T_{staged}=L_{stage}+\sum_c\hat t_{eval,c}+12WC/BW_{write}+\hat T_{gather,staged}+T_{dependency}.$$

Here r_c is the actual multiplicity of computations, not simply the four geometric corners: corners belonging to one rigid body merge into one generalized response, and the CSR representation may include inactive historical rows. Count the same row population on both sides. All retained zero-response curvature required by the solver remains present.

## Fusion and lifetime

Fuse two stages only when their dependency and synchronization requirements are satisfiable and

$$\Delta T=\Delta L+\Delta T_{global\ intermediate}-\Delta T_{resource\ pressure}-\Delta T_{barrier/tail}>0.$$

Independent producers may occupy disjoint block ranges in one launch. Producer–consumer stages requiring a global barrier cannot be fused by placing an ordinary block barrier between them. Data may remain in registers/shared memory only for the lifetime covered by that synchronization scope. Topology and geometry reuse do not justify caching a material Hessian where the component contract prohibits it.

## Layout choice

A candidate layout specifies independent material workers, contact workers, centers per warp/block, world lanes, tile extent, shared patch contents, reduction tree and producer/consumer publication points. Select a layout by predicted *complete local/outer cost*, including packing, metadata refresh and reduction effects, not one kernel in isolation. A scene name or vertex-count cutoff is not a cost model.

Use held-out scales and contact states to validate prediction error and selection ranking. Model uncertainty must be reported. A fitted choice that regresses the held-out complete solve is not promoted merely because its own calibration case improved.
