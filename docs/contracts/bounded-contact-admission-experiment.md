# Width-limited batch admission in frozen spatial DAT

Experimental GPU entry for the two-direction shared simplex. Production adoption requires a separate decision. The packed LP has finite nonnegative coordinate caps and objective coefficients, fourteen coefficients per spatial contact row and original row identities. Rebuild the private caps from the input on every graph replay. Pay for all admission work inside the measured solve.

For the maximization problem with rows Ax ≤ b and box 0 ≤ x ≤ U, a positive entry a_ij gives

    x_j ≤ (b_i + sum over a_ik < 0 of |a_ik| U_k) / a_ij.

The other positive terms are nonnegative. A synchronous sweep from the input box can therefore reduce multiple caps without removing any feasible solution. The implementation rounds caps outward. Every original row remains in the solver.

On inputs reaching the existing large-row path, join the positive columns of violated rows at the tightened corner. A wide connected support can conservatively decline batch admission early. Otherwise run the native movable-column closure, row compaction and component construction. Read component widths from the actual tables that will drive the next pivot. Accept the complete batch if the native preparation succeeded and its largest component fits the 256-variable wide basis. Solve directly from those tables. When declined, pass the tightened caps to the ordinary working-set solver. The limit bounds the newly admitted full batch only. It imposes no restriction on components required by the ordinary solver.

For a small input fitting the one-block workspace, a row with a single positive coefficient and at most one negative coefficient implies an affine upper bound x_j ≤ g x_p + d with g ≥ 0. Select one such bound per coordinate and compose by pointer doubling. Every composition gives another necessary bound even when some other rows were omitted from that composition. Verify the resulting corner against the original box and *every* original row with the existing feasibility tolerance. If that check passes, a nonnegative objective is maximized at this componentwise upper bound to the feasibility precision of the native solver. Otherwise continue with the ordinary solver. General signed rows and long connected components can require the ordinary path.

The one-block workspace supports at most 1024 rows and 4096 coordinates. The complete-batch screen is enabled from 4096 rows, the threshold of the existing large-row replay. Size thresholds constrain resource use. The decision additionally depends on current device rows, bounds and exact prepared widths. The input carries no frame or scene identifier.

## Build and replay

From the repository root, set SIMPLEX to the directory containing the native two-direction franka_shared_simplex.cu and maximal_scalar/spatial_components.cuh. The tested snapshot is build/checks/1012-hot-t3uzjih9/lookup. Its two SHA-256 digests are 8aab02f92f97bb59a133a8f2ba4a0a73974c2fa7afb5dc797d2e102ad755d59d and ce4b0c339c0dd2b7b6e85f945295f2c82f9b18d229b0e3f28888862a6d0025ed.

```sh
cmake -S tests/contact/maximal_scalar/bounded_admission -B build/bounded-admission \
    -DSIMPLEX_SOURCE_DIR="$SIMPLEX" -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build/bounded-admission -j1
```

Load the shared object for both the full and restricted native solvers. Use capture_bounded_admission in tests/contact/maximal_scalar/bounded_admission.py with the production-shaped input buffer, private packed buffer, normal basis initialization and working-set closure. Read the output and ordinary solver status after replay. Diagnostics include the admission decision, exact prepared width when computed, kept rows, bound composition count and the early width estimate. Timing uses CUDA events around graph replay. The HiGHS audit solves the original frozen matrix and checks a dual objective bound separately from timed replays.

## Feasible intermediate DAT steps

Isolated alternative for predictions and intermediate outers whose contract only requires a feasible accepted step. Start from feasible x on the frozen rows and let d be the remaining displacement toward the original trial. For a row with slack s and signed contributions h_j = a_j d_j, limit each positive contributor's scale to min(1,s / sum max(0,h_j)). Take the minimum of that bound over its incident rows. The resulting increase in the row's left side cannot exceed s, even if every negative contribution independently vanishes. An owner-wide direction can instead use the signed sum for that owner before applying the same proof. An optional common advance takes the minimum feasible ratio along the complete trial direction, followed by an independent residual advance. Each segment has feasible endpoints within the same affine constraints, hence is feasible throughout in exact arithmetic. The GPU publishes FP32 and checks every input row and box; only successful status constitutes acceptance. Requires a feasible initial anchor; geometric CCD and completeness of detection are outside this guarantee.

### Parallel dual exchange

The wide-component path retains a feasible pivot choice while considering additional improving directions. In the same traversal used for axis ratio tests, warps record the nonzero row support of each projected direction. A new direction whose support is disjoint from the retained supports leaves all prior ratio bounds intact. Its individual ratio step can be added, and the combined pivot matrix is block diagonal. This is a sufficient test and can decline a feasible combination.

When the leading directions couple, evaluate the native pair selector once and retain its chosen faces. An independent axis can extend a singleton or the coupled pair. Apply the accepted batch to one pre-exchange dictionary. On rejection use the retained choice. The optional spatial trace packs rank-two counts in the low 32 bits of slot 9 and rank-three counts in the high bits.
