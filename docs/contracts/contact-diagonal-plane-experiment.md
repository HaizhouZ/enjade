# Delassus diagonal: mesh and plane scope

User authorized tracing the historically quiet diagonal-scale path on2026-11-03.
Read archived sources/data only; do not execute archived launchers or restore AOT.
Historical native_stiffness.py includes plane rows when subtracting contact from
bulk and replaces normal coefficients for both mesh and plane rows. The later
local-normal-recovery experiment leaves planes in bulk and scales mesh only.
These are distinct algorithms, in addition to their flat/curved geometry change.

Use native FP32,10ms,5outer*PCG10,RFon,LSoff,DAT2,one substep,6D and current
build/native AOT. Fixed fixtures: existing curved-split and a flat model read from
the archive, with initial positions compared exactly to the old quiet trajectory.
Do not claim that old missing provenance is reconstructed by that comparison.
No area, point substitution, FBA, row deletion, extra linear solve or new penalty.

Sequential controls per fixture:
1. Native baseline.
2. Disabled adapter: extra native assemblies only; restored matrix,RHS,inverse
   and complete trajectory must match native bitwise before enabled arms.
3. Mesh-only normal scale100/(jn diag(B_with_planes)^-1 jnT).
4. Mesh-only normal scale using B_without_planes. Only bulk definition changes.
5. Same mesh scale and bulk, additionally scale plane normal response and its
   frozen force recovery. Tangential penalty remains native. Only plane response
   policy changes from4to5. This tests the historical coefficient scope, not the
   historical host BSR publisher or old AOT.

Bulk is extracted by temporarily zeroing mesh tangents, optionally disabling
plane active flags only during diagnostic assembly, then restoring all bytes.
Clear incidence counters and rebuild rigid partials for every extra assembly.
No detection, geometry, history refresh or solve occurs during extraction.
Plane coverage/DAT and native penalty-growth bookkeeping remain unchanged.

For changed response reuse native conditional depth, projected normal/Coulomb
force and episode law with anisotropic k_normal, native k_tangent. Mesh response
is republished before native assembly. For plane response, suppress native plane
contributions only during rigid partial construction, then add FP32 per-vertex
J^T f and J^T H J to those same partials; native reduction/BSR/preconditioner and
the single native PCG follow. Require no active soft-plane rows for this bounded
experiment; fail if that condition changes, never silently skip their response.
After PCG, override only plane recovered force using the same frozen f,H,J and
Coulomb projection. Native mesh recovery, episode and penalty bookkeeping remain.

Save each run in a new output directory, actual initial states/settings/AOT,
mesh/plane coefficient ranges, floor load, trial-anchor mismatch and trajectories.
Snapshot assertions check unchanged geometry/history and diagonal symmetry.
FP64 may compute offline statistics only; all response/assembly arithmetic FP32.
Neither historical nor new low-motion metrics alone establish complete sandwich
or Franka acceptance; do not run Franka here.

Read-only `--verify-run` reconstructs the before/after generalized force and
matrix differences independently in FP64 from saved supports. It also compares
the actual block inverse against the saved matrix and compares reassembled bulk
diagonal with historical contact-subtraction arithmetic. No reference inverse
or other offline quantity may be written into a simulation. Verify recorded
output hashes first and save results in a separate new directory.

## Coupled overlap candidate (isolated, not adopted)

With `--overlap`, run native, disabled neutral, all_true_bulk, then all_overlap.
The last pair changes only the normal coefficient. Let Jn contain every admitted
mesh and plane normal row and W=Jn diag(B)^-1 Jn^T using the same true bulk.
Use k_i=100/sum_j(abs(W_ij)), with the same historical constant100. All rows,
friction, force recovery, history transfer, penalty growth and native solver
remain. Zero-compliance rows retain their stored k as in the diagonal control.
No dense inverse, additional linear solve or regularization is introduced.
FP32 host Gram computation is a bounded experiment, not a production cost claim.

For positive row sums, K W is similar to sqrt(K) W sqrt(K). Its absolute row
sums are100, so the normal bulk-normalized spectrum is bounded by100. Duplicating
all identical rows divides each coefficient by their count and preserves their
summed zero-history response. This does not prove invariance for general mesh
refinement or duplicated historical multipliers. Native row-history transfer is
deliberately unchanged to isolate the coefficient hypothesis; it remains an
unresolved second mechanism. Tangential curvature is not covered by this bound.
