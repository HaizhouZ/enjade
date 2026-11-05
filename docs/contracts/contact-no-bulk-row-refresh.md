# No-bulk primal PCG contact-row refresh diagnostic

User asks to investigate whether contact discretization explains different
stability (2026-11-04). Experimental only; no production adoption.
Use the reproduced target-initial no-bulk branch, dt=.01,5outer,PCG10+RF,
complete Vertex detection/DAT, same material, history and FB/radial coefficient
law, local diagonal scale, and FP32 block inverse. Run retained control and two
live-row repeats; no bulk solve or final primal recovery.

The sole intervention replaces step-retained solve rows by the currently
published row keys and rebuilds support, normal, generalized Jacobian, gap
reference and tangent frame at each outer. Existing internal multipliers/omega
continue; normal multiplier stays scalar and tangent multiplier is transported
through its old/new frame. New rows start zero, as in the retained control.
Native contact history remains unchanged. This tests a row-update policy as a
whole, not any one normal/support/retirement component in isolation.
Record actual frame initial vs target, row births/deaths, support/normal changes,
complete trajectories and counts. Compare the control against the fresh quiet
retained runs. A changed trajectory is not itself proof of worse stability;
measure impact and late motion separately and check geometry. No altered budget,
force clipping, material, preconditioner, target or initial-guess option.

## Physical-history diagnostic

The optional `--native-history` experiment keeps live rows in every arm. Its
control carries the preceding FB internal multipliers, exactly as the live-row
experiment above. Two intervention repeats instead initialize every row at each
outer from the native history's physical force, transformed into its current
contact frame and divided by dt squared. This reproduces the historical
`fb-native-lifecycle` history mode. Omega starts at one and is recomputed by the
unchanged FB law. No history buffer is modified by this initialization.

This changes the nonlinear iterate: FB's stored internal multiplier is not in
general equal to physical force / dt squared because physical force includes
omega. It therefore tests the multiplier initialization policy, not an equivalent
representation change. Keep all other settings and target initial fixed; record
the multiplier difference in physical-force units and how many rows are seeded.
No extra solve, native lifecycle change, coefficient change or production adoption.

The follow-up `--history-births` isolates when physical history is used. All rows
are live. The control imports native physical force every outer as above. Two
birth-only repeats import it only when a key has no preceding internal row;
surviving rows retain and transport internal multipliers as in the live control.
Thus cross-frame/new-key initialization is retained while only per-outer
reinitialization of surviving keys is removed. Record birth/survivor counts.

## Physical-force projection diagnostic

`--physical-clip` keeps verified target initialization and live geometry with
carried internal multipliers. Compare an unchanged FB control with two runs
that project the returned PHYSICAL force to nonnegative normal force and the
Coulomb disk. Re-encode internal lambda as physical_force/(dt²*omega) wherever
omega is nonzero; zero-weight channels stay zero. This is the archived physical
projection policy, applied after the single PCG with no new displacement solve.
Record before/after negative normal and friction excess at every outer, along
with projection magnitude. Recompute the reported local residual after clipping;
projection is not claimed to preserve the original linear equilibrium exactly.
Do not call unprojected low vibration physically valid without this audit.

## Normal min-map reproduction

`--minmap` compares physically projected FB control against two min-map repeats.
All use live geometry and carried internal multipliers, verified target initial,
physical-force Coulomb projection/re-encoding, the same radial tangent law,
regularizer and one PCG. Stage the exact archived minmap.py helper and run its
branch-derivative, unchanged-tangent and active-AL-Schur checks before scenarios.
Only normal omega/c/h change via that helper. This retests the historical claim
that replacing FB by min-map preserves quietness, without trusting old initial
conditions. No use of original/current-position initialization, bulk inverse,
parameter tuning or production adoption. Keep raw forces/trajectories and repeats.

## Installed BSR/PCG interface reproduction

`--native-layout` keeps the physically projected FB law, live rows and carried
internal state fixed. Compare the existing dense diagnostic packing with two
runs using the original solver's installed BSR storage and `solver.pcg.solve`.
Extract only the exact archived `native_layout_pcg` publisher function; do not
execute its launcher or change its arithmetic. It updates contact coefficients,
RHS and local block inverse, then audits the assembled matrix before one PCG.
Reject unsupported sparsity rather than dropping a nonzero block. Retain the
original RF history and frame reset supplied by the native solver.

Record native call count, matrix publication error and FP32 inverse counts.
The diagnostic-packing control is unchanged apart from read-only force checks.
All arms use target soft initial and the same 5x10 budget; no bulk solve, extra
iteration, new preconditioner or production source change. This tests the linear
solver interface as a whole, including storage/reduction order, not bitwise
identity of the native and dense diagnostic kernels.

## Native finish input diagnostic

`--finish-buffers` keeps projected FB and installed BSR-PCG in all arms. Compare
the existing finish order against two repeats that publish the already computed
physical mesh/plane forces to the recovery output buffers BEFORE native dual
metadata kernels read them. Keep the subsequent existing history overwrite
unchanged. This isolates stale/transient recovery inputs; no recovery kernel,
new solve, target change or force-law change. Count publications and inspect
unpublished input finiteness without rejecting the unchanged control. No
production adoption. Native initialization and complete detection remain intact.
