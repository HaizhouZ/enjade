# Historical diagonal response reproduction

User explicitly requests reproducing the quiet historical result first, with
correct force recovery (2026-11-03). New overlap candidate is suspended.
This isolated entry reconstructs the archived algorithm on current native AOT;
it neither runs an archived launcher nor restores retired binaries. Native
production defaults and complete VT/EE geometry remain unchanged.

Fixed flat fixture, FP32, dt=.01,5outer,PCG10 including RF, no line search,
DAT2,one substep. Native mesh/plane history, episode, penalty growth and detection.
Four arms: native; disabled host publisher (bitwise native); host original-k
response/recovery; host diagonal-normal response/recovery. Last pair changes only
normal coefficient. Both host arms use all mesh and plane rows. Bulk diagonal
is computed by subtracting the actual assembled contact tangents, exactly as in
the historical definition. Scale100 is unchanged, tangent stiffness native.

Publish generalized matrix/RHS into current BSR storage. Preserve shared material
aliases; fail on missing changed support. Same soft3x3/rigid6x6 block-Jacobi
preconditioner, with explicit single-precision LAPACK sgetrf/sgetri host inversion.
The archived np.linalg.inv interface and earlier reproduction used an FP64
internal solve despite FP32 input/output; that arithmetic is not permitted by
the user's runtime constraint and must not be restored. This precision correction
preserves the same mathematical blocks and block-Jacobi definition. Its arithmetic
difference from the archived publisher is recorded. Disabled publisher round-trips original bytes,
does not recompute inverses, and must match the entire native trajectory.

Immediately after the single native PCG call, save its generalized increment
before trial/DAT can overwrite it. Use the exact frozen f,H,J that formed the
published system to compute f-HJdx, then project normal and Coulomb tangent.
After native dual update, overwrite only physical history forces and mesh
episode with this cached result; leave native penalty growth untouched. Save
raw/projected forces, dx, full frozen inputs and actual writeback at every
sampled outer. Independent FP64 offline reconstruction must validate recovery
and writeback; FP64 must never feed runtime.

Exact historical episode handling uses the normal dot product of the projected
recovered force, not the pre-projection normal scalar. Record any differing
activation decisions at every outer. Assert the history row count matches the
native response extent. Save all post-DAT trial/anchor positions to locate the
first divergence from archived trajectories, without replaying archived states
or changing initialization. These observations add no solve or state update.

Only current inertial-target initialization is permitted, including reproduction
diagnostics. The user explicitly reiterated this requirement. There is no
alternative initialization option or hook. Historical source may be inspected,
but an initialization difference cannot authorize restoring a retired policy.

Fresh output directory and actual loaded AOT evidence are mandatory. No Franka
or success declaration follows from execution completion or a scalar metric.

Precision correction validation: native and disabled complete trajectories must
match before enabled arms run. Save the selected LAPACK entry points and their
input/output dtypes in provenance. Verify saved block inverses against FP64 only
offline. No new preconditioner, iteration, coefficient, or initialization option.

Historical component reproduction (`--normal-only`): compare full linear recovery
with the archived `cross-al-normal-linear` arm. Both use the identical all-contact
diagonal normal coefficient and AL tangent assembly. The only changed component
is tangential force writeback: retain the projected frozen linear normal force,
recompute the original tangential AL force from the frozen history and current
endpoint slip, and project it into the disk defined by that recovered normal
force. Endpoint slip uses the native endpoint history IDs/weights for mesh rows,
as the archived experiment did; plane support is unchanged. Episode follows the
same recovered normal scalar and native penalty growth is retained. No plane
support intervention is combined with this mode. Run native/disabled controls
first, then full-linear and normal-linear arms. Save selected force and endpoint
supports in addition to the unmodified frozen recovery evidence; an independent
offline oracle must verify the selected normal/tangential update and writeback.
This reproduces a distinct historical successful arm, not a claim of matching
the archived full-linear trajectory or completing all-scene acceptance.

Reproducibility diagnostic (`--canonical-order`): the archived publisher sums
rows in temporary native history-row order, whereas native assembly uses stable
contact identity order. Compare that original publisher with the same FP32
formula accumulated in lexicographic mesh-key order followed by plane-index /
vertex-index order. Reorder the complete local capture, including writeback slot
mapping; do not modify native rows, keys, history, geometry or support. No row is
removed. Normal/tangent response, scale100, full linear recovery, block inverse,
budget and initialization stay identical. This is a numerical-order experiment,
not claimed bitwise equivalence to old arithmetic. Native and disabled controls
must match before the original-order, canonical-order and canonical repeat runs.
Capture frames2–5 as well as existing samples to identify the earliest difference.
Save the untouched native matrix/RHS, canonical keys and source slots alongside
published systems. Compare both canonical complete trajectories including all
trial/anchor positions. If they differ, do not claim ordering fixed repeatability.

User-directed original-file execution (2026-11-04): the user explicitly asks to
run reference-linear-delassus/native_stiffness.py.txt directly. This authorizes
this specific exception to the archived-entry restriction. Stage byte-identical
copies of that file and its run.py.txt dependency in a fresh output directory;
execute the original native_stiffness script without rewriting its functions.
Use its own scene builder, capture, publisher, solve, endpoint and diagnostics.
An outer launcher records constructor conditions without modifying the solver.
Preserve the earlier FP32 requirement by intercepting only its NumPy inverse
call with explicit single-precision LAPACK after Simulation construction; report
this one arithmetic adaptation, never call the run fully unmodified numerically.
Run original baseline and shadow and require complete trajectory equality, then
normal/al/linear/native bookkeeping and a repeat. Current AOT and current sole
inertial-target initialization remain mandatory. No ordering or support adapters.

2026-11-04 user explicitly requires Vertex AL reproduction as well as the
no-bulk FB experimental branch. Authorize a paired initialization diagnostic in
`run_al_initial_reproduction.py`: same exact archived native_stiffness.py and
publisher, normal/al/linear/native bookkeeping, explicit FP32 inverses, current
AOT, target/current initial guesses twice each. At pre-initial-DAT boundary only,
the current arm copies anchor to surface trial and committed body pose to trial;
inertia and following lifecycle stay unchanged. This is isolated diagnosis,
not restoring a production initial-guess option. Target baseline/shadow must
match before experimental arms. Record every pre/post-DAT initial and first
assembled state, original counters and complete trajectories. Keep this result
separate from the successful retained-row FB/no-bulk branch.

Latest user instruction supersedes the paired initial-guess experiment: do not
run current-position initialization again. Those completed arms are negative
controls only. The entry now runs target-only native baseline/shadow followed
by normal/al/linear/native and two normal/radial/linear/native arms. This repeats
the historical tangent substitution while keeping original AL normal response,
linear projected force recovery, native history, BSR PCG, target and budget fixed.
Use the exact archived script's existing tangent option; no new formula is
introduced. Both radial runs must report 1000 coefficient evaluations but zero
bulk solves. The native baseline/shadow must remain bitwise identical. Record
actual initial target equality on every frame and all complete trajectories.

## Target-only continuous-gap comparison

The `--continuous-gap` diagnostic keeps original AL tangents, local diagonal
normal stiffness, linear projected recovery and native bookkeeping. Compare
the original conditional effective depth with `depth - offset` on both sides
of zero, including plane rows represented by the same reference response.
Keep the offset, material, row identities/support, history and iteration budget.
This matches the effective normal gap in the FB comparison without changing
the NCP function. It is not production adoption.

Stage a separate copy of the archived script with exactly one expression
replacement inside `response`; save both sources and their hashes. Native
baseline/shadow and the conditional control execute the byte-identical original.
Two continuous repeats execute the adapted copy. Assembly force/curvature and
linear recovery must use the same changed response; native history metadata
updates remain unmodified. Old diagnostic fields comparing reconstructed force
against native rows now measure the intended intervention, not reconstruction
error; they cannot be used as an equivalence oracle. Validate the scalar change
at negative/zero/positive depths, with nonzero and zero offset, before running.
All arms use verified target initial, current AOT, FP32 and 5x10.

## Reverse normal-response substitution

`--fb-normal` keeps the native AL tangent block, conditional gap, episode,
history, original BSR PCG and projected linear recovery. At the archived
capture's existing response boundary, replace only the normal scalar force
intercept and curvature by the existing FB primal-contact coefficient function.
Use the same bulk-diagonal normal compliance, physical prior force and effective
gap. Multiply the replacement by the unchanged episode weight. Reject any
nonzero damping rather than silently removing it. Tangential force/curvature
components must be unchanged within FP32 rounding; record these checks.

This is a component ablation, not a fully derived new friction model: the AL
tangent block remains frozen from the original AL response, while final force
projection uses the recovered normal force. No independent internal FB state
is introduced. Stage the exact original and a separate single-insertion copy,
run native/shadow/AL controls and two FB-normal repeats with target verified.
This reverse test is required before identifying the normal response as a
sufficient repair of the original AL path. No production adoption.

`--fb-continuous-gap` then keeps that normal-FB/AL-tangent substitution fixed
and compares its native conditional gap with the continuous depth-offset gap
used by the quiet FB path. Run the conditional FB block as control, then two
continuous FB repeats; retain native baseline/shadow checks. Separate staged
sources differ only at the normal gap expression inside the inserted block.
This tests the interaction after the normal-only reverse substitution; it must
not be reported as a gap-only change relative to unmodified AL.

`--fb-internal-normal` keeps the conditional-gap normal-FB block, native AL
tangent, episode scaling, force projection and native BSR-PCG fixed. Its control
initializes the normal FB variable from physical history every outer. Two
intervention repeats instead carry the normal internal variable for surviving
contact keys within a timestep. New keys and frame starts use the same native
physical history as control. Re-encode the projected normal physical force as
force/(dt²*omega) after recovery; zero omega yields zero internal variable.
Drop keys absent from the current outer. No tangent history change, cross-frame
internal state, extra solve, initial-position option or production adoption.
Record carry counts and differences from native physical-history initialization.
This tests a nonlinear iterate representation, not equivalent AL arithmetic.

`--fb-radial-tangent` holds that carried-normal FB/native lifecycle fixed. Only
the tangential force intercept and curvature are replaced by the existing
radial FB coefficients. Tangential variables still initialize from native
physical history; the tangent law sees the same carried normal variable as the
normal law. Use each tangential Jacobian's own bulk-diagonal scale. Preserve
episode weighting on both channels, conditional normal gap, native recovery
projection and normal-only internal carry. Assert normal force/curvature stay
unchanged within FP32 rounding at this substitution. One PCG per outer, no
production adoption. Run native/shadow, normal-carry control, two radial repeats.

`--fb-full-state` follows with two separated interventions, still at target
POSITION initialization. The radial-response control carries normal variables
and seeds tangential variables from native physical force every outer. First
carry tangential variables too for surviving keys, transporting their world
tangent vector into the new frame; two repeats. Then, with full within-step
carry fixed, initialize newly admitted keys (including frame starts) to ZERO
CONTACT MULTIPLIERS instead of physical-history force; two repeats. Native
history buffers/metadata remain maintained and unmodified by seeding. This
matches the quiet reference's internal-variable birth policy without changing
position initial, detection, timestep, PCG or projection. Record both seed
differences and carry counts. These are FB experiments, not original AL.

`--al-zero-births` tests the same seeding question in the archived original
AL + local-diagonal normal stiffness + linear recovery path, with no FB law.
After auditing/reconstructing the ACTUAL native rows for matrix subtraction,
set only the host response's copied prior force to zero for newly seen keys
(all keys at each frame start). Surviving keys continue native physical history.
Native history buffers are not cleared; geometry, penalty/episode metadata,
linear projection, native tangent law and PCG remain unchanged. Native/shadow,
original AL control and two intervention repeats, all target positions.

`--native-minmap` holds the verified quiet native full-state/zero-birth FB setup
fixed and replaces only the normal coefficient law with the exact archived
normal_minmap helper. Stage that helper byte-for-byte and execute its derivative,
tangent-preservation and active-branch Schur checks. Keep regularization, radial
tangents, internal carry, zero contact-variable births, episode, gap, projection,
target positions, original PCG and native lifecycle. Baseline/shadow precede one
FB control and two min-map repeats. This tests the normal law within the native
workflow; it does not claim min-map and original AL have identical activation
branches. No production changes.

`--normal-zero` tests a smaller native response change. Control is original
AL/linear/diagonal with zero prior force on newly seen keys. The intervention
uses the previously checked FB normal block with within-frame internal normal
carry, while keeping original AL tangent response and the same zero prior-force
birth policy. Zeroing applies to the host prior-force copy, not native history
buffers or positions. The normal substitution must preserve AL tangential
components within FP32 rounding. Native/shadow, AL zero-birth control, and two
normal-FB repeats. This tests sufficiency of normal FB without radial tangents;
it is not a claim to reproduce the unchanged historical AL algorithm.

## FB normal curvature with AL normal force diagnostic

`--normal-stiffness` follows the target-only normal-zero experiment. Both arms
use original AL tangent, zero prior-force births, native lifecycle, conditional
gap, projected frozen linear recovery, existing internal-normal carry and one
PCG10 per outer. Control uses the already-tested normal FB response. The
intervention obtains K=omega²/D from that same FB coefficient evaluation, then
uses AL force max(0, prior_normal_force - K*gap) and curvature K on its active
branch, zero otherwise. Episode weights apply exactly once. No coefficient is
tuned; the existing FB regularization is unchanged. Tangential f/H must remain
unchanged. Record differences in normal intercept and active branch.

This isolates replacement of the normal force/activation law while retaining
the FB-derived candidate stiffness. It does NOT hold the entire matrix equal
when branches differ, and it does NOT reproduce the original fixed100/s AL.
Carry is retained only to evaluate the identical stiffness recipe; do not claim
this mixed diagnostic is a new production formulation. Native/shadow controls,
one FB-normal control and two AL-force/FB-stiffness repeats. Actual target
initial verified each frame, FP32 runtime/current AOT, full VT/EE, fixed5x10.

## Standalone fresh-process FB reproduction

`--fb-reproduce` runs exactly ONE fb_zero trajectory in a fresh Python process,
with no preceding native or experimental simulation. The numerical core and
BSR publisher must hash exactly to the previously neutral-controlled, repeated
full-state FB source (6a0cdefed41140608a2a86593b0ef15878bbfb73181b8ee72485fb6ebb4d609f
and073ea2954d23d7e6fb945ba491486ab323c1fa4a18b0088a485f448059437908).
This is not a new intervention and does not re-run the native/shadow controls
inside that process: those would defeat the specific empty-process test.
Their prior result remains evidence, not inferred for a changed formula.
Verify source hashes before any Simulation constructor. Retain every target
initial witness, FP32-only inverse hook, source/AOT/state hashes and one PCG
per outer. Run two separate processes in fresh directories and compare actual
conditions and complete trajectories/geometry afterward. No initialization
option, warmup simulation, result overwrite, production change or acceptance
of the original AL formula.

The reproduction entry reads only the curated repository fixture
`tests/contact/fixtures/al-fb-reference.zip`: byte-identical native_stiffness.py,
run.py and minmap.py from the recorded historical archive. No binaries, initial
states, settings or trajectories are bundled. This removes dependence on the
3.4GB historical-results archive for execution, without changing source bytes.
Pin the fixture as an ExperimentRecord input and keep the generated standalone
core/publisher hash checks. Historical trajectory reviews may still require
the historical evidence archive; they are not simulation dependencies.
