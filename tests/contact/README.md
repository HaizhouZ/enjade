# Contact investigation entry points

`run_native.py` is the fixed baseline entry for the current contact investigation:

```sh
.venv/bin/python tests/contact/run_native.py --output results/contact-checks/native-001
```

It runs two identical 200-frame native curved-split simulations, using the
versioned fixture and `build/native` only. It cannot select an experimental
adapter, change iteration budgets, or overwrite an existing result.
Passing this check establishes repeatability, not acceptable physical motion.

Historical scripts under `results/` have been archived and removed from the
executable tree. Do not extract/run them as current tests. A new experimental
entry requires a written isolated design, identified single intervention and
an unchanged-response control; add it here only after that review.

Franka remains a later acceptance stage after the sandwich suite passes.
`tests/robot/check_franka_double_fold.py` is retired because it overwrote a fixed
output directory and did not control all comparison conditions. Do not bypass
that retirement by invoking archived result scripts.

Other repository unit tests are retained. This allowlist does not certify them
or authorize an automatic full-suite run; inspect the relevant test before use.

`run_offset_continuity.py` is an isolated diagnostic entry reviewed against
`docs/contracts/contact-offset-continuity-experiment.md`. It first requires a
complete unchanged-response control against an existing native run, then tests
only the negative-depth offset branch. It cannot select different budgets or
fixtures. It is not a production repair or sandwich acceptance.

`audit_discretization.py` is read-only FP64 analysis of the native-neutral
snapshots from that entry. It reconstructs accumulated normal Gram matrices,
fixed-active penalty growth and key-based nodal history changes. It runs no
simulation and writes only to a fresh result directory. Key-based differences
are explicitly not claims about actual historical source selection.

`run_native_modes.py` captures complete native soft/6D frozen systems, verifies
the full trajectory against an existing native run, then performs offline
modal analysis under `docs/contracts/contact-mode-diagnostic.md`. No changed
runtime response, extra assembly or solve. FP64 results are never written back.

`run_interpolated_prior.py` tests only interpolation versus positive-part order
in the native prior-depth offset, as specified in
`docs/contracts/interpolated-prior-depth-experiment.md`. It uses the same paired
runner and mandatory external-native neutrality, without deleting VT/EE rows.

`audit_coupled_metric.py` is the offline normal-cone metric oracle specified in
`docs/contracts/contact-coupled-metric-experiment.md`. It checks duplicate and
convex-interpolation invariance, physical-history equivalence, new-direction
coverage, and saved native full-system states. Its FP64 QP is not permitted as
an extra runtime solver; no trajectory or production acceptance follows.

`run_diagonal_planes.py` isolates the historical diagonal coefficient's mesh and
analytic-plane scope under `docs/contracts/contact-diagonal-plane-experiment.md`.
Fixed flat/curved fixtures, native/bitwise-neutral controls, then one-factor
changes to bulk definition and plane normal response; current AOT only.
Its `--verify-run` mode checks saved assembly differences and native block
inverses offline, without running or modifying a simulation.
Its `--overlap` experiment compares the all-contact diagonal scale with a normal
compliance absolute-row-sum scale; the independent contract states its spectral
bound and the unchanged row-history limitation.

`run_diagonal_reproduction.py` follows `contact-diagonal-reproduction.md` to
reconstruct the old all-contact diagonal response and frozen force writeback
using current AOT and only inertial-target initialization. It includes native
and bitwise disabled controls and saved before-solve/after-solve/writeback evidence.
Its `--plane-history-support` mode tests the single plane-retirement intervention
in `contact-plane-history-support-experiment.md`, with unchanged full mesh rows,
inertial-target initialization and native/disabled controls.
Its mutually exclusive `--normal-only` mode reproduces the archived successful
normal-linear force update, changing only tangential writeback relative to the
full-linear diagonal arm, under the same reproduction contract and controls.
Its `--canonical-order` mode checks whether identity-ordered FP32 accumulation
removes the host publisher's repeatability defect; it includes the original-order
arm, native/disabled controls and an independent canonical repeat.

Read-only AOT source verification may use `python -m vertex_lab.aot.build --verify`
against `build/native/artifacts`, restricted with `--only` to the contact response,
history, recovery, initialization, assembly and PCG operations used by these
entries. This computes source fingerprints only; it does not build, select old
artifacts, run scenarios or change the native baseline. Save the command/output
in a fresh contact-checks directory and check the manifest remains unchanged.

`check_material_reproduction.py` is retired from execution after its typed-operand
guard rejected the proposed shadow before simulation. Subsequent IR comparison
proved the discrepancy is only an unused `plane.recovered` parameter and exactly
recovered the loaded fingerprints. Its failed source/evidence is retained; do not
rerun or bypass its guard. No shadow trajectory or changed AOT was adopted.

Explicit user exception, 2026-11-04: `run_reference_file.py` directly executes
byte-identical staged copies of the user-specified native_stiffness.py.txt and
its publisher dependency, under contact-diagonal-reproduction.md. This does not
authorize other archived launchers or old AOT. Its only arithmetic adaptation
enforces FP32 inverse calls; it records actual conditions and gates enabled runs
on the original baseline/shadow equality. Every execution uses a fresh directory.

`run_no_bulk_initial_reproduction.py` is retired from further execution: its
current-position arms are prohibited by the latest user instruction. The saved
paired diagnostic and source snapshots remain evidence only. It was the isolated reconstruction
of the historical no-bulk primal-PCG experiment under
`contact-no-bulk-initial-reproduction.md`. It stages exact archived runner/helper
copies and runs target/current initial guesses twice, with current AOT and FP32
block inverses. The current-position arm is diagnostic only; production remains
unchanged. Saves actual pre/post-DAT initial states, complete trajectories and
source provenance. Not a general-purpose archive-script entry.
`review_no_bulk_initial.py OUTPUT_DIRECTORY` independently checks the saved
outputs, measures whole-trajectory deformation/contact geometry, and renders a
synchronized historical/target/current video. It executes no simulation.
`run_al_initial_reproduction.py` now permits target initialization only. Under
`contact-diagonal-reproduction.md`, it runs native baseline/shadow, original AL
with local diagonal scale and linear force recovery, and two radial-tangent
substitution runs. Archived source copies, current AOT, FP32 only; actual target
initial is checked on every frame. No current-position arm remains.
Its `--continuous-gap` mode keeps AL tangents and compares the original effective
depth with continuous `depth - offset`, using one audited expression replacement
in a separate staged script. Original baseline/shadow/control remain unchanged;
the two modified arms keep the offset and native bookkeeping.
Its mutually exclusive `--fb-normal` mode replaces only the normal force and
curvature block with existing FB coefficients, preserving AL tangent, conditional
gap, episode and native history/PCG. This reverse component test is experimental.
Its `--fb-continuous-gap` follow-up holds the normal FB substitution fixed and
compares conditional versus continuous gap with two repeats and original controls.
`run_no_bulk_row_refresh.py` isolates step-retained versus live contact row
refresh under `contact-no-bulk-row-refresh.md`, with verified target initial,
unchanged no-bulk solver and FP32, retained control and two live repeats.
Its `--native-history` diagnostic keeps live geometry in all arms and compares
carried FB internal multipliers with native physical-force initialization at each
outer. Target initial is asserted; this is not a current-position initial option.
The mutually exclusive `--history-births` follow-up compares physical-history
initialization on every outer with initialization only for newly admitted keys.
Its `--physical-clip` mode checks actual-force admissibility and isolates projection
of physical force (and consistent internal multiplier re-encoding), without a
second displacement solve. All arms use live rows and verified target initial.
Its `--minmap` mode keeps physical projection in all arms and replaces only the
normal FB coefficients with the exact archived min-map helper, whose algebraic
checks run before the target-only scenarios.
Its `--native-layout` mode fixes the projected FB contact algorithm and tests the
original installed BSR/PCG interface using the exact archived matrix publisher,
with matrix transfer audits, target checks and one PCG per outer.
Its `--finish-buffers` mode uses projected FB and installed BSR-PCG throughout;
only publishing the computed force before native finish reads its buffers differs.
It adds no solve or kernel and retains the existing final history overwrite.
`run_al_initial_reproduction.py --fb-internal-normal` compares the normal-only FB
substitution with physical-history initialization against carrying its internal
normal variable between outers. Native tangent, gap, episode, PCG and target
initialization stay fixed; frame starts/new keys use native physical history.
Its `--fb-radial-tangent` mode holds this normal carry fixed and changes only
tangential response to the existing radial FB law, with native physical tangent
history and episode weights retained. Normal-preservation checks are mandatory.
Its `--fb-full-state` mode fixes radial response, first carries tangent variables
within a frame, then tests zero contact-multiplier births with that carry fixed.
These are separately repeated interventions; POSITION initial stays target.
Its `--al-zero-births` mode tests zero prior-force seeds on newly seen keys in
the ORIGINAL AL/linear/diagonal response. It uses no FB coefficients and does
not clear native history buffers or change position initialization.
Its `--native-minmap` mode holds the quiet native full-state zero-contact-birth
workflow fixed and changes only the normal law via the exact archived min-map
helper. Its derivative/Schur/tangent checks run before simulation. Target only.
Its `--normal-zero` mode retains original AL tangent response and zero prior-force
births, comparing original AL normal response against the carried FB normal block.
Target positions, native lifecycle, PCG and projection remain unchanged.

Its `--normal-stiffness` mode keeps the normal-zero setup and compares FB normal
response with AL normal force/activation using FB-derived candidate curvature.
No tuning, new solver or initial-position option; see its isolated contract.

`run_fba_reproduction.py` is the fresh actual-upstream SolverFBA verification
under `fba-target-reproduction.md`: archived flat configuration reconstructed
from current model data, no archived launcher execution, two200frame runs,
actual per-frame target witnesses, complete source/config/provenance. This is
FBA's bulk/dual path, distinct from the no-bulk Vertex experimental branch.

`run_al_initial_reproduction.py --fb-reproduce` is the fixed standalone Vertex
FB positive reproduction: one200frame trajectory, no earlier simulation in
the process, target only, same pinned numerical core/publisher as the verified
full-state experiment. Invoke twice with distinct fresh output directories.
This is not the original AL formula and has no current-position option.

The AL/FB reproduction entry now reads the small versioned source fixture
`fixtures/al-fb-reference.zip`, not the external historical-results archive.
It contains only three byte-identical source inputs (see adjacent manifest),
no AOT, trajectories or initial states. Existing generated-core hash guards
remain. Historical review tools still read archived evidence when requested.

`run_al_initial_reproduction.py --factorial-case N` runs one fixed configuration
of the full 160-case contact-update factorial, described in
`contact-factorial-experiment.md`. `--controls-only` verifies native/disabled
neutrality. `run_contact_factorial.py` schedules the complete fixed grid with
repeats and verified controls; no budget/initial/AOT tuning options are exposed.

`run_franka_factor.py` is the explicitly user-requested Franka transfer check
under `contact-franka-factorial-experiment.md`. Its preflight verifies disabled
neutrality and same-input dense/sparse assembly on the current sandwich. Fixed
Franka native/disabled/zero/history cases run the immutable accepted 41x41 model
and recorded motion in build/production-acceptance/franka-combined: ABD, joint DAT,
DAT8, line search ON, 1260 frames at1/120s and5x10, target initial, current AOT only. No retired
runner, budget/material change, bulk inverse or contact-feature deletion.

`run_fba_reproduction.py --contact-warmstart` is the2026-11-05 authorized
OFF/ON cross-frame force-history ablation. All other inputs/budgets remain fixed;
use separate fresh directories, with the normal invocation as OFF control.

`run_franka_factor.py --case disabled --audit-wiring` is the read-only native
trajectory audit in contact-franka-factorial-experiment.md. It evaluates candidate
rows without publishing them and checks actual native linear recovery/history;
full1260frame positions/poses must match006/native bitwise.

2026-11-05 corrected transfer: run_franka_factor.py --case sandwich executes
native/disabled and two repeats each of coherent normal-K zero/history variants,
200frames with unchanged5x10 target/DAT2/LSoff conditions. Preflight now uses an
independent coherent-law oracle, not the old mismatched factorial formula.
Franka cases use the corrected normal/tangent force and matching contact-work
integral under the revised contact-franka-factorial-experiment.md contract.
`check_contact_work.py` verifies FP32 analytic contact-work against offline FP64
quadrature only; no simulation or runtime FP64.
