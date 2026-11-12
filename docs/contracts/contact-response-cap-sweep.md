# Isolated response-cap causal test

User2026-11-07 challenges attributing vibration to the cap and authorizes testing.
Existing scalar unloading result is insufficient to establish trajectory causality.
Do not modify production or infer adoption from the test.

Fixed grid: cloth sandwich upper mass0.1/10kg; loaded physical history preserved;
geometry response OFF; dt.01,200frames,5outer,10PCG,target,RF on,linesearch off,
completeVT/EE and all friction/recovery/history parameters unchanged. For each mass
run native/disabled controls first, then two repeats of cap multipliers.25,1,4,16,
and uncapped relative to4/1.05. Zero cap means existing uncappedFB formula.
Only normal cap parameter changes within each mass. All models/settings/current
AOT/configuration hashes are recorded. Observations are queued GPU work/force
samples exported after stepping. No CPU solver or observation feedback.

Report complete time traces, full and post-impact box/cloth motion, net contact
work and support/weight. Do not infer success from one final-frame value or remove
failed cases. A candidate runtime rejection must be recorded and the fixed plan
continues, without parameter retries. Uncapping is not assumed to improve results.

## Gap-branch and history diagnosis (2026-11-07)

User asks to resolve148's visible uncapped improvement and earlier stability
claims. Isolated diagnostic, not production adoption. New fixed batch at10kg:
1. Loaded history preserved, saturated friction: cap both gap branches, neither,
   only g<0, only g>=0; two repeats each.
2. Existing loaded-history decay enabled, same saturated friction: cap both or
   neither; two repeats each.
Native/disabled controls first. Unchanged full200frames,target,5x10,currentAOT,
RF,searchOFF,VT/EE,materials,geometry,linear recovery. No added iterations.
Use the same effective gap g and current FB evaluation point as existing code.
Selective cap changes only whether d'=max(d,w²*s/cap), t'=t+(d'-d)*p is applied;
assembly and recovery continue to use identical F,H. Defaults remain both.
At p>=0, the fixed-position FB residual phi=hypot(g,s*p)-g-s*p has sign opposite
of g. Thus the branches isolate residual growth versus unloading, NOT necessarily
actual force growth versus unloading after the coupled primal displacement.
Record the latter separately; never describe gap selection as exact directional
clipping of the final dual increment.
Queue full per-outer force/seed/gap/response and nodal work observations, export
only after stepping; selected sparse equations at frames50/75/150 permit
same-input offline counterfactual solves. Preserve failures and all attempted
cells. Require native/disabled equality before candidates. No runtime CPU solve.

## Comprehensive validation (2026-11-08)

User requests full coverage. Freeze25models: existing9surface types×base/split
at10g upper mass; flat cloth masses.1/1/10kg; rigid-only masses.01/.1/1/10kg.
The flat10g mass cell is already in the18surface cells. All soft surfaces use
current .5mm collision half-thickness, matching the1mm material thickness;
record this explicitly rather than silently executing the retired zero-thickness
surface fixture. Otherwise reuse existing geometry/material/contact settings.
For each model native/disabled controls then cap0/4÷1.05 × positive-normal
history decay on/off, two repeats:250trajectories total. Saturated friction,
physical normal mapping, target,200frames,dt.01,5x10,RF,searchOFF,completeVT/EE,
currentAOT fixed. Two independent child processes maximum; no parameter tuning.
Queue compact force/support/work observations and committed/fullouter positions.
Failed candidate attempts remain recorded and other planned cells continue;
control mismatches stop that model and are not relabeled as algorithm failures.
All successful and failed cells appear in one table, with full-motion videos and
explicit geometry/subdivision/mass/config/AOT source evidence. Numerical metrics
are descriptive; no new tiny-amplitude pass threshold.
After reviewing sandwich trajectories, eligible cases transfer via the fixed
Franka cap-validation batch: original1260frames,doublefold,dt1/120,5x10,
searchON,ABD/jointDAT,unchanged saved input and commands; native/disabled first,
2repeats each of the four same options. Correctly pass the model's alpha*gamma
history decay to the existing adapter; its preservation flag otherwise has no
effect if left at the adapter default1. This is test wiring, not production.
Do not run Franka acceptance while sandwich failures remain unqualified.

### Test adapter consistency prerequisite (2026-11-08)
Comprehensive150 exposed an obsolete analytic-plane subtraction in the Warp
experimental adapter: its captured native tangent Hessian still used kn in the
sliding branch, whereas current production projected_force uses kn*min(1,mu*fn/|t|).
Correct only this test wiring. Validate captured force and normal/tangent Hessian
against an independent CPU evaluation of the current production formula over
inactive, sticking, sliding, damping and offset branches. This is not a new cap
or friction mechanism. Repeat the identical25model plan in a fresh directory;
retain150 as invalid adapter evidence, not physical rejection of cap/FB. No
production source/AOT/model/initial/budget changes are authorized by this repair.

## Uncapped, force-history-preserving full matrix (2026-11-08)
User explicitly requests uncapped/no-decay tests over all weights/surfaces and
Franka, with automatic report and videos. Fix fb_uncapped_loaded_history:
fb_normal_cap=0, preserve_loaded_history=True, coherent saturated friction,
physical normal/tangent continuation. Native transport projects a live zero-normal
history to zero; hence preserving positive-normal history cancels decay on every
nonzero admissible contact force. Keep normal transport, retirement and penalty
parameter gamma update unchanged; no global alpha/gamma retuning or permanent
invalid-contact history. This removes force decay, not contact retirement.

Full Cartesian matrix:9existing surface types ×base/split×upper masses
.01/.1/1/10kg=72models, plus4rigid-only plane masses. For each: native/disabled
controls and2repeats of the one fixed candidate,304trajectories. Collision soft
half-thickness.5mm,dt.01,200frames,target,5x10,RF,searchOFF,currentAOT fixed.
Only mass/inertia change across mass axis; materials/geometry otherwise retain
that surface's original settings. Freeze model/settings/source/AOT hashes.
Run at most2case processes concurrently, queue GPU observations, export after.
Failures retained; no tuning or budget changes. Use fresh output and allowlisted
--uncapped-validation-suite/--uncapped-validation-case entrypoints.

After sandwich execution, user explicitly requests Franka even if some sandwich
cells fail: run diagnostic full1260-frame doublefold with original motion,
dt1/120,5x10,searchON,ABD/jointDAT,currentAOT, target. Native/disabled controls then
2repeats fb_uncapped_loaded_history. Mark unqualified results as diagnostics, not
physical acceptance. The automatic suite dispatches --uncapped-validation-batch.
No change to native AL law or automatic production adoption of FB is inferred.

Batch evidence optimization: hash loaded external shared libraries once per fresh
batch, reuse only while device/inode/size/mtime/ctime are unchanged, and fully
rehash at batch completion. Preserve the actual loaded-library paths and hashes
in each run. Source, model, settings and current AOT remain individually checked.
The disabled adapter installs no callbacks and launches no internal-array clears.

Franka disabled control: installing a disabled adapter must leave prepare, PCG,
recovery and dual dispatch exactly unchanged, and use identical saved initial
state/model/settings/AOT. Record full-trajectory bitwise equality and divergence
without using a chaotic full-rollout identity as the sole wiring gate. Do not
hide divergence or describe it as equality. Enabled cases may proceed after this
no-op dispatch check; this is not numerical or physical acceptance.

## Franka first-grasp failure diagnosis (2026-11-08)
Fixed automatic first420frame prefix, original motion/target/dt1/120/5x10/searchON,
completeVT/EE, sameAOT. Native/disabled then cap0/4÷1.05 × loaded-history
preservation false/true, two independent repeats each. No new contact formula.
Only existing four options vary. Queue the existing all-outer grasp observations,
record closing axis/normal/tangent force, contact rows, finger motion, clothheight.
For candidate first-grasp diagnostics omit redundant saved trial/anchor arrays;
retain their in-memory checks and all initial-error/state/force observations.
This is causal diagnosis, not doublefold acceptance or production adoption.

### Historical uncapped transfer diagnosis (2026-11-08)
Fixed --uncapped-origin-batch: current native/disabled controls followed by two
repeats each of fb_normal_zero, al_fb_stiffness, fb_uncapped_loaded_history.
Original first420frames, target, currentAOT, completeVT/EE and5x10 unchanged.
Only existing named configurations; no old code or AOT executed. Compare saved006
config/source/trajectory evidence read-only. Current source/AOT/model/settings
and initial conditions verified automatically. This is a diagnostic screen,
not full doublefold acceptance. No new production formula or tuning authorized.

### Uncapped component factorial (2026-11-08)
After historical uncapped success reproduces on currentAOT, --uncapped-component-batch
runs normal-history mapping0/1 × first-outer tangent seed0/1 × coherent+saturated
friction0/1, two repeats, native/disabled first, original420frames/target/5x10.
Normal-history1 sets mapped first-outer normal seed and physical normal remapping
each outer;0 retains old raw internal continuation. Tangent changes only first
outer history. Friction changes cone/activity and saturated quadratic response
together. Cap0 and native history decay fixed for ALL eight cells. Endpoints must
exactly match existing fb_normal_zero and fb_uncapped_saturated_tangent options.
This diagnosis separates grouped changes; further individual isolation is needed
before attributing a group effect to a single operation. GPU observations queued.
Short-prefix controls also omit saved trial/anchor after computing full-array
SHA256 for bitwise comparison. Retain committed geometry, commands, poses,
initial checks, line-search data and per-outer force observations. No physical
acceptance from completion or automatic height metric alone.

### Normal-history transition isolation (2026-11-08)
--uncapped-normal-batch fixes coherent saturated friction and first-outer tangent
history ON, cap0 and decayON. Cartesian first-outer mapped normal seed0/1 ×
per-outer physical normal remapping0/1, two repeats and native/disabled controls,
original420frames/target/5x10/currentAOT. Endpoints equal corresponding158cells.
Queue read-only row probes at frames60,75,90,100,120,150,180, all five outers:
cloth/finger and cloth/plane rows only, gap, compliance, transported history,
raw carried p, mapped p, both counterfactual F/K at SAME input, actualF/K and
recovered normal force/displacement. Probes cannot write any physics input.
No CPU solver or runtime feedback; assert observation capacity after stepping.
Offline FP64 formula reconstruction is diagnostic only. No production adoption.

### Final no-decay single-factor confirmation (2026-11-08)
--uncapped-seed-batch compares fb_uncapped_loaded_history against the same
configuration with ONLY frame_normal_seed=0, two repeats+native/disabled,
420frames,target,5x10,currentAOT,all other options identical. Native transported
force decay is compensated in both, outer physical continuation retained,
friction response and tangent warmstart unchanged. Enable identical queued
normal-history probes on both. This intentionally resets first-outer normal
seed in one diagnostic cell; it is NOT a claim of preserving all frame-normal
warmstart information or a production fix. All failed/partial runs remain in
reports; offline publication must handle them rather than label them complete.
