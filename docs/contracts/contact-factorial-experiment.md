# Full contact-update factorial — experimental only

User request 2026-11-04: run all combinations of the factors discussed, with
correct AOT and actual parameters. No production adoption or numerical changes.

Fixed: existing flat sandwich, 200 frames, dt=0.01, 5 outer × PCG10, RF on,
line search off, DAT2, one substep, full native VT/EE and plane detection,
cloth inertial-target initial, original body initial, FP32 arithmetic,
current build/native/artifacts and pcg_artifacts. No bulk solve.

Six factors, Cartesian product of 160 configurations:
1. normal response: native AL stiffness; AL with 100/s; AL with FB-derived
   candidate K; FB; minmap (same checked archived normal helper).
2. tangent response: original AL; radial FB.
3. force recovery: original native nonlinear endpoint update; frozen linear
   recovery followed by physical normal/Coulomb projection.
4. normal internal-variable carry: physical reseed each outer; within-frame carry.
5. tangent internal-variable carry: physical reseed each outer; within-frame carry.
6. new-key/frame-start force seed: native physical history; zero.

Native/100/s AL normal without radial tangent does not consume internal carry;
AL tangents do not consume tangent carry. Such inactive factors remain listed
and are actually run; do not interpret their random differences as causal effects.
For FB-derived K with AL force, internal normal carry feeds K only; the AL force
intercept still uses physical history. For radial tangents normal carry feeds
both normal coefficient calculation and radial tangent state.

Endpoint recovery means keep actual native finish's physical force and episode,
not re-evaluate an invented FB endpoint formula. Linear recovery is the checked
archived f-HJdx, captured immediately after the single PCG, then projected and
written after native finish; episode follows the same historical writeback.
Native penalty-growth and geometric history bookkeeping remain unchanged.
Internal variables for the next outer are re-encoded from the selected physical
force. Zero seeding changes copied inputs only, not position or native history.

Baseline/disabled must match bitwise. A fully native disabled configuration
uses unmodified native calls. A separate native-coefficient publisher control
quantifies the host assembly/inverse arithmetic change; it cannot be mislabeled
as bitwise native. Exact existing successful cores are retained as positive
controls. Algebraic checks cover all generated configurations and inactive-factor
identity before any full grid run. Original source bytes, generated source,
config, argv, model/state, all mapped AOT manifests/binaries are pinned.

Run controls before the grid, fresh directory per case. Prefer sequential GPU
runs to avoid concurrent external scheduling as a confound. Every frame verifies
actual target initial; every case verifies 1000 original PCG calls, zero bulk,
fixed actual solver settings and unmodified source/AOT at exit. Record all q,
trial/anchor, actual initial witnesses, row counts and intervention counters.
Never silently skip a failed combination: preserve its failure and continue
independent combinations. Two independent repetitions of every combination are
required for causal ranking; produce all one-factor matched contrasts and report
variability, not just the best run. First-pass status is explicitly incomplete.

Save raw height range and second-difference RMS for the last 50 frames,
maximum edge/rest and saved-frame intersections for finalists. Present all
combinations in a filterable table and render matched videos from pinned outputs.
No success threshold is invented; distinguish low motion from correctness and
from complete production acceptance. No old current-position trajectory is run.

Execution detail: four isolated processes may share the GPU for throughput;
no performance comparison is made. Every combination repeats independently.
All semantically disabled native/AL/endpoint/history configurations bypass host
publication regardless of unused carry flags, so an inactive switch cannot
change the arithmetic path. Raw mapped native-library paths/hashes are recorded.

## Interpretation correction — 2026-11-05
This does not change the executed grid. Current native recovery is already frozen
linear recovery plus projection. Therefore the recorded `endpoint` factor means
retaining native recovered forces based on the original native contact inputs;
`linear` means overwriting them with recovery from candidate coefficients. The
publisher changes BSR/RHS but leaves native input buffers unchanged. These arms
must not be described as nonlinear versus linear force recovery. The AL tangent
recipe also clips against100/s-derived normal force before normal replacement;
it preserves the tangent formula type, not native tangential numerical response.
