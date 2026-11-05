# Contact investigation entry points

This is the executable allowlist. Use only the entries below for contact
investigation. Every simulation uses a fresh directory under
`results/contact-checks`, complete contact features, target position initial,
and current `build/native/artifacts` / `build/native/pcg_artifacts`.
A completed run is not physical acceptance. No full regression is implied.

Current evidence and unresolved work: [handoff](../../docs/records/contact-vibration-handoff.md).
Production updates require separate authorization; these adapters remain experiments.
Franka acceptance follows successful sandwich cases unless the user explicitly
requests a different test. Native/disabled equality must precede an intervention.

## Baseline and reference reproduction

| Entry | Purpose and fixed options |
| --- | --- |
| `run_native.py --output DIR` | Two native 200-frame curved-split runs; no experimental selector. |
| `run_fba_reproduction.py --output DIR` | Actual upstream FBA at pinned revision; two target-initial runs. `--contact-warmstart` changes only official cross-frame force history. Requires the recorded Newton/Warp checkout, never a historical AOT fallback. |
| `run_al_initial_reproduction.py --output DIR --fb-reproduce` | One standalone Vertex FB positive reproduction, pinned generated core. Run twice in separate fresh directories. |
| `run_al_initial_reproduction.py --output DIR --native-minmap` | FB/minmap normal-law comparison with the existing radial tangent/state policy. |
| `run_al_initial_reproduction.py --output DIR --normal-stiffness` | Preserve the historical composite AL/FB-stiffness positive for reproduction. Its assembled tangent cap precedes normal replacement: do not describe it as changing only stiffness. |

The AL/FB runner's other explicitly isolated historical modes remain available:
`--controls-only`, `--continuous-gap`, `--fb-normal`, `--fb-continuous-gap`,
`--fb-internal-normal`, `--fb-radial-tangent`, `--fb-full-state`,
`--al-zero-births`, `--normal-zero`. With no mode it runs its original AL/radial
comparison. These reproduce recorded formulas; their labels do not certify
single-factor causality or a passing production algorithm.
Source inputs live in `fixtures/al-fb-reference.zip`, with adjacent SHA256 manifest.
No source is loaded from an old result directory. Original generated-core guards
are retained; no current-position initial option or factorial selector exists.

## Current transfer diagnostic

`run_franka_factor.py --output DIR --case CASE` uses one explicit normal-K adapter,
not the retired factorial generator. Allowed cases:

| Case | Work |
| --- | --- |
| `preflight` | 40-frame native/disabled controls and independent assembly oracle. |
| `sandwich` | Fixed 200-frame native/disabled and two zero/history repetitions, 5×10, RF, DAT2, line search off. |
| `native`, `disabled` | Accepted immutable Franka model/motion, 1260 frames, 5×10, ABD, joint DAT8, line search on. Disabled must match the sibling native result. |
| `zero`, `history` | Same Franka inputs; experimental force seeding. Require sibling preflight/native/disabled controls with unchanged source/AOT fingerprints. |

The adapter uses its own normal force consistently for tangent clipping,
assembly, recovery and contact work. The completed transfer **failed grasp
acceptance**; it is not an approved replacement. Its large sandwich height range
includes drift and is not by itself a vibration amplitude.
`check_contact_work.py --output DIR` is an offline FP64 quadrature oracle for the
FP32 work integral; it runs no simulation.

## Other isolated diagnostics

| Entry | Scope |
| --- | --- |
| `run_offset_continuity.py` | Offset branch only; external native-neutral control required. |
| `run_interpolated_prior.py` | Positive-part/interpolation order; native-neutral control required. |
| `run_diagonal_planes.py` | Mesh/plane diagonal-scale scope; `--overlap` isolates the row-sum alternative. `--verify-run` is offline. |
| `run_diagonal_reproduction.py` | Diagonal response reproduction; isolated `--plane-history-support`, `--normal-only`, `--canonical-order` modes. |
| `run_no_bulk_row_refresh.py` | Retained/live rows; isolated `--native-history`, `--history-births`, `--physical-clip`, `--minmap`, `--native-layout`, `--finish-buffers` modes. Versioned source fixtures only. |
| `run_native_modes.py` | Native-neutral frozen-system capture and offline modal analysis. |
| `audit_discretization.py` | Saved-input analysis only; no runtime writeback. |
| `audit_coupled_metric.py` | Offline contact-metric oracle; not an additional runtime solver. |

Read-only AOT verification may use `python -m vertex_lab.aot.build --verify`,
restricted to relevant operations. It never authorizes restoring old AOT.
Other repository unit tests remain available after checking their relevance.

## Removed entry points

The invalid factorial generator/dispatcher/`--factorial-case` option, old
`--audit-wiring` adapter, direct external-reference launcher, current-position
initial runner/reviewer and rejected material-shadow runner have been deleted.
Their exact old sources remain in Git commit `8a22b88` and run snapshots for
inspection, not execution. The one-off permissions for those launchers do not
make them current tests. The retired `tests/robot/check_franka_double_fold.py` stub is deleted too.
