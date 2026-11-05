# Fresh upstream FBA target-initial reproduction

Experimental evidence only. The user requires both FBA and Vertex low-motion
reproduction and rejects current-position initialization as a solution.
Re-run the unchanged SolverFBA in the clean local fork at
0d6bb6faa7c4a8820176bccad7c26b665ca6b553, using the archived flat sandwich setup.
Do not execute archived launchers or adopt this as production Vertex code.

Build cloth from current cloth_sandwich rest mesh, masses, constitutive arrays
and bending arrays; copy its two box dimensions/positions/masses and recorded
FBA contact settings. Preserve the historical PD-stage neohookean option,
5 outer / 10 NSN linear iterations / dt .01 / one substep / no warmstart,
face/self contacts. Two fresh200frame runs. This is upstream FBA's actual
bulk/dual-Schur solve, not the separately tested inverse-free Vertex FB path.
Do not label their material/linear algebra discretizations identical.

Disable only the local-phase CUDA graph, as in the archived stage witness,
to observe the first local-phase input on each frame. Assert x_cur equals
x_inertia exactly before that phase; independently reconstruct target from
state input q, v, force, inverse mass and gravity with FP32 tolerance. Save
all1000 before-local and after-local positions,200 target/input witnesses,
201 completed q/body poses, actual model/config/source/library hashes. Do not
change initial state or any force/solve operation. Check both runs' model
arrays exactly equal and save repeated trajectory differences; repeatability
is not assumed. Compare archived raw FBA trajectory only after new runs finish.

Use current Vertex AOT only for model preparation. Record clean fork revision
and source hashes, current AOT identity, loaded dependency paths and Warp dtype.
Do not claim production acceptance, original AL reproduction or a unique
stability cause from this independent FBA rerun.

## Authorized warm-start ablation, 2026-11-05
User asks whether enabling force warm start causes vibration. Add the sole
experimental switch `--contact-warmstart` to this entry point. Fresh OFF control
and ON runs both use the exact pinned upstream revision and unchanged inputs,
target initial,200frames,5x10,dt.01,one substep. Two repetitions per condition.
No production/AOT changes. Verify restored external source hashes against the
previous provenance, compare model arrays and OFF trajectory to the verified
reproduction, inspect what upstream warmstart actually carries, and report late
relative-height range/second-difference motion and synchronized video.
