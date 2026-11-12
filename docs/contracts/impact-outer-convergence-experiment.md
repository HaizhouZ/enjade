# Impact outer convergence — diagnostic only

User request 2026-11-12: increasing outer iterations may remove some rebound.
Run the same current native FB 10kg flat sandwich for200frames at dt.01,
target initialization, completeVT/EE, line search enabled, physical history,
no cap/no decay. Change ONLY outer sweeps5/20/80; PCG stays10 per outer.
Normal epsilon stays.01 and tangential law is unchanged. No production adoption.

Use run_production_update.py automated batch/case entries. Freeze source/AOT
and settings in plan before dispatch. Five-outer control must match155 model,
initial state and all saved trajectories bitwise before candidates run.
Only current build/native artifacts and pcg_artifacts are allowed.
Observations remain queued onGPU, exported after stepping: full motion and
support, final-outer row snapshots for first40frames at every tested budget.
Measure early upward box velocity, cloth shape excursion, late variation,
force peaks, accepted-geometry separated force and FB residual. Report both
trial and accepted geometry limitations; do not equate smaller linear residual
or a completed run with physical acceptance. No Franka or unrelated tests.
