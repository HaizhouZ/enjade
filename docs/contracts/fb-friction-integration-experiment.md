# FB normal and friction integration — isolated candidate

2026-11-10 user requests FB for both complementarity conditions, retaining PCG.
Not a production default. The current request replaces the full-FB weighted
variables by physical forces on both axes. The legacy FB/AL path remains a
separate reference. Do not copy normal response into tangent penalty, add a cap,
erase physical history, or introduce GMRES. The original064 tangent-only
experiment is historical; it does not describe this physical-variable change.

Reference: FBA Appendix A.2 equations43–45, B.2 equations55–57:
https://arxiv.org/html/2503.15078v1#A2.SS2

In physical variables the conditions are gap >=0 perpendicular to normal force
>=0; tangent speed >=0 perpendicular to mu*normal-force - |tangent-force| >=0;
and tangent force opposes slip when sliding. At zero slip any force in the disk
is allowed, determined by coupled equilibrium. Both scalar complementarity
conditions use FB; the direction condition is retained, not replaced by another
scalar FB. This is a radial Coulomb disk, not a component-wise friction box.

Current formulation: docs/math/fb-physical-force.md. Both unknowns and all
histories are physical forces in N. Read transported force once, evaluate FB in
those variables, solve the primal Schur system, recover/project physical force,
and save it directly. No inverse w*p=f, no force/dt² variables, no separate force
history, no frame-zero/re-add or birth-force override in this full-FB path.
New native contacts obtain their history from the native contact lifecycle.
Normal response is w/d, not w²/d. Tangent uses its own radial FB coefficient;
normal force is frozen in that block during one solve, as before. Existing
numerical regularization and physical cone projection remain explicit. At the
zero-tangent static state use the continuous e=0 limit, not 1/dt. This changes
mathematics relative to067/068 and requires independent tests, not equivalence
claims. No GMRES, no copied normal response, no new response cap.

Run component independent formula/limiting-state/AL-parameter-independence checks
first. Then --fb-friction-audit in the allowlisted sandwich entry runs native,
disabled and two repeats each of mixed and full-FB candidates with original
200frames/dt.01/5x10/fullVT-EE/target. Stop candidates on disabled mismatch.
Current AOT and all runtime settings are recorded. No Franka acceptance until
the sandwich physically passes. No baseline/iteration tuning after failure.

User-requested Franka diagnostic (2026-11-10): --fb-friction-batch in the existing
Franka entry compares fb_uncapped_loaded_history and fb_full_friction_history.
The physical-force fullFB configuration is explicitly recorded; it is no longer
the old weighted formula with only fb_friction changed. Original062 model/motion/target/nonzero-history,
420frames, dt1/120,5x10,fullVT/EE,currentAOT. Per latest user correction, do not run native AL again. With --control-source,
reuse existing input metadata and preserve its failed complete-signature control
record; run only two repeats each of the two FB paths. No claim of full disabled
trajectory equivalence or production acceptance. Candidate inputs, pinned current experiment sources, production/AOT and settings
remain asserted. Versioned metadata checks every configuration difference:
legacy mapping/seeding options are off in physical-force-v1. These removals
belong to the variable reformulation; they are not a single-factor ablation.
Reuse queued GPU grasp observations and existing accepted material-point travel
measurement. Automatically generate force/slip plots and oblique grasp videos.
This explicit diagnostic is not Franka production acceptance and does not require
064 to establish a general sandwich improvement. No tuning or control retries.

### Physical history lifecycle
Current all-FB configuration owns no internal force or row-epoch history.
The native physical history is the sole source for frame entry and each outer.
The current physical-force block bypasses legacy AL, mappings and force seeding
switches. Legacy experiments remain separate; they are not fallbacks for fullFB.
Verify physical equations, limits, Schur and projected recovery with component
GPU tests. No trajectory campaign is part of this conversion request.
