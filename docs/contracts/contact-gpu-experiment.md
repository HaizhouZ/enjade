# GPU contact experiment (not a production default)

Authorized 2026-11-05: move the existing contact batch computations to GPU.

Use Warp, following the user's request to implement in the existing FBA framework. Do not introduce a separate handwritten CUDA backend. Reusing that framework does not authorize switching back to its bulk/dual-CR solver or changing the experiment's contact law.

- Keep target initialization, complete VT/EE, model, material, DAT, RF, timestep and 5×10 budget unchanged.
- Reproduce the existing normal/tangent coefficient laws and frozen linear force recovery. This is execution migration, not a new contact algorithm.
- Read native assembled data on GPU, replace contact contributions on GPU, call the existing primal PCG once, and recover physical force and experiment internal variables on GPU.
- Never transfer matrices or solver vectors to CPU during stepping. Queue trajectory observations on the simulation stream and export after stepping.
- Preserve sparse BSR bulk storage and per-contact nonzero Jacobian blocks. Apply the primal Schur operator by sparse products and local accumulation; do not allocate a global dense matrix or Jacobian. Local 3×3/6×6 preconditioning blocks are permitted.
- Preserve the existing RF history recurrence and its iteration accounting. Validate finite-budget results against the current native PCG, not just a converged reference. Capture the fixed GPU launch schedule while keeping its coefficient arrays mutable between outers.
- CPU reference formulas may check saved inputs offline. Validate the disabled control against native before reporting experiment results; numerical execution is not physical acceptance.
- Keep the old FBA-derived retained-row semantics distinct from the native-contact experiment. Do not substitute one for the other merely to make every mode use the new implementation.

## Franka transfer (authorized 2026-11-05)

Run the best sandwich configurations on the immutable recorded Franka input:
`fb_zero`, `fb_normal_zero`, and `al_fb_stiffness`, plus native/disabled controls.
Preserve ABD12, recorded controller, dt=1/120, 1260 frames, 5 outer × 10 PCG,
RF, joint DAT8, full VT/EE, target initial and native line search. The native
line-search merit remains common to all cases; this is a transfer experiment,
not a replacement merit derivation. Experimental force recovery must use the
accepted, line-search-scaled displacement. Read dt from the actual simulation.
Extend only the sparse GPU adapter's body basis and local preconditioner to 12D.
The retained FBA entry cannot preserve this line search and is excluded, not
silently run with altered settings. Verify disabled/native equality first.

## Loaded-history decay ablation (experimental, authorized 2026-11-07)
The fixed `--loaded-history-audit` flag compares existing capped FB/saturated
friction with preserving transported positive-normal physical force at frame
entry. Native transport has multiplied that force by alpha*gamma; the adapter
undoes this factor only for a positive normal force, before all experimental
normal/tangent seed calculations. Reject zero decay factors for this intervention.
Keep stiffness/episode decay, zero-force handling, born/lost contacts, projection,
response cap and iteration budget unchanged. Disabled adapter must match native.
Run via the existing heavy-suite or individual sandwich entry; no production adoption.
