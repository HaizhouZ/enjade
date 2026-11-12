# Loaded contact geometry response (isolated experiment)

User2026-11-07 requests full-trajectory verification after the load-dependent
linearization audit. Not a production change or exact full dual-state Newton.

1. Use existing cloth-10 fixture, target initialization,200frames,dt.01,5x10,
   RF on, searchOFF, fullVT/EE, currentAOT. Preserve positive loaded history,
   FB capped response and repaired friction exactly as existing comparison.
2. Run native/disabled controls, unchanged FB reference, disabled geometry
   adapter, then two enabled repetitions. No manual parameter tuning.
3. At each PCG entry assemble the PSD upper bound of the normal loaded geometry
   stiffness on the current anchor's closest-feature branch. Project its point
   coordinate blocks through the existing generalized displacement maps. Add it
   to the matrix and block diagonal, with no new RHS force or multiplier change.
4. Existing10-slot RF-PCG, force recovery, projection, DAT,history and commit
   remain unchanged. The extra matrix is a zero-step quadratic surrogate;
   it changes the step but not force evaluation at zero step. This is not a
   complete anchor/trial Jacobian: anchor responsiveness is approximated by
   the existing displacement map, and derivative of DAT is not included.
5. Test disabled adapter identity, independent local matrix/derivative oracle,
   and full motion/support/force histories. Report failures/locking/regression.
   No acceptance from completed run alone. No Franka until sandwich qualifies.

GPU sparse rows only; asynchronous observations exported after stepping.
No dense runtime matrix, extra physical iteration, force decay or new cap.
