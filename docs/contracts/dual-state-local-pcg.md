# Dual state with PCG

The production step keeps an **anchor** for contact geometry and a **trial** for
the dynamics iterate. Both advance within one call to `Simulation.step()`.
The same order applies to eager and captured stepping.

1. Start the anchor and material prior at the previously accepted state. Start
   the trial at the inertial prediction. Apply prescribed targets through the
   kinematic state transitions and reset the PCG residual history.
2. For Hybrid DAT or global CCD, search the motion from anchor to trial before
   the first dynamics update and keep the anchor at its starting state. The
   ordinary DAT path also accepts an initial portion of the inertial trial.
3. Refresh contact geometry at the anchor and assemble material, joint and
   contact response terms for the trial. Warm-start contact response on the
   first outer iteration. The [PCG solve](local-only-pcg.md) advances the trial,
   using the [line search](trial-linesearch.md) when enabled.
4. Recover the contact force from the frozen linear response evaluated with the
   applied displacement. Project the recovered normal and tangential forces
   according to the [contact law](contact-complementarity.md). Advance the
   anchor with the configured [geometric acceptance](dual-state-dat-acceptance.md).
   Keep the dynamics trial intact through geometric acceptance.
5. After the configured outer iterations, commit the anchor and compute velocity
   from the accepted displacement over the time step. Retain physical contact
   history for the next step.

For articulated bodies, the [joint component](robot-articulation.md) owns the
joint frames, constraints and drive states. Collision proxy positions follow
their body pose. A failed solve or acceptance reports a device status and
rejects the step.

## Optional refinement

`SolverSettings(refinement=True)` enables the refinement schedule for
joint-free mesh FEM scenes, including joint-free ABD rigid bodies. It uses
scalar DAT. For a 20-outer schedule it refreshes force-contact geometry and
the bulk tangent on corrections 1, 5, 9, 13 and 17. Intervening corrections
reuse those quantities and recompute the loads and contact response. Each
acceptance still checks swept VT/EE coverage. See the solver settings for
supported combinations.
