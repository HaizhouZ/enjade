# Franka pouring liquid — 2026-10-07

User: “你改成franka拿着一个水杯倒水倒另一个”.

- [ ] Connect native articulated rigid bodies to the existing MPM joint contact solve.
- [ ] Build a Franka-held source cup and stationary receiving cup; execute tilt/return using joint drives, with actual MPM liquid contact/flow.
- [ ] Verify joint/contact state, volume/domain validity and transferred liquid; preserve failures and raw trajectories.
- [ ] Render the saved arm/cup/liquid motion with the existing studio renderer quality and publish a video.

References: contracts/mpm-lite.md, contracts/mpm-fem-contact.md, contracts/robot-articulation.md; math/mpm-fem-contact.md, math/mpm-liquid.md, math/robot-articulation.md. Scene starts with an established rigid grasp represented by a fixed hand/cup constraint; pickup and frictional grasp acquisition are not part of this request. No liquid motion is prescribed. Keep20×5 budget; disclose physical time step and weak compressibility. Existing bag demo remains accessible.

Initial runs identified scene/coordinate defects: IK principal-angle mismatch in the initial drive target; a folded IK branch intersecting link5/hand; a1mm source-cup/finger overlap. The corrected side grasp is centred between the fingers and uses an unfolded initial IK branch. The subsequent full path retains native joint drives, with velocity feedforward; joint limits remain disabled in the solver.

After those repairs, the source genuinely empties, with joint errors of order3µm. At first receiver impact DAT latches32: saved `franka-pour-dat-probe/failure-dat.npz` identifies VT404, particle16009 against receiver vertices16634/16638/16630. All four points have exactlyz=.0495 in FP32; FP64 closest distance is0. The cached normal becomes horizontal, with cross-side gaps down to-.04794m. This is loss of separation through repeated FP32 anchor publication, not a robot drive error. Add a conservative publication-roundoff reserve to existing gap budgets, using the existing8e-7 coordinate scale, without relaxing invalid-geometry checks or changing contact forces. Verify repeated approaches and native relative-motion invariants before accepting the pouring run.

## Scope correction after user time complaint
Dynamic articulation trials did not produce a valid complete pour: large joint errors remain unresolved, including at increased/decreased joint penalty and smaller dt. Stop these trials. Deliver the requested visual demo with explicitly labelled kinematic Franka/cup targets and physically solved MPM liquid/contact; do not claim dynamic grasp success.

## Kinematic demo result
Command: .venv/bin/python examples/franka_pour.py --output results/mpm-lite/franka-pour-kinematic
260 frames / 4.333 s completed without native error, simulation loop 25.789 s. At frame 260, source 0, receiver 572/572, outside 0; mean J 0.998213, min J 0.897202, max J 1.053222. Native accepted joint-frame error 5.77e-8 m. This validates kinematic demo transfer, not dynamic articulation; the dynamic failure ticket remains open. Render saved particles and accepted body poses.
