# Franka second-grasp state controller

User-authorized application controller. The first fold retains its recorded
joint targets through frame600. The second fold observes accepted cloth vertices
and body poses before each physical step. It only writes joint target inputs;
no force/history/position/velocity or solver-setting interventions. Native GPU
physics, live GPU gravity feedforward, 5 outer ×10 PCG, dt1/120, shell half-thickness
0.1mm, full VT/EE and DAT remain unchanged.

## States

1. Wait for open fingers and a settled current material patch after the first
   fold. Search the material neighborhood of the existing second-fold region in its
   actual geometry. Choose the position covering the most vertices in the pad
   interior, with ground clearance; retain those material identities for feedback.
2. Approach above that patch, then descend to center it in the pad interior.
   Recompute the position from current cloth geometry, respecting ground clearance.
   Transition only when accepted hand position and pad coverage satisfy the gates.
3. Close at bounded target speed. Once commanded closure, actual aperture below
   12mm, and multiple material vertices inside the pad are observed, start transport
   immediately. No additional closure-speed settling or probe-lift wait. These are
   controller grip-entry predicates, not proof of static friction or physical success.
4. Transport directly to the placement point along the fold arc over 2 seconds,
   using the recorded controller's cubic smoothstep angle (zero endpoint velocity).
   Advance every timestep, independent of tracking
   error and transient pad coverage. Never pause and resume to wait for cloth.
   Selected-material coverage remains a diagnostic throughout transport; loss of
   these selected vertices from the pad does not establish loss of every contact
   and does not interrupt the trajectory.
5. Open after actual hand arrival at the placement point. Cloth placement and
   selected-material coverage remain observations, not gates that wait for cloth
   to catch up. There is no separate slow lowering stage.
   Retreat only after actual opening. Finish on actual retreat arrival.

Host-side geometry observation and seven-joint IK are application control, not
part of native physics or a claim of GPU policy throughput. During transport and placement stages, an application Cartesian integral correction tracks
the desired hand position (gain2/s, maximum10mm per coordinate); it changes joint
reference positions through IK, not joint drive gains or physical state. Command speed bounds,
state position/coverage tolerances, stable-frame counts and timeout are explicit
controller configuration in the run record. Time parametrizes command ramps;
elapsed time alone never authorizes initial grip or release; once grip entry is
observed, time advances the transport trajectory continuously. Timeout reports
failure and holds, rather than advancing to pretend success. No attachment,
friction/gain increase, solver fallback, or automatic reset.

The existing allowlisted runner exposes this controller explicitly. Disabled
mode keeps the original recorded target path. Preserve actual model, state,
command sequence, transitions, observations, original input and current AOT in
fresh outputs. Check disabled behavior and geometry/state predicates, then run
the complete state sequence and render an oblique video. Physical success is
reported separately from finite execution and completion of the command sequence.
