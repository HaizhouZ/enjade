# Franka Panda cloth grasp

Authorized by “清理代码 实现franka 抓布” and the2026-10-06 correction rejecting the20×10 budget and unstable cloth. The example uses native articulated rigid bodies, cloth, PCG/RF, AL and DAT; no prescribed dynamic poses or cloth attachments.

## Scene and control

Construct the cloth through the [shell material API](shell-material-api.md), with physical inputs from `configs/franka/cloth.json`. Material conversion belongs to the library; the example must not directly modify material arrays. This API migration retains the values and motion below.

Use the licensed Panda asset with a fixed base, seven dynamic revolute arm joints and two dynamic prismatic fingers. Keep source collision geometry/inertias; fixed wrist/hand links merge through the generic URDF contract. The derived asset explicitly replaces the source finger mimic declaration with independent drives. This is not an exact mechanical mimic implementation. No joint limits are enforced; nonadjacent robot/cloth collisions remain active.

The unpinned37cm square cloth has41×41 vertices, areal mass0.16kg/m², membrane modulus200N/m, Poisson ratio0.25 and bending rigidity7.111111e-7N·m. Elastic coefficients match the preceding flexible-cloth demo; this is not the original high-stiffness cloth benchmark. Native metric-rate membrane dissipation uses viscosity mu×0.001s; hinge-rate damping uses hinge stiffness×0.01s. These are explicit material choices, not a measured fabric calibration. Contact damping remains zero. Contact radius0.5mm, margin1mm, friction1.6, plane friction0.7, initial stiffness1600 and beta1000 remain unchanged.

Arm drives use implicit joint PD800/40 plus sampled gravity feedforward; fingers use implicit PD1000/18.8 and symmetric references. Source IK configurations define a reference path only. Retain the original GRASP reference; the raised-height diagnostic did not solve the full scenario and is rejected. The retained controller is joint PD, not the rejected sampled Cartesian impedance or force-control prototypes. Verify initial FK and gravity effort against independent potential-energy differences.

User's fixed-budget correction2026-10-06: use the original cubic smoothstep reference path, rest until0.2s, approach until0.8s, closure until1.2s, preload until1.5s, lift until2.0s, hold until2.5s. Default dt=1/120s,20outer×5 matrix actions withRF,300steps; RF consumes one of the five actions as in its existing contract. No extra physical substeps or slower command schedule. Hold material/configuration fixed during the first budget test. This target is pending full scenario verification; the earlier4.6s10×10 result is not evidence of passing it.

## Ordered execution

1. Validate scene/FK; save model, references, parameters and source identity.
2. Set native joint controls from the reference and measured gravity load. Never write dynamic poses.
3. Advance the native coupled solver. The dual-state starting iterate uses [plane-aware initialization](plane-contact.md); physical prior and inertial target remain unchanged.
4. Save accepted vertices/poses, actual joint controls, contact load components, strain, motion energy and joint errors. On failure preserve the prefix with the failed frame; never present it as a complete pass.
5. Evaluate the full trajectory and hold interval, then render accepted states at physical playback speed with full-arm and grasp-detail views.

Existing acceptance limits remain: full duration, finite state, no below-ground vertex beyond20μm tolerance, grasp patch height>50mm throughout hold, both finger normal-load sums>1mN, maximum length-scaled anchor joint error<1mm, and full-trajectory absolute edge strain<25%. During hold require opposing outward normal loads>10mN on both fingers and finger-center drift<1mm. A summed normal load alone does not establish an opposing grip.

Report pre-contact motion and equal-duration hold-window motion separately. Improvements from initialization, material dissipation and slower commands must not be attributed solely to a solver change. Contact multipliers are finite-budget diagnostics, not certified converged forces; passed scenario checks do not prove arbitrary-scene robustness.

The startup maximum-speed acceptance check is removed by the2026-10-28 user decision accepting the measured micrometre-scale startup noise. All other acceptance limits above remain.
