# FB tangent radius stage — isolated diagnostic

User-authorized slip investigation after159. Keep both normal and tangent FB,
their compliance,regularization and history. Change ONLY the radius used for
the tangent radialFB coefficient from mu*max(history_fn,0) to
mu*max(current_normal_affine_intercept,0). This intercept is evaluated at the
current linearization point by native normal_complementarity. Do not substitute
normal derivative, change friction coefficient, overwrite history, seed/reset
forces, change final projection or add new state. Keep original tangent ft.
All force/curvature/search/recovery evaluations share the candidate function.

This is a staggered evaluation variant, not the exact coupled Jacobian and not
a proof that the intercept equals final accepted normal force. It can also
reduce the radius when the intercept falls. At normal roots Fn=history_fn it
must reproduce original FB tangent. No production adoption before validation.

GPU formula check: native normal force/curvature bitwise unchanged, tangent
equals original radialFB evaluated with same ft and selected radius; both
positive and negative intercepts,static/sliding and anisotropicst. Current
rigid/cloth25/80%300frame5x10clamp,target,history,no cap/decay,completeVT/EE,
current AOT. Native/disabled80%permodel controls exact.
Current follow-up uses the installed physical-radius birth/within-step retention
repair; do not require equality to pre-repair160. Add native/disabled/candidate
rigid4xpressure at the same absolute80% pull used in174. Require the current
native4xpressure trajectory to match174. Preserve all original1x cases; no
baseline or budget tuning. Reports compute conclusions from this run, never
reuse162 numerical conclusions. Record full-load relative vertex motion and
unloading vertical motion/force peaks as well as coverage and center drift.
Save current frame140outer1/5 contact inputs/recovery/geometry for direct local
coefficient comparisons, queuedGPU only. Keep actual-motion/coverage/preload
criteria and automatic report/video. No Franka unless smallcase passes.
