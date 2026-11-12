# Early lift: isolated linear accuracy diagnostic

Authorized by the2026-11-07 goal to distinguish solver error/nonconvergence from
the geometry response. Experimental evidence only; no production adoption.

Keep cloth-10, completeVT/EE,target,dt.01,200frames,5outer,RF,searchOFF,loaded
history and force/recovery laws unchanged. Native/disabled5x10 controls run first.
The fixed candidate grid is geometry off/on ×10/100PCG, two repeats each.
The100-slot cell changes ONLY the existing Warp PCG iteration count before graph
capture, retaining RF, preconditioner, stopping threshold and matrix. Record both
the baseline requested budget and actual experimental budget. It is not a5x10
acceptance result. All observations remain queuedGPU copies.

Compare saved identical frozen equations against offlineFP64 sparse direct
solutions. ExtraPCG must actually reduce the error before attributing trajectory
changes to linear accuracy. If the existing early-stop threshold prevents this,
record that limitation; do not silently change it. Independent trajectories are
not exact checkpoint replays. A single-system counterfactual is not a full-motion
causal proof. No new force law, preconditioner, decay or geometry threshold.

For box lift, the fixed same-frame continuation samples frames55/75, two repeats.
Preceding frames and the terminal frame's first five outers remain10PCG. Continue
that SAME frame to1000outers, using100PCG only from outer6 onward; do not advance
physical time or recompute target/prior. Preserve RF and all force/history laws.
Queue selected frozen systems and all accepted endpoints/support forces. A tail
is not a reference until both primal residual and state/force iteration changes
are checked. Never treat a stopped1000outer tail as automatically converged.

Read-only contact-work audit uses the unchanged200frame5x10 geometry-off/on
pairs, two repeats and native/disabled controls. After each accepted outer,
queue recovered row-force contributions at vertices, frozen-normal and tangent
work against actual frame-prior-to-trial and prior-to-anchor displacement, with
plane/contact types separated. Export after the trajectory. No force/target/
iteration change and no host feedback. Use fifth-outer forces for frame energy
and impulse accounting; do not sum all outer works as physical time work.
