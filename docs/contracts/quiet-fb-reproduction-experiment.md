# Quiet FB reproduction — isolated experiment, not production

Authorized outcome: reproduce the historical whole-trajectory low cloth vibration.
Fixed scene: surface-flat-base-mass10, cloth half thickness .5mm, target initial,
200 frames, dt .01, 5 outer × 10 PCG, full VT/EE, ordinary DAT. Current native
and pcg artifacts only. No cap, no loaded-force decay for FB candidates. No GMRES.

1. Snapshot sources, loaded artifacts, actual model/settings and initial states.
2. Run native AL and disabled adapter once; require complete trajectory equality.
   These are adapter controls, not candidate low-vibration results.
3. Run retained fb_uncapped_loaded_history twice and physical-force all-FB Warp
   twice, unchanged Options. This compares complete law/history blocks, not one
   factor. Old branch preserves its mapped normal plus projected saturated
   tangent; do not secretly replace its adaptive tangent penalty or initialization.
4. Run native physical FB/no decay twice separately as current reference. Native
   reference differs in backend; do not attribute its difference to one equation.
5. Verify equal numerical model arrays/initial geometry/solver budgets. Record
   intended contact-form/history-policy changes. Keep failures without retries.
6. Report frame0 onward at identical camera and spatial scale, including a cloth
   only view with rigid occlusion removed, no displacement magnification. Report
   all four50-frame windows, cloth height traces, max step and second difference,
   shape and world height ranges, and upper support. None alone proves stability.
   Original147/148 raw outputs were deleted; no bitwise historical identity claim.

Only run_production_update.py --quiet-fb-reproduction-batch/report/--quiet-fb-reproduction-case
are executable interfaces. Fixed case names are legacy and native-reference;
helper quiet_fb_reproduction.py is not an entrypoint. No production changes,
manual variable changes, additional iteration budget, or automatic Franka.

Follow-up fixed frame-entry diagnostic (139): add the existing historical160
fb_uncapped_loaded_history_zero_frame variant, two repetitions. Only
frame_normal_seed1→0 changes against old mapped-frame baseline; physical history
storage, outer remapping and tangent history remain unchanged. This tests an
existing historical successful setting, not adoption or arbitrary retuning.
The additional flag --quiet-fb-frame-seed-batch produces a fresh complete batch.

Native reconstruction (140): use the current native sparse solver and diagnostic
shared response JIT with old normal physical-force inversion (24 bisections,
w*p=L), F=w*(p+phi/d), K=w*w/d, d=1.01c+.01w*w*s, and existing adaptive-kt
projected/saturated tangent using the current normal predictor. No copying normal
derivatives to tangent. Preserve physical history through native no-decay
transport. This reconstructs old local algebra, not old episode birth/FP32
transport or a bitwise archived execution. Check GPU formulas independently,
then nativeFB/disabled complete equality and two reconstructed repeats. All other
138 conditions fixed. --quiet-fb-native-reconstruction-batch is the sole new entry.

Historical impact reproduction (141): replay the147 uncapped recipe on CURRENT
AOT: heavy_support cloth-10, fb_cap_loaded_history with cap override0, queued
contact-work observation enabled as in147. Native/disabled complete control,
then exactly two200-frame repetitions. No new contact algorithm/intervention.
Compare actual options/model/initial state to saved153 and its original q;
153 is adjacent surviving evidence, never a substitute for deleted147 raw data.
Measure actual upward cloth displacement from preimpact frame10, one-frame
upward steps and height above the actual lower surface, including frames0–40.
Render original153 and new trajectories with identical cameras/time without
displacement exaggeration; identify whether historic detail rendering omitted
the impact, without asserting that this explains unavailable147 footage.
Entry: --quiet-fb-historical-batch/report, helper quiet_fb_history is not executable.

Read-only current-impact diagnosis (142): sole --quiet-fb-impact-audit entry runs current native FB reference200frames then identical reference with queued GPU observation for first40frames. Original140 source/AOT hashes and complete q/trial/anchor/body_pose must match. Record physical row IDs, weights, frozen force/H, normal/history/parameters, recovered physical force and pre-PCG/pre-DAT/post-DAT motion. Export after stepping only. No changed response, history, budget, collision or control. Analyze actual momentum and normal work, not F/mg alone; preserve failures.

User follow-up: specifically test why line search does not prevent overshoot. --quiet-fb-impact-linesearch-batch adds the sole intervention linesearch=False/True with the existing fixed nine candidates/Armijo/Gauss rule, no cap, no decay, identical200frames/5x10/currentAOT/target/model. Both use queued row observations; off must reproduce140/143 exactly. On records all candidate works/errors and alpha. This is diagnostic, not production adoption; assess positive normal work on accepted physical motion separately from merit descent before DAT.

User-authorized lowered normal response (147): only normal FB epsilon .01→.1 in d=(1+epsilon)c+epsilon*w²*s, F=history+phi/d,K=w/d. Zero-gap loaded gain100/s→10/s. Keep residual/compliance/tangential FB/physical histories and final Coulomb projection unchanged; no cap. Use shared projected_force override coherently in native assembly, force-work search and recovery; current AOT bulk/PCG, no alternative solver. Disabled override must exactly match146on full200frame trajectory, model/initial conditions fixed, original5x10 and target. GPU formula oracle checks force/curvature and same-input unchanged tangent. Automatic --impact-normal-gain-batch/case/report entry only; isolated child per law. Record compiled sources/hashes and failures. Report full motion, force and actual geometric thickness clearance; no claim success solely from lower force. Not production adoption.

Minmap gain follow-up148: actual native normal_form=minmap, normal d=(1+epsilon)c+epsilon*w²*s with epsilon.01 vs.1, active K100/s vs10/s. Existing minmap saturated projected tangent retains its adaptive penalty and Coulomb law; changed normal predictor may change saturation naturally. Replace normal_complementarity in direct minmap force-work search too, not only projected_force. Native/disabled must match full trajectory and inputs; same147fixed settings. --impact-minmap-gain-batch/case/report are sole entries; helper not standalone. No FB/minmap equivalence claim: their tangent laws differ. Diagnostic only, no adoption.
