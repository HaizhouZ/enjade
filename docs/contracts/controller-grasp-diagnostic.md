# Controller-only grasp diagnostic

Isolated experiment requested by the user; not a production default change.
Keep current native FB and existing shared-minmap-scale contact laws fixed,
target initial guess, full VT/EE, retained physical history, no cap/decay,
dt1/120 and5x10. Run420frames from the same fixture. No AL control.

For each law run original controller, finger drive kp×4/kd×2, extra closure,
and their combination. Extra closure subtracts1.3mm per finger times the
original closure fraction clip((.025-target)/.0247,0,1); initial target and
arm trajectory remain identical. Negative final target is a commanded preload,
not prescribed interpenetration. Preserve joint limits and collision handling.
Record actual target arrays, joint gains, effective model and loaded AOT.

Before candidates, compare original FB with identity controller intervention:
require complete q/poses/commands and accepted alpha equality. On mismatch stop
and retain evidence. Never change budget or contact settings for a passing run.
Report fixed material point height, cloth maximum height, holding through
frames300–320, and synchronized oblique video. First-grasp outcome alone is
not a solver accuracy or full folding acceptance. Publish failures as failures.
