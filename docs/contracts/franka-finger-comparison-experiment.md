# Matched Franka pure-finger diagnostic

Experimental comparison authorized by “查。拿纯双指对比”; not a production algorithm or default.

1. Build the retained Franka scene and verify all saved baseline model arrays and motion references against the current inputs.
2. Preserve the soft model, contact settings, Panda finger shapes/masses/inertias and both finger joint frames/drives exactly. Remove seven arm bodies and their joints; retain the original merged hand as a kinematic parent with its original geometry. Remap the two finger joints only. Dynamic finger states remain solver outputs.
3. Use nominal hand forward kinematics from the unchanged joint reference as the prescribed hand target. An optional second condition replays the measured baseline hand poses; label the two conditions separately. DAT still accepts the kinematic target, so measure actual tracking error.
4. Run300steps at dt1/120,20outer×5 actions withRF and unchanged contact/material data. Save actual states, controls, contact multiplier diagnostics, strains and all baseline gates. No increased budget, material tuning or altered solver.
5. Compare close/preload/lift/hold with the saved full-arm run. Nominal reference matching alone does not isolate dynamic arm coupling because actual hand tracking may differ. The measured replay narrows this confound; removing arm collision geometry is another explicit difference.
