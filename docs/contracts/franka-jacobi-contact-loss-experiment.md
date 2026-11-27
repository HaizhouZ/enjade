# Experimental Jacobi grouping comparison

On the archived Franka first-lift checkpoint, compare native per-coordinate and per-owner feasible steps with grouping restricted to cloth or to ABD. In each original inequality, sum the signed contributions within each group and budget only positive group contributions against the remaining slack. Apply the most restrictive bound from all rows touching that group. Ungrouped coordinates each receive a separate bound. Use the same physical caps, final dual, 16 intermediate sweeps and original publication checks. Check both limiting grouping cases against the existing implementation. Diagnostic only.

## Reversible component update (experimental)

Keep eight simultaneous sweeps, the input LP, acceptance bounds, and final dual solve. Preserve the first sweep for a paired comparison. In subsequent sweeps form a box-clipped objective step in normalized coordinates, project that proposal onto violated row halfspaces, average incident corrections, and certify the resulting signed displacement with the existing conservative row budget. The one-half normalized objective step is an experimental choice. Apply the budget to both signs. No convergence claim or production adoption.

The selected Franka lift uses maximal-coordinate scalar joint DAT for prediction and the first four corrections, with native point DAT in those corrections. The fifth correction accepts the current trial using the full spatial dual simplex, with independent cloth and ABD components and the displacement objective. Publish that solution directly and commit the frame. The recorded controller, FB configuration and number of corrections belong to the scenario.
