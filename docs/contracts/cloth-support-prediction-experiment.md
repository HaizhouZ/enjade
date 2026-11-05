# Cloth support prediction experiment

Experimental diagnostic only; not an approved production workflow.

For the paired stationary-box and plane support scenario, retain identical material, geometry above the support, impact motion, time step, solver budget and contact settings. Compare their predicted soft positions, anchor, per-outer contact response and accepted trajectories. As an isolated diagnostic, apply the existing plane-prediction formula to cloth over the fixed box's top face; this assumes a planar box and is not a general contact algorithm. A second diagnostic starts the soft trial at the first DAT anchor while retaining the original inertia target. Neither diagnostic changes contact laws, production code, or the DAT acceptance algorithm.

Check the original cloth sandwich, ground control, and complete two-gripper grasp; report local oscillation, area change, interpenetration and trajectory changes. A reduced oscillation does not by itself establish physical correctness, equivalence to the unmodified scheme, or suitability for general shapes and moving bodies.
