# PCG lift outer experiment

User authorized 2026-11-13. Isolated experiment, not a production default.
Use current native center-hold fixture, original controller, FB/no decay,
complete VT/EE, shell half-thickness, current native AOT and RF-PCG inner=10.
Generate one grasp using 5 outer until the controller first enters lift.
At the step boundary save all reachable simulator device tensors, the control
target buffers, simulation time and the complete application controller state.
No artificial force, velocity, stiffness or state projection is introduced.

Validate restoration against the immediate unmodified native 5-outer step:
positions, velocities, body poses, contact histories and ground state must be
bitwise identical. Verify all saved tensor bytes before every branch.
Compare 5, 10 and 20 outer from that same state, with inner fixed at 10.
Keep the same feedback controller; report differences in its realized commands.
Record the first step separately and continue 120 steps (one second) to observe
release and grasp survival. Do not retune the grasp or budgets to obtain success.

Measure actual cloth lift/contact release, ground normal force and separated
loaded vertices, patch movement relative to fingers, controller coverage and
simulation time. Saved force is not proof of accepted-position equilibrium.
Capture accepted positions and plane histories each outer. Preserve initial
state, settings, actual AOT and source provenance. No direct solver is used.
