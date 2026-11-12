# Pure cloth comparison with upstream FBA

Authorized 2026-11-13; isolated experiment, no production changes.
Use upstream PranaLabs/newton commit
0d6bb6faa7c4a8820176bccad7c26b665ca6b553, not the retired local FBA rewrite.

Use the same 41x41 alternating triangle mesh, side0.37m, thickness0.0002m,
density800kg/m3, Poisson0.25 and Young1e6Pa. Add a100x Young case to inspect
high stiffness with the SAME parameters in both engines. Keep bending modulus
3.5555549402488396e-5Nm, disable material damping in both. The sheet stays in
the XY plane, gravity is (0,-9.81,0), all top edge vertices pinned. There are
no ground, robot or self contacts. This is an in-plane hanging/stretch test;
it cannot certify bending, friction or Franka performance.

The same area-lumped physical masses, initial positions, zero velocities and
triangle connectivity are exported once. Vertex uses its native stable
Neo-Hookean membrane, five outer/ten inner RF-PCG, linesearch enabled, dt1/120,
one substep. FBA uses its upstream Neo-Hookean model, five PD iterations and
native prefactored bulk inverse. Set its triangle mu=Eh/(2(1+nu)) and
lambda=Eh*nu/(1-nu^2). Retain its automatic small-strain gauge; explicitly
record it. Do not claim the nonlinear constitutive laws are identical.
FBA pin stiffness1e12 is recorded and actual pin drift checked. Both bend
models are inactive at an exactly planar state; check out-of-plane drift.

Run120steps, record all positions and velocities plus phase timings. Native
repeat at Young1e6 must match the first native trajectory exactly. No candidate
Vertex solver is installed; the repeat is the unchanged production control.
Report bottom displacement, mean displacement, triangle singular strains,
velocity, pin error and full shapes. No iteration escalation to pass.
Timing excludes initialization/JIT when possible, explicitly labels eager
host overhead, and is not equal-work/equal-time solver acceptance. Record
source hashes, fixture, actual settings and current Vertex AOT. Preserve failures.
