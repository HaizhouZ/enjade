# Plane history support during diagonal reproduction

Isolated diagnostic, not a production default or completed vibration fix.
User requests reproduction of the historical quiet all-contact diagonal result
under sole inertial-target initialization and unchanged FP32/5x10 budget.

Observed witness: historical first-frame lower box bottom 0.0004999996 m,
current 0.0005000001 m. At the next frame the strict geometric plane admission
drops all four current lower-box rows. Its first outer descends approximately
0.981 mm; the historical supported box descends approximately 0.001 mm.
This is an observed branch discrepancy, not a proven cause of late vibration.

One intervention: retain an already admitted rigid-plane row when the existing
physical history still has positive normal force and its native AL normal
response at the current point is positive. Use the original stored penalty and
prior-depth rule, with no added distance tolerance. Admit the union with native
geometric admission; never remove native rows or alter mesh VT/EE selection.
Fixed planar fixture only, stationary plane, nonanalytic 6D proxies, one substep.

After historical frozen-force writeback, evaluate a geometrically retired row
using that recovered force and the native post-dual penalty. Retain its active
flag and update its physical prior depth. At frame prediction, if native geometry
retires an active supported row, apply the same existing alpha*gamma force decay
and max(initial,gamma*k) penalty warmstart exactly once, then retain it. No extra
solve, changed preconditioner, changed coefficient scale, or displacement update.

Use run_diagonal_reproduction.py --plane-history-support. Run native and disabled
publisher/support hooks first, requiring full native trajectory equality. Then
run the historical diagonal response with support disabled and enabled, keeping
all settings and observation hooks identical. Save each admitted row, prior and
published force/penalty/depth, positions, and trial/anchor trajectory. Check mesh
history, all trial/anchor positions and native active rows are unchanged by the
support publication. Fresh output, current AOT and independent frozen-force
verification are required. Failure excludes this single intervention's
sufficiency; quiet flat output alone does not pass the sandwich suite.
