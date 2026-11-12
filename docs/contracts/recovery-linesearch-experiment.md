# Recovery-consistent line-search experiment

Isolated experiment authorized by user “做”, 2026-11-06; not production adoption.

- Keep native assembly, frozen force recovery, history, complete VT/EE, target
  initialization, RF, DAT and 200 frames at dt=10ms, 5 outer × 10 PCG.
- Replace only contact work evaluation in the existing candidate search.
  Let d be its frozen relative-point direction, f the assembled force and H its
  assembled response. Integrate minus projected (f-t H d) dot d from 0 to alpha.
  Add alpha f dot d minus alpha² d dot H d / 2 to replace, not double count,
  the contact part already present in the global quadratic model.
- Use the existing normal/nonnegative and Coulomb-disk projection. No nonlinear
  reevaluation at candidate geometry, new damping, force cap or softening.
- Preserve native candidate amounts, Armijo test, reduction and direction scaling.
  This is directional work, not a global conservative friction potential and not
  a certificate for the subsequent DAT or committed trajectory.
- Instantiate an isolated subclass of the current search kernel and compile only
  the sandwich terms variant. Native AOT remains untouched. Disabled experiment
  compiles the unmodified terms and must match native physical arrays/alphas.
- Independently check the FP32 integral against offline FP64 force quadrature,
  including unloading, sliding, zero response and slanted normals. Freeze all
  inputs/AOT and record the experiment source and generated kernel.
- Run native, disabled, candidate, then an independent repeat. Report same-scale
  video, motion and zero-step counts. No Franka before sandwich acceptance.
