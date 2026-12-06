# PCG assembly and solve

The dynamics step assembles the current symmetric system in block sparse row
(BSR) form. The precompiled CuTe kernels consume the assembled operator,
right-hand side, and block-Jacobi inverse. See the [step lifecycle](dual-state-local-pcg.md)
for the trial and anchor inputs and [residual forwarding](local-pcg-residual-forwarding.md)
for the inner iteration budget.

1. Prepare material incidence and static block support from the model.
2. Publish current contact support from the live contact slots. Reuse reserved
   row intervals when their active lengths fit. Keep explicit identity and
   capacity checks for row updates.
3. Assemble numeric material, inertia, joint, and contact contributions. Fixed
   coordinates are eliminated from the correction. Loads on free coordinates
   still include the influence of prescribed positions.
4. Solve for the trial correction. The diagonal inverse uses three coordinates
   per soft vertex and six or twelve per dynamic rigid body, according to its
   coordinate representation. The cooperative solve traverses the active row
   entries. Nonfinite or invalid linear solves report a device status.
5. Apply the correction through the trial update. Line search and force
   recovery are downstream of this solve.

The triangle shell and tetrahedral mesh terms use the same BSR assembly
interface. [MPM coupling](mpm-fem-contact.md) contributes through its grid
assembly interface. The batch owns its mutable solver state and graph workspace.

## Optional cloth corrections

`SolverSettings(coarse_modes=k)` uses a Galerkin correction with `3*k`
coordinates. Setup computes the low eigenmodes of the rest-state PD stiffness
on the free cloth vertices with the mass weighting. Compatible worlds reuse
the basis. Each outer iteration projects the current assembled operator onto
that basis and solves the resulting dense system before PCG. The runtime
coarse matrix includes the current contact contributions.

`pd_cloth=True` changes the cloth material assembly independently of the
coarse correction. `pdas=True` uses the previous outer's recovered force
before Coulomb projection to predict the sliding branch for supported mesh
contacts. The predictor resets at each time step. See the
[solver guide](../sphinx/configuration.rst) for user settings and defaults.
