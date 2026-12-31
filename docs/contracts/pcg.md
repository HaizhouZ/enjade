# PCG assembly and solve

All trial directions go through `PCGAlgo.solve()`. The batch owns the
workspace, the iteration budget and the bound operator. See the
[step lifecycle](dual-state-local-pcg.md) for trial and anchor inputs.

## Assembled mesh systems

The precompiled CuTe kernels in `solver/pcg/pcg.py` consume the assembled
block sparse row (BSR) operator, right-hand side and block-Jacobi inverse.

1. Prepare material incidence and static block support from the model.
2. Publish current contact support from the live contact slots. Reuse reserved
   row intervals when their active lengths fit; otherwise grow via a bounded
   buddy arena (with power-of-two row padding and explicit capacity failure on
   exhaustion). Keep explicit identity and capacity checks for row updates.
3. Assemble numeric material, inertia, joint, and contact contributions. Fixed
   and massless coordinates are eliminated from the correction (exact zero
   direction and displacement). Loads on free coordinates still include the
   influence of prescribed positions.
4. Solve for the trial correction. The diagonal inverse uses 3x3 blocks per
   soft vertex and 6x6 or 12x12 per dynamic rigid body, according to its
   coordinate representation. The cooperative solve gathers only valid entries
   into its block cache, preserving ascending column order and never walking
   reserved holes. Single-block reductions publish directly in shared memory.
   For independent concurrent batches, the shared matrix cache budgets for at
   least two CTAs per SM when device thread limits permit. Nonfinite or invalid
   linear solves report a device status and prevent state acceptance.
5. Apply the correction through the trial update. Line search and force
   recovery are downstream of this solve.

The triangle shell and tetrahedral mesh terms use the same BSR assembly
interface. Each contiguous BSR batch owns its mutable solver state.

## Compact grids and section coordinates

[MPM coupling](mpm-fem-contact.md) and Cosserat sections bind the CuTe DSL
kernel in `solver/pcg/resident.py` to the same solve entry point. A cooperative
launch owns the entire recurrence, including convergence checks, residual
forwarding and reductions. MeshBudget shares a resident wave across worlds.
Grid-stride passes visit every active row even when only one block is available.

The matrix-free grid product applies inertia, hexahedral tangents, contact
terms and material links. Mixed products include the FEM, contact and rigid
BSR rows. Each section has six independent coordinates. Its contact markers
receive the lifted direction before the product and return forces and moments
after it. All contributions share the same PCG scalar reductions.

Parallel cyclic reduction (PCR) applies the section preconditioner. When
there are spare blocks, they apply block Jacobi to the other rows while the
chain is factored. The groups synchronize before publishing the new direction.
Independent rods without contact solve the chain directly with the same PCR
levels. Compact row identities can change between frames, so the solver
resets history before the first Newton sweep.

## Pressure

ST-FLIP uses a separate MAC pressure operator in `domains/fluid/pressure.py`.
Jacobi and polynomial preconditioning both run within one cooperative
pressure solve per fluid iteration. Two-way feedback occurs at the
fluid-solid coupling boundary.

## Residual Forwarding (RF)

The [projected recurrence](../math/residual-forwarding-experiment.md) runs
inside the preconditioned conjugate gradient kernel:

- Each physical step resets RF history to zero.
- Each outer evaluates $Ae$ from the current BSR, seeds with
  $e (e^\top f) / (e^\top A e)$ (zero when history is zero), and runs
  `inner - 1` projected PCG updates. For positive $\rho$, save the next
  unfinished direction divided by $\sqrt{\rho}$.
- With RF disabled, the same PCG consumes zero history and runs `inner`
  standard PCG updates.
- Retains FP32 arithmetic, the $2^{-40}$ body residual mask against the
  original preconditioned RHS norm (not applied to soft-only worlds), and full
  rigid block inverses. All RF history, residual, and workspace buffers
  participate in graph capture and reset.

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
