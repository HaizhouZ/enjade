# Hexahedral FEM/contact coupling

The MPM grid remains a one-point Q1 hexahedral mesh. With grid displacement u, cell F=(I+sum_i u_i g_i^T)S and bulk energy sum_c V_c psi(F_c). Multiplying the velocity objective by dt^-2 gives inertia sum_i m_i/(2dt²)||u_i-dt v_i*||² plus this elastic energy. This is the position-space convention of the existing FEM solve.

For a collision surface vertex s at reference y_s, B_si=sum_c w_cs/8 over the eight corners i of each of its eight center samples. Thus y_s(u)=y_s+B_s u. Surface vertices carry neither independent inertia nor elasticity. For contact force f_s, the grid force is B^T f_s; the grid contact tangent is B^T H_ss B, the grid/body cross block B^T H_sb and its transpose. Virtual work d_u^T B^T f_s=(B d_u)^T f_s and symmetry are required. Contact stiffness cannot simply be added to a nearest grid node.

For the compressible neo-Hookean energy, with A=F^-T and a=mu-lambda logJ:
P=mu F-a A,
H_ij,kl=mu delta_ik delta_jl+lambda A_ij A_kl+a A_il A_kj.
Project this symmetric9x9 constitutive tangent onto PSD for PCG while retaining the exact gradient. Condense to nodes with b_i=S^T g_i. Fixed grid nodes have zero search direction. The node diagonal preconditioner includes the bulk diagonal and sum_s B_si² H_ss (the latter is a block-Jacobi approximation if contacts couple multiple surface vertices).

For fixed B during one physical step, if both trial and anchor satisfy the surface embedding, a common accepted fraction a for all grid nodes and surface vertices preserves it: y_anchor+a(y_trial-y_anchor)=y_s+B[u_anchor+a(u_trial-u_anchor)]. DAT must solve its existing inequalities with this shared scalar ownership, including rigid-body motion; post-hoc taking a minimum of independently solved factors is not generally safe when opening motion pays for another object's closing motion.

Duplicate composite interpolation entries combine into27 distinct grid nodes, with separable weights ((1-f)/2,1/2,f/2) per axis. The existing local assembler temporarily sees a positive auxiliary diagonal on dependent surface rows to produce an invertible local contact block; its inertial gradient and action are subtracted before B^T elimination; the reduced preconditioner uses the contact Hessian without this diagonal, and those rows have zero independent residual/preconditioner. This contributes no surface inertia to the condensed operator.
