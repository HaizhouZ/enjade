# Hexahedral FEM/contact coupling

The MPM grid remains a one-point Q1 hexahedral mesh. With grid displacement u, cell F=(I+sum_i u_i g_i^T)S and bulk energy sum_c V_c psi(F_c). Multiplying the velocity objective by dt^-2 gives inertia sum_i m_i/(2dt²)||u_i-dt v_i*||² plus this elastic energy. This is the position-space convention of the existing FEM solve.

For a collision sample s at reference y_s, choose the closest Cartesian grid plane among the three axes (ties prefer x, then y, then z); together with the containing cell in the two remaining axes this identifies one grid face. Let the tangential cell coordinates be a,b in [0,1]. Its four corners have weights B_s=((1-a)(1-b),(1-a)b,a(1-b),ab). Define y_s(u)=y_s+B_s u, retaining the reference normal offset from the grid face. The map reproduces translations and tangential affine variation; it does not reproduce general affine normal variation at an off-face sample. Face selection and weights remain fixed within a physical step.

Surface vertices carry neither independent inertia nor elasticity. For contact force f_s, the grid force is B^T f_s; the grid contact tangent is B^T H_ss B, the grid/body cross block B^T H_sb and its transpose. Virtual work d_u^T B^T f_s=(B d_u)^T f_s and symmetry are required. This is a four-corner contact discretization, not a truncation of the former27 weights. In particle-contact mode, x_new is the accepted four-corner sample and v_new=(x_new-x_old)/dt. The Lite center gradient still supplies G and F history; it is not redefined as a face-tangential derivative. This kinematic consistency does not establish equivalence to Lite center velocity transfer or momentum conservation for the changed contact discretization.

For the compressible neo-Hookean energy, with A=F^-T and a=mu-lambda logJ:
P=mu F-a A,
H_ij,kl=mu delta_ik delta_jl+lambda A_ij A_kl+a A_il A_kj.
Project this symmetric9x9 constitutive tangent onto PSD for PCG while retaining the exact gradient. Condense to nodes with b_i=S^T g_i. Fixed grid nodes have zero search direction. The node diagonal preconditioner includes the bulk diagonal and sum_s B_si² H_ss (the latter is a block-Jacobi approximation if contacts couple multiple surface vertices).

For fixed B during one physical step, if both trial and anchor satisfy the surface embedding, a common accepted fraction a for all grid nodes and surface vertices preserves it: y_anchor+a(y_trial-y_anchor)=y_s+B[u_anchor+a(u_trial-u_anchor)]. DAT must solve its existing inequalities with this shared scalar ownership, including rigid-body motion; post-hoc taking a minimum of independently solved factors is not generally safe when opening motion pays for another object's closing motion.

Each sample references exactly four distinct coplanar grid corners with nonnegative weights summing to one. The dependent surface has exactly zero independent inertia. Evaluating each contact with this composed Jacobian gives the corresponding reduced gradient and tangent without introducing auxiliary inertial terms.

The same PSD projection can be evaluated in the singular-vector basis F=U diag(s) Vᵀ.
The three diagonal modes U_i V_iᵀ have symmetric coupling
D_ij=mu delta_ij+lambda/(s_i s_j)+a delta_ij/s_i².
Each off-diagonal pair has orthonormal modes (U_i V_jᵀ ± U_j V_iᵀ)/sqrt(2),
with eigenvalues mu ± a/(s_i s_j). Clamp the eigenvalues of D and these six scalars
at zero, then rotate back. This is the identical nine-dimensional spectral projection,
not a changed constitutive approximation. A one-sided three-column Jacobi SVD avoids
forming FᵀF and losing small singular values by subtraction. Validate against an
independent dense eigendecomposition, including rotated, repeated and anisotropic stretches.
