# MPM Lite elastic grid integration

Reference: https://arxiv.org/html/2602.07853v1 equations1–17. Particle rest volumes Vp, masses rho Vp, histories Fp and velocity gradients Gp are carriers; all integration quadrature is at cell centers. P2C trilinear weights conserve mass, first moments and extensive stress. Transfer affine momentum m(v+G(xc-xp)); center-to-node weights1/8 and gradients gi=(2bi-1)/(4h) in3D. Return velocity and velocity gradient by the same trilinear interpolation, without a new particle-centered force solve.

First material: compressible neo-Hookean psi(F)=mu/2(||F||²-3)-mu logJ+lambda/2(logJ)², J>0. Kirchhoff stress tau=mu(FFᵀ-I)+lambda logJ I. This is a valid isotropic material instance of the paper's general formulation; it is not the paper's split neo-Hookean example or Hencky law.

Stress reconstruction: tau=U diag(ti) Uᵀ. Let z=lambda logJ. Then bi=(ti+mu-z)/mu>0 and sum(log(bi))-2z/lambda=0. The left side strictly decreases on z<min(ti+mu), from positive infinity to negative infinity, giving a unique SPD B for lambda>0. Reconstruct S=U diag(sqrt(bi)) Uᵀ, so tau(S)=tau. Forlambda=0, bi=1+ti/mu directly (positive input required). Numerical bounds/iterations and residual tolerance are recorded with implementation validation.

The retained grid potential and joint BSR solve are defined in [MPM/FEM contact](mpm-fem-contact.md). There is no standalone node-wise grid integrator.

Load Gc=sum_i vi giᵀ and vc=sum_i vi/8, then Gp=sum_c wcp Gc and vp=sum_c wcp vc. The original particle position update is xp+=dt vp and Fp=(I+dt Gp)Fp. In particle-contact mode, the accepted four-corner contact positions replace that position update, as defined in mpm-fem-contact.md; particle velocity is (x_new-x_old)/dt, while G and F retain this center-gradient transfer. Positive cell reference/update does not prove positive particle update; check particle determinants and domain separately.
