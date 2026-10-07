# Experimental frictional sand relaxation
Reference for the pressure-dependent yield cone: Klar et al., Drucker-Prager Elastoplasticity for Sand Animation, 2016, https://www.math.ucdavis.edu/~jteran/papers/KGPSJT16.pdf .
This explicit demo material retains the existing neo-Hookean elastic predictor, rather than claiming that paper's Hencky elasticity/return map.

Elastic history Fe gives tau=mu(Fe Fe^T-I)+lambda log(det Fe) I. Require f=norm(dev tau)+alpha tr(tau)<=0, alpha=sqrt(2/3)*2 sin(phi)/(3-sin(phi)), zero cohesion.
Let principal elastic logarithmic stretches ei, m=sum(ei)/3, di=ei-m.
If m>=0, relax Fe to its polar rotation (zero stress; tensile separation).
If m<0, retain Fe unchanged when f<=0. Otherwise find the largest a in [0,1] satisfying f(m+a di)<=0 by bisection, reconstructing stretches exp(m+a di) while retaining polar rotation. This is an isochoric deviatoric relaxation, not an associated plastic flow or a consistent implicit elastoplastic tangent. The grid solve uses elastic prediction; relaxation occurs after particle Load.
The a=0 state is isotropic compression and feasible. For m fixed, sum(exp(2(m+a di))) is nondecreasing on a>=0 (its derivative starts at zero and its second derivative is nonnegative), so reducing a cannot increase the neo-Hookean elastic energy. Shear-stress norm and mean stress are nondecreasing along this ray, making the scalar yield crossing monotone.
Plastic determinant Jp multiplies by det(Fe_trial)/det(Fe_return). Thus Jtotal=det(Fe)*Jp is unchanged by relaxation. Mass and initial quadrature volumes are unchanged. This scalar history is sufficient for this isotropic perfect-plastic material; no fabric/hardening evolution is claimed.
Objectivity follows from spectral relaxation of Fe Fe^T and preservation of its polar rotation. Invalid determinants remain failures. Floating-point spectral/bisection tolerance is tested.
