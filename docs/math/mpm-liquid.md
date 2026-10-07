# Weakly compressible MPM liquid

For rest volume $V_0$, density $\rho_0$, bulk modulus $K>0$, deformation determinant $J>0$:

$$\psi(F)=\frac K2(\log J)^2,\qquad P=K\log J F^{-T},\qquad \tau=K\log J I,\qquad p=-K\log J/J.$$

Any isochoric deformation or rotation leaves energy unchanged. This is a barotropic compressible fluid model with zero static shear modulus, not a low-stiffness elastic solid. Tensile pressure is permitted; cavitation and physical viscosity are not included. The small-strain bulk modulus is $K$.

Stress averaging gives $t_c=(\sum_p w_{cp} V_{0p} K\log J_p)/(\sum_p w_{cp} V_{0p})$. The reconstructed stretch $S_c=\exp(t_c/(3K))I$ exactly reproduces the cell Kirchhoff stress. No division by shear modulus or eigenvector reconstruction is needed.

The exact constitutive tangent follows the elastic expression at $\mu=0,\lambda=K$. Use its existing PSD projection for PCG without changing the gradient. Particle volume updates by $J_{new}=\det(I+\Delta t G)J_{old}$. Replacing particle $F$ by $J_{new}^{1/3}I$ removes unobservable isochoric history and preserves energy, density and pressure. Invalid determinants remain errors, not clamps.

Independent FEM coordinates $q_f$ augment the grid unknowns $u$. Surface coordinates remain $y=y_0+Bu$. With $T=\operatorname{diag}(B,I_f)$ on the contact coordinates, reduced contact gradient is $T^T g$ and tangent $T^T H T$, including grid/FEM cross blocks. FEM inertia and internal energy are not condensed away. Native pin constraints remain zero variations; physical reaction on the hanging support is allowed.

For a current valid grid-cell deformation $L$ and proposed increment $D_L$, let $A=L^{-1}D_L$. Choose $a=\min(1,0.9/\max_c\|A_c\|_F)$ across occupied cells. Then $\|t a A\|_2\leq0.9<1$ for all $t\in[0,1]$, so $I+taA$ is nonsingular and its determinant remains positive by continuity. Consequently $\det((L+aD_L)S)>0$ when $\det L,\det S>0$. Scaling the whole joint correction preserves its dependent-surface relation. This bound ensures domain validity, not objective descent or nonlinear convergence.
