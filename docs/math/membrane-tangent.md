# Old-normal/new-tangent membrane approximation

Let $F=[f_0,f_1]\in\mathbb R^{3\times2}$ be the membrane deformation gradient, $G=F^TF$, $J=\sqrt{\det G}$, and $n=(f_0\times f_1)/J$ for nondegenerate geometry. Let $\mu>0$ be the shear coefficient and $s=\widehat\lambda(J-\alpha)$ the unchanged area stress coefficient. Force remains the negative gradient of the existing stable Neo-Hookean energy; metric damping is unchanged.

For normal perturbations $\delta F=n u^T$, use the positive approximation

$$N=\mu I_2+\frac{\max(s,0)}{J}\operatorname{cof}(G).$$

For tangent-plane perturbations, retain the current projected base modes $\max(\mu+s,0)$ and $\max(\mu-s,0)$ and the unchanged positive area-gradient outer product. Normal and tangent-plane subspaces do not couple in this approximation. This defines the selected approximate tangent, not a change to the elastic energy or its gradient.

$N$ is positive semidefinite because $\operatorname{cof}(G)$ is positive semidefinite and both coefficients are nonnegative. At stress-free unit rest $s=-\mu$, hence $N=\mu I_2$; normal curvature does not vanish. Under a rigid rotation the normal subspace rotates with $F$ and its two-dimensional coefficients remain unchanged. At rest only the tangent-plane restriction is required to match the energy Hessian.

Map the deformation-gradient tangent to nodal coordinates using the existing rest-shape gradients and rest-area factor. For unit rest gradients $B=[[-1,-1],[1,0],[0,1]]$, the normal nodal block is $A_0 B N B^T$. The same map defines diagonal blocks and matrix actions. Energy-gradient finite differences continue to test forces; they must not be used to equate the approximate full tangent with the exact energy Hessian.
