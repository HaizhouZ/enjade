# Frictional sand relaxation

`MPMSand` is an experimental material. Each particle first receives the
[elastic prediction](mpm-lite.md). After grid transfer, relax its elastic
deformation $F_e$ with a cohesionless Drucker–Prager yield test.

$$
f(\tau)=\|\operatorname{dev}\tau\|_F+\alpha\operatorname{tr}\tau,\qquad
\alpha=\sqrt{2/3}\,\frac{2\sin\phi}{3-\sin\phi}.
$$

The input friction angle is in degrees. Let $e_i$ be the logarithms of
the principal elastic stretches, $m=\log(\det F_e)/3$ and $d_i=e_i-m$.

- If $m\ge0$, return to the polar rotation. The elastic stress vanishes.
- In compression, keep the prediction if $f\le0$. Otherwise find the
  largest $a\in[0,1]$ such that the stretches $\exp(m+a d_i)$ satisfy
  $f\le0$. The kernel tests $a=1$ and performs 24 bisection updates.

The compression branch preserves volume because $\sum_i d_i=0$.
At $a=0$ the stress is isotropic and compressive. As $a$ increases,
$\sum_i\exp(2(m+a d_i))$ is nondecreasing by convexity and its zero
derivative at the origin. Reducing $a$ cannot increase the elastic
energy at fixed volume.

The plastic volume factor is multiplied by the trial elastic determinant
on the tensile branch and stays unchanged in compression. This preserves
the product $J_p\det F_e$ through relaxation. The grid solve uses an
elastic tangent before the particle return.

**Implementation.** See `model/mpm_lite.py` (`_relax_material`) and
`model/particles.py` (`MPMSand`). The yield cone follows
[Klar et al., Drucker–Prager Elastoplasticity for Sand Animation](https://www.math.ucdavis.edu/~jteran/papers/KGPSJT16.pdf).
EnJade uses a Neo-Hookean predictor and the relaxation above.
