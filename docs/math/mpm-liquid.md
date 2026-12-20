# Weakly compressible liquid

`MPMLiquid` uses bulk modulus $K>0$ and zero shear modulus. For
$J=\det F>0$, the [elastic model](mpm-lite.md) with $\mu=0$ and
$\lambda=K$ reduces to

$$
\begin{aligned}
\psi(F)&=\tfrac K2(\log J)^2,\qquad
P=K\log J\,F^{-\top},\\
\tau&=K\log J\,I,\qquad p=-K\log J/J.
\end{aligned}
$$

Isochoric shear and rotation leave the energy unchanged. The model
permits tension and has no cavitation or physical viscosity term.

For an occupied cell, the volume-weighted stress and reconstructed stretch
are

$$
t_c=\frac{\sum_p w_{cp} V_p K\log J_p}{\sum_p w_{cp}V_p},
\qquad S_c=\exp(t_c/(3K))I.
$$

Substitution gives $\tau(S_c)=t_c I$. The [grid tangent](mpm-fem-contact.md)
uses the same spectral projection as the elastic material. After transfer,
$J_p^+=\det(I+hG_p^+)J_p$ and the stored deformation becomes
$(J_p^+)^{1/3}I$. This retains volume, density and pressure while discarding
shear history. An invalid determinant sets a failure flag.

**Implementation.** See `model/particles.py` (`MPMLiquid`) and
`model/mpm_lite.py` (`_initialize_material` and the `volume_only` branch
in `_load_particles`).
