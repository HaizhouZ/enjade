# Units and scaling

EnJade fixes mass in kilograms and time in seconds. `Model.to_length_unit`
accepts `"m"` and `"cm"`. Let $s$ be the ratio of the new to the old number
of length units per metre. Converting metres to centimetres gives $s=100$.

| Quantity | Multiply by |
| --- | --- |
| Position, linear velocity, gravity, linear force | $s$ |
| Area, moment of inertia, energy, torque | $s^2$ |
| Volume | $s^3$ |
| Inverse rest edge matrix, volumetric Lamé coefficients | $1/s$ |
| Membrane coefficients, mass, time, angles, friction | $1$ |
| Edge bending coefficient and its damping coefficient | $s$ |
| Collision half-thickness, contact radius, compliant width, explicit margin | $s$ |
| Reference contact area | $s^2$ |
| Revolute drive gains and effort | $s^2$ |
| Prismatic targets, target speed and effort | $s$ |

A translational force changes as $f'=sf$. Its derivative with respect to
position is unchanged, so $H\Delta x=f$ gives $\Delta x'=s\Delta x$.
For mixed coordinates, write $q'=Tq$, with unit entries for angles and
affine matrix components. Since $E'=s^2E$,

$$
f'=s^2 T^{-\top}f,\qquad H'=s^2 T^{-\top}H T^{-1}.
$$

A change of units can therefore affect the numerical conditioning of a
mixed system. The physical equivalence of the equations does not imply
bitwise agreement of trajectories.

Model conversion rescales stored model inputs. Supply external commands,
custom gravity and absolute speed tolerances in the new units. A relative
linear tolerance is dimensionless. An attached material point system has
its own grid and particle state, which `Model.clone` shares.

**Implementation.** See `model/scene.py` (`to_length_unit` and
`ContactSettings.packed`), `model/joints.py` (`rescale`) and
`model/body_model.py`. The stored contact parameter `beta` scales by
$1/s$. The [normal response](fb-physical-force.md) derives its local
compliance from the assembled diagonal. The legacy `stiffness`
field does not set the Fischer–Burmeister curvature.
