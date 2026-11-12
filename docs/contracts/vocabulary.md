# Contact production update vocabulary

| term | symbol | definition | source | owner |
| --- | --- | --- | --- | --- |
| physical normal multiplier | lambda | Normal contact force entering momentum balance, in N after area conversion | Approved production plan | Contact history |
| FB gap derivative | w | Negative gap derivative of the FB residual; used in the physical-force increment equation | FBA equations | Contact response |
| bulk diagonal | diag(B) | Current scalar diagonal of the contact-free matrix in solve coordinates | Approved production plan | Assembly |
| normal compliance | s | Jn diag(B)^(-1) Jn^T; prescribed DOFs excluded | Approved production plan | Contact response |
| normal response | K | Coefficient relating normal displacement to the frozen affine force | Complementarity mathematics | Contact response |
| tangent penalty | kt | Existing history-dependent coefficient of the unprojected tangent-force predictor | Existing contact implementation | Contact history |
| saturated tangent response | — | Tangent quadratic coefficient reduced by Coulomb-disk saturation | Existing production repair | Contact response |
| force_decay | — | Whether frame-entry transport applies the original force decay; independent of penalty history and episode lifetime | Approved production plan | Contact settings |

Current native FB stores only physical force; it has no weighted internal force
variable. Historical experimental variables must not be presented as current state. Normal response, tangent penalty and saturated tangent response must not
be described as one stiffness when they are distinct quantities.
