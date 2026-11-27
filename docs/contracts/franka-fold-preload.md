# Franka double-fold grip preload experiment

The recorded double-fold controller optionally increases inward PD effort on both prismatic fingers. The nominal open and closed targets are 25 mm and 0.3 mm. Ramp the extra position bias in proportion to commanded closure, reaching preload divided by each finger's position gain at full closure. The native controller derives target velocity from the resulting trajectory; during the hold the extra closing effort at the same joint state equals the requested newtons per finger. This setting is an experiment. Zero selects the original recorded commands.

Apply the same rule to the second fold after replanning. Save applied commands, both finger normal loads and both transport outcomes under the existing physical gate. The run uses the existing contact solver and recorded arm controller.
