"""FP64 reference for endpoint work with isotropic FB compliance."""
import numpy as np


def endpoint_force(normal, slip, history, depth, mu, damping, compliance):
    """Project the radial FB response onto the updated friction disk."""
    old = max(0., history @ normal)
    gap, scaled = -depth, compliance * old
    radius = np.hypot(gap, scaled)
    if radius == 0:
        return np.zeros(3)
    a = 1 - gap / radius
    b = compliance * (1 - scaled / radius)
    load = max(0., old + (radius - gap - scaled) / (1.01*b + .01*compliance*a*a))
    if not load:
        return np.zeros(3)

    def project(t):
        return t * min(1., mu * load / max(np.linalg.norm(t), 1e-30))

    tangent = project(history - (history @ normal) * normal)
    velocity = slip - (slip @ normal) * normal
    length = np.linalg.norm(tangent)
    x = np.linalg.norm(velocity)
    y = compliance * max(0., mu*load - length)
    h = np.hypot(x, y) - y
    den = compliance * length + x - h
    numerator = compliance * h
    divisor = 1.01*numerator + .01*compliance*den
    if divisor > 0:
        tangent -= (den * velocity + numerator * tangent) / divisor
    return (load - damping * min(0., slip @ normal)) * normal + project(tangent)


if __name__ == "__main__":
    from check_mixed_linesearch import contact_oracle
    contact_oracle(slanted=True)
