"""Analytic swept VT, EE and plane cases through the EnJade GPU CCD kernel."""

import numpy as np
from vertex_lab.contact.global_ccd import bind_sweeps

from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field


def check():
    # Independent worlds cover a crossing between separated endpoints, a common
    # translation, a receding point, a moving triangle and a finite shell.
    cases = (
        "vt",
        "ee",
        "plane",
        "translate",
        "recede",
        "moving_face",
        "shell",
        "release",
        "compress",
        "rotating_release",
        "rotating_compress",
    )
    worlds = len(cases)
    x = np.zeros((worlds, 4, 3), np.float32)
    dx = np.zeros_like(x)
    header = max(v for v in vars(Field).values() if type(v) is int) + 1
    ints = np.zeros((worlds, header + 11), np.int32)
    f = np.zeros((worlds, 5), np.float32)
    queue = np.zeros((worlds, 2, 2), np.int32)
    sizes = np.zeros((worlds, 2), np.int32)
    planes = np.zeros((worlds, 1, 8), np.float32)
    for i, case in enumerate(cases):
        x[i] = [[0, 0, 1], [-1, -1, 0], [1, -1, 0], [0, 1, 0]]
        dx[i, 0, 2] = -2
        planes[i, 0, 2] = 1
        planes[i, 0, 7] = -10
        ints[i, Field.surface_tri_indices] = header
        ints[i, header : header + 3] = [1, 2, 3]
        ints[i, Field.surface_edge_indices] = header + 3
        ints[i, header + 3 :] = [0, 0, 0, 1, 0, 0, 2, 3]
        ints[i, Field.dat_gamma] = 4
        f[i, 4] = 0.9
        sizes[i, 0] = 1
        if case in ("release", "compress"):
            # Frozen left-finger VT at the first zero step in the 5x100 fold.
            motion = np.array(
                [
                    [
                        0.21275100111961365,
                        -0.18309658765792847,
                        0.0010286190081387758,
                        -1.4132908290775958e-05,
                        -0.0006923946202732623,
                        0.00011988428013864905,
                    ],
                    [
                        0.2101641595363617,
                        -0.18313996493816376,
                        0.00098347885068506,
                        -2.2813677787780762e-05,
                        -0.0005408674478530884,
                        -0.00021913531236350536,
                    ],
                    [
                        0.21956121921539307,
                        -0.1828121840953827,
                        0.000826352508738637,
                        -6.289780139923096e-05,
                        -0.0006147325038909912,
                        -3.0130671802908182e-05,
                    ],
                    [
                        0.21009527146816254,
                        -0.17472167313098907,
                        0.0007177715306170285,
                        1.6540288925170898e-06,
                        -0.0007720142602920532,
                        -0.00030003790743649006,
                    ],
                ],
                dtype=np.float32,
            )
            x[i] = motion[:, :3]
            dx[i] = motion[:, 3:] if case == "release" else -motion[:, 3:]
            f[i, 1:4] = 0.0001
        if case in ("rotating_release", "rotating_compress"):
            # Cloth vertex 2 and rotating cloth face (4, 45, 44) during lift.
            x[i] = [[.220769763,-.176551268,.000592733559],
                    [.220946178,-.177352503,.000576936989],
                    [.221277773,-.167861566,.000629272137],
                    [.219848946,-.167697936,.00970513839]]
            dx[i] = [[-.000291049480,.000146493316,-.000042345433],
                     [.000031962991,.000078588724,-.000012925349],
                     [-.000447973609,.000090897083,-.000102246937],
                     [.000103026629,.000054657459,-.000294559635]]
            if case == "rotating_compress":
                dx[i] *= -1
            f[i, :4] = .0001
        if case == "ee":
            x[i] = [[-1, 0, 1], [1, 0, 1], [0, -1, 0], [0, 1, 0]]
            dx[i, 1, 2] = -2
            sizes[i] = [0, 1]
            queue[i, -1] = [0, 1]
        if case == "plane":
            sizes[i] = 0
            planes[i, 0, 7] = 0
        if case == "translate":
            dx[i, :, 2] = -2
        if case == "recede":
            x[i, 0, 2] = 0.26
            f[i, 0] = 0.25
            dx[i, 0, 2] = 1
        if case == "moving_face":
            dx[i, 0, 2] = 0
            dx[i, 1:, 2] = 2
        if case == "shell":
            f[i, :4] = 0.1
    inputs = [gpu.tensor(a) for a in (ints, f, x, dx, queue, sizes, planes)]
    alpha = gpu.ones((worlds, 3))
    factors = gpu.ones((worlds, 4))
    bodies = gpu.ones((worlds, 1))
    counts = gpu.zeros((worlds, 8), dtype="int64")
    bind_sweeps(*inputs, alpha, factors, bodies, counts, 0.0005)()
    expected = np.array([0.4995, 0.4995, 0.4995, 1.0, 1.0, 0.4995, 0.3996, 1.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(
        factors.numpy(), np.tile(expected[:, None], (1, 4)), atol=2e-7
    )
    np.testing.assert_allclose(bodies.numpy()[:, 0], expected, atol=2e-7)
    print(dict(zip(cases, factors.numpy()[:, 0].tolist())))


if __name__ == "__main__":
    check()
