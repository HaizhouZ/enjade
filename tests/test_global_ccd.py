import json
from pathlib import Path

import cuda.bindings.driver as cuda
import numpy as np
from cutlass import cute

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common import runtime as rt
from enjade.common.fields import Field
from enjade.contact.global_ccd import bind_sweeps


def _check_global_ccd():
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
        "abd_close",
        "abd_release",
        "abd_ee_close",
    )
    worlds = len(cases)
    x = np.zeros((worlds, 4, 3), np.float32)
    dx = np.zeros_like(x)
    header = max(v for v in vars(Field).values() if type(v) is int) + 1
    ints = np.zeros((worlds, header + 15), np.int32)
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
        ints[i, header + 3 : header + 11] = [0, 0, 0, 1, 0, 0, 2, 3]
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
            x[i] = [
                [0.220769763, -0.176551268, 0.000592733559],
                [0.220946178, -0.177352503, 0.000576936989],
                [0.221277773, -0.167861566, 0.000629272137],
                [0.219848946, -0.167697936, 0.00970513839],
            ]
            dx[i] = [
                [-0.000291049480, 0.000146493316, -0.000042345433],
                [0.000031962991, 0.000078588724, -0.000012925349],
                [-0.000447973609, 0.000090897083, -0.000102246937],
                [0.000103026629, 0.000054657459, -0.000294559635],
            ]
            if case == "rotating_compress":
                dx[i] *= -1
            f[i, :4] = 0.0001
        if case == "ee":
            x[i] = [[-1, 0, 1], [1, 0, 1], [0, -1, 0], [0, 1, 0]]
            dx[i, 1, 2] = -2
            sizes[i] = [0, 1]
            queue[i, -1] = [0, 1]
        if case.startswith("abd_"):
            # A single float32 ulp of clearance must survive ABD publication.
            ints[i, Field.body_count] = 2
            ints[i, Field.vertex_body] = header + 11
            x[i, :, 2] = 1
            high = np.nextafter(np.float32(1), np.float32(2))
            if case == "abd_ee_close":
                x[i] = [[-1, 0, high], [1, 0, high], [0, -1, 1], [0, 1, 1]]
                ints[i, -4:] = [0, 0, 1, 1]
                dx[i, :2, 2] = -0.001
                sizes[i] = [0, 1]
                queue[i, -1] = [0, 1]
            else:
                ints[i, -4:] = [0, 1, 1, 1]
                x[i, 0, 2] = high
                dx[i, 0, 2] = 0.001 if case == "abd_release" else -0.001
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
    expected = np.array([0.4995, 0.4995, 0.4995, 1.0, 1.0, 0.4995, 0.3996, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(factors.numpy(), np.tile(expected[:, None], (1, 4)), atol=2e-7)
    np.testing.assert_allclose(bodies.numpy()[:, 0], expected, atol=2e-7)


def test_global_ccd():
    _check_global_ccd()


def test_separating_plane():
    cases = json.loads(
        (Path(__file__).parents[1] / "experiments/body/fixtures/dat-lock-primitives.json").read_text()
    )["cases"]
    data = dict(
        positions=np.array([c["points"] for c in cases], np.float32).reshape(-1, 3),
        pairs=np.column_stack(
            [
                np.array([c["kind"] for c in cases]),
                np.arange(4 * len(cases)).reshape(-1, 4),
            ]
        ).astype(np.int32),
        geom=np.array([c["old_normal"] for c in cases], np.float32),
    )
    count = len(data["pairs"])
    n = len(data["positions"])
    tri_start = 128
    edge_start = tri_start + 3 * count
    body_start = edge_start + 8 * count
    candidate_start = body_start + n
    I = np.zeros(candidate_start + 5 * count, np.int32)
    I[Field.vertex_count] = n
    I[Field.body_count] = n
    I[Field.vertex_body] = body_start
    I[body_start : body_start + n] = np.arange(n, dtype=np.int32)
    I[Field.surface_tri_indices] = tri_start
    I[Field.surface_edge_indices] = edge_start
    I[Field.dat_candidates] = candidate_start
    I[Field.reference] = 0
    I[Field.collision_thickness] = 3 * n
    I[Field.dat_gamma] = 4 * n
    I[Field.length_scale] = 4 * n + 1
    I[Field.dat_eps] = 4 * n + 2
    queue_items = []
    for row, (kind, a, b, c, d) in enumerate(data["pairs"]):
        if kind == 0:
            I[tri_start + 3 * row : tri_start + 3 * row + 3] = (b, c, d)
            queue_items.append((int(kind), int(a), row))
        else:
            I[edge_start + 8 * row : edge_start + 8 * row + 8] = (-1, -1, a, b, -1, -1, c, d)
            queue_items.append((int(kind), 2 * row, 2 * row + 1))
    F = np.r_[
        data["positions"].ravel(), np.zeros(n, np.float32), np.float32(0.85), np.float32(1), np.float32(1e-6)
    ].astype(np.float32)
    integers, scalars = rt.tensor(I[None]), rt.tensor(F[None])
    positions = rt.tensor(data["positions"][None])
    anchor = rt.zeros((1, n, 12))
    curve = rt.zeros((1, n, 5))
    motion = rt.zeros((1, n, 12))
    displacement = rt.zeros((1, n, 3))
    factors = rt.ones((1, n))
    keys = rt.zeros((1, count, 2), dtype="int32")
    settings = rt.zeros((1, 2))
    settings[:, 1] = 1e3
    geometry = rt.zeros((1, count, 10))
    coefficients = rt.zeros((1, count, 8))
    status = rt.zeros((1, 3), dtype="int32")
    active = rt.zeros((1, count), dtype="int32")
    active_count = rt.zeros((1,), dtype="int32")
    previous, next_ = rt.zeros((1, 2 * n)), rt.ones((1, 2 * n))
    queue = rt.zeros((1, 1, 2), dtype="int32")
    sizes = rt.zeros((1, 2), dtype="int32")
    search_motion = rt.zeros((1, n))
    scan = programs().contact.dat_refine.scan_geometry
    for kind, left, right in queue_items:
        sizes.zero_()
        sizes[:, kind] = 1
        queue[:, 0, :] = np.array([[left, right]], np.int32)
        scan(kind, False)(
            cute.runtime.from_dlpack(anchor).mark_layout_dynamic(leading_dim=anchor.ndim - 1),
            cute.runtime.from_dlpack(curve).mark_layout_dynamic(leading_dim=curve.ndim - 1),
            cute.runtime.from_dlpack(motion).mark_layout_dynamic(leading_dim=motion.ndim - 1),
            cute.runtime.from_dlpack(active).mark_layout_dynamic(leading_dim=active.ndim - 1),
            cute.runtime.from_dlpack(active_count).mark_layout_dynamic(leading_dim=active_count.ndim - 1),
            cute.runtime.from_dlpack(coefficients).mark_layout_dynamic(leading_dim=coefficients.ndim - 1),
            cute.runtime.from_dlpack(geometry).mark_layout_dynamic(leading_dim=geometry.ndim - 1),
            cute.runtime.from_dlpack(integers).mark_layout_dynamic(leading_dim=integers.ndim - 1),
            cute.runtime.from_dlpack(displacement).mark_layout_dynamic(leading_dim=displacement.ndim - 1),
            cute.runtime.from_dlpack(factors).mark_layout_dynamic(leading_dim=factors.ndim - 1),
            cute.runtime.from_dlpack(keys).mark_layout_dynamic(leading_dim=keys.ndim - 1),
            cute.runtime.from_dlpack(positions).mark_layout_dynamic(leading_dim=positions.ndim - 1),
            cute.runtime.from_dlpack(scalars).mark_layout_dynamic(leading_dim=scalars.ndim - 1),
            cute.runtime.from_dlpack(settings).mark_layout_dynamic(leading_dim=settings.ndim - 1),
            cute.runtime.from_dlpack(status).mark_layout_dynamic(leading_dim=status.ndim - 1),
            cute.runtime.from_dlpack(next_).mark_layout_dynamic(leading_dim=next_.ndim - 1),
            cute.runtime.from_dlpack(previous).mark_layout_dynamic(leading_dim=previous.ndim - 1),
            cute.runtime.from_dlpack(queue).mark_layout_dynamic(leading_dim=queue.ndim - 1),
            cute.runtime.from_dlpack(sizes).mark_layout_dynamic(leading_dim=sizes.ndim - 1),
            cute.runtime.from_dlpack(search_motion).mark_layout_dynamic(leading_dim=search_motion.ndim - 1),
            0,
            1,
            cuda.CUstream(rt.current_stream().cuda_stream),
        )
    assert not status.numpy()[:, 2].any(), status.numpy()
    assert status.numpy()[0, 0] == count
    geom = geometry.numpy()[0]
    positions = np.array([c["points"] for c in cases], np.float32).reshape(-1, 3)
    pair_indices = np.column_stack(
        (np.array([c["kind"] for c in cases]), np.arange(4 * count).reshape(-1, 4))
    ).astype(np.int32)
    xyz = positions[pair_indices[:, 1:]].astype(float)
    front = np.where(
        data["pairs"][:, 0, None] == 0,
        np.arange(4)[None, :] == 0,
        np.arange(4)[None, :] < 2,
    )

    def gap(normals):
        p = np.sum(normals[:, None, :] * xyz, axis=2)
        return np.min(np.where(front, p, np.inf), axis=1) - np.max(np.where(~front, p, -np.inf), axis=1)

    old = gap(data["geom"][:, :3].astype(float))
    new = gap(geom[:, :3].astype(float))
    assert np.sum(old < -1e-7) > 0
    assert np.all(new[geom[:, 9] == 0] >= 0), new.min()
