import json
from pathlib import Path

import cuda.bindings.driver as cuda
import numpy as np
import numpy.typing as npt
import pytest

import enjade as ej
from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import programs
from enjade.core.fields.spec import Field
from enjade.interactions.contact.global_ccd import bind_sweeps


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
    bind_sweeps(
        inputs[0],
        inputs[1],
        inputs[2],
        inputs[3],
        inputs[4],
        inputs[5],
        inputs[6],
        alpha,
        factors,
        bodies,
        counts,
        0.0005,
    )()
    expected = np.array(
        [
            0.4995,
            0.4995,
            0.4995,
            1.0,
            1.0,
            0.4995,
            0.3996,
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ]
    )
    np.testing.assert_allclose(
        factors.numpy(expected=np.float32),
        np.tile(expected[:, None], (1, 4)),
        atol=2e-7,
    )
    np.testing.assert_allclose(
        bodies.numpy(expected=np.float32)[:, 0], expected, atol=2e-7
    )


def test_global_ccd():
    _check_global_ccd()


def test_separating_plane():
    cases = json.loads(
        (
            Path(__file__).parents[1]
            / "experiments/body/fixtures/dat-lock-primitives.json"
        ).read_text()
    )["cases"]
    data_positions = np.array([c["points"] for c in cases], np.float32).reshape(-1, 3)
    data_pairs = np.column_stack(
        [np.array([c["kind"] for c in cases]), np.arange(4 * len(cases)).reshape(-1, 4)]
    ).astype(np.int32)
    data_geom = np.array([c["old_normal"] for c in cases], np.float32)
    count = len(data_pairs)
    n = len(data_positions)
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
    queue_items: list[tuple[int, int, int]] = []
    for row, pair in enumerate(data_pairs):
        kind, a, b, c, d = (int(value) for value in pair)
        if kind == 0:
            I[tri_start + 3 * row : tri_start + 3 * row + 3] = (b, c, d)
            queue_items.append((int(kind), int(a), row))
        else:
            I[edge_start + 8 * row : edge_start + 8 * row + 8] = (
                -1,
                -1,
                a,
                b,
                -1,
                -1,
                c,
                d,
            )
            queue_items.append((int(kind), 2 * row, 2 * row + 1))
    F = np.r_[
        data_positions.ravel(),
        np.zeros(n, np.float32),
        np.float32(0.85),
        np.float32(1),
        np.float32(1e-6),
    ].astype(np.float32)
    integers, scalars = gpu.tensor(I[None]), gpu.tensor(F[None])
    positions = gpu.tensor(data_positions[None])
    anchor = gpu.zeros((1, n, 12))
    curve = gpu.zeros((1, n, 5))
    motion = gpu.zeros((1, n, 12))
    displacement = gpu.zeros((1, n, 3))
    settings = gpu.zeros((1, 2))
    settings[:, 1] = 1e3
    geometry = gpu.zeros((1, count, 10))
    coefficients = gpu.zeros((1, count, 8))
    status = gpu.zeros((1, 3), dtype="int32")
    active = gpu.zeros((1, count), dtype="int32")
    active_count = gpu.zeros((1,), dtype="int32")
    previous, next_ = gpu.zeros((1, 2 * n)), gpu.ones((1, 2 * n))
    queue = gpu.zeros((1, 1, 2), dtype="int32")
    sizes = gpu.zeros((1, 2), dtype="int32")
    search_motion = gpu.zeros((1, n))
    scan = programs().solver.hybrid_dat.scan.kernel.scan_geometry
    for kind, left, right in queue_items:
        sizes.zero_()
        sizes[:, kind] = 1
        queue[:, 0, :] = np.array([[left, right]], np.int32)
        scan(kind, False, False, False)(
            anchor.as_cute(),
            curve.as_cute(),
            motion.as_cute(),
            active.as_cute(),
            coefficients.as_cute(),
            geometry.as_cute(),
            integers.as_cute(),
            displacement.as_cute(),
            positions.as_cute(),
            scalars.as_cute(),
            settings.as_cute(),
            previous.as_cute(),
            queue.as_cute(),
            sizes.as_cute(),
            search_motion.as_cute(),
            active_count.as_cute(),
            status.as_cute(),
            next_.as_cute(),
            0,  # predict
            0,  # compact
            1,  # one warp scans the single queued pair
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
    assert not status.numpy()[:, 2].any(), status.numpy()
    assert status.numpy()[0, 0] == count
    geom = np.take(geometry.numpy(expected=np.float32), 0, axis=0)
    positions = np.array([c["points"] for c in cases], np.float32).reshape(-1, 3)
    pair_indices = np.column_stack(
        (np.array([c["kind"] for c in cases]), np.arange(4 * count).reshape(-1, 4))
    ).astype(np.int32)
    xyz = positions[pair_indices[:, 1:]].astype(np.float64)
    front = np.where(
        data_pairs[:, 0, None] == 0,
        np.arange(4)[None, :] == 0,
        np.arange(4)[None, :] < 2,
    )

    def gap(normals: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        p = np.sum(normals[:, None, :] * xyz, axis=2)
        return np.min(np.where(front, p, np.inf), axis=1) - np.max(
            np.where(~front, p, -np.inf), axis=1
        )

    old = gap(data_geom[:, :3].astype(np.float64))
    new = gap(geom[:, :3].astype(np.float64))
    assert np.sum(old < -1e-7) > 0
    assert np.all(new[geom[:, 9] == 0] >= 0), new.min()


def test_global_ccd_interleaved_queues():
    # Each queue has a hit past the first grid stride. VT grows forward,
    # EE backward. The two worlds have opposite limiting primitive types.
    count = 1024 * 64 + 1
    header = max(v for v in vars(Field).values() if type(v) is int) + 1
    layout = np.zeros((2, header + 11), np.int32)
    layout[:, Field.surface_tri_indices] = header
    layout[:, Field.surface_edge_indices] = header + 3
    layout[:, header:] = [1, 2, 3, 0, 0, 4, 5, 0, 0, 6, 7]
    pos = np.tile(
        np.array(
            [
                [0, 0, 1],
                [-1, -1, 0],
                [1, -1, 0],
                [0, 1, 0],
                [-1, 0, 1],
                [1, 0, 1],
                [0, -1, 0],
                [0, 1, 0],
            ],
            np.float32,
        ),
        (2, 1, 1),
    )
    delta = np.zeros_like(pos)
    delta[:, 0, 2] = [-4, -2]
    delta[:, 4:6, 2] = [[-2], [-4]]
    queue = np.zeros((2, 2 * count, 2), np.int32)
    queue[:, :count, 0] = 1  # Shared vertex, excluded.
    queue[:, count - 1] = [0, 0]
    queue[:, count] = [0, 1]
    sizes = np.full((2, 2), count, np.int32)
    args = [
        gpu.tensor(a)
        for a in (layout, np.zeros((2, 8), np.float32), pos, delta, queue, sizes)
    ]
    alpha, factors, bodies = gpu.ones((2, 3)), gpu.ones((2, 8)), gpu.ones((2, 1))
    counters = gpu.zeros((2, 8), dtype="int64")
    sweep = bind_sweeps(
        args[0],
        args[1],
        args[2],
        args[3],
        args[4],
        args[5],
        gpu.zeros((2, 0, 8)),
        alpha,
        factors,
        bodies,
        counters,
        0.0005,
    )
    sweep()
    np.testing.assert_allclose(
        alpha.numpy(expected=np.float32),
        [[0.24975, 0.4995, 1], [0.4995, 0.24975, 1]],
        atol=2e-7,
    )
    np.testing.assert_allclose(factors.numpy(expected=np.float32), 0.24975, atol=2e-7)
    np.testing.assert_array_equal(counters.numpy()[:, 3:6], [[1, 0, 0], [0, 1, 0]])


def test_global_ccd_captured_mesh_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from solver_helpers import cloth

    from enjade import Simulation, SimulationCfg, SolverSettings
    from enjade.backend.aot.dispatch import artifact_directory, runtime_library
    from enjade.execution.settings import SolverComparison
    from enjade.interactions.contact.global_ccd import accd_entry

    # Only the native ACCD entry is installed here. The two CuTe kernels
    # must use the same selected library as the rest of the solver.
    support = tmp_path / "artifacts"
    support.mkdir()
    (support / "libuipc_accd.so").symlink_to(
        artifact_directory().resolve() / "libuipc_accd.so"
    )
    (tmp_path / "pcg_artifacts").symlink_to(
        artifact_directory("pcg_artifacts").resolve()
    )
    monkeypatch.setenv("VERTEX_KERNEL_LIBRARY", str(runtime_library().directory))
    monkeypatch.setenv("VERTEX_NATIVE_DIR", str(tmp_path))
    accd_entry.cache_clear()
    model = cloth(9, size=0.4, height=0.1)
    model.contact.capacity = 4096
    solver = SolverSettings(
        inner=10,
        linesearch=True,
        hybrid_dat_coordinates=None,
        comparison=SolverComparison(global_ccd=True),
        record_dat_stats=True,
        audit_contact_queues=True,
    )
    sim = Simulation(
        model,
        num_envs=2,
        cache_capacity=8192,
        cache_slack=0.001,
        cfg=SimulationCfg(dt=1 / 120, sweeps=5, solver=solver),
    )
    run = sim.capture_run(record=4)
    run.launch([2, 0]).result()
    result = run.launch([2, 4]).result()
    assert not result["error"]
    for i, info in enumerate(sim.execution_report()):
        if "anchor" not in info:
            raise KeyError("Expected anchor counters")
        assert info["anchor"]["checks"] == 4
        assert "terminal" not in info
        report = sim.dat_report(i)
        if "counts" not in report:
            raise KeyError("Expected CCD counters")
        assert report["counts"][0]["calls"] == 20
    sim.reset()
    assert accd_entry.cache_info().misses == 1


def test_accd_linear_motion_grid_search():
    from enjade import Simulation, SimulationCfg, SolverSettings
    from enjade.core.layout.mesh import grid
    from enjade.execution.settings import SolverComparison

    # Move a small patch across a stationary sheet. The grid reads packed
    # (dx, dy, dz, bend) while native traversal uses the declared strides.
    a, fa = grid((-0.16, -0.16, 0.2), 33, 0.32, alternating=False)
    b, fb = grid((-0.014, -0.014, 0.2016), 4, 0.03, alternating=False)
    q = np.vstack((a.numpy(), b.numpy()))
    model = ej.SceneCfg(
        fem=ej.MeshCfg(
            positions=q,
            triangles=np.vstack((fa.numpy(), fb.numpy() + len(a))),
            collision_thickness=0.0005,
        )
    ).to_model()
    model.contact.capacity = 65536
    solver = SolverSettings(
        inner=10,
        linesearch=True,
        hybrid_dat_coordinates=None,
        comparison=SolverComparison(global_ccd=True),
        audit_contact_queues=True,
    )
    sim = Simulation(
        model,
        cache_capacity=65536,
        cache_slack=0.0002,
        cfg=SimulationCfg(dt=1 / 120, sweeps=5, gravity=(0, 0, 0), solver=solver),
    )
    sim.enable_graph()
    v = np.zeros_like(q)
    v[len(a) :, 0] = 0.1
    v[len(a) :, 2] = -0.04
    sim.world.set_kinematics(q, v)
    sim.step()
    (info,) = sim.execution_report()
    if (
        "route" not in info
        or "anchor_keys" not in info
        or "incremental_keys" not in info
    ):
        raise KeyError("Expected grid counters")
    assert info["route"] == "guarded-grid"
    for rows in (info["anchor_keys"], info["incremental_keys"]):
        assert all(n == ref > 0 and errors == 0 for n, ref, errors in rows)
    if sim.world.contact_schedule is None:
        raise ValueError("Expected contact schedule")
    motion = sim.world.contact_schedule.stages["anchor"].d.search_delta.numpy()
    assert motion.shape == (1, len(q), 4)
    np.testing.assert_array_equal(motion[..., 3], 0.0)
