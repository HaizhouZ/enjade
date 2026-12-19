import cuda.bindings.driver as cuda
import numpy as np
from cutlass import cute
from solver_helpers import probe_library

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.fields import Field


def reference(x, fb):
    g, f, s = x.T
    y = s * f
    r = np.hypot(g, y)
    if fb:
        a = np.zeros_like(g)
        b = s.copy()
        phi = np.zeros_like(g)
        live = r > 0
        a[live] = 1 - g[live] / r[live]
        b[live] = s[live] * (1 - y[live] / r[live])
        phi[live] = r[live] - g[live] - y[live]
    else:
        active = g <= y
        a = active.astype(float)
        b = s * ~active
        phi = -np.minimum(g, y)
    d = 1.01 * b + 0.01 * a * a * s
    return np.c_[f + phi / d, a / d, phi, a, b, d]


def test_contact_compliance():

    from enjade.contact.contact_area import evaluate_mesh

    native = programs().contact
    n, cap = 8, 4
    header = np.zeros((1, 65), "int32")
    header[0, Field.contact_area_enabled] = 1
    points = np.zeros((1, n, 3), "float32")
    points[0, :4, 2] = [0.005, 0.008, 0.0101, 0.007]
    ids = np.full((1, 4, cap), -1, "int32")
    ids[0, 0], ids[0, 1] = np.arange(4), np.arange(4) + 4
    weights = np.zeros((1, 4, cap), "float32")
    weights[0, :2] = [[1], [-1]]
    state = np.zeros((1, cap, 8), "float32")
    state[0, :, 2] = [2, 0, 1, 4]
    state[0, :, 3] = 1000
    state[0, :, 6] = 1
    state[0, :, 7] = [1, 0.5, 1, 1]
    data = np.zeros((1, 16, cap), "float32")
    data[0, 12], data[0, 14], data[0, 15] = 0.5, 0.002, 0.01
    area = np.array([[0.2, 3, 1, 0]], "float32")
    bulk = np.full((1, 3 * n), 4000, "float32")
    args = {
        "first": 0,
        "integration.integers": gpu.tensor(header),
        "integration.trial": gpu.tensor(points),
        "integration.status": gpu.tensor(np.array([[0, cap, 0]], "int32")),
        "assembly_data.bulk_diagonal": gpu.tensor(bulk),
        "assembly_data.diagnostic": gpu.zeros((1, 3), dtype=gpu.int32),
        "history.ids": gpu.tensor(ids),
        "history.weights": gpu.tensor(weights),
        "history.rows": gpu.tensor(np.array([[3, 1, 0, 2]], "int32")),
        "history.state": gpu.tensor(state),
        "history.data": gpu.tensor(data),
        "history.corner_masks": gpu.zeros((1, cap), dtype=gpu.int32),
        "area_weight": gpu.tensor(area),
        "inputs": gpu.empty((1, cap, 20)),
        "predictor": gpu.zeros((1, 1, 1)),
        "compliance": gpu.empty((1, cap)),
        "tangent_compliance": gpu.empty((1, cap, 2)),
    }
    for form in (1, 2):
        header[0, Field.contact_normal_form] = form
        args["integration.integers"].copy_(header)
        args["history.corner_masks"].zero_()
        native.contact_area.evaluate_mesh(0, False)(
            *[
                cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim - 1)
                for name in ("area_weight", "assembly_data.bulk_diagonal", "assembly_data.diagnostic")
            ],
            None,
            None,
            None,
            *[
                cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim - 1)
                for name in (
                    "compliance",
                    "history.data",
                    "history.ids",
                    "history.corner_masks",
                    "history.rows",
                    "history.state",
                    "history.weights",
                    "inputs",
                    "predictor",
                    "integration.integers",
                    "integration.status",
                    "integration.trial",
                    "tangent_compliance",
                )
            ],
            128,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        actual = args["inputs"].numpy()[0]
        loaded = []
        for i in range(cap):
            np.testing.assert_array_equal(actual[i, :4].view("int32"), ids[0, :, i])
            np.testing.assert_array_equal(actual[i, 4:8], weights[0, :, i])
            force, kn = 0.0, 0.0
            if area[0, i] > 0:
                depth = float(data[0, 15, i]) - float(points[0, i, 2])
                gap = -depth
                seed = state[0, i, 2]
                row = reference(np.array([[gap, seed, float(area[0, i]) * 2 / 4000]]), form == 2)[0]
                force = row[0] * float(area[0, i]) * float(state[0, i, 7])
                kn = row[1] * float(area[0, i]) * float(state[0, i, 7])
            np.testing.assert_allclose(actual[i, 8:11], [0, 0, force], rtol=2e-5, atol=1e-5)
            np.testing.assert_allclose(actual[i, 16], kn, rtol=2e-5, atol=1e-5)
            np.testing.assert_array_equal(actual[i, 17:20], 0)
            if force != 0 or kn != 0:
                loaded.append(i)
        masks = np.zeros(cap, np.int32)
        masks[loaded] = 3  # both soft corners have nonzero weight
        np.testing.assert_array_equal(args["history.corner_masks"].numpy()[0], masks)
        np.testing.assert_array_equal(args["history.state"].numpy(), state)
        np.testing.assert_array_equal(args["assembly_data.diagnostic"].numpy(), 0)

    points[0, 1, 0] = 0
    args["integration.trial"].copy_(points)
    # Exercise the actual recovery entry, not a second copy of its scalar helper.
    from enjade.contact.recovery import mesh, planes

    direction = np.zeros((n, 3, 1), "float32")
    direction[:4, 2, 0] = [0.0002, -0.0001, 0.0001, 0]
    args["assembly.displacement"] = gpu.tensor(direction)
    for form in (1, 2):
        header[0, Field.contact_normal_form] = form
        args["integration.integers"].copy_(header)
        args["history.corner_masks"].zero_()
        native.contact_area.evaluate_mesh(0, False)(
            *[
                cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim - 1)
                for name in ("area_weight", "assembly_data.bulk_diagonal", "assembly_data.diagnostic")
            ],
            None,
            None,
            None,
            *[
                cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim - 1)
                for name in (
                    "compliance",
                    "history.data",
                    "history.ids",
                    "history.corner_masks",
                    "history.rows",
                    "history.state",
                    "history.weights",
                    "inputs",
                    "predictor",
                    "integration.integers",
                    "integration.status",
                    "integration.trial",
                    "tangent_compliance",
                )
            ],
            128,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        frozen = args["inputs"].numpy().copy()
        native.recovery.mesh(0, False)(
            *[
                cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim - 1)
                for name in (
                    "integration.integers",
                    "integration.trial",
                    "assembly.displacement",
                    "integration.status",
                    "history.rows",
                    "history.state",
                    "history.data",
                    "inputs",
                    "predictor",
                    "area_weight",
                )
            ],
            None,
            None,
            None,
            None,
            1,  # A single block must cover every live row.
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        recovered = args["inputs"].numpy()[0, :, 17:20]
        for i in range(cap):
            force = 0.0
            if area[0, i] > 0:
                force = max(
                    0.0, float(frozen[0, i, 10]) - float(frozen[0, i, 16]) * float(direction[i, 2, 0])
                ) / float(area[0, i])
            np.testing.assert_allclose(recovered[i], [0, 0, force], rtol=3e-5, atol=2e-5)
        np.testing.assert_array_equal(args["history.state"].numpy(), state)
    frozen = args["inputs"].numpy().copy()
    args["first"] = 1
    args["history.corner_masks"].zero_()
    native.contact_area.evaluate_mesh(0, False)(
        *[
            cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim - 1)
            for name in ("area_weight", "assembly_data.bulk_diagonal", "assembly_data.diagnostic")
        ],
        None,
        None,
        None,
        *[
            cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim - 1)
            for name in (
                "compliance",
                "history.data",
                "history.ids",
                "history.corner_masks",
                "history.rows",
                "history.state",
                "history.weights",
                "inputs",
                "predictor",
                "integration.integers",
                "integration.status",
                "integration.trial",
                "tangent_compliance",
            )
        ],
        128,
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    np.testing.assert_array_equal(args["inputs"].numpy()[:, :, :17], frozen[:, :, :17])
    np.testing.assert_array_equal(args["history.state"].numpy(), state)
    args["first"] = 0

    expected_variants = {(0, False), (6, False), (6, True), (12, False), (12, True)}
    for factory, exported in ((mesh, native.recovery.mesh), (planes, native.recovery.planes)):
        assert set(factory.aot_choices) == expected_variants
        for variant in expected_variants:
            assert exported(*variant) is not None

    from enjade.contact.contact_area import evaluate_planes

    table = np.zeros((1, 2, 22), "float32")
    table[0, :, :3] = [[0, 0, 1], [0.6, 0, 0.8]]
    active = np.ones((2, n, 1), "int32")
    active[0, 3] = 0
    args.update(
        {
            "plane_data.table": gpu.tensor(table),
            "plane_data.active": gpu.tensor(active),
            "plane_data.compliance": gpu.empty((2, n, 1)),
            "plane_data.depth": gpu.zeros((2, n, 1)),
            "plane_data.state": gpu.zeros((2, n, 4, 1)),
            "plane_data.tangent_compliance": gpu.zeros((2, n, 2, 1)),
            "integration.scalars": gpu.zeros((1, 2 * n)),
        }
    )
    bulk[0, 0:3] = [1000, 2000, 3000]
    bulk[0, 3:6] = 0
    args["assembly_data.bulk_diagonal"].copy_(bulk)
    header[0, Field.contact_area_enabled] = 0
    header[0, Field.collision_thickness] = n
    args["integration.integers"].copy_(header)
    plane_state = np.zeros((2, n, 4, 1), "float32")
    plane_state[:, :, :3, 0] = table[0, :, None, :3] * 2
    args["plane_data.state"].copy_(plane_state)
    native.contact_area.evaluate_planes(0, False)(
        *[
            cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim - 1)
            for name in ("assembly_data.bulk_diagonal", "assembly_data.diagnostic")
        ],
        None,
        None,
        None,
        *[
            cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim - 1)
            for name in (
                "integration.integers",
                "integration.trial",
                "plane_data.active",
                "plane_data.compliance",
                "plane_data.state",
                "plane_data.table",
                "plane_data.tangent_compliance",
            )
        ],
        gpu.empty((0,), dtype=gpu.int32).as_cute(0),
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    expected = np.zeros((2, n, 1))
    for p in range(2):
        for v in range(n):
            diag = bulk[0, 3 * v : 3 * v + 3].astype(float)
            expected[p, v, 0] = (
                np.divide(table[0, p, :3].astype(float) ** 2, diag, out=np.zeros(3), where=diag > 0).sum()
                if active[p, v, 0]
                else 0
            )
    np.testing.assert_allclose(args["plane_data.compliance"].numpy(), expected, rtol=2e-6, atol=1e-10)
    tangent_expected = np.zeros((2, n, 2, 1))
    for p in range(2):
        normal = table[0, p, :3].astype(float)
        axis = np.eye(3)[np.argmin(abs(normal))]
        t = np.cross(normal, axis)
        t /= np.linalg.norm(t)
        basis = np.array([t, np.cross(normal, t)])
        for v in range(n):
            diag = bulk[0, 3 * v : 3 * v + 3].astype(float)
            if active[p, v, 0]:
                tangent_expected[p, v, :, 0] = np.divide(
                    basis * basis, diag, out=np.zeros((2, 3)), where=diag > 0
                ).sum(axis=1)
    np.testing.assert_allclose(
        args["plane_data.tangent_compliance"].numpy(), tangent_expected, rtol=2e-6, atol=1e-10
    )
    np.testing.assert_array_equal(args["plane_data.state"].numpy(), plane_state)
    import inspect

    for factory, exported in (
        (evaluate_mesh, native.contact_area.evaluate_mesh),
        (evaluate_planes, native.contact_area.evaluate_planes),
    ):
        assert set(factory.aot_choices) == expected_variants
        assert not any("inverse" in name for name in inspect.signature(factory).parameters)
        for variant in expected_variants:
            assert exported(*variant) is not None


def _check_compliance_probe(dofs):
    rng = np.random.default_rng(167 + dofs)
    count, soft = 96, (6 if dofs else 12)
    width = 3 * soft + 2 * dofs
    bulk = np.exp(rng.uniform(2, 10, (2, width))).astype("float32")
    bulk[:, 3:6] = 0  # Prescribed soft vertex.
    if dofs:
        bulk[1, 3 * soft + dofs :] = 0  # Prescribed second body in one world.
    pose = rng.normal(size=(2, 2, 7)).astype("float32")
    basis = rng.normal(size=(2, 2, 12, 12)).astype("float32")
    ids = rng.integers(-1, 12, (count, 4), dtype=np.int32)
    x = rng.normal(size=(count, 31)).astype("float32")
    x[:, 4:7] /= np.linalg.norm(x[:, 4:7], axis=1)[:, None]
    ids[:3] = [[0, 0, -1, -1], [6, 6, -1, -1], [6, 7, 8, 0]]
    x[:2, :4] = [1, -1, 0, 0]
    x[:2, 10:13] = x[:2, 7:10]
    x[:2, 22:25] = x[:2, 19:22]
    layout = np.zeros((2, 77), np.int32)
    layout[:, Field.vertex_body] = 65
    layout[:, Field.soft_vertex_count] = soft
    layout[:, 65:] = [-1] * 6 + [0] * 3 + [1] * 3
    out = gpu.zeros((2, count))
    fields = [gpu.tensor(a) for a in (layout, bulk, pose, basis)]
    fields += [gpu.zeros((2, 12, 3)), gpu.tensor(ids), gpu.tensor(x), out]
    tensors = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim - 1) for t in fields]
    stream = cuda.CUstream(gpu.current_stream().cuda_stream)
    module = probe_library()
    kernel = module[f"probe_{dofs}"]
    kernel(*tensors, stream)
    expected = np.zeros((2, count))
    separate = np.zeros_like(expected)
    for w in range(2):
        inverse = np.divide(1.0, bulk[w].astype(float), out=np.zeros(width), where=bulk[w] > 0)
        for i in range(count):
            columns = np.zeros((4, width))
            n = x[i, 4:7].astype(float)
            for c, v in enumerate(ids[i]):
                if v < 0:
                    continue
                if v < soft:
                    columns[c, 3 * v : 3 * v + 3] = x[i, c] * n
                else:
                    b = (v - soft) // 3
                    point = x[i, 7 + 3 * c : 10 + 3 * c].astype(float)
                    material = x[i, 19 + 3 * c : 22 + 3 * c].astype(float)
                    if dofs == 6:
                        local = np.r_[n, np.cross(point - pose[w, b, :3], n)]
                    else:
                        map_to_world = np.kron(np.r_[1.0, material][None], np.eye(3))
                        local = n @ map_to_world @ basis[w, b].astype(float)
                    columns[c, 3 * soft + dofs * b : 3 * soft + dofs * (b + 1)] = x[i, c] * local
            expected[w, i] = columns.sum(axis=0) ** 2 @ inverse
            separate[w, i] = (columns**2).sum(axis=0) @ inverse
    np.testing.assert_allclose(out.numpy(), expected, atol=2e-7, rtol=6e-6)
    np.testing.assert_array_equal(out.numpy()[:, :2], 0)
    assert np.max(np.abs(expected - separate)) > 0.001, (
        "Fixture must detect squaring corners before combining"
    )


def test_compliance_probe():
    for dofs in (0, 6, 12):
        _check_compliance_probe(dofs)


def test_default_contact_distances():
    import pytest
    from enjade.model.scene import ContactSettings, cloth
    from enjade.solver.runtime import Simulation

    c = ContactSettings()
    assert c.widths() == (0.0001, 0.0001)
    assert c.packed(.0005)[:2] == [.0005, .001]
    assert c.packed(.0005)[9:11] == [.0005, .001]
    assert c.packed(.001)[:2] == [.0005, .0015]
    assert ContactSettings(margin=.001).packed(.0005)[1] == .0015
    assert ContactSettings(radius=0).widths() == (0., 0.)
    with pytest.raises(ValueError):
        ContactSettings(soft_contact_width=-1).validate()
    sim = Simulation(cloth(4, thickness=.0005))
    world = sim.world
    np.testing.assert_allclose(world.settings.numpy()[[0, 1, 9, 10]], [.0005, .001]*2)
    region = slice(Field.mesh_width, Field.plane_width+1)
    np.testing.assert_allclose(world.integers[region].numpy().view('f'), .0001)
    world.update_contact(soft_contact_width=0.)
    np.testing.assert_array_equal(world.integers[region].numpy(), [0, 0])
    sim.reset()
    np.testing.assert_array_equal(sim.world.integers[region].numpy(), [0, 0])


def test_contact_infeasibility_certificate():
    from scipy.sparse import csr_matrix
    from enjade.contact.confinement import certificate

    # Three contacts around a cycle, no fixed vertices and no ground.
    J = csr_matrix([[1., -1., 0.], [0., 1., -1.], [-1., 0., 1.]])
    y = certificate(J, np.array([.2, .1, -.1]))
    np.testing.assert_allclose(y, np.full(3, 1/3))
    assert certificate(J, np.array([.2, .1, -.31])) is None
    assert certificate(J[:2], np.array([.2, .1])) is None
    assert certificate(csr_matrix((1, 0)), np.array([.2])) is not None


def test_contact_warning_on_first_step():
    import pytest
    from enjade.model.scene import Model
    from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings

    def run(interval):
        points = np.array([[-.01, -.01, .0005], [.01, -.01, .0005], [0, .01, .0005]], 'f')
        model = Model.mesh(points, [[0, 1, 2]], mass=.001, collision_thickness=.00025,
                           planes=[(0, 0, 1, 0), (0, 0, -1, -.001)])
        cfg = SimulationCfg(dt=1/120, sweeps=5, contact_warning_interval=interval,
                            solver=SolverSettings(inner=10, hybrid_dat_coordinates=None))
        sim = Simulation(model, cfg=cfg)
        sim.step()
        return sim.world.positions().copy()

    baseline = run(0)
    with pytest.warns(RuntimeWarning, match="Infeasible linearized.*0.15 mm"):
        checked = run(1)
    np.testing.assert_array_equal(checked, baseline)
