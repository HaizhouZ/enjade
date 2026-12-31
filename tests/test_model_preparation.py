from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
from numpy.typing import ArrayLike

from enjade import ClothCfg, MeshCfg, PlaneCfg, SceneCfg, ShellMaterial, TriangleMeshCfg
from enjade.api.model import ContactSettings
from enjade.backend import runtime as gpu
from enjade.core.layout import mesh as preparation
from enjade.core.layout.body_model import BodyModel

"""Independent initialization oracles and explicit preparation traffic boundary."""


def reference_mesh(
    positions: ArrayLike,
    triangles: ArrayLike = (),
    tets: ArrayLike = (),
    mass: float | np.ndarray = 0.001,
    membrane: tuple[float, float, float] | None = None,
    solid: tuple[float, float, float] = (100000.0, 0.3, 0.0),
    bending: tuple[float, float] | None = None,
    pinned: ArrayLike = (),
    planes: ArrayLike = (),
    contact: ContactSettings | None = None,
    name: str = "world",
    bodies: tuple[BodyModel, ...] = (),
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    q = np.asarray(positions, dtype=np.float32).reshape(-1, 3).copy()
    tri = np.asarray(triangles, dtype=np.int32).reshape(-1, 3).copy()
    tet = np.asarray(tets, dtype=np.int32).reshape(-1, 4).copy()
    if len(tet) and (not len(tri)):
        boundary: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
        for ids in tet:
            for local in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)):
                face = tuple(int(ids[i]) for i in local)
                boundary.setdefault(tuple(sorted(face)), []).append(face)
        if any(len(faces) > 2 for faces in boundary.values()):
            raise ValueError("Nonmanifold tetrahedral boundary")
        tri = (
            np.asarray(
                [faces[0] for faces in boundary.values() if len(faces) == 1],
                dtype=np.int32,
            )
            .reshape(-1, 3)
            .copy()
        )
    if membrane is None:
        membrane = (0.0, 0.0, 0.0) if len(tet) else (20.0, 20.0, 0.0)
    if bending is None:
        bending = (0.0, 0.0) if len(tet) else (0.0001, 0.0)
    n = len(q)
    if any(np.any(x < 0) or np.any(x >= n) for x in (tri, tet)):
        raise ValueError("Mesh index out of range")
    poses: list[np.ndarray] = []
    areas: list[float] = []
    for a, b, c in tri:
        u, v = (q[b].astype(float) - q[a], q[c].astype(float) - q[a])
        length, area2 = (np.linalg.norm(u), np.linalg.norm(np.cross(u, v)))
        if area2 < 1e-12:
            raise ValueError("Degenerate rest triangle")
        dm = np.array([[length, np.dot(u, v) / length], [0, area2 / length]])
        poses.append(np.linalg.inv(dm))
        areas.append(area2 * 0.5)
    tetpose: list[np.ndarray] = []
    for e in tet:
        dm = (q[e[1:]].astype(float) - q[e[0]]).T
        if np.linalg.det(dm) <= 1e-12:
            raise ValueError("Tetrahedra require positive nonzero rest volume")
        tetpose.append(np.linalg.inv(dm))
    edges: dict[tuple[int, ...], list[int]] = {}
    for a, b, c in tri:
        for u, v, opposite in ((a, b, c), (b, c, a), (c, a, b)):
            key = tuple(sorted((int(u), int(v))))
            if key not in edges:
                edges[key] = [int(opposite), -1, int(u), int(v)]
            elif edges[key][1] == -1:
                row = edges[key]
                if (u, v) != (row[3], row[2]):
                    raise ValueError("Surface winding must be consistent")
                row[1] = int(opposite)
            else:
                raise ValueError("Nonmanifold surface edge")
    edge = np.asarray(list(edges.values()), dtype=np.int32).reshape(-1, 4).copy()
    angles: list[float] = []
    lengths: list[float] = []
    for a, b, c, d in edge:
        ev = q[d].astype(float) - q[c]
        lengths.append(np.linalg.norm(ev))
        theta = 0.0
        if a >= 0 and b >= 0:
            n1 = np.cross(q[c] - q[a], q[d] - q[a]).astype(float)
            n2 = np.cross(q[d] - q[b], q[c] - q[b]).astype(float)
            n1 /= np.linalg.norm(n1)
            n2 /= np.linalg.norm(n2)
            theta = np.arctan2(
                np.dot(np.cross(n1, n2), ev / lengths[-1]),
                np.clip(np.dot(n1, n2), -1, 1),
            )
        angles.append(theta)
    E, nu, kd = solid
    if E < 0 or not -1 < nu < 0.5 or kd < 0:
        raise ValueError("Invalid isotropic solid coefficients")
    mu, lam = (E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu)))
    flags = np.ones(n, np.int32)
    flags[np.asarray(pinned, dtype=np.int32)] = 0
    data = {
        "particle_mass": np.broadcast_to(mass, (n,)).astype(np.float32).copy(),
        "particle_flags": flags,
        "tri_indices": tri,
        "tri_poses": np.asarray(poses, np.float32).reshape(-1, 2, 2),
        "tri_areas": np.asarray(areas, np.float32),
        "tri_materials": np.tile([*membrane, 0, 0], (len(tri), 1)).astype(np.float32),
        "tet_indices": tet,
        "tet_poses": np.asarray(tetpose, np.float32).reshape(-1, 3, 3),
        "tet_materials": np.tile([mu, lam, kd], (len(tet), 1)).astype(np.float32),
        "edge_indices": edge,
        "edge_rest_angle": np.asarray(angles, np.float32),
        "edge_rest_length": np.asarray(lengths, np.float32),
        "edge_bending_properties": np.tile(bending, (len(edge), 1)).astype(np.float32),
    }
    return (q, data)


def reference_area_lumped_mass(
    q: np.ndarray, faces: np.ndarray, areal_density: float
) -> np.ndarray:
    """Lump one third of each rest triangle's mass to each incident vertex."""
    area = (
        np.linalg.norm(
            np.cross(q[faces[:, 1]] - q[faces[:, 0]], q[faces[:, 2]] - q[faces[:, 0]]),
            axis=1,
        )
        / 2
    )
    mass = np.zeros(len(q))
    for col in range(3):
        np.add.at(mass, faces[:, col], area * areal_density / 3)
    return mass


def reference_map_plate_bending(model: PlateModel, modulus: float) -> None:
    """Map source plate modulus to the native length-weighted hinge law."""
    areas: dict[tuple[int, ...], float] = {}
    for tri, area in zip(model.data["tri_indices"], model.data["tri_areas"]):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((int(tri[a]), int(tri[b]))))
            areas[key] = areas.get(key, 0.0) + float(area)
    for index, (edge, length) in enumerate(
        zip(model.data["edge_indices"], model.data["edge_rest_length"])
    ):
        if edge[1] >= 0:
            model.data["edge_bending_properties"][index, 0] = (
                modulus * float(length) / areas[tuple(sorted(map(int, edge[2:])))]
            )


def reference_build_contact_areas(model: AreaModel) -> tuple[np.ndarray, np.ndarray]:
    if len(model.data["tet_indices"]):
        raise ValueError(
            "Area-weighted contact currently supports shells and rigid bodies"
        )
    if model.contact.reference_area <= 0:
        raise ValueError("A positive fixed contact reference area is required")
    n = len(model.rest)
    soft = model.soft_vertex_count
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    area = np.zeros(n, dtype=np.float64)
    for tri, measure in zip(model.data["tri_indices"], model.data["tri_areas"]):
        if np.any(tri >= soft):
            raise ValueError("Shell triangle crosses rigid ownership")
        area[tri] += float(measure) / 3
        for i in tri[1:]:
            parent[find(int(i))] = find(int(tri[0]))
    roots = [find(i) for i in range(soft)]
    _, component = np.unique(roots, return_inverse=True)
    labels = np.empty(n, np.int32)
    labels[:soft] = component
    base = int(component.max() + 1) if soft else 0
    begin = soft
    for j, body in enumerate(model.bodies):
        labels[begin : begin + len(body.points)] = base + j
        begin += len(body.points)
    if soft and np.any(area[:soft] <= 0):
        raise ValueError("Area-weighted soft vertices must belong to a shell surface")
    area[:soft] /= model.contact.reference_area
    area[soft:] = 1
    return (area.astype(np.float32), labels)


@dataclass
class AreaModel:
    rest: np.ndarray
    soft_vertex_count: int
    data: dict[str, np.ndarray]
    bodies: list[BodyModel]
    contact: ContactSettings


@dataclass
class PlateModel:
    rest: np.ndarray
    data: dict[str, np.ndarray]


def host(value: gpu.Tensor | ArrayLike) -> np.ndarray:
    return value.numpy() if isinstance(value, gpu.Tensor) else np.asarray(value)


@contextmanager
def sealed_preparation():
    export = gpu.Tensor.numpy

    def metadata(
        value: gpu.Tensor, *, expected: type[np.generic] | None = None
    ) -> np.ndarray:
        assert (
            value.dtype in ("int32", "float64") and value.ndim == 1 and len(value) <= 10
        ), (
            value.shape,
            value.dtype,
        )
        return export(value) if expected is None else export(value, expected=expected)

    with patch.object(gpu.Tensor, "numpy", metadata):
        yield


def compare_geometry():
    rng = np.random.default_rng(836)
    for n in (2, 5, 17):
        q = np.array(
            [[i / n, j / n, 0.01 * rng.normal()] for j in range(n) for i in range(n)]
        )
        tri_rows: list[tuple[int, int, int]] = []
        for j in range(n - 1):
            for i in range(n - 1):
                a = j * n + i
                tri_rows.extend(((a, a + 1, a + n + 1), (a, a + n + 1, a + n)))
        tri = np.asarray(tri_rows, np.int32)
        with sealed_preparation():
            model = SceneCfg(
                fem=MeshCfg(positions=q, triangles=tri, collision_thickness=0.0001)
            ).to_model()
        rest, expected = reference_mesh(q, tri)
        for name, value in expected.items():
            actual = host(vars(model.data)[name])
            if value.dtype.kind in "iu":
                np.testing.assert_array_equal(actual, value)
            else:
                np.testing.assert_allclose(actual, value, rtol=3e-6, atol=3e-7)
        density = 0.384
        expected_mass = reference_area_lumped_mass(q, tri, density).astype(np.float32)
        with sealed_preparation():
            mass = preparation.shell_mass(q, tri, density)
        np.testing.assert_allclose(host(mass), expected_mass, rtol=1e-6, atol=0)
        raw = PlateModel(
            rest=rest, data={k: host(v) for k, v in vars(model.data).items()}
        )
        # The cloth material initializes boundary hinges with its bending
        # modulus before the plate mapping updates interior hinges.
        raw.data["edge_bending_properties"][:, 0] = 0.009
        reference_map_plate_bending(raw, 0.009)
        with sealed_preparation():
            plate = SceneCfg(
                cloth={
                    "plate": ClothCfg(
                        geometry=TriangleMeshCfg(vertices=q, faces=tri),
                        material=ShellMaterial(bending_modulus=0.009),
                    )
                }
            ).to_model()
        np.testing.assert_allclose(
            host(plate.data.edge_bending_properties),
            raw.data["edge_bending_properties"],
            rtol=1e-6,
            atol=0,
        )


def compare_area():
    q = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0], [4, 0, 0], [3, 1, 0]], np.float32
    )
    m = SceneCfg(
        fem=MeshCfg(
            positions=q,
            triangles=[[1, 2, 0], [4, 5, 3]],
            collision_thickness=0.0001,
        ),
        contact=ContactSettings(reference_area=0.03),
    ).to_model()
    raw = AreaModel(
        rest=q,
        soft_vertex_count=6,
        data={k: host(v) for k, v in vars(m.data).items()},
        bodies=[],
        contact=m.contact,
    )
    expected, labels = reference_build_contact_areas(raw)
    with sealed_preparation():
        area, components, _, _ = m.contact_areas()
    np.testing.assert_allclose(host(area), expected, rtol=1e-6, atol=0)
    result = host(components)
    np.testing.assert_array_equal(
        result[:, None] == result[None, :], labels[:, None] == labels[None, :]
    )


def compare_tets():
    q = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], np.int32)
    _, expected = reference_mesh(q, tets=tets)
    with sealed_preparation():
        m = SceneCfg(fem=MeshCfg(positions=q, tets=tets)).to_model()
    for name in ("tri_indices", "edge_indices"):
        np.testing.assert_array_equal(host(vars(m.data)[name]), expected[name])
    np.testing.assert_allclose(
        host(m.data.tet_poses), expected["tet_poses"], rtol=1e-6, atol=1e-7
    )


def compare_builder():
    q = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float64)
    with sealed_preparation():
        mesh = TriangleMeshCfg(vertices=q, faces=[[0, 1, 2]])
        m = SceneCfg(
            cloth={
                "one": ClothCfg(geometry=mesh),
                "two": ClothCfg(geometry=mesh, position=(2, 0, 0)),
            },
            planes={"floor": PlaneCfg(normal=(0, 0, 2), offset=1)},
        ).to_model()
        scaled = m.to_length_unit("cm")
    np.testing.assert_array_equal(
        host(m.rest), np.concatenate([q, q + [2, 0, 0]]).astype(np.float32)
    )
    np.testing.assert_array_equal(host(m.planes), [[0, 0, 1, 0.5]])
    np.testing.assert_array_equal(host(scaled.rest), host(m.rest) * 100)
    np.testing.assert_array_equal(
        host(scaled.data.particle_mass), host(m.data.particle_mass)
    )


def invalid_inputs():
    q = np.eye(3)
    for tri in (
        [[0, 1, 1]],
        [[0, 1, 3]],
        [[0, 1, 2], [0, 1, 2]],
        [[0, 1, 2], [1, 0, 2], [0, 1, 2]],
    ):
        try:
            SceneCfg(
                fem=MeshCfg(positions=q, triangles=tri, collision_thickness=0.0001)
            ).to_model()
        except ValueError:
            pass
        else:
            raise AssertionError(("accepted invalid mesh", tri))


def validation_inputs():
    model = SceneCfg(
        fem=MeshCfg(
            positions=np.eye(3), triangles=[[0, 1, 2]], collision_thickness=0.0001
        )
    ).to_model()
    invalid = (
        ("collision_vertex_mask", np.array([1, 0.5, 0], np.float32)),
        ("collision_vertex_mask", np.ones(2, np.int32)),
        ("dat_group", np.array([1, 2, 0], np.int32)),
        ("dat_group", np.array([0, 1, 3], np.int32)),
        ("dat_group", np.arange(3, dtype=np.float32)),
        ("particle_mass", np.array([1, -1, 1], np.float32)),
        ("particle_mass", np.array([1, np.nan, 1], np.float32)),
    )
    for on_device in (False, True):
        for key, value in invalid:
            candidate = model.clone()
            candidate.rest = host(candidate.rest)
            for field, data in vars(candidate.data).items():
                if isinstance(data, gpu.Tensor):
                    vars(candidate.data)[field] = host(data)
            vars(candidate.data)[key] = gpu.tensor(value) if on_device else value
            try:
                candidate.validate()
            except ValueError:
                pass
            else:
                raise AssertionError(("accepted invalid field", key, on_device))
    raw = model.clone()
    raw.rest = host(raw.rest)
    for field, data in vars(raw.data).items():
        if isinstance(data, gpu.Tensor):
            vars(raw.data)[field] = host(data)
    raw.data.collision_vertex_mask = np.array([True, False, True])
    raw.data.dat_group = np.arange(3, dtype=np.uint64)
    raw.validate()


def multiworld_reuse():
    from solver_helpers import cloth

    from enjade.api.simulation import Simulation, SimulationCfg

    model = cloth(5)
    model.contact.capacity = 256
    with sealed_preparation():
        sim = Simulation(model, num_envs=3, cfg=SimulationCfg(sweeps=2))
        assert sim.preparation.statistics == {
            "inputs": 1,
            "bvh": 2,
            "compact-plan": 1,
            "material-plan": 1,
            "query-plan": 2,
            "wide-children": 2,
        }
    assert not sim.preparation.inputs and not sim.preparation.material_plans
    a, b, c = [batch.local_data for batch in sim.runtime_batches]
    assert a.plan.scales.data_ptr() == b.plan.scales.data_ptr()
    assert a.plan.scales.data_ptr() == c.plan.scales.data_ptr()
    assembly_a, assembly_b, assembly_c = [
        solver.assembly for solver in sim.execution.solvers
    ]
    for first, second in (
        (a.plan.elements, b.plan.elements),
        (assembly_a.material.rows, assembly_b.material.rows),
        (assembly_a.material.columns, assembly_b.material.columns),
        (assembly_a.material.sources, assembly_b.material.sources),
    ):
        assert first.data_ptr() == second.data_ptr()
    contact_states: list[gpu.Tensor] = []
    for world in sim.worlds:
        assert world.contact_history is not None
        contact_states.append(world.contact_history.state)
    for buffers in (
        [x.data.coefficients for x in (assembly_a, assembly_b, assembly_c)],
        [x.data.inverse for x in (assembly_a, assembly_b, assembly_c)],
        [x.data.rows for x in (assembly_a, assembly_b, assembly_c)],
        [x.contact_inputs for x in sim.runtime_batches],
        [world.velocity for world in sim.worlds],
        [world.force for world in sim.worlds],
        contact_states,
        [world.position_data for world in sim.worlds],
    ):
        assert len({buffer.data_ptr() for buffer in buffers}) == 3
    sim.enable_graph()
    sim.step()
    np.testing.assert_array_equal(sim.worlds[0].positions(), sim.worlds[1].positions())
    for index, world in enumerate(sim.worlds[:2]):
        materials = world.model.data.tri_materials
        assert isinstance(materials, gpu.Tensor)
        values = materials.clone()
        values[0, 0] = 22.0 + index
        world.update_material(tri_materials=values)
    assert sim.worlds[0].material_revision == sim.worlds[1].material_revision
    assert sim.worlds[0].input_key != sim.worlds[1].input_key
    sim.reset()
    assert (
        sim.runtime_batches[0].local_data.plan.scales.data_ptr()
        != sim.runtime_batches[1].local_data.plan.scales.data_ptr()
    )
    sim.reset()
    assert sim.preparation.statistics["bvh"] == 2
    assert sim.preparation.statistics["material-plan"] == 1


def test_model_preparation():
    compare_geometry()
    compare_area()
    compare_tets()
    compare_builder()
    invalid_inputs()
    validation_inputs()
    multiworld_reuse()


def test_tet_boundary_covers_last_block_after_face_deduplication():
    # 17 pairs sharing one face each: 136 inputs, but only 119 unique keys.
    # Launching by key count used to skip the last eight input faces.
    pairs = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=np.int32)
    tets = np.concatenate([pairs + 5 * i for i in range(17)])
    expected = {
        tuple(sorted((5 * i + a, 5 * i + b, 5 * i + tip)))
        for i in range(17)
        for a, b in ((0, 1), (1, 2), (2, 0))
        for tip in (3, 4)
    }
    faces = preparation.tet_boundary(tets).numpy()
    assert len(faces) == len(expected)
    assert {tuple(sorted(face)) for face in faces} == expected


def test_compiled_mesh_owns_device_indices():
    faces = gpu.tensor([[0, 1, 2]], dtype=gpu.int32)
    geometry = TriangleMeshCfg(vertices=np.eye(3), faces=faces)
    model = SceneCfg(cloth={"sheet": ClothCfg(geometry=geometry)}).to_model()
    faces.fill_(0)
    np.testing.assert_array_equal(host(model.data.tri_indices), [[0, 1, 2]])
