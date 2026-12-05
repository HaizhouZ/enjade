from dataclasses import dataclass
from typing import Any

"""Independent initialization oracles and explicit preparation traffic boundary."""

from contextlib import contextmanager
from unittest.mock import patch

import model_preparation_oracle as oracle
import numpy as np

from enjade.common import runtime as gpu
from enjade.model import mesh as preparation
from enjade.model.scene import ContactSettings, Model
from enjade import ClothCfg, PlaneCfg, SceneCfg, TriangleMeshCfg


@dataclass
class AreaModel:
    rest: Any
    soft_vertex_count: Any
    data: Any
    bodies: Any
    contact: Any


@dataclass
class PlateModel:
    rest: Any
    data: Any


def host(value):
    return value.numpy() if isinstance(value, gpu.Tensor) else np.asarray(value)


@contextmanager
def sealed_preparation():
    export = gpu.Tensor.numpy

    def metadata(value):
        assert (
            value.dtype in ("int32", "float64") and value.ndim == 1 and len(value) <= 10
        ), (value.shape, value.dtype)
        return export(value)

    with patch.object(gpu.Tensor, "numpy", metadata):
        yield


def compare_geometry():
    rng = np.random.default_rng(836)
    for n in (2, 5, 17):
        q = np.array(
            [[i / n, j / n, 0.01 * rng.normal()] for j in range(n) for i in range(n)]
        )
        tri = []
        for j in range(n - 1):
            for i in range(n - 1):
                a = j * n + i
                tri.extend(((a, a + 1, a + n + 1), (a, a + n + 1, a + n)))
        tri = np.asarray(tri, np.int32)
        with sealed_preparation():
            model = Model.mesh(q, tri, collision_thickness=0.0001)
        rest, expected = oracle.mesh(q, tri)
        for name, value in expected.items():
            actual = host(vars(model.data)[name])
            if value.dtype.kind in "iu":
                np.testing.assert_array_equal(actual, value)
            else:
                np.testing.assert_allclose(actual, value, rtol=3e-6, atol=3e-7)
        density = 0.384
        expected_mass = oracle.area_lumped_mass(q, tri, density).astype(np.float32)
        with sealed_preparation():
            mass = preparation.shell_mass(q, tri, density)
        np.testing.assert_allclose(host(mass), expected_mass, rtol=1e-6, atol=0)
        raw = PlateModel(rest=rest, data={k: host(v) for k, v in vars(model.data).items()})
        oracle.map_plate_bending(raw, 0.009)
        with sealed_preparation():
            model.plate_bending(0.009)
        np.testing.assert_allclose(
            host(model.data.edge_bending_properties),
            raw.data["edge_bending_properties"],
            rtol=1e-6, atol=0,
        )
    print("PASS reference matrices, hinge winding/order, mass and plate mapping")


def compare_area():
    q = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0], [4, 0, 0], [3, 1, 0]], np.float32
    )
    m = Model.mesh(
        q, [[1, 2, 0], [4, 5, 3]], collision_thickness=0.0001, contact=ContactSettings(reference_area=0.03)
    )
    raw = AreaModel(
        rest=q,
        soft_vertex_count=6,
        data={k: host(v) for k, v in vars(m.data).items()},
        bodies=[],
        contact=m.contact,
    )
    expected, labels = oracle.build_contact_areas(raw)
    with sealed_preparation():
        area, components, _, _ = m.contact_areas()
    np.testing.assert_allclose(host(area), expected, rtol=1e-6, atol=0)
    result = host(components)
    np.testing.assert_array_equal(
        result[:, None] == result[None, :], labels[:, None] == labels[None, :]
    )
    print("PASS ordered contact area and connected-surface equivalence")


def compare_tets():
    q = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], np.int32)
    _, expected = oracle.mesh(q, tets=tets)
    with sealed_preparation():
        m = Model.mesh(q, tets=tets)
    for name in ("tri_indices", "edge_indices"):
        np.testing.assert_array_equal(host(vars(m.data)[name]), expected[name])
    np.testing.assert_allclose(
        host(m.data.tet_poses), expected["tet_poses"], rtol=1e-6, atol=1e-7
    )
    print("PASS GPU tetrahedral exterior and inverse rest matrices")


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
    print("PASS multi-object ownership, translation, plane and unit preparation")


def invalid_inputs():
    q = np.eye(3)
    for tri in (
        [[0, 1, 1]],
        [[0, 1, 3]],
        [[0, 1, 2], [0, 1, 2]],
        [[0, 1, 2], [1, 0, 2], [0, 1, 2]],
    ):
        try:
            Model.mesh(q, tri, collision_thickness=0.0001)
        except ValueError:
            pass
        else:
            raise AssertionError(("accepted invalid mesh", tri))
    print("PASS invalid index, repeated corner, winding and nonmanifold rejection")


def validation_inputs():
    model = Model.mesh(np.eye(3), [[0, 1, 2]], collision_thickness=0.0001)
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
    print("PASS host/device validation parity, binary masks and DAT representatives")


def multiworld_reuse():
    from enjade.model.scene import cloth
    from enjade.solver.runtime import Simulation, SimulationCfg

    model = cloth(5)
    model.contact.capacity = 256
    changed = model.clone()
    changed.data.tri_materials[0, 0] = 21.0
    with sealed_preparation():
        sim = Simulation(model, num_envs=3, cfg=SimulationCfg(sweeps=2))
        assert sim.preparation.statistics == {
            "inputs": 1, "bvh": 2, "compact-plan": 1, "material-plan": 1,
            "query-plan": 2, "wide-children": 2,
        }
        # Replacing one world rebuilds the batch with two distinct materials.
        sim.replace_world(2, changed, None, None)
    assert sim.preparation.statistics == {
        "inputs": 2,
        "bvh": 4,
        "compact-plan": 2,
        "material-plan": 3,
        "query-plan": 6,
        "wide-children": 6,
    }, sim.preparation.statistics
    assert not sim.preparation.inputs and not sim.preparation.material_plans
    a, b, c = [batch.local_data for batch in sim.runtime_batches]
    assert a.plan.scales.data_ptr() == b.plan.scales.data_ptr()
    assert a.plan.scales.data_ptr() != c.plan.scales.data_ptr()
    assembly_a, assembly_b, assembly_c = [solver.assembly for solver in sim.solvers]
    for first, second in (
        (a.plan.elements, b.plan.elements),
        (assembly_a.material.rows, assembly_b.material.rows),
        (assembly_a.material.columns, assembly_b.material.columns),
        (assembly_a.material.sources, assembly_b.material.sources),
    ):
        assert first.data_ptr() == second.data_ptr()
    for buffers in (
        [x.data.coefficients for x in (assembly_a, assembly_b, assembly_c)],
        [x.data.inverse for x in (assembly_a, assembly_b, assembly_c)],
        [x.data.rows for x in (assembly_a, assembly_b, assembly_c)],
        [x.contact_inputs for x in sim.runtime_batches],
        [world.velocity for world in sim.worlds],
        [world.force for world in sim.worlds],
        [world.contact_history.state for world in sim.worlds],
        [world.position_data for world in sim.worlds],
    ):
        assert len({buffer.data_ptr() for buffer in buffers}) == 3
    sim.enable_graph()
    sim.step()
    np.testing.assert_array_equal(sim.worlds[0].positions(), sim.worlds[1].positions())
    for index, world in enumerate(sim.worlds[:2]):
        values = world.model.data.tri_materials.clone()
        values[0, 0] = 22.0 + index
        world.update_material(tri_materials=values)
    assert sim.worlds[0].material_revision == sim.worlds[1].material_revision
    assert sim.worlds[0].input_key != sim.worlds[1].input_key
    sim._rebuild_solver()
    assert (
        sim.runtime_batches[0].local_data.plan.scales.data_ptr()
        != sim.runtime_batches[1].local_data.plan.scales.data_ptr()
    )
    sim.reset()
    assert sim.preparation.statistics["bvh"] == 2
    assert sim.preparation.statistics["material-plan"] == 3
    print("PASS multiworld immutable reuse, heterogeneous inputs, isolation and reset")


if __name__ == "__main__":
    compare_geometry()
    compare_area()
    compare_tets()
    compare_builder()
    invalid_inputs()
    validation_inputs()
    multiworld_reuse()
