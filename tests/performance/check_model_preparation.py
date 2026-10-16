"""Independent initialization oracles and explicit preparation traffic boundary."""

import copy
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from vertex_lab.common import runtime as gpu
from vertex_lab.common.packing import reorder_model
from vertex_lab.contact.contact_state import build_contact_areas
from vertex_lab.model.model import Model, ContactSettings
from vertex_lab.model.modeling import SceneBuilder
from vertex_lab.model import preparation
import model_preparation_oracle as oracle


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
            model = Model.mesh(q, tri)
        rest, expected = oracle.mesh(q, tri)
        for name, value in expected.items():
            actual = host(model.data[name])
            if value.dtype.kind in "iu":
                np.testing.assert_array_equal(actual, value)
            else:
                np.testing.assert_allclose(actual, value, rtol=3e-6, atol=3e-7)
        density = 0.384
        expected_mass = oracle.area_lumped_mass(q, tri, density).astype(np.float32)
        with sealed_preparation():
            mass = preparation.shell_mass(q, tri, density)
        np.testing.assert_array_equal(host(mass), expected_mass)
        raw = SimpleNamespace(
            rest=rest, data={k: host(v) for k, v in model.data.items()}
        )
        oracle.map_plate_bending(raw, 0.009)
        with sealed_preparation():
            preparation.plate_bending(model, 0.009)
        np.testing.assert_array_equal(
            host(model.data["edge_bending_properties"]),
            raw.data["edge_bending_properties"],
        )
    print("PASS reference matrices, hinge winding/order, mass and plate mapping")


def compare_reorder():
    q = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0], [4, 0, 0], [3, 1, 0]], np.float32
    )
    m = Model.mesh(q, [[1, 2, 0], [4, 5, 3]])
    raw = SimpleNamespace(
        rest=q, data={k: host(v) for k, v in m.data.items()}, bodies=[]
    )
    raw.clone = lambda: copy.deepcopy(raw)
    _, expected, inverse = oracle.reorder_model(raw, "color_spatial")
    with sealed_preparation():
        actual, order, backward = reorder_model(m, "color_spatial")
    np.testing.assert_array_equal(host(order), expected)
    np.testing.assert_array_equal(host(backward), inverse)
    np.testing.assert_array_equal(host(actual.rest), q[expected])
    print("PASS exact physical spatial permutation and inverse")


def compare_area():
    q = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0], [4, 0, 0], [3, 1, 0]], np.float32
    )
    m = Model.mesh(
        q, [[1, 2, 0], [4, 5, 3]], contact=ContactSettings(reference_area=0.03)
    )
    raw = SimpleNamespace(
        rest=q,
        soft_vertex_count=6,
        data={k: host(v) for k, v in m.data.items()},
        bodies=[],
        contact=m.contact,
    )
    expected, labels = oracle.build_contact_areas(raw)
    with sealed_preparation():
        area, components = build_contact_areas(m)
    np.testing.assert_array_equal(host(area), expected)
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
        np.testing.assert_array_equal(host(m.data[name]), expected[name])
    np.testing.assert_allclose(
        host(m.data["tet_poses"]), expected["tet_poses"], rtol=1e-6, atol=1e-7
    )
    print("PASS GPU tetrahedral exterior and inverse rest matrices")


def compare_builder():
    q = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float64)
    with sealed_preparation():
        m = (
            SceneBuilder()
            .add_shell_material("a")
            .add_mesh("triangle", q, [[0, 1, 2]])
            .add_shell_object("one", "triangle", "a")
            .add_shell_object("two", "triangle", "a", position=(2, 0, 0))
            .add_plane("floor", normal=(0, 0, 2), offset=1)
            .build()
        )
        scaled = m.to_length_unit("cm")
    np.testing.assert_array_equal(
        host(m.rest), np.concatenate([q, q + [2, 0, 0]]).astype(np.float32)
    )
    np.testing.assert_array_equal(host(m.planes), [[0, 0, 1, 0.5]])
    np.testing.assert_array_equal(host(scaled.rest), host(m.rest) * 100)
    np.testing.assert_array_equal(
        host(scaled.data["particle_mass"]), host(m.data["particle_mass"])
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
            Model.mesh(q, tri)
        except ValueError:
            pass
        else:
            raise AssertionError(("accepted invalid mesh", tri))
    print("PASS invalid index, repeated corner, winding and nonmanifold rejection")


def validation_inputs():
    model = Model.mesh(np.eye(3), [[0, 1, 2]])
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
            candidate.data = {k: host(v) for k, v in candidate.data.items()}
            candidate.data[key] = gpu.tensor(value) if on_device else value
            try:
                candidate.validate()
            except ValueError:
                pass
            else:
                raise AssertionError(("accepted invalid field", key, on_device))
    raw = model.clone()
    raw.rest = host(raw.rest)
    raw.data = {k: host(v) for k, v in raw.data.items()}
    raw.data["collision_vertex_mask"] = np.array([True, False, True])
    raw.data["dat_group"] = np.arange(3, dtype=np.uint64)
    raw.validate()
    print("PASS host/device validation parity, binary masks and DAT representatives")


def multiworld_reuse():
    from vertex_lab.model.model import cloth
    from vertex_lab.solver.runtime import Simulation

    model = cloth(5)
    model.contact.capacity = 256
    changed = model.clone()
    changed.data["tri_materials"][0, 0] = 21.0
    with sealed_preparation():
        sim = Simulation([model.clone(), model.clone(), changed], sweeps=2)
    assert sim.preparation.statistics == {
        "inputs": 2,
        "bvh": 2,
        "compact-plan": 2,
        "material-plan": 2,
        "query-plan": 4,
    }, sim.preparation.statistics
    assert not sim.preparation.inputs and not sim.preparation.results
    a, b, c = [batch.compact_local for batch in sim.runtime_batches]
    assert a.plan["geometry_scale"].data_ptr() == b.plan["geometry_scale"].data_ptr()
    assert a.plan["geometry_scale"].data_ptr() != c.plan["geometry_scale"].data_ptr()
    for name in ("elements", "material_rows", "material_cols", "sources"):
        assert a.pcg.arrays[name].data_ptr() == b.pcg.arrays[name].data_ptr()
    for name in ("coefficients", "inverse", "rowptr", "bits", "contact_inputs"):
        assert len({local.pcg.arrays[name].data_ptr() for local in (a, b, c)}) == 3
    for attr in ("velocity", "force", "contact_slot_state", "args"):
        values = [getattr(world, attr) for world in sim.worlds]
        if attr == "args":
            values = [v[2] for v in values]
        assert len({v.data_ptr() for v in values}) == 3
    sim.enable_graph()
    sim.step()
    np.testing.assert_array_equal(sim.worlds[0].positions(), sim.worlds[1].positions())
    for index, world in enumerate(sim.worlds[:2]):
        values = world.model.data["tri_materials"].clone()
        values[0, 0] = 22.0 + index
        world.update_material("tri_materials", values)
    assert sim.worlds[0].material_revision == sim.worlds[1].material_revision
    assert sim.worlds[0].input_key != sim.worlds[1].input_key
    sim._rebuild_solver()
    assert (
        sim.runtime_batches[0].compact_local.plan["geometry_scale"].data_ptr()
        != sim.runtime_batches[1].compact_local.plan["geometry_scale"].data_ptr()
    )
    sim.reset()
    assert sim.preparation.statistics["bvh"] == 2
    assert sim.preparation.statistics["material-plan"] == 3
    print("PASS multiworld immutable reuse, heterogeneous inputs, isolation and reset")


if __name__ == "__main__":
    compare_geometry()
    compare_reorder()
    compare_area()
    compare_tets()
    compare_builder()
    invalid_inputs()
    validation_inputs()
    multiworld_reuse()
