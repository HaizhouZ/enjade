"""GPU checks for physical material forces and accepted plastic history."""

from pathlib import Path
from typing import TypedDict, Unpack

import numpy as np
import numpy.typing as npt
import pytest

import enjade as ej
from enjade import (
    FibericFEM,
    Model,
    PlaneCfg,
    Plasticity,
    RodMaterial,
    SceneCfg,
    ShellMaterial,
    Simulation,
    SimulationCfg,
    TriangleMeshCfg,
)
from enjade.api import _compile
from enjade.api.world import World
from enjade.backend.runtime import Tensor
from enjade.core.fields.spec import Field


class PullOptions(TypedDict, total=False):
    sweeps: int


def reference(
    sim: Simulation, field: int, count: int, world: int = 0
) -> npt.NDArray[np.float32]:
    w = sim.worlds[world]
    start = int(w.header[field])
    return w.scalars[start : start + count].numpy(expected=np.float32)


def test_fiberic_fem_direction_and_control() -> None:
    q = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], np.float32)
    tri = [[0, 1, 2]]
    stretch = q.copy()
    stretch[1, 0] *= 1.1

    def force(
        material: ShellMaterial, *, direction: list[int] | None = None
    ) -> npt.NDArray[np.float32]:
        m = _compile.shell(
            material, q, tri, pinned_vertices=[0, 1, 2], direction=direction
        )
        sim = Simulation(m, cfg=SimulationCfg(gravity=(0, 0, 0)))
        sim.worlds[0].set_targets(stretch)
        sim.step()
        return (
            sim.execution.solvers[0]
            .assembly.data.forces.numpy(expected=np.float32)[:9, 0]
            .reshape(3, 3)
        )

    native = force(ShellMaterial())
    disabled = force(FibericFEM(longitudinal=0, transverse=0), direction=[1, 0, 0])
    np.testing.assert_array_equal(disabled, native)
    sheet = FibericFEM(longitudinal=1e6, transverse=0)
    along = force(sheet, direction=[1, 0, 0])
    across = force(sheet, direction=[0, 1, 0])
    np.testing.assert_allclose(across, native, atol=1e-5)
    tension = 1e6 * sheet.thickness * 0.005 * 0.5 * (1.1**2 - 1) * 1.1 / 0.1
    np.testing.assert_allclose(
        along - native, [[tension, 0, 0], [-tension, 0, 0], [0, 0, 0]], atol=2e-5
    )

    # Updating the matrix moduli must leave the longitudinal reinforcement active.
    m = _compile.shell(ShellMaterial(), q, tri, pinned_vertices=[0, 1, 2])
    sim = Simulation(m, cfg=SimulationCfg(gravity=(0, 0, 0)))
    sim.enable_graph()
    graph, solver = sim.graph, sim.execution.solvers[0]
    sim.world.update_material(
        tri_materials=[[0, 0, 0, sheet.longitudinal * sheet.thickness, 0]]
    )
    sim.reset()
    assert sim.graph is not graph and sim.execution.solvers[0] is solver
    sim.world.set_targets(stretch)
    sim.step()
    assembly = sim.execution.solvers[0].assembly
    forces = assembly.data.forces.numpy(expected=np.float32)[:9, 0].reshape(3, 3)
    np.testing.assert_allclose(forces, along - native, atol=2e-5, rtol=1e-5)
    # The Gauss–Newton block between corners 0 and 1 is rank one.
    # Inspect it before publication eliminates prescribed rows.
    assembly.call_material()
    (pair,) = np.flatnonzero(
        (assembly.material.pairs.numpy(expected=np.int32) == [0, 1]).all(axis=1)
    )
    block = (
        assembly.data.coefficients[9 * pair : 9 * pair + 9]
        .numpy(expected=np.float32)
        .reshape(3, 3)
    )
    k = sheet.longitudinal * sheet.thickness * 0.005 * (1.1 / 0.1) ** 2
    np.testing.assert_allclose(block, np.diag([-k, 0, 0]), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("solid", [False, True])
def test_plastic_return_and_reset(solid: bool) -> None:
    q = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], np.float32)
    law = Plasticity(yield_strain=0.02, rate=60)
    if solid:
        m = ej.SceneCfg(
            fem=ej.MeshCfg(
                positions=q, tets=[[0, 1, 2, 3]], pinned=range(4), plasticity=law
            )
        ).to_model()
        dim, field = 3, Field.tet_poses
    else:
        q = q[:3]
        m = _compile.shell(
            ShellMaterial(), q, [[0, 1, 2]], pinned_vertices=range(3), plasticity=law
        )
        dim, field = 2, Field.tri_poses
    s = Simulation(m, num_envs=2)
    s.enable_graph()
    assert all(o.hybrid_dat_coordinates == "unit" for o in s.effective_pcg_options)
    start = reference(s, field, dim**2)
    for world, scale in zip(s.worlds, (1.2, 1.01)):
        target = q.copy()
        target[:, 0] *= scale
        world.set_targets(target)
    s.step()
    expected = start.copy()
    assert law.yield_strain is not None
    expected[0] *= np.exp(
        -(np.log(1.2) - law.yield_strain) * (1 - np.exp(-law.rate * s.dt))
    )
    np.testing.assert_allclose(reference(s, field, dim**2), expected, rtol=1e-5)
    np.testing.assert_array_equal(reference(s, field, dim**2, 1), start)
    if not solid:
        for i, value in enumerate((expected, start)):
            packed = (
                s.execution.solvers[i]
                .assembly.local.plan.elements.numpy()[0, 7:11]
                .view(np.float32)
            )
            np.testing.assert_allclose(packed, value, rtol=1e-5)
    s.reset([1])
    np.testing.assert_allclose(reference(s, field, dim**2), expected, rtol=1e-5)
    graph = s.graph
    name = "tet_poses" if solid else "tri_poses"
    rest = getattr(s.worlds[0].model.data, name).numpy() * 1.1
    s.worlds[0].update_material(**{name: rest})
    with pytest.raises(RuntimeError, match="material changes"):
        s.reset([1])
    s.reset([0])
    s.step()
    s.reset()
    assert s.graph is graph
    np.testing.assert_array_equal(reference(s, field, dim**2), rest.ravel())
    np.testing.assert_array_equal(reference(s, field, dim**2, 1), start)
    assert not s.worlds[0].plastic_strain.numpy().any()


def pull_and_release(
    model: Model,
    axis: int,
    force: float,
    hold: int,
    release: int,
    **options: Unpack[PullOptions],
) -> tuple[World[Tensor], np.float32 | np.float64, np.float32 | np.float64]:
    assert isinstance(model.rest, Tensor)
    q = model.rest.numpy(expected=np.float32)
    end = q[:, axis] == q[:, axis].max()
    sim = Simulation(model, cfg=SimulationCfg(gravity=(0, 0, 0), **options))
    sim.enable_graph()
    load = np.zeros_like(q)
    load[end, axis] = force / end.sum()
    for _ in range(hold):
        sim.world.set_forces(load)
        sim.step()
    peak = sim.world.positions()[end, axis].mean()
    sim.world.set_forces(np.zeros_like(q))
    for _ in range(release):
        sim.step()
    return sim.world, peak, sim.world.positions()[end, axis].mean()


def test_unload_retains_plastic_extension() -> None:
    q = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], np.float32)
    for law in (None, Plasticity(yield_strain=0.01, rate=500)):
        model = _compile.shell(
            ShellMaterial(membrane_damping_time=0.012),
            q,
            [[0, 1, 2]],
            pinned_vertices=[0, 2],
            plasticity=law,
        )
        world, peak, final = pull_and_release(model, 0, 0.4, 16, 120)
        assert peak > 0.105
        reference_length = 1 / world.reference_snapshot()["tri_poses"][0, 0, 0]
        assert final == pytest.approx(reference_length, abs=1e-5)
        if law is None:
            assert reference_length == pytest.approx(0.1)
        else:
            assert reference_length > 0.115


@pytest.mark.parametrize("rope", [True, False], ids=["rod", "carton"])
def test_unloaded_length(rope: bool) -> None:
    for law in (None, Plasticity(yield_strain=0.002, yield_angle=0.06, rate=15)):
        if rope:
            axis, force = 0, 0.32
            line = np.linspace([0, 0, 0], [0.2, 0, 0], 12)
            model = _compile.fiber_rod(RodMaterial(), line, pinned=[0], plasticity=law)
        else:
            axis, force = 2, 20.0
            size = [0.15, 0.15, 0.12]
            paper = FibericFEM(
                young=1e6, bending_modulus=0.002, membrane_damping_time=0.002
            )
            geometry = paper.box(size).geometry
            assert isinstance(geometry, TriangleMeshCfg)
            bottom = np.flatnonzero(np.asarray(geometry.vertices)[:, axis] == 0)
            model = SceneCfg(
                fem=paper.box(size, pinned_vertices=bottom, plasticity=law)
            ).to_model()
        assert isinstance(model.rest, Tensor)
        initial = model.rest.numpy(expected=np.float32)[:, axis].max()
        _, peak, final = pull_and_release(model, axis, force, 24, 216, sweeps=5)
        assert peak > final + 0.0002
        if law is None:
            assert final == pytest.approx(initial, abs=0.00002)
        else:
            assert initial + 0.0002 < final < initial + 0.002


def test_permanent_crease() -> None:
    q = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, -0.1, 0]], np.float32)
    m = _compile.shell(
        ShellMaterial(),
        q,
        [[0, 1, 2], [1, 0, 3]],
        pinned_vertices=range(4),
        plasticity=Plasticity(yield_angle=0.1, rate=240),
    )
    s = Simulation(m)
    count = len(m.data.edge_indices)
    target = q.copy()
    target[3] = [0, -0.1 * np.cos(0.6), 0.1 * np.sin(0.6)]
    s.worlds[0].set_targets(target)
    s.step()
    current = reference(s, Field.edge_rest_angle, count)
    assert np.max(abs(current)) == pytest.approx(
        0.5 * (1 - np.exp(-240 * s.dt)), abs=1e-5
    )
    s.reset([0])
    np.testing.assert_array_equal(reference(s, Field.edge_rest_angle, count), 0)


def test_rod_and_carton_graph(tmp_path: Path) -> None:
    law = Plasticity(yield_strain=0.01, yield_angle=0.04)
    rod = RodMaterial()
    line = np.linspace([0, 0, 0.25], [0.2, 0, 0.25], 12)
    rope = _compile.fiber_rod(rod, line, pinned=[0], plasticity=law)
    np.testing.assert_allclose(rod.centerline(rope.rest), line, atol=1e-7)
    assert isinstance(rope.data.particle_mass, Tensor)
    assert isinstance(rope.rest, Tensor)
    assert rope.data.particle_mass.numpy(expected=np.float32).sum() == pytest.approx(
        rod.density * np.pi * rod.radius**2 * 0.2
    )
    carton = SceneCfg(
        fem=FibericFEM().box([0.15, 0.15, 0.12], origin=[0, 0, 0.03], plasticity=law),
        planes={"floor": PlaneCfg()},
    ).to_model()
    for model in (rope, carton):
        path = tmp_path / "model.npz"
        model.save(path)
        restored = Model.load(path)
        assert restored.plasticity == law
        sim = Simulation(restored)
        sim.enable_graph()
        assert sim.effective_pcg_options[0].hybrid_dat_coordinates == "unit"
        for _ in range(120):
            sim.step()
        x = sim.worlds[0].position_data.numpy(expected=np.float32)
        assert np.isfinite(x).all()
        if model is rope:
            np.testing.assert_allclose(
                x[:3], rope.rest.numpy(expected=np.float32)[:3], atol=1e-6
            )
            assert rod.centerline(x)[-1, 2] < 0.20
        else:
            assert 0 <= x[:, 2].min() < 0.002
        assert isinstance(model.data.tri_poses, Tensor)
        poses = reference(sim, Field.tri_poses, model.data.tri_poses.numel())
        assert (
            np.max(abs(poses - model.data.tri_poses.numpy(expected=np.float32).ravel()))
            > 1e-4
        )
        assert np.all(np.linalg.det(poses.reshape(-1, 2, 2)) > 0)


def test_material_axis_yield(tmp_path: Path) -> None:
    q = np.array([[0.0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]])
    material = FibericFEM()
    law = Plasticity(fiber_yield=(0.02, 0.15), rate=5000)
    m = _compile.shell(
        material,
        q,
        [[0, 1, 2]],
        direction=[1, 0, 0],
        pinned_vertices=range(3),
        plasticity=law,
    )
    path = tmp_path / "sheet.npz"
    m.save(path)
    sim = Simulation(Model.load(path))
    w = sim.worlds[0]
    w.set_targets(q * 1.10)
    sim.enable_graph()
    sim.step()
    pose = w.reference_snapshot()["tri_poses"][0]
    np.testing.assert_allclose(pose, np.diag([np.exp(0.02) / 0.11, 10]), atol=1.0e-5)


def test_score_softening_reset() -> None:
    q = np.array([[0.0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, -0.1, 0]])
    paper = FibericFEM(bending_modulus=0.001)

    def build(scores: list[tuple[int, int, float]]) -> Model:
        return _compile.shell(
            paper,
            q,
            [[0, 1, 2], [1, 0, 3]],
            direction=[1, 0, 0],
            pinned_vertices=range(4),
            scores=scores,
            plasticity=Plasticity(yield_angle=0.1, crease_softening=2, rate=240),
        )

    m = build([(0, 1, 0.5)])
    assert isinstance(m.data.edge_bending_properties, Tensor)
    assert isinstance(m.data.edge_indices, Tensor)
    unscored = build([]).data.edge_bending_properties
    assert isinstance(unscored, Tensor)
    initial = m.data.edge_bending_properties.numpy(expected=np.float32)[:, 0]
    expected = unscored.numpy(expected=np.float32)[:, 0]
    expected[m.data.edge_indices.numpy(expected=np.int32)[:, 1] >= 0] *= 0.5
    np.testing.assert_allclose(initial, expected)
    sim = Simulation(m)
    sim.enable_graph()
    w = sim.worlds[0]
    q[3] = [0, -0.1 * np.cos(0.6), 0.1 * np.sin(0.6)]
    w.set_targets(q)
    sim.step()
    state = w.reference_snapshot()
    flow = abs(state["edge_rest_angle"])
    assert flow.max() > 0.2
    np.testing.assert_allclose(
        state["edge_bending_properties"][:, 0], initial * np.exp(-2 * flow), rtol=2e-6
    )
    sim.reset([0])
    np.testing.assert_allclose(
        w.reference_snapshot()["edge_bending_properties"][:, 0], initial
    )
    w.set_targets(q)
    sim.step()
    state = sim.worlds[0].reference_snapshot()
    assert abs(state["edge_rest_angle"]).max() > 0.2
    sim.step()


def test_shell_rod_transported_section_geometry() -> None:
    path = np.array([[0, 0, 0], [0.04, 0.01, 0], [0.08, 0.01, 0.015], [0.12, 0, 0.02]])
    expected = np.array(
        [
            [0.00097014249, -0.00388056994, 0],
            [0.04051243141, 0.00603318447, -0.00004227295],
            [0.07955867052, 0.00603218190, 0.01475171559],
            [0.11907326430, -0.00387638039, 0.01966112666],
        ]
    )
    rest = _compile.fiber_rod(RodMaterial(), path).rest
    assert isinstance(rest, Tensor)
    positions = rest.numpy(expected=np.float32).reshape(-1, 3, 3)
    np.testing.assert_allclose(positions[:, 0], expected, atol=1e-8, rtol=1e-7)
    np.testing.assert_allclose(positions.mean(axis=1), path, atol=1e-8)
