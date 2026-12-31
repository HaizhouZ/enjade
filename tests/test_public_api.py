import pickle
import unittest
from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from negative_helpers import expect_failure, expect_scene_failure
from numpy.typing import NDArray

import enjade
from enjade import Simulation, SimulationCfg, SolverSettings
from enjade.backend import runtime as gpu


def _sheet(height: float, ground: bool = True) -> enjade.Model:
    cloth = enjade.ClothCfg(
        geometry=enjade.ClothGridCfg(vertices_per_side=3), position=(0, 0, height)
    )
    planes = {"floor": enjade.PlaneCfg()} if ground else {}
    return enjade.SceneCfg(cloth={"sheet": cloth}, planes=planes).to_model()


class PublicApiTests(unittest.TestCase):
    def test_pin_by_local_position(self):
        vertices = [(-0.15, 0, 0), (0.15, 0, 0), (0, 0, -0.2)]
        for _ in range(3):
            vertices = vertices[1:] + vertices[:1]
            scene = enjade.SceneCfg(
                cloth={
                    "scarf": enjade.ClothCfg(
                        geometry=enjade.TriangleMeshCfg(
                            vertices=vertices, faces=[(0, 1, 2)]
                        ),
                        position=(0, 0, 0.4),
                        pin_where=lambda x, y, z: z > 1,
                    ),
                }
            )
            with self.assertRaisesRegex(ValueError, "no vertices"):
                scene.to_model()
            scene.cloth["scarf"].pin_where = lambda x, y, z: z >= -0.005
            flags = scene.to_model().data.particle_flags
            assert isinstance(flags, gpu.Tensor)
            self.assertEqual(
                flags.numpy(expected=np.int32).tolist(),
                [int(vertex[2] < 0) for vertex in vertices],
            )

    def test_legacy_entry_points_are_gone(self):
        self.assertFalse(hasattr(enjade, "SceneBuilder"))
        model = enjade.SceneCfg(cloth={"sheet": enjade.ClothCfg()}).to_model()
        for old_option in ("dt", "sweeps", "gravity", "solver_options"):
            with self.subTest(option=old_option):
                expect_failure(
                    enjade.Simulation, TypeError, None, model, **{old_option: None}
                )

    def test_exports(self):
        for name in enjade.__all__:
            with self.subTest(name=name):
                self.assertIn(name, dir(enjade))
                self.assertEqual(getattr(enjade, name).__name__, name)
        with self.assertRaises(AttributeError):
            _ = enjade.unknown_option

    def test_edit_solver_settings(self):
        settings = enjade.SolverSettings()
        settings.inner = 10
        sim = enjade.Simulation(
            enjade.SceneCfg(cloth={"sheet": enjade.ClothCfg()}).to_model(),
            cfg=enjade.SimulationCfg(solver=settings),
        )
        settings.inner = 20
        self.assertEqual(sim.effective_pcg_options[0].inner, 10)
        sim.solver_options = settings
        self.assertEqual(sim.effective_pcg_options[0].inner, 20)
        options = sim.solver_options
        report = sim.dat_report()
        assert "cloth_final_lp" in report
        self.assertEqual(report["cloth_final_lp"], "scalar")
        options.cloth_final_lp = "component"
        report = sim.dat_report()
        assert "cloth_final_lp" in report
        self.assertEqual(report["cloth_final_lp"], "component")
        options.inner = 10
        options.linesearch = True
        self.assertEqual(options.hybrid_dat_coordinates, "auto")
        self.assertEqual(
            sim.effective_pcg_options[0],
            replace(options, hybrid_dat_coordinates="unit"),
        )
        for snapshot in (
            copy(options),
            deepcopy(options),
            pickle.loads(pickle.dumps(options)),
        ):
            self.assertEqual(snapshot, options)
            snapshot.inner = 12
            self.assertEqual(snapshot.inner, 12)
            self.assertEqual(options.inner, 10)
        with self.assertRaises(ValueError):
            options.inner = 0
        self.assertEqual(options.inner, 10)
        sim.enable_graph()
        with self.assertRaises(ValueError):
            options.inner = 8
        self.assertEqual(options.inner, 10)
        sim.step()
        sim.sweeps = 2
        with self.assertRaisesRegex(RuntimeError, "enable_graph"):
            sim.step()
        sim.enable_graph()
        sim.step()
        self.assertAlmostEqual(sim.time, 2 * sim.dt)
        expect_failure(setattr, AttributeError, None, sim, "dt", 0.1)

    def test_replication(self):
        model = enjade.SceneCfg(
            cloth={"sheet": enjade.ClothCfg(position=(0, 0, 0.2))}
        ).to_model()
        sim = enjade.Simulation(model, num_envs=4, cfg=enjade.SimulationCfg(sweeps=5))
        self.assertEqual((sim.num_envs, sim.batch_execution), (4, "concurrent"))
        forces = sim.worlds[0].positions() * 0
        forces[:, 0] = 0.001
        sim.worlds[0].set_forces(forces)
        sim.step()
        self.assertGreater(
            sim.worlds[0].positions()[:, 0].mean(),
            sim.worlds[1].positions()[:, 0].mean(),
        )
        sim.reset()
        self.assertEqual(sim.num_envs, 4)
        for n in (0, -1, 1.5, True):
            expect_failure(enjade.Simulation, ValueError, None, model, num_envs=n)
        expect_failure(enjade.Simulation, TypeError, None, [model], num_envs=2)

        def factory(i: object) -> enjade.Model:
            return model

        for invalid in ([model], [model, model], iter([model]), factory):
            with self.subTest(value=invalid):
                expect_failure(
                    enjade.Simulation, TypeError, "one SceneCfg or Model", invalid
                )
        self.assertEqual(enjade.Simulation(model=model).num_envs, 1)


@pytest.mark.parametrize("size", [9, 21, 41, 63])
@pytest.mark.parametrize("mode", ["unit", None])
def test_precompiled_hybrid_grid_sizes(size: int, mode: Literal["unit"] | None):
    """Exercise both dispatch branches and the large-component scratch path."""
    import numpy as np

    # Hold edge length fixed so density does not change the contact workload per vertex.
    mesh = enjade.ClothGridCfg(vertices_per_side=size, size=0.03 * (size - 1))
    scene = enjade.SceneCfg(
        cloth={"sheet": enjade.ClothCfg(geometry=mesh, position=(0, 0, 0.2))}
    )
    sim = enjade.Simulation(
        scene,
        cfg=enjade.SimulationCfg(
            solver=enjade.SolverSettings(hybrid_dat_coordinates=mode)
        ),
    )
    sim.step()
    assert np.isfinite(sim.worlds[0].positions()).all()
    del sim


@pytest.mark.parametrize("coordinates", ["unit", "mm"])
def test_cloth_final_plane_cap(coordinates: Literal["unit", "mm"]):
    """At oblique impact only the shared fraction limits tangential progress."""

    def motion(cloth_final_lp: Literal["scalar", "component"] = "scalar") -> np.ndarray:
        solver = SolverSettings(
            hybrid_dat_coordinates=coordinates, cloth_final_lp=cloth_final_lp
        )
        sim = Simulation(
            _sheet(0.002), cfg=SimulationCfg(dt=1 / 120, sweeps=1, solver=solver)
        )
        initial = sim.world.positions().copy()
        sim.world.set_kinematics(initial, np.tile(np.float32([1, 0, -2]), (9, 1)))
        sim.step()
        return (sim.world.positions() - initial)[4]

    scalar = motion()
    component = motion(cloth_final_lp="component")
    np.testing.assert_allclose(scalar[2], component[2], atol=1e-7)
    assert -0.0015 <= scalar[2] < 0
    assert 0 < scalar[0] < component[0]


def _check_state_ownership(ground: bool):
    model = _sheet(0.05, ground)
    model.contact.capacity = 128
    simulation = Simulation(
        model,
        num_envs=2,
        cfg=SimulationCfg(sweeps=2, solver=SolverSettings(linesearch=True)),
    )
    saved: list[tuple[NDArray[np.float32], NDArray[np.float32]]] = []
    for batch, solver in zip(
        simulation.runtime_batches, simulation.execution.solvers, strict=True
    ):
        assert solver.integration is batch.integration
        assert solver.contact.integration is batch.integration
        assert solver.plane.data is batch.plane_data
        assert batch.plane_data.table.shape[1] == int(ground)
    for index, world in enumerate(simulation.worlds):
        assert world.contact_history is not None and world.plane_history is not None
        world.contact_history.state.fill_(index + 1)
        world.plane_history.state.fill_(index + 3)
        saved.append(
            (
                world.contact_history.state.numpy(expected=np.float32),
                world.plane_history.state.numpy(expected=np.float32),
            )
        )
        assert world.plane_history.state.shape[0] == int(ground)
    simulation.solver_options = SolverSettings(inner=6, linesearch=True)
    for world, (slots, planes) in zip(simulation.worlds, saved, strict=True):
        assert world.contact_history is not None and world.plane_history is not None
        np.testing.assert_array_equal(
            world.contact_history.state.numpy(expected=np.float32), slots
        )
        np.testing.assert_array_equal(
            world.plane_history.state.numpy(expected=np.float32), planes
        )
    assert all(world.contact_history is not None for world in simulation.worlds)
    first = simulation.worlds[0].contact_history
    second = simulation.worlds[1].contact_history
    assert first is not None and second is not None
    second.state[0, 0] = 9
    first.state.fill_(7)
    assert float(second.state.numpy(expected=np.float32)[0, 0]) == 9
    simulation.reset()
    for world in simulation.worlds:
        assert world.contact_history is not None and world.plane_history is not None
        np.testing.assert_array_equal(
            world.contact_history.state.numpy(expected=np.float32), 0
        )
        np.testing.assert_array_equal(
            world.plane_history.state.numpy(expected=np.float32), 0
        )
    histories: list[tuple[NDArray[np.float32], NDArray[np.float32]]] = []
    for world in simulation.worlds:
        assert world.contact_history is not None and world.plane_history is not None
        histories.append(
            (
                world.contact_history.state.numpy(expected=np.float32),
                world.plane_history.state.numpy(expected=np.float32),
            )
        )
    run = simulation.capture_run(record=10)
    for world, (slots, planes) in zip(simulation.worlds, histories, strict=True):
        assert world.contact_history is not None and world.plane_history is not None
        np.testing.assert_array_equal(
            world.contact_history.state.numpy(expected=np.float32), slots
        )
        np.testing.assert_array_equal(
            world.plane_history.state.numpy(expected=np.float32), planes
        )
    run.launch(10)
    result = run.result()
    assert result["completed"] == 10 and result["error"] == 0, result


def test_state_ownership():
    for ground in (False, True):
        _check_state_ownership(ground)


@pytest.mark.parametrize("normal_form", ["fb", "minmap"])
def test_friction_limit_stages(normal_form: str, tmp_path: Path):
    """The contact law and final projection must be independently selectable."""
    from enjade.core.fields.spec import Field

    model = _sheet(0.002)
    assert model.contact.freeze_friction_limit == "assembly"
    model.contact.normal_form = normal_form
    law = 2 if normal_form == "fb" else 1
    modes: tuple[
        tuple[Literal["assembly", "recovery", "both", "neither"], int, int], ...
    ] = (
        ("assembly", -law, 0),
        ("neither", law, 0),
        ("both", -law, 1),
        ("recovery", law, 1),
    )
    for mode, form, recovery in modes:
        model.contact.freeze_friction_limit = mode
        path = tmp_path / f"{mode}.npz"
        model.save(path)
        loaded = enjade.Model.load(path)
        assert loaded.contact.freeze_friction_limit == mode
        sim = Simulation(loaded)
        header = sim.world.integers[:8].numpy()
        assert header[Field.contact_normal_form] == form
        assert header[Field.freeze_friction_recovery] == recovery
    object.__setattr__(model.contact, "freeze_friction_limit", "invalid")
    with pytest.raises(ValueError, match="freeze_friction_limit"):
        model.validate()


def test_step_settings_validate_edits_before_assignment():
    sim = Simulation(_sheet(0.2), cfg=SimulationCfg(sweeps=3))
    sim.enable_graph()
    for value in (True, 1.9, 0, -1, 2**31, float("nan")):
        expect_failure(setattr, ValueError, None, sim, "sweeps", value)
    with pytest.raises(ValueError):
        sim.batch_execution = "typo"
    assert (sim.sweeps, sim.batch_execution) == (3, "serial")
    sim.step()


def test_scene_is_the_only_model_builder():
    for name in ("MPMAlgo", "CudaRod", "CosseratRod", "tetrahedron", "STFLIP"):
        assert not hasattr(enjade, name)
    scene = enjade.SceneCfg(cloth={"sheet": enjade.ClothCfg()})
    model = scene.to_model()
    with pytest.raises(TypeError, match="SceneCfg"):
        enjade.Model(model.rest, model.data)
    assert isinstance(enjade.FibericFEM().box((0.1, 0.1, 0.1)), enjade.ClothCfg)
    for name in ("mesh", "with_bodies", "with_joints", "add_mpm", "plate_bending"):
        assert not hasattr(model, name)
    expect_scene_failure(TypeError, "fem", fem=model)
    for domain in ("cloth", "solids", "rods", "mpm", "fluids", "planes"):
        expect_scene_failure(TypeError, domain, **{domain: {"x": model}})


def test_archive_preserves_named_fields(tmp_path: Path):
    import json

    block = enjade.MPMCfg(
        positions=[[0.4, 0.4, 0.4]],
        rest_volumes=0.01**3,
        material=enjade.MPMClay(young=np.float32(2.0e4)),
    )
    scene = enjade.SceneCfg(
        mpm={"z": block, "a": replace(block, positions=[[0.43, 0.4, 0.4]])}
    )
    path = tmp_path / "scene.npz"
    scene.to_model().save(path)
    restored = enjade.Model.load(path)
    assert restored.mpm is not None and restored.mpm.field_count == 2
    with np.load(path) as data:
        arrays = dict(data)
    meta = json.loads(str(arrays["metadata"]))
    spec = meta["materials"]["mpm"]
    for sizes in (None, [2]):
        if sizes is None:
            del spec["field_sizes"]
        else:
            spec["field_sizes"] = sizes
        np.savez(
            path,
            metadata=json.dumps(meta),
            **{key: value for key, value in arrays.items() if key != "metadata"},
        )
        with pytest.raises(ValueError, match="MPM"):
            enjade.Model.load(path)


def test_named_fluid_archive_requires_disjoint_ranges(tmp_path: Path):
    import json

    cfg = enjade.STFLIPSettings((0.28, 0.28, 0.32), 0.002, 0.008, 0.004, 0.001)
    water = enjade.STFLIPCfg(positions=[[0.1, 0.1, 0.1]], settings=cfg)
    path = tmp_path / "water.npz"
    enjade.SceneCfg(
        fluids={"left": water, "right": replace(water, positions=[[0.2, 0.2, 0.2]])}
    ).to_model().save(path)
    with np.load(path) as data:
        arrays = dict(data)
    meta = json.loads(str(arrays["metadata"]))
    meta["materials"]["samples"]["right"] = [0, 1]
    np.savez(
        path,
        metadata=json.dumps(meta),
        **{key: value for key, value in arrays.items() if key != "metadata"},
    )
    with pytest.raises(ValueError, match="fluid"):
        enjade.Model.load(path)


def test_named_fem_preserves_shared_plasticity():
    law = enjade.Plasticity(yield_strain=0.02)
    sheet = enjade.ClothCfg(plasticity=law)
    pair = enjade.SceneCfg(
        cloth={"left": sheet, "right": replace(sheet, position=(0.5, 0, 0))}
    )
    assert pair.to_model().plasticity == law
    pair.cloth["right"].plasticity = None
    with pytest.raises(ValueError, match="plasticity"):
        pair.to_model()


@pytest.mark.parametrize("domain", ["rods", "mpm", "fluids", "cloth"])
def test_compilation_owns_scene_inputs(domain: str):
    x = np.array([[0.10, 0.10, 0.10], [0.12, 0.10, 0.10]])
    gravity = [0.0, 0.0, -9.81]
    spec = {
        "rods": enjade.RodCfg(centerline=x),
        "mpm": enjade.MPMCfg(
            positions=x, rest_volumes=1e-6, settings=enjade.MPMSettings(gravity=gravity)
        ),
        "fluids": enjade.STFLIPCfg(
            positions=x,
            settings=enjade.STFLIPSettings(
                (0.28, 0.28, 0.32), 0.002, 0.008, 0.004, 0.001, gravity=gravity
            ),
        ),
        "cloth": enjade.ClothCfg(position=(0.1, 0.1, 0.1)),
    }[domain]
    scene = enjade.SceneCfg(
        contact=enjade.ContactSettings(friction=0.8),
        planes={"floor": enjade.PlaneCfg(normal=(0, 0, 2))},
    )
    if domain == "rods":
        assert isinstance(spec, enjade.RodCfg)
        scene.rods = {"item": spec}
    elif domain == "mpm":
        assert isinstance(spec, enjade.MPMCfg)
        scene.mpm = {"item": spec}
    elif domain == "fluids":
        assert isinstance(spec, enjade.STFLIPCfg)
        scene.fluids = {"item": spec, "other": replace(spec, positions=x + 0.04)}
    else:
        assert isinstance(spec, enjade.ClothCfg)
        scene.cloth = {"item": spec}
    model = scene.to_model()
    x[0, 0] = 0.15
    gravity[2] = 55.0
    scene.contact.friction = 0.1
    assert model.contact.friction == 0.8
    assert isinstance(model.planes, gpu.Tensor)
    np.testing.assert_allclose(model.planes.numpy(expected=np.float32), [[0, 0, 1, 0]])
    if domain != "cloth":
        sim = Simulation(model)
        assert sim.gravity[2] == pytest.approx(-9.81)
        assert sim.positions("item")[0, 0, 0] == pytest.approx(0.10)


def test_prescribed_collider_requires_distinct_pins():
    sheet = enjade.ClothCfg(
        geometry=enjade.ClothGridCfg(vertices_per_side=2),
        pinned_vertices=[0] * 4,
        prescribed_collider=True,
    )
    with pytest.raises(ValueError, match="every vertex"):
        enjade.SceneCfg(cloth={"s": sheet}).to_model()


def test_paper_rejects_collinear_samples():
    line = [[0.3 + i * 0.03, 0.3 + i * 0.03, 0.3] for i in range(3)]
    spec = enjade.MPMCfg(positions=line, rest_volumes=1e-6, material=enjade.MPMPaper())
    with pytest.raises(ValueError, match="flat sheet"):
        enjade.SceneCfg(mpm={"sheet": spec}).to_model()


@pytest.mark.parametrize(
    "args",
    [
        {"triangles": [[0, 1, 2.9]]},
        {"triangles": np.array([[2**32, 1, 2]])},
        {"pinned": np.array([2**32 + 1], dtype=np.uint64)},
        {"membrane": (1.0, 1.0)},
        {"membrane": (1.0, 1.0, 0.0, 0.0)},
        {"bending": (0.01,)},
    ],
)
def test_mesh_input_layout(args: dict[str, object]):
    mesh = enjade.MeshCfg(
        positions=np.eye(3), triangles=[[0, 1, 2]], collision_thickness=0.001
    )
    with pytest.raises(ValueError):
        enjade.SceneCfg(fem=replace(mesh, **args)).to_model()


def test_single_fluid_rejects_empty_samples():
    settings = enjade.STFLIPSettings((1, 1, 1), 0.001, 0.05, 0.02, 0.01)
    with pytest.raises(ValueError, match="nonempty"):
        enjade.SceneCfg(
            fluids={"water": enjade.STFLIPCfg(positions=[], settings=settings)}
        ).to_model()


def test_mpm_numpy_settings(tmp_path: Path):
    settings = enjade.MPMSettings(
        spacing=np.float32(0.02),
        dt=np.float32(0.002),
        particle_radius_ratio=np.float32(0.5),
    )
    spec = enjade.MPMCfg(positions=[[0.15] * 3], rest_volumes=1.0e-6, settings=settings)
    model = enjade.SceneCfg(mpm={"one": spec}).to_model()
    Simulation(model).step()
    model.save(tmp_path / "grid.npz")
    Simulation(enjade.Model.load(tmp_path / "grid.npz")).step()
