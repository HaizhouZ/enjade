"""One contract for every solid bound to a frame, including mixed fluid scenes."""
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from solver_helpers import box

from enjade import PlaneCfg, Simulation, SimulationCfg, SolverSettings
from enjade.model.joints import JointModel

from .scenes import groups, mixed, snapshot, solids


def combinations_for(scene):
    keys = sorted(groups(scene))
    return [part for n in range(int(scene.fem is None), len(keys) + 1) for part in combinations(keys, n)]


def subset(scene, selected):
    return replace(scene, **{name: () if isinstance(value, tuple) else {}
                             for name, value in groups(scene).items() if name not in selected})


@settings(max_examples=2, deadline=None, derandomize=True)
@given(sweeps=st.integers(1, 6), steps=st.integers(1, 6))
@example(sweeps=3, steps=2)
@example(sweeps=5, steps=6)
def test_solid_route(sweeps, steps):
    # Compilation binds mutable layers and particle storage. Each subset owns fresh inputs.
    for selected in combinations_for(solids()):
        sim = Simulation(subset(solids(), selected), cfg=SimulationCfg(dt=0.001, sweeps=sweeps),
                         num_envs=2, batch_execution="serial")
        names = tuple(sim.worlds[0].model.assets)
        start = {name: sim.positions(name) for name in names}
        sim.enable_graph()
        for _ in range(steps):
            sim.step()
        captured = snapshot(sim)
        # Semi-implicit free fall detects omissions common to both execution paths.
        dz = sim.gravity[2] * sim.dt**2 * steps * (steps + 1) / 2
        for name, q in start.items():
            delta = (captured[f"positions-{name}"] - q).mean(axis=1)
            np.testing.assert_allclose(delta, np.tile([0, 0, dz], (len(delta), 1)), atol=2e-6, err_msg=name)
        sim.reset()
        sim.graph = None
        for _ in range(steps):
            sim.step()
        for key, values in snapshot(sim).items():
            np.testing.assert_allclose(values, captured[key], atol=2e-6, err_msg=str(key))
        check_grid_workspace(sim)


def check_grid_workspace(sim):
    for s in sim._solvers:
        if s._mpm is None:
            continue
        pcg, data = s.pcg, s.assembly.data
        assert pcg.nodes == len(data.solution)
        if pcg.forwarding:
            assert pcg.history.shape == data.solution.shape
        elif not pcg.residual_forwarding:
            assert pcg.history is None
        assert pcg.soft_result.data_ptr() == data.displacement.data_ptr()
        assert not any(hasattr(data, name) for name in ("unit_start", "unit_size", "bounds", "cache_control"))
        work = pcg.workspace
        for buf in (work.residual, work.direction, work.product, work.preconditioned, work.sums):
            assert any(arg is buf.cute_flat for arg in pcg._submit_solve._arguments)


@pytest.mark.parametrize("selected", combinations_for(mixed()))
@settings(max_examples=1, deadline=None, derandomize=True)
@given(resets=st.lists(st.integers(0, 1), min_size=1, max_size=3))
@example(resets=[1, 0])
def test_world_isolation(selected, resets):
    scene = subset(mixed(), selected)
    if scene.fluids and len(selected) == 1:
        for fluid in scene.fluids.values():
            fluid.settings = replace(fluid.settings, dynamic_topology=False)
    cfg = None
    if scene.obstacles and (scene.fluids or scene.rods):
        if scene.mpm:
            # Grid DAT uses 6D bodies. Fluid feedback to dynamic bodies requires affine DOFs.
            scene.obstacles = (box(mode="static", center=(.08, .20, .21)),)
        elif not scene.rods and not scene.cloth:
            cfg = SimulationCfg(dt=.002, solver=SolverSettings(affine_bodies=True))
        else:
            scene.obstacles = (box(mode="static", center=(.02, .20, .21)), *scene.obstacles)
            scene.joints = (JointModel(0, 1, "prismatic", parent_position=(.03, 0, 0),
                                       child_position=(-.03, 0, 0)),)
            scene.planes = {"floor": PlaneCfg()}
            cfg = SimulationCfg(dt=.002, solver=SolverSettings.mesh_hybrid())
    model = scene.to_model(cfg)
    serial, parallel = (Simulation(model, cfg=cfg, num_envs=2, batch_execution=mode)
                        for mode in ("serial", "concurrent"))
    initial = snapshot(serial)
    clocks = [0, 0]
    for sim in (serial, parallel):
        sim.enable_graph()
    for env in [None, *resets]:
        if env is not None:
            clocks[env] = 0
            for sim in (serial, parallel):
                before = snapshot(sim)
                sim.reset([env])
                if scene.fluids:
                    np.testing.assert_array_equal(sim.positions("water")[env], scene.fluids["water"].positions.astype("f"))
                assert [w.frames for w in sim.worlds] == clocks
                for key, values in snapshot(sim).items():
                    peer = 1 - env
                    np.testing.assert_array_equal(values[peer], before[key][peer], err_msg=str(key))
                    np.testing.assert_allclose(values[env], initial[key][env], atol=2e-6, err_msg=str(key))
        clocks = [n + 1 for n in clocks]
        for sim in (serial, parallel):
            sim.step()
            assert [w.frames for w in sim.worlds] == clocks
        left, right = snapshot(serial), snapshot(parallel)
        if env is None and scene.fluids:
            assert serial.time == serial.dt
            assert left["velocities-water"][..., 2].mean() < 0
            assert serial.topology.counts(0)["fluid"] == len(scene.fluids["water"].positions)
        if env is None:
            first = left
        for key, values in left.items():
            np.testing.assert_allclose(values, right[key], atol=2e-6, err_msg=str(key))
            if env is not None:
                np.testing.assert_allclose(values[env], first[key][env], atol=2e-6, err_msg=str(key))
