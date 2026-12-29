"""Check resident material storage on independently resettable worlds."""

import numpy as np
import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    rule,
    run_state_machine_as_test,
)

from enjade import Simulation, SimulationCfg
from enjade.common import runtime as gpu
from enjade.common.fields import Field

from .scenes import fluid_scene, solids


def resident(w):
    fields = (w.position_data, w.velocity, w.target, w.force, w.gravity, w.planes, w.settings, w.count)
    if w.mpm is not None:
        fields += tuple(getattr(w.mpm, key) for key in w.mpm._reset_fields())
    if w.rod is not None:
        fields += (w.rod.nodes, w.rod.rest, w.rod.props, w.rod.load, w.rod.matrix)
    if w.flow is not None:
        fields += (w.flow.x, w.flow.v, w.flow.storage[0], w.flow.storage[1])
    return w, tuple(field.data_ptr() for field in fields)


def weights(w):
    return dict(fem=w.model.data.particle_mass.numpy()[w.model.material_slice("fem")],
                mpm=w.mpm.mass.numpy(), rod=w.rod.mass)


class Edits(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.sim = Simulation(solids(), num_envs=2)
        self.initial = {k: m.sum(dtype=float) for k, m in weights(self.sim.worlds[0]).items()}
        self.clocks = [0, 0]
        self.bindings = [resident(w) for w in self.sim.worlds]

    @rule()
    def step(self):
        self.sim.step()
        self.clocks = [n + 1 for n in self.clocks]

    @rule(env=st.integers(0, 1))
    def reset(self, env):
        peer = self.sim.worlds[1-env]
        before = peer.positions()
        self.sim.reset([env])
        self.clocks[env] = 0
        np.testing.assert_array_equal(peer.positions(), before)

    @rule()
    def recapture(self):
        self.sim.enable_graph()

    @rule(outer=st.integers(2, 6), inner=st.integers(2, 8))
    def budget(self, outer, inner):
        self.sim.reset()
        run = self.sim.capture_run()
        run.set_iteration_budget(outer=outer, inner=inner)
        assert not run.launch(1).result()["error"]
        self.sim.reset()
        self.clocks = [0, 0]

    @invariant()
    def valid(self):
        assert not self.sim.failed
        assert [resident(w) for w in self.sim.worlds] == self.bindings
        for clock, w in zip(self.clocks, self.sim.worlds, strict=True):
            assert clock == w.frames == w.mpm.steps == w.rod.frames
            for name, value in weights(w).items():
                assert value.sum(dtype=float) == pytest.approx(self.initial[name], rel=2e-5)
        for name in self.initial:
            values, offsets = self.sim.positions(name, packed=True)
            assert offsets[0] == 0 and offsets[-1] == len(values) and np.isfinite(values).all()
            for i, world in enumerate(self.sim.worlds):
                np.testing.assert_array_equal(values[offsets[i]:offsets[i+1]], world.positions(name))


def test_edits(pytestconfig):
    long = pytestconfig.getoption("--long")
    run_state_machine_as_test(Edits, settings=settings(
        max_examples=50 if long else 6, stateful_step_count=20 if long else 5,
        deadline=None, print_blob=True,
    ))


def test_resident_frame(monkeypatch):
    sim = Simulation(solids(), cfg=SimulationCfg(dt=.001), num_envs=2)
    sim.enable_graph()
    graph = sim.graph
    read = gpu.Tensor.numpy

    def trace(t):
        assert t is sim._status
        return read(t)

    with monkeypatch.context() as guard:
        guard.setattr(gpu.Tensor, "numpy", trace)
        for _ in range(3):
            sim.step()
    assert sim.graph is graph
    for w in sim.worlds:
        assert np.isfinite(w.mpm.F.numpy()).all()
        assert w.model.collision_geometry[0].data_ptr() == w.integers[int(w.header[Field.surface_tri_indices]):].data_ptr()


def test_failed_reservation_keeps_live_batches(monkeypatch):
    from enjade.model.fem_topology import reserve_fem

    sim = Simulation(solids(), cfg=SimulationCfg(dt=.001), num_envs=2)
    sim.enable_graph()
    graph = sim.graph
    batches = tuple(sim.runtime_batches)
    before = [resident(w) for w in sim.worlds]

    def fail(**kwargs):
        raise RuntimeError("injected capture failure")

    with monkeypatch.context() as patch:
        patch.setattr(sim, "_capture_step", fail)
        with pytest.raises(RuntimeError, match="injected capture failure"):
            reserve_fem(sim, 1)
    assert sim.graph is graph
    assert all(old is live for old, live in zip(batches, sim.runtime_batches, strict=True))
    assert [resident(w) for w in sim.worlds] == before
    sim.step()
    sim.reset([1])
    reserve_fem(sim, 1)
    sim.step()
    assert np.isfinite(sim.positions("fem")).all()


@pytest.mark.parametrize("case", ["cloth", "reserved", "fem", "solids", "flow", "mixed"])
def test_material_reset(case):
    from enjade.model.fem_topology import reserve_fem
    from enjade.model.scene import cloth

    if case in ("cloth", "reserved"):
        scene = cloth(7)
    elif case in ("fem", "solids"):
        scene = solids(mixed=case == "solids")
    else:
        scene = fluid_scene("cloth" if case == "flow" else "mixed")
    dt = .002 if case in ("flow", "mixed") else .001
    sim = Simulation(scene, cfg=SimulationCfg(dt=dt), num_envs=2)
    if case == "reserved":
        reserve_fem(sim, 1)
    sim.enable_graph()
    solvers, batches = tuple(sim._solvers), tuple(sim.runtime_batches)
    before = [resident(w) for w in sim.worlds]
    left, right = sim.worlds
    peer = batches[0].local_data.plan.elements.numpy().copy()
    sim.step()
    right.update_material(tri_materials=right.model.data.tri_materials, stiffness_scale=1.2)
    sim.reset()
    graph = sim.graph
    assert graph is not None and graph.key.current(sim)
    np.testing.assert_array_equal(batches[0].local_data.plan.elements.numpy(), peer)
    from enjade.assembly.plan import CompactMaterialPlanAlgo
    plan = batches[1].local_data.plan
    expected = CompactMaterialPlanAlgo(batches[1]).data
    for field in ("elements", "scales", "edge_angles"):
        np.testing.assert_array_equal(getattr(plan, field).numpy(), getattr(expected, field).numpy())
    sim.step()
    sim.reset()
    assert graph is sim.graph
    assert tuple(sim._solvers) == solvers and tuple(sim.runtime_batches) == batches
    assert [resident(w) for w in sim.worlds] == before
    assert sim.time == left.frames == right.frames == 0

    # Repeating an edit on a private table must also reuse the captured loop.
    run = sim.capture_run()
    saved = run.graph
    run.launch(1)
    right.update_material(tri_materials=right.model.data.tri_materials, stiffness_scale=1.3)
    result = run.reset([1]).launch(1).result()
    assert result["error"] == 0 and [w["completed"] for w in result["worlds"]] == [2, 1]
    assert run.graph is saved and sim._solvers[1] is solvers[1]
