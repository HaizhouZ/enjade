"""Check resident material storage on independently resettable worlds."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np
import pytest
from hypothesis import settings, stateful
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    rule,
)

from enjade import Simulation, SimulationCfg
from enjade.backend import runtime as gpu
from enjade.core.fields.spec import Field

from .scenes import fluid_scene, solids

if TYPE_CHECKING:
    from enjade.api.world import World


def resident(w: World[gpu.Tensor]) -> tuple[World[gpu.Tensor], tuple[int, ...]]:
    fields = (
        w.position_data,
        w.velocity,
        w.target,
        w.force,
        w.gravity,
        w.planes,
        w.settings,
        w.count,
    )
    if w.mpm is not None:
        fields += tuple(getattr(w.mpm, key) for key in w.mpm.reset_fields())
    if w.rod is not None:
        fields += (w.rod.nodes, w.rod.rest, w.rod.props, w.rod.load, w.rod.matrix)
    if w.flow is not None:
        fields += (w.flow.x, w.flow.v, w.flow.storage[0], w.flow.storage[1])
    return w, tuple(field.data_ptr() for field in fields)


def weights(w: World[gpu.Tensor]) -> dict[str, np.ndarray]:
    assert w.mpm is not None and w.rod is not None
    assert isinstance(w.model.data.particle_mass, gpu.Tensor)
    return {
        "fem": w.model.data.particle_mass.numpy(expected=np.float32)[
            w.model.material_slice("fem")
        ],
        "mpm": w.mpm.mass.numpy(expected=np.float32),
        "rod": w.rod.mass,
    }


class Edits(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.sim = Simulation(solids(), num_envs=2)
        self.initial = {
            k: m.sum(dtype=float) for k, m in weights(self.sim.worlds[0]).items()
        }
        self.clocks = [0, 0]
        self.bindings = [resident(w) for w in self.sim.worlds]

    @rule()
    def step(self):
        self.sim.step()
        self.clocks = [n + 1 for n in self.clocks]

    @rule(env=st.integers(0, 1))
    def reset(self, env: int):
        peer = self.sim.worlds[1 - env]
        before = peer.positions()
        self.sim.reset([env])
        self.clocks[env] = 0
        np.testing.assert_array_equal(peer.positions(), before)

    @rule()
    def recapture(self):
        self.sim.enable_graph()

    @rule(outer=st.integers(2, 6), inner=st.integers(2, 8))
    def budget(self, outer: int, inner: int):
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
            assert w.mpm is not None and w.rod is not None
            assert clock == w.frames == w.mpm.steps == w.rod.frames
            for name, value in weights(w).items():
                assert value.sum(dtype=float) == pytest.approx(
                    self.initial[name], rel=2e-5
                )
        for name in self.initial:
            values, offsets = self.sim.positions(name, packed=True)
            assert (
                offsets[0] == 0
                and offsets[-1] == len(values)
                and np.isfinite(values).all()
            )
            for i, world in enumerate(self.sim.worlds):
                np.testing.assert_array_equal(
                    values[offsets[i] : offsets[i + 1]], world.positions(name)
                )


class _Stateful(Protocol):
    def run_state_machine_as_test(
        self, factory: type[RuleBasedStateMachine], /, *, settings: settings
    ) -> None: ...


def test_edits(pytestconfig: pytest.Config):
    _run_edits(stateful, long=bool(pytestconfig.getoption("--long")))


def _run_edits(runner: _Stateful, *, long: bool) -> None:
    runner.run_state_machine_as_test(
        Edits,
        settings=settings(
            max_examples=50 if long else 10,
            stateful_step_count=20 if long else 5,
            deadline=None,
            print_blob=True,
        ),
    )


def test_resident_frame(monkeypatch: pytest.MonkeyPatch):
    sim = Simulation(solids(), cfg=SimulationCfg(dt=0.001), num_envs=2)
    sim.enable_graph()
    graph = sim.graph
    read = gpu.Tensor.numpy

    def trace(t: gpu.Tensor, *, expected: type[np.generic] | None = None) -> np.ndarray:
        assert t is sim.execution.batch_status
        return read(t) if expected is None else read(t, expected=expected)

    with monkeypatch.context() as guard:
        guard.setattr(gpu.Tensor, "numpy", trace)
        for _ in range(3):
            sim.step()
    assert sim.graph is graph
    for w in sim.worlds:
        assert w.mpm is not None and w.model.collision_geometry is not None
        assert np.isfinite(w.mpm.F.numpy(expected=np.float32)).all()
        fields = Field.surface_tri_indices, Field.surface_edge_indices
        for src, field in zip(w.model.collision_geometry, fields, strict=True):
            assert isinstance(src, gpu.Tensor)
            start = int(w.header[field])
            packed = w.integers[start : start + src.numel()].view(src.shape)
            np.testing.assert_array_equal(src.numpy(), packed.numpy())


@pytest.mark.parametrize("case", ["cloth", "fem", "solids", "flow", "mixed"])
def test_material_reset(case: str):
    from solver_helpers import cloth

    if case == "cloth":
        scene = cloth(7)
    elif case in ("fem", "solids"):
        scene = solids(mixed=case == "solids")
    else:
        scene = fluid_scene("cloth" if case == "flow" else "mixed")
    dt = 0.002 if case in ("flow", "mixed") else 0.001
    sim = Simulation(scene, cfg=SimulationCfg(dt=dt), num_envs=2)
    sim.enable_graph()
    solvers, batches = tuple(sim.execution.solvers), tuple(sim.runtime_batches)
    before = [resident(w) for w in sim.worlds]
    left, right = sim.worlds
    peer = batches[0].local_data.plan.elements.numpy().copy()
    sim.step()
    right.update_material(
        tri_materials=right.model.data.tri_materials, stiffness_scale=1.2
    )
    sim.reset()
    graph = sim.graph
    assert graph is not None and graph.key.current(sim)
    np.testing.assert_array_equal(batches[0].local_data.plan.elements.numpy(), peer)

    plan = batches[1].local_data.plan
    expected = batches[1].prepare_materials()
    for field in ("elements", "scales", "edge_angles"):
        np.testing.assert_array_equal(
            getattr(plan, field).numpy(), getattr(expected, field).numpy()
        )
    sim.step()
    sim.reset()
    assert graph is sim.graph
    assert (
        tuple(sim.execution.solvers) == solvers
        and tuple(sim.runtime_batches) == batches
    )
    assert [resident(w) for w in sim.worlds] == before
    assert sim.time == left.frames == right.frames == 0

    # Repeating an edit on a private table must also reuse the captured loop.
    run = sim.capture_run()
    saved = run.graph
    run.launch(1)
    right.update_material(
        tri_materials=right.model.data.tri_materials, stiffness_scale=1.3
    )
    result = run.reset([1]).launch(1).result()
    assert "worlds" in result
    assert result["error"] == 0 and [w["completed"] for w in result["worlds"]] == [2, 1]
    assert run.graph is saved and sim.execution.solvers[1] is solvers[1]
