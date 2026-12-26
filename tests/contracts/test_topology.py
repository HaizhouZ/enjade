"""Exercise public edits on live, independently resettable worlds."""
import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule, run_state_machine_as_test

from enjade import Simulation
from enjade.model.opening import OpeningConflict
from .scenes import solids


def weights(w):
    return dict(fem=w.model.data.particle_mass.numpy()[w.model.material_slice("fem")],
                mpm=w.mpm.mass.numpy(), rod=w.rod.mass)


class Edits(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.sim = Simulation(solids(), num_envs=2)
        self.initial = {k: m.sum(dtype=float) for k, m in weights(self.sim.worlds[0]).items()}
        self.clocks = [0, 0]
        self.edited = set()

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

    @rule(env=st.integers(0, 1), data=st.data(), cut=st.booleans())
    def edit(self, env, data, cut):
        material = data.draw(st.sampled_from(sorted(self.sim.topology.counts(env))))
        self.change(env, material, cut)

    def change(self, env, material, cut):
        top = self.sim.topology
        key = env, material
        w = self.sim.worlds[env]
        graph, n = self.sim.graph, len(top.events)
        if not cut:
            if material == "fem":
                result = top.tear((1., 1.), env_id=env)
            else:
                result = top.fracture(1., material=material, env_id=env)
        else:
            before = weights(w)[material].reshape(-1) @ w.velocities(material)
            point = w.positions(material).mean(0)
            if material == "rod":
                point[0] -= .01  # Cut inside a segment, away from the central joint.
            if key in self.edited:
                point[0] += 1
            normal = (1, 0, .4) if material == "fem" else (1, 0, 0)
            gap = {"rod": .004, "fem": .0015, "mpm": 0.}[material]
            result = top.cut(point, normal, material=material, gap=gap, env_id=env)
        if cut and key not in self.edited:
            assert result is not None and len(top.events) == n + 1
            event = top.events[-1]
            assert (event.env_id, event.material) == key and event.after > event.before
            updated = self.sim.worlds[env]
            after = weights(updated)[material].reshape(-1) @ updated.velocities(material)
            np.testing.assert_allclose(after, before, atol=self.initial[material]*2e-6, rtol=2e-5)
            self.edited.add(key)
        else:
            assert result is None and len(top.events) == n
            assert self.sim.graph is graph and self.sim.worlds[env] is w

    def rejected_joint(self, env):
        # This cut hits the central node within the mesh self-contact clearance.
        top, world, graph = self.sim.topology, self.sim.worlds[env], self.sim.graph
        before, count = world.positions("rod"), len(top.events)
        with pytest.raises(OpeningConflict):
            top.cut(before.mean(0), (1, 0, 0), material="rod", gap=.004, env_id=env)
        assert self.sim.worlds[env] is world and self.sim.graph is graph and len(top.events) == count
        np.testing.assert_array_equal(world.positions("rod"), before)

    @invariant()
    def valid(self):
        assert not self.sim.failed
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


@pytest.mark.parametrize("case", sorted((Path(__file__).parents[1] / "regressions").glob("*.json")),
                         ids=lambda p: p.stem)
def test_replay(case):
    machine = Edits()
    for name, *args in json.loads(case.read_text()):
        assert name in {"step", "recapture", "budget", "reset", "change", "rejected_joint"}
        getattr(machine, name)(*args)
        machine.valid()
