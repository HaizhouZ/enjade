"""Exercise material fracture and topology migration on live, independently resettable worlds."""
import json
from pathlib import Path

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
from solver_helpers import rejected_edit, seed_crack, seed_section

from enjade import BondedSheets, Simulation, SimulationCfg, STFLIPCfg, STFLIPSettings
from enjade.contact import remap
from enjade.model.opening import OpeningConflict

from .scenes import fluid_scene, solids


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
        self.change(env, material, cut, data.draw(st.booleans()))

    def change(self, env, material, cut, zero=False):
        top = self.sim.topology
        key = env, material
        w = self.sim.worlds[env]
        graph, n = self.sim.graph, len(top.events)
        if not cut or key in self.edited:
            if material == "fem":
                result = top.tear((1., 1.), env_id=env)
            else:
                result = top.fracture(1., material=material, env_id=env)
        else:
            before = weights(w)[material].reshape(-1) @ w.velocities(material)
            point = w.positions(material).mean(0)
            normal = (1, 0, .4) if material == "fem" else (1, 0, 0)
            gap = 0. if zero else {"rod": .004, "fem": .0015, "mpm": 0.}[material]
            if material == "rod":
                result = seed_section(top, 5, gap=gap, env_id=env)
            else:
                result = seed_crack(top, point, normal, material=material, gap=gap, env_id=env)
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
        # This split falls just short of the central node within the mesh self-contact clearance.
        with rejected_edit(self.sim, None, OpeningConflict, env):
            seed_section(self.sim.topology, 5, .999, gap=.004, env_id=env)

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


def test_damage_edit_history():
    scene = Edits()
    sim = scene.sim
    states = {
        kind: sim.topology.enable_fracture(kind, fracture_energy=1.0)
        for kind in ("rod", "fem", "mpm")
    }
    sim.enable_graph()
    sim.step()
    scene.rejected_joint(0)
    for kind, state in states.items():
        if kind == "fem":
            state.energy[:, 0, 0] = 1
            work = state.energy.sum()
        scene.change(0, kind, True)
        if kind == "fem":
            assert state.energy.trace(axis1=1, axis2=2).sum() == pytest.approx(work)
        sim.step()
        assert all(s.spent == 0 for s in states.values())
    sim.reset([1])
    assert states["fem"].energy.trace(axis1=1, axis2=2).sum() == pytest.approx(work)
    sim.reset([0])
    assert all(not s.energy.any() for s in states.values())
    with pytest.raises(RuntimeError, match="fracture"):
        sim.capture_run()


@pytest.mark.parametrize("stage", ["coupling", "capture", "bonds", "mixed", "water", "wall"])
def test_edit_publication(stage, monkeypatch):
    """Fail after staging a candidate, then retry the identical edit on the old world."""
    scene = fluid_scene("mixed") if stage == "wall" else solids(stage == "mixed")
    if stage == "water":
        settings = STFLIPSettings((.4, .4, .4), .001, .01, .005, .001, dynamic_topology=True)
        scene.fluids["water"] = STFLIPCfg(positions=[[.24, .24, .26]], settings=settings)
    sim = Simulation(scene, cfg=SimulationCfg(dt=.001) if stage != "wall" else None)
    sim.enable_graph()
    sim.step()
    w, bonds = sim.world, scene.fem
    if bonds:
        layout, peak = bonds._layout, bonds.peak
    if w.flow:
        handle = w.flow.handle
    if stage == "capture":
        target = sim, "enable_graph"
    elif stage == "coupling":
        target = remap, "restore_coupling"
    elif w.flow:
        target = type(w.flow), "_restore_flow"
    else:
        target = BondedSheets, "rebind"
    original = getattr(*target)

    def fail(*args, **kwargs):
        if stage in ("bonds", "mixed"):
            original(*args, **kwargs)
            assert args[0].bound is not w and args[0]._layout is not layout
        elif w.flow:
            assert args[0].world is not w
        else:
            assert sim.world is not w
        raise RuntimeError("failed staged edit")

    def split():
        if stage == "wall":
            return seed_section(sim.topology, 4, gap=.004)
        return seed_crack(sim.topology, [.237, .24, .22], [1, 0, .4], gap=.0015, material="fem")

    with monkeypatch.context() as patch, rejected_edit(sim, "failed staged edit", RuntimeError):
        patch.setattr(*target, fail)
        split()
    if bonds:
        assert bonds.bound is w and bonds._layout is layout and bonds.peak is peak
    if w.flow:
        assert sim.flow.world is w and sim.flow.handle is handle
    sim.step()
    assert split() and len(sim.topology.events) == 1
    assert sim.world is not w and (not bonds or bonds.bound is sim.world)
    sim.step()
    if w.flow:
        assert sim.flow.world is sim.world and sim.flow.check()[3] == 3
        sim.reset()
        assert sim.flow.check()[3] == 0 and (not bonds or not bonds.peak.any())
