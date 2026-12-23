from types import SimpleNamespace

import numpy as np

from enjade.assembly.bsr.step import AssemblyAlgo
from enjade.common.fields import Field
from enjade.model.data import TransitionPhase
from enjade.model.scene import Model
from enjade.solver._schedule.assembly import AssemblyPlan
from enjade.solver.dual_state_step import DualStateSolve
from enjade.solver.runtime import Simulation, SimulationCfg


def _check_contact_schedule(bodies, mesh):
    events = []

    def stage(name, *expected):
        def call(*args):
            assert args == expected
            events.append(name)

        return call

    assembly = AssemblyAlgo.__new__(AssemblyAlgo)
    assembly.dynamic_pattern = mesh
    assembly.analytic_collision = True
    assembly.initial_dt = 0.02
    assembly.data = SimpleNamespace(is_mpm=False, nt=1, tasks=1, soft=4, bodies=int(bodies))
    for name in ("prefix", "columns", "references", "factors", "material", "publish", "bulk"):
        setattr(assembly, "call_" + name, stage(name))
    assembly.call_contact = stage("contact", True, 0.02)
    assembly.call_body = stage("body", True)
    solve = DualStateSolve.__new__(DualStateSolve)
    solve.assembly = assembly
    solve.refinement = None
    solve.dat = SimpleNamespace(empty_refresh=None)
    solve.states = {TransitionPhase.TRIAL_BIND: (stage("trial_bind"),)}
    assembly.refresh = (stage("support"),)
    solve.pcg = SimpleNamespace(initialize=stage("pcg_initialize"))
    solve.joint = SimpleNamespace(prepare=stage("joint_prepare"))
    solve.body_transition = (
        SimpleNamespace(call_bulk=stage("body_bulk"), initialize=stage("body_complete")) if bodies else None
    )
    solve.contact = SimpleNamespace(
        geometry_calls=((stage("geometry"),),) * 2,
        publication_calls=((stage("ids"),),) * 2 if mesh else ((), ()),
        mesh_contacts=mesh,
        area_enabled=True,
        area_call=stage("area"),
        response_calls=((stage("outer_planes"), stage("outer_mesh")), (stage("planes"), stage("mesh")))
    )
    solve.assembly_plan = AssemblyPlan.bind(solve, hybrid_dat=False, joint_dat=False)
    solve.prepare_outer(1)
    expected = ["geometry", "trial_bind", "pcg_initialize", "joint_prepare"]
    if mesh:
        expected += ["ids", "support"]
    expected += ["area", "factors", "bulk"]
    if bodies:
        expected.append("body_bulk")
    if mesh and not bodies:
        expected.append("prefix")
    expected += ["planes", "mesh"]
    if bodies:
        expected.append("body_complete")
    if bodies or not mesh:
        expected.append("prefix")
    if mesh:
        expected += ["columns", "references"]
    expected += ["material", "contact"]
    if bodies:
        expected.append("body")
    assert events == expected + ["publish"]

    events.clear()
    solve.prepare_outer(0)
    assert "outer_planes" in events
    assert not {"planes", "mesh"}.intersection(events)
    events.clear()
    solve.contact.response_calls = ((), (stage("rebound"),))
    solve.prepare_outer(1)
    assert "rebound" in events and "planes" not in events


def test_prepare_outer():
    for bodies in (False, True):
        for mesh in (False, True):
            _check_contact_schedule(bodies, mesh)


def test_finish_outer():
    events = []

    def stage(name):
        return lambda: events.append(name)

    solve = DualStateSolve.__new__(DualStateSolve)
    solve.linesearch = stage("search")
    solve.contact_recovery = SimpleNamespace(calls=(stage("recovery"),))
    solve.contact = SimpleNamespace()

    solve.transitions = {TransitionPhase.TRIAL: (stage("trial"),)}
    solve.joint = None
    solve.dual_calls = (stage("history"),)
    solve.accept = lambda reset: events.append("DAT")
    solve.finish_outer()
    assert events == ["search", "recovery", "trial", "history", "DAT"], events
    events.clear()
    solve.finish_outer(lambda reset: events.append("full DAT"))
    assert events == ["search", "recovery", "trial", "history", "full DAT"], events


def check_batch(b, separated_trial=False, thickness=0.0):
    slots = b.contact
    h = slots.history
    I = b.integration.integers
    world = slots.world_group[0]
    tri = I[0, world.header[Field.surface_tri_indices] :][:3].numpy().astype(np.int32)
    point = next(v for v in range(4) if v not in tri.tolist())
    b.integration.scalars[:, world.header[Field.collision_thickness] + point] = thickness
    meta = int(I[0, Field.contact_features])
    face = int(I[0, meta + 1])
    cap = h.ids.shape[2]
    assert h.births.shape == h.rows.shape
    assert h.births.data_ptr() == h.order_work.data_ptr()
    h.keys[:, :, 0] = np.array([[point, face]], np.int32)
    h.ids[:, :, 0] = np.r_[point, tri].astype(np.int32)[None]
    h.weights[:, :, 0] = np.array([[1, -0.5, -0.25, -0.25]], np.float32)
    h.data[:, 3:5, 0] = np.array([[point, face]], np.int32).view(np.float32)
    h.state[:, 0, :] = np.array([0, 0, 7, 200, 0, 0, 1, 1], np.float32)
    h.control[:, 1] = 1
    h.previous[:, 0] = 0
    h.rows[:, 0] = 0
    h.free_count.fill_(cap - 1)
    b.integration.settings[:, 0] = 0.0005
    b.integration.settings[:, 1] = 0.0015
    slots.search_pages.Sizes.zero_()

    def refresh(height, first=0):
        for pos in (b.integration.positions, b.integration.trial):
            pos[:, point, 2] = height
        # Full native geometry/support/response/assembly, without a solve or timestep.
        b.prepare_outer(first)

    refresh(0.0004 + thickness, 1)
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
    np.testing.assert_array_equal(h.state[:, 0, 2].numpy(), 7)
    slots.inputs[:, 0, 17:20] = np.array([0, 0, 7], np.float32)
    slots.finish()
    np.testing.assert_array_equal(h.state[:, 0, 7].numpy(), 1)
    refresh(0.0004 + thickness)
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
    np.testing.assert_array_equal(h.state[:, 0, 2].numpy(), 7)
    slots.inputs[:, 0, 17:20] = np.array([0, 0, 7], np.float32)
    slots.finish()
    # Positive force and full episode must not keep a separated row alive.
    if separated_trial:
        b.integration.positions[:, point, 2] = 0.0004 + thickness
        b.integration.trial[:, point, 2] = 0.003
        b.prepare_outer(0)
        np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
        np.testing.assert_array_equal(h.state[:, 0, 2].numpy(), 7)
        np.testing.assert_array_equal(h.free_count.numpy(), cap - 1)
        # Trial crosses back into contact without retiring/rebirthing its history.
        refresh(0.0004 + thickness)
        np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
        np.testing.assert_array_equal(h.state[:, 0, 2].numpy(), 7)
    # Once active, both small separation and leaving search margin keep the row
    # and physical history for this step, even after recovered force becomes zero.
    for height in (0.0008 + thickness, 0.003 + thickness):
        refresh(height)
        np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
        np.testing.assert_array_equal(h.state[:, 0, 2].numpy(), 7)
        slots.inputs[:, 0, 17:20] = np.array([0, 0, 7], np.float32)
        slots.finish()
    slots.inputs[:, 0, 17:20] = np.array([0, 0, 0], np.float32)
    slots.finish()
    refresh(0.003 + thickness)
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
    np.testing.assert_array_equal(h.state[:, 0, :3].numpy(), 0)
    # Next timestep reassesses geometry even if trial penetrates.
    b.integration.positions[:, point, 2] = 0.0008 + thickness
    b.integration.trial[:, point, 2] = -0.001
    b.prepare_outer(1)
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 0)
    np.testing.assert_array_equal(h.free_count.numpy(), cap)
    np.testing.assert_array_equal(h.order_rank[:, :4].numpy(), -1)
    offsets = b.assembly.local.contact_offsets.numpy()
    ends = b.assembly.data.contact_ends.numpy()
    np.testing.assert_array_equal(ends, offsets[:, : ends.shape[1]])
    np.testing.assert_array_equal(b.integration.status[:, 2].numpy(), 0)
    # The candidate remains searchable: outside cannot be born, inside can.
    slots.search_pages.Sizes[:, 0] = 1
    slots.search_pages.Queue[:, 0, 0] = point
    slots.search_pages.Queue[:, 0, 1] = 0
    refresh(0.0008 + thickness)
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 0)
    # A new contact must overwrite the previous sort's scratch before use.
    h.order_work.fill_(-1)
    refresh(0.0004 + thickness)
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
    np.testing.assert_array_equal(b.integration.status[:, 2].numpy(), 0)
    return dict(
        worlds=len(slots.world_group),
        retained_force_N=7,
        inside_distance_mm=0.4,
        retired_distance_mm=0.8,
        half_thickness_mm=thickness * 1000,
        retired_rows=1,
        reborn_inside=1,
        step_retained_outside_margin=True,
        zero_force_retained_within_step=True,
        stale_incidence=False,
    )


def _check_contact_retirement(form="fb", separated_trial=False, thickness=0.0):
    q = np.array([[0.25, 0.25, 0.0004], [0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    m = Model.mesh(q, np.array([[1, 2, 3]], np.int32), collision_thickness=0.0001)
    m.contact.capacity = 16
    m.contact.normal_form = form
    m.contact.force_decay = False
    sim = Simulation(m, cfg=SimulationCfg(sweeps=1, gravity=(0, 0, 0)), cache_capacity=1024)
    for b in sim._solvers:
        check_batch(b, separated_trial, thickness)


def test_contact_retirement():
    for form in ("minmap", "fb"):
        _check_contact_retirement(form)
        _check_contact_retirement(form, True)
        _check_contact_retirement(form, True, 0.0005)


class Solver:
    def __init__(self):
        self.calls = []

    def advance(self, sweeps):
        self.calls.append(sweeps)


def test_step_dat_schedule():
    simulation = Simulation.__new__(Simulation)
    simulation.batch_execution = "serial"
    simulation.runtime_batches = [object(), object()]
    simulation._solvers = [Solver(), Solver()]
    simulation.sweeps = 3
    simulation._advance()
    expected = [3]
    assert all(solver.calls == expected for solver in simulation._solvers)
    simulation._advance()
    assert all(solver.calls == expected * 2 for solver in simulation._solvers)
