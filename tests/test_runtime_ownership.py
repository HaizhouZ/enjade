"""Runtime invariants across solver rebinds, live edits and CUDA streams."""

import numpy as np
import pytest
from solver_helpers import box

from enjade import Simulation, SimulationCfg, SolverSettings
from enjade.common import runtime as gpu
from enjade.model.body_model import rotation
from enjade.model.joints import JointModel
from enjade.model.scene import cloth
from enjade.solver.runtime import SolverComparison


def moving_box(affine=False):
    model = cloth(5).with_bodies([box(mode="kinematic")])
    return Simulation(model, cfg=SimulationCfg(sweeps=4, solver=SolverSettings(affine_bodies=affine)))


@pytest.mark.parametrize("affine", [False, True])
def test_command_order_is_independent_of_solver_layout(affine):
    xyz = np.array([0.001, 0.0, 0.5], np.float32)
    quat = np.array([np.cos(0.015), 0, np.sin(0.015), 0], np.float32)
    sim = moving_box(not affine)
    world = sim.world
    world.set_body_target(0, xyz, quat)
    world.body_force[0, 2] = 0.25
    for layout in (affine, not affine, affine):
        sim.solver_options.affine_bodies = layout
        expected = np.r_[xyz, rotation(quat).T.ravel() if layout else quat]
        np.testing.assert_allclose(world.body_target.numpy()[0], expected, atol=1e-7)
        assert float(world.body_force[0, 2]) == 0.25
    sim.solver_options.inner = 9
    control = moving_box(affine)
    control.solver_options.inner = 9
    control.world.set_body_target(0, xyz, quat)
    control.world.body_force[0, 2] = 0.25
    for case in (sim, control):
        case.step()
    np.testing.assert_array_equal(world.body_pose.numpy(), control.world.body_pose.numpy())
    assert float(world.body_pose[0, 0]) == pytest.approx(0.001)
    sim.reset()
    assert float(sim.world.body_target[0, 0]) == 0
    assert float(sim.world.body_force[0, 2]) == 0


def test_contact_edits_use_build_validation_and_leave_no_partial_writes():
    body = box()
    body.soft_contact_width = 0.00035
    model = cloth(5).with_bodies([body])
    sim = Simulation(model)
    world = sim.world
    before = world.settings.numpy(), world.integers.numpy(), world.header.copy()
    with pytest.raises(ValueError, match="soft_contact_width"):
        world.update_contact(radius=0.0002, friction=0.2)
    assert world.model.contact == model.contact
    for old, new in zip(before, (world.settings.numpy(), world.integers.numpy(), world.header), strict=True):
        np.testing.assert_array_equal(new, old)
    world.update_contact(radius=body.soft_contact_width, friction=0.2)
    settings = world.settings.numpy()
    sim.reset()
    np.testing.assert_array_equal(sim.world.settings.numpy(), settings)
    model.contact.radius = 0.0002
    with pytest.raises(ValueError, match="soft_contact_width"):
        Simulation(model)


def test_cross_stream_snapshot_joins_the_last_writer(monkeypatch):
    model = cloth(9, size=0.4, height=0.1)
    model.contact.capacity = 4096
    cfg = SimulationCfg(dt=1/120, sweeps=5, solver=SolverSettings(
        inner=10, linesearch=True, hybrid_dat_coordinates=None,
        comparison=SolverComparison(global_ccd=True), record_dat_stats=True,
    ))
    sim = Simulation(model, cfg=cfg, cache_capacity=8192)
    run = sim.capture_run()
    writer, reader = gpu.Stream(), gpu.Stream()
    joins = []
    wait = gpu.Stream.wait_stream

    def track(self, other):
        if self is reader and other is writer:
            joins.append(True)
        wait(self, other)

    monkeypatch.setattr(gpu.Stream, "wait_stream", track)
    for n, read in enumerate((sim.dat_report, sim.world.positions, sim.world.velocities,
                              sim.world.contact_snapshot, sim.execution_report, sim.positions), 1):
        with gpu.stream(writer):
            run.launch(2)
        joins.clear()
        with gpu.stream(reader):
            snapshot = read()
        assert joins, read
        assert not run.result()["error"]
        if read == sim.dat_report:
            assert snapshot["counts"][0]["calls"] == n * 2 * sim.sweeps
        elif read == sim.world.positions:
            np.testing.assert_array_equal(snapshot, sim.world.positions())


def test_saved_graph_requires_same_generation_and_controls():
    sim = Simulation(cloth(7), cfg=SimulationCfg(sweeps=4, solver=SolverSettings(coarse_modes=4)))
    sim.enable_graph()
    saved = sim.graph
    sim.graph = None
    sim.set_coarse_correction(False)
    sim.graph = saved
    with pytest.raises(RuntimeError, match="enable_graph"):
        sim.step()
    sim.enable_graph()
    saved = sim.graph
    sim.replace_world(0, cloth(6), None, None)
    sim.graph = saved
    with pytest.raises(RuntimeError, match="enable_graph"):
        sim.step()
    assert sim.time == 0
    sim.enable_graph()
    sim.step()


def test_static_contact_bindings_validate_before_mutation():
    sim = Simulation(cloth(7))
    run = sim.capture_run()
    run.set_global_ccd(True)
    before = sim.world.settings.numpy()
    with pytest.raises(ValueError, match="CCD"):
        sim.world.update_contact(radius=0.00025, friction=0.25)
    np.testing.assert_array_equal(sim.world.settings.numpy(), before)
    run.set_global_ccd(False)
    sim.world.update_contact(radius=0.00025, friction=0.25)
    run.set_global_ccd(True)
    assert not run.launch(1).result()["error"]
    model = cloth(7).with_bodies([box(center=(-0.04, 0, 0.5)), box(center=(0.04, 0, 0.5))])
    model = model.with_joints([
        JointModel(0, 1, "revolute", parent_position=[0.04, 0, 0], child_position=[-0.04, 0, 0])
    ])
    fb = Simulation(model, cfg=SimulationCfg(
        solver=SolverSettings.mesh_hybrid(cloth_only_fb_offset=True)))
    fb.world.update_contact(friction=0.25)
    def check_surface():
        settings = fb._solvers[0].contact.force_settings[0].numpy()
        assert settings[0] == 0 and settings[2] == 0.25
        np.testing.assert_array_equal(settings[1:], fb.world.settings.numpy()[1:])

    check_surface()
    fb.solver_options.inner = 8
    check_surface()
    with pytest.raises(ValueError, match="0.5 mm"):
        fb.world.update_contact(radius=0.00025)
    fb.reset()
    check_surface()
    assert not fb.capture_run().launch(1).result()["error"]


def test_failed_rebind_keeps_controls_and_pending_result(monkeypatch):
    sim = moving_box()
    sim.world.set_body_target(0, (0.001, 0, 0.5), (1, 0, 0, 0))
    sim.world.body_force[0, 0] = 1
    run = sim.capture_run()
    run.launch(1)

    def fail():
        raise RuntimeError("capture rejected")

    with monkeypatch.context() as patch:
        patch.setattr(run, "_capture_frames", fail)
        with pytest.raises(RuntimeError, match="capture rejected"):
            run.set_iteration_budget(outer=3, inner=8)
    assert sim.time == sim.dt and not sim.failed
    assert run.result()["completed"] == 1
    assert float(sim.world.body_target[0, 0]) == pytest.approx(0.001)
    assert float(sim.world.body_force[0, 0]) == 1
    assert run.launch(1).result()["completed"] == 2


def test_rejected_storage_cannot_publish_a_partial_world(monkeypatch):
    from enjade.solver._schedule.execution import Execution

    sim = moving_box()
    run = sim.capture_run(record=2)
    run.launch(1)
    old = sim.world
    bind = Execution.bind

    def broken(self, owner, world):
        bind(self, owner, world)
        del owner.pcg.workspace.exchange

    monkeypatch.setattr(Execution, "bind", broken)
    with pytest.raises(TypeError, match="missing.*exchange"):
        sim.replace_world(0, cloth(7), None, None)
    assert sim.world is old and sim.device_run is run
    assert run.launch(1).result()["completed"] == 2


def test_device_capture_cannot_be_discarded_by_assignment():
    sim = Simulation(cloth(5))
    run = sim.capture_run()
    run.launch(1)
    with pytest.raises(AttributeError):
        sim.device_run = None
    assert run.result()["completed"] == 1


def test_raw_replay_rejects_displaced_graph(monkeypatch):
    sim = Simulation(cloth(5))
    sim.enable_graph()
    old = sim.graph
    sim.replace_world(0, cloth(6), None, None)
    sim.enable_graph()
    current = sim.graph
    runner = sim.capture_run()
    saved = runner.graph
    sim.reset()
    # Spy on the last native boundary. Never submit a graph of freed pointers.
    submitted = []
    monkeypatch.setattr(gpu.Graph, "replay", lambda graph: submitted.append(graph))
    for graph in (old, current, saved):
        with pytest.raises(RuntimeError, match="invalidated"):
            graph.replay()
    assert not submitted


@pytest.mark.parametrize("contact", [False, True])
def test_rod_stream_order_across_cut(contact, monkeypatch):
    from enjade import CosseratMaterial, Topology
    from enjade.solver.rod import CudaRod

    strand = CosseratMaterial().create_rod(
        np.linspace([0, 0, 0.2], [0.2, 0, 0.2], 21), pinned=[0]
    )
    rod = CudaRod(strand, 0.002, contact=contact)
    old = rod.graph
    writer, reader = gpu.Stream(), gpu.Stream()
    joins = []
    wait = gpu.Stream.wait_stream

    def track(self, other):
        joins.append((self, other))
        return wait(self, other)

    monkeypatch.setattr(gpu.Stream, "wait_stream", track)
    with gpu.stream(writer):
        rod.set_load(gravity=(0, 0, -1))
    with gpu.stream(reader):
        rod.step()
    assert (reader, writer) in joins
    joins.clear()
    with gpu.stream(writer):
        assert Topology(rod).cut([0.105, 0, 0], [1, 0, 0], gap=0.002)
    assert (writer, reader) in joins
    with gpu.stream(reader):
        rod.step()
    joins.clear()
    with gpu.stream(writer):
        rod.reset()
    assert (writer, reader) in joins
    rod.step()
    rod.download()
    submitted = []
    monkeypatch.setattr(gpu.Graph, "replay", lambda graph: submitted.append(graph))
    with pytest.raises(RuntimeError, match="invalidated"):
        old.replay()
    assert not submitted



def test_rod_refuses_stale_contact_graph_after_configuration_change():
    from enjade import CosseratMaterial
    from enjade.solver.rod import CudaRod

    strand = CosseratMaterial().create_rod(
        np.linspace([0, 0, 0.2], [0.2, 0, 0.2], 21), pinned=[0]
    )
    rod = CudaRod(strand, 0.002, contact=True)
    sim = rod.simulation
    original = sim.sweeps
    sim.sweeps += 1
    with pytest.raises(RuntimeError, match="bindings changed"):
        rod.step()
    assert rod.frames == 0
    sim.sweeps = original
    rod.step()
    rod.download()
    assert rod.frames == 1


def test_device_replay_invalid_after_live_recapture():
    sim = Simulation(cloth(5))
    run = sim.capture_run()
    old = run.graph
    run.set_iteration_budget(outer=3, inner=8)
    assert run.graph is not old
    with pytest.raises(RuntimeError, match="invalidated"):
        old.replay()
    assert run.launch(1).result()["completed"] == 1


def test_rod_alternating_streams_match_serial_after_cut():
    from enjade import CosseratMaterial, Topology
    from enjade.solver.rod import CudaRod

    def run(a, b):
        with gpu.stream(a):
            x = np.linspace([0, 0, 0.2], [0.2, 0, 0.2], 21)
            rod = CudaRod(CosseratMaterial().create_rod(x, pinned=[0]), 0.002)
        for i in range(8):
            with gpu.stream(b):
                if i == 4:
                    assert Topology(rod).cut([0.105, 0, 0], [1, 0, 0], gap=0.002)
                rod.set_load(gravity=(0, i / 8, -9.81))
            with gpu.stream(a):
                rod.step()
        with gpu.stream(b):
            rod.check()
            return rod.nodes.numpy(), rod.rest.numpy()

    first, second = gpu.Stream(), gpu.Stream()
    reference = run(first, first)
    mixed = run(first, second)
    for expected, actual in zip(reference, mixed, strict=True):
        np.testing.assert_array_equal(expected, actual)


def test_retired_mesh_bindings_release_without_cyclic_gc():
    """Both graph generations should retire once their last owner goes away."""
    import gc
    import weakref

    from enjade import Model, Topology

    def trial():
        x = np.vstack((np.zeros(3), 0.1 * np.eye(3)))
        sim = Simulation(Model.mesh(x, tets=[[0, 1, 2, 3]]))
        sim.enable_graph()
        sim.step()
        tracked = {}

        def record(stage):
            solver = sim._solvers[0]
            for name, obj in (
                ("solver", solver), ("world", sim.world), ("graph", sim.graph),
                ("active", solver.assembly.data.active._allocation),
                ("status", sim._status._allocation),
            ):
                tracked[f"{stage}.{name}"] = weakref.ref(obj)

        record("initial")
        assert Topology(sim).cut([0.035, 0, 0], [1, 0, 0])
        sim.step()
        record("rebound")
        return tracked

    # Exclude one-off import frames from the lifetime measurement.
    trial()
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        refs = trial()
        alive = [name for name, ref in refs.items() if ref() is not None]
        assert not alive, alive
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize(
    "site, code",
    [("eager", 700), ("step", 719), ("saved", 700), ("launch", 719), ("result", 700)],
)
def test_cuda_execution_failure_is_sticky_across_owner_handles(monkeypatch, site, code):
    """Inject the runtime return code only. Do not damage the test CUDA context."""
    sim = moving_box()
    run = None
    if site in ("launch", "result"):
        run = sim.capture_run()
        graph = run.graph
    else:
        if site != "eager":
            sim.enable_graph()
        graph = sim.graph
    if site == "result":
        run.launch(1)
    reads = []

    def simulated_readback():
        return (gpu.cudart.cudaError_t(code),)

    def failed_launch(*args):
        reads.append("launch")
        gpu._graph_check(code)

    def failed_readback(tensor):
        if tensor is (run.state if run is not None else sim._status):
            reads.append("readback")
            gpu._cuda(simulated_readback)
        return original(tensor)

    original = gpu.Tensor.numpy
    with monkeypatch.context() as patch:
        if site in ("saved", "launch"):
            patch.setattr(gpu.Graph, "replay", failed_launch)
        else:
            patch.setattr(gpu.Tensor, "numpy", failed_readback)
        with pytest.raises(RuntimeError, match=str(code)):
            if site == "saved":
                graph.replay()
            elif site == "launch":
                run.launch(1)
            elif site == "result":
                run.result()
            else:
                sim.step()
    assert len(reads) == 1 and sim.failed and sim.time == 0
    actions = [sim.world.positions, sim.reset]
    if graph is not None:
        actions.append(graph.replay)
    if run is not None:
        actions.extend((lambda: run.launch(1), run.result, run.reset))
    else:
        actions.extend((sim.step, sim.enable_graph))
    for action in actions:
        with pytest.raises(RuntimeError, match=f"CUDA.*{code}"):
            action()
    assert sim.failed and sim.time == 0


def test_nonfatal_cuda_error_does_not_invalidate_binding(monkeypatch):
    sim = moving_box()
    sim.enable_graph()
    with monkeypatch.context() as patch:
        patch.setattr(gpu.Graph, "replay", lambda _graph: gpu._graph_check(1))
        with pytest.raises(RuntimeError):
            sim.step()
    assert not sim.failed and sim.time == 0
    sim.step()
    assert sim.time == sim.dt


@pytest.mark.parametrize("path", ["copy", "strided", "bound"])
def test_graph_keeps_captured_storage_without_keeping_tensor(path):
    """Never submit a freed address, even when the source view has gone."""
    import weakref

    values = np.arange(32, dtype=np.float32).reshape(4, 8)
    graph = gpu.Graph()
    out = gpu.empty((4, 4))

    def record(graph):
        storage = gpu.tensor(values)
        src = storage[:, ::2] if path == "strided" else storage[:2].view(4, 4)
        if path == "bound":
            launch = gpu.BoundLaunch(
                gpu._storage_kernels()[values.dtype][0],
                src.cute_pointer, out.cute_pointer, 4, 4, 4, 1, 4, 1,
            )
        with graph.capture():
            if path == "bound":
                launch()
            else:
                out.copy_(src)
        return weakref.ref(storage), weakref.ref(src._allocation)

    tensor, allocation = record(graph)
    assert tensor() is None
    assert allocation() is not None
    graph.replay()
    expected = values[:, ::2] if path == "strided" else values[:2].reshape(4, 4)
    np.testing.assert_array_equal(out.numpy(), expected)
    del graph
    assert allocation() is None


def test_capture_owns_bound_tensor_and_releases_on_abort():
    import weakref

    from enjade.aot.dispatch import programs

    def capture(graph, abort):
        counters = gpu.zeros((1, 8), dtype="int64")
        allocation = weakref.ref(counters._allocation)
        kernel = gpu.BoundLaunch(programs().contact.global_ccd.begin, counters.as_cute())
        try:
            with graph.capture():
                kernel()
                if abort:
                    raise ValueError("cancel")
        except ValueError as exc:
            assert str(exc) == "cancel"
        return allocation

    graph = gpu.Graph()
    assert capture(graph, True)() is None
    storage = capture(graph, False)
    assert storage() is not None
    graph.replay()
    gpu.current_stream().synchronize()
    del graph
    assert storage() is None


def test_native_scheduler_fault_propagates_to_simulation(monkeypatch):
    from enjade.solver._schedule.execution import submit

    def failed_kernel(stream):
        return 719

    sim = moving_box()
    monkeypatch.setattr(Simulation, "_advance", lambda self: submit(failed_kernel))
    with pytest.raises(gpu.CudaExecutionError, match="719.*failed_kernel") as failure:
        sim.step()
    assert failure.value.code == 719 and sim.failed
    with pytest.raises(RuntimeError, match="719.*failed_kernel.*Simulation.step"):
        sim.reset()


def test_fault_during_rod_download_blocks_contact_replay(monkeypatch):
    from enjade import CosseratMaterial
    from enjade.solver.rod import CudaRod

    q = np.linspace([0, 0, 0.2], [0.2, 0, 0.2], 21)
    rod = CudaRod(CosseratMaterial().create_rod(q), 0.002, contact=True)
    original = gpu.Tensor.numpy

    def read(t):
        if t is rod.nodes:
            gpu.raise_cuda_error("rod download", 700)
        return original(t)

    with monkeypatch.context() as patch:
        patch.setattr(gpu.Tensor, "numpy", read)
        with pytest.raises(gpu.CudaExecutionError, match="700"):
            rod.download()
    assert rod.simulation.failed
    for action in (rod.step, rod.reset, rod.simulation.step):
        with pytest.raises(RuntimeError, match="700.*CudaRod.download"):
            action()


@pytest.mark.parametrize(
    "code", [226, 700, 702, 710, 714, 715, 716, 717, 718, 719, 721, 810, 911]
)
def test_fatal_cuda_api_codes(code):
    """driver_types.h requires process restart after these execution failures."""
    with pytest.raises(gpu.CudaExecutionError, match=f"{code}.*cudaGraphLaunch"):
        gpu._graph_check(code, "cudaGraphLaunch")


def test_rod_graph_misalignment_invalidates_shared_owner(monkeypatch):
    from enjade import CosseratMaterial, Topology
    from enjade.solver.rod import CudaRod

    q = np.linspace([0, 0, 0.04], [0.2, 0, 0.04], 21)
    rod = CudaRod(CosseratMaterial().create_rod(q), 0.002, ground=True)
    graph = rod.graph
    with monkeypatch.context() as patch:
        patch.setattr(
            gpu.Graph, "replay", lambda self: gpu._graph_check(716, "cudaGraphLaunch")
        )
        with pytest.raises(gpu.CudaExecutionError, match="716.*cudaGraphLaunch"):
            rod.step()
    assert rod.frames == 0 and rod.simulation.failed
    actions = (
        rod.step,
        graph.replay,
        rod.reset,
        rod.simulation.step,
        rod.simulation.world.positions,
        lambda: Topology(rod).cut([0.1, 0, 0], [1, 0, 0]),
    )
    for action in actions:
        with pytest.raises(RuntimeError, match="716.*cudaGraphLaunch.*replay"):
            action()
