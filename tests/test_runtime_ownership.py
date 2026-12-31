"""Runtime invariants across solver rebinds, live edits and CUDA streams."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import pytest
from contracts.scenes import moving_box, pinned_strand
from solver_helpers import box, cloth

import enjade as ej
from enjade import Simulation, SimulationCfg, SolverSettings
from enjade.api import _compile
from enjade.backend import runtime as gpu
from enjade.core.layout.body_model import rotation
from enjade.core.layout.cosserat import CosseratRod
from enjade.core.layout.joints import JointModel
from enjade.execution.settings import SolverComparison

if TYPE_CHECKING:
    from enjade.backend.runtime import Graph, Stream
    from enjade.core.contracts import DATReport


@pytest.mark.parametrize("affine", [False, True])
def test_command_order_is_independent_of_solver_layout(affine: bool):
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
    np.testing.assert_array_equal(
        world.body_pose.numpy(), control.world.body_pose.numpy()
    )
    assert float(world.body_pose[0, 0]) == pytest.approx(0.001)
    sim.reset()
    assert float(sim.world.body_target[0, 0]) == 0
    assert float(sim.world.body_force[0, 2]) == 0


def test_contact_edits_use_build_validation_and_leave_no_partial_writes():
    body = box()
    body.soft_contact_width = 0.00035
    model = _compile.attach_bodies(cloth(5), [body])
    sim = Simulation(model)
    world = sim.world
    before = world.settings.numpy(), world.integers.numpy(), world.header.copy()
    with pytest.raises(ValueError, match="soft_contact_width"):
        world.update_contact(radius=0.0002, friction=0.2)
    assert world.model.contact == model.contact
    for old, new in zip(
        before,
        (world.settings.numpy(), world.integers.numpy(), world.header),
        strict=True,
    ):
        np.testing.assert_array_equal(new, old)
    world.update_contact(radius=body.soft_contact_width, friction=0.2)
    settings = world.settings.numpy()
    sim.reset()
    np.testing.assert_array_equal(sim.world.settings.numpy(), settings)
    model.contact.radius = 0.0002
    with pytest.raises(ValueError, match="soft_contact_width"):
        Simulation(model)


def test_cross_stream_snapshot_joins_the_last_writer(monkeypatch: pytest.MonkeyPatch):
    model = cloth(9, size=0.4, height=0.1)
    model.contact.capacity = 4096
    cfg = SimulationCfg(
        dt=1 / 120,
        sweeps=5,
        solver=SolverSettings(
            inner=10,
            linesearch=True,
            hybrid_dat_coordinates=None,
            comparison=SolverComparison(global_ccd=True),
            record_dat_stats=True,
        ),
    )
    sim = Simulation(model, cfg=cfg, cache_capacity=8192)
    run = sim.capture_run()
    writer, reader = gpu.Stream(), gpu.Stream()
    joins: list[bool] = []
    wait = gpu.Stream.wait_stream

    def track(self: Stream, other: Stream) -> None:
        if self is reader and other is writer:
            joins.append(True)
        wait(self, other)

    monkeypatch.setattr(gpu.Stream, "wait_stream", track)
    dat_reads: list[DATReport] = []

    def read_dat() -> DATReport:
        report = sim.dat_report()
        dat_reads.append(report)
        return report

    for n, read in enumerate(
        (
            read_dat,
            sim.world.positions,
            sim.world.velocities,
            sim.world.contact_snapshot,
            sim.execution_report,
            sim.positions,
        ),
        1,
    ):
        with gpu.stream(writer):
            run.launch(2)
        joins.clear()
        with gpu.stream(reader):
            snapshot = read()
        assert joins, read
        assert not run.result()["error"]
        if read == read_dat:
            report = dat_reads[-1]
            if "counts" not in report:
                raise KeyError("Expected CCD counters")
            assert report["counts"][0]["calls"] == n * 2 * sim.sweeps
        elif read == sim.world.positions:
            np.testing.assert_array_equal(snapshot, sim.world.positions())


def test_saved_graph_requires_same_generation_and_controls():
    sim = Simulation(
        cloth(7), cfg=SimulationCfg(sweeps=4, solver=SolverSettings(coarse_modes=4))
    )
    sim.enable_graph()
    saved = sim.graph
    sim.graph = None
    sim.set_coarse_correction(False)
    sim.graph = saved
    with pytest.raises(RuntimeError, match="enable_graph"):
        sim.step()
    sim.enable_graph()
    saved = sim.graph
    sim.reset()
    assert sim.graph is saved
    sim.step()
    sim.reset()
    sim.graph = None
    sim.solver_options.pdas = not sim.solver_options.pdas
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
    model = _compile.attach_bodies(
        cloth(7), [box(center=(-0.04, 0, 0.5)), box(center=(0.04, 0, 0.5))]
    )
    model = _compile.attach_joints(
        model,
        [
            JointModel(
                0,
                1,
                "revolute",
                parent_position=[0.04, 0, 0],
                child_position=[-0.04, 0, 0],
            )
        ],
    )
    fb = Simulation(
        model,
        cfg=SimulationCfg(solver=SolverSettings.mesh_hybrid(cloth_only_fb_offset=True)),
    )
    fb.world.update_contact(friction=0.25)

    def check_surface():
        settings = fb.execution.solvers[0].contact.integration.settings[0]
        assert settings.data_ptr() == fb.world.settings.data_ptr()
        assert settings.numpy()[2] == 0.25

    check_surface()
    fb.solver_options.inner = 8
    check_surface()
    with pytest.raises(ValueError, match="0.5 mm"):
        fb.world.update_contact(radius=0.00025)
    fb.reset()
    check_surface()
    assert not fb.capture_run().launch(1).result()["error"]


@pytest.mark.parametrize("contact", [False, True])
def test_rod_stream_order_across_reset(contact: bool, monkeypatch: pytest.MonkeyPatch):
    from enjade.api.rod import CudaRod

    strand = pinned_strand()
    rod = CudaRod(strand, 0.002, contact=contact)
    old = rod.graph
    writer, reader = gpu.Stream(), gpu.Stream()
    joins: list[tuple[Stream, Stream]] = []
    wait = gpu.Stream.wait_stream

    def track(self: Stream, other: Stream) -> None:
        joins.append((self, other))
        return wait(self, other)

    monkeypatch.setattr(gpu.Stream, "wait_stream", track)
    with gpu.stream(writer):
        rod.set_load(gravity=(0, 0, -1))
    with gpu.stream(reader):
        assert not rod.forces.any()
        assert (reader, writer) in joins
        rod.step()
    assert (reader, writer) in joins
    joins.clear()
    with gpu.stream(writer):
        rod.reset()
    assert (writer, reader) in joins
    with gpu.stream(reader):
        rod.step()
    joins.clear()
    with gpu.stream(writer):
        rod.reset()
    assert (writer, reader) in joins
    rod.step()
    rod.download()
    assert rod.graph is old


def test_rod_refuses_stale_contact_graph_after_configuration_change():
    from enjade.api.rod import CudaRod

    strand = pinned_strand()
    rod = CudaRod(strand, 0.002, contact=True)
    sim = rod.simulation
    if sim is None:
        raise ValueError("Expected contact simulation")
    original = sim.sweeps
    sim.sweeps += 1
    with pytest.raises(RuntimeError, match="bindings changed"):
        rod.step()
    assert rod.frames == 0
    sim.sweeps = original
    rod.step()
    rod.download()
    assert rod.frames == 1


def test_rod_alternating_streams_match_serial():
    from enjade import CosseratMaterial
    from enjade.api.rod import CudaRod

    def run(a: Stream, b: Stream):
        with gpu.stream(a):
            x = np.linspace([0, 0, 0.2], [0.2, 0, 0.2], 21)
            rod = CudaRod(
                CosseratRod(x, material=CosseratMaterial(), pinned=[0]), 0.002
            )
        for i in range(8):
            with gpu.stream(b):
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


@pytest.mark.parametrize("rigid", [False, True])
def test_retired_mesh_bindings_release_without_cyclic_gc(rigid: bool):
    """Both graph generations should retire once their last owner goes away."""
    import gc
    import weakref

    def trial():
        x = np.vstack((np.zeros(3), 0.1 * np.eye(3)))
        bodies = [box("static", center=(0.3, 0, 0))] if rigid else []
        sim = Simulation(
            ej.SceneCfg(
                fem=ej.MeshCfg(positions=x, tets=[[0, 1, 2, 3]]),
                obstacles=tuple(bodies),
            ).to_model()
        )
        sim.enable_graph()
        sim.step()
        tracked: dict[str, weakref.ReferenceType[object]] = {}

        def record(stage: str) -> None:
            solver = sim.execution.solvers[0]
            graph = sim.graph
            if graph is None:
                raise ValueError("Expected captured graph")
            for name, obj in (
                ("solver", solver),
                ("world", sim.world),
                ("graph", graph),
                ("assembly", solver.assembly),
                ("active", solver.assembly.data.active.allocation),
                ("status", sim.execution.batch_status.allocation),
            ):
                tracked[f"{stage}.{name}"] = weakref.ref(obj)

        record("initial")
        sim.reset()
        sim.enable_graph()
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
def test_cuda_execution_failure_is_sticky_across_owner_handles(
    monkeypatch: pytest.MonkeyPatch, site: str, code: int
):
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
        if run is None:
            raise ValueError("Expected captured run")
        run.launch(1)
    reads: list[str] = []

    def simulated_readback():
        return (gpu.cudart.cudaError_t(code),)

    def failed_launch(*args: object) -> None:
        reads.append("launch")
        gpu.check_graph_result(code)

    def failed_readback(tensor: gpu.Tensor, **kwargs: object):
        if tensor is (run.state if run is not None else sim.execution.batch_status):
            reads.append("readback")
            gpu.cuda_call(simulated_readback)
        return original(tensor, **kwargs)

    original = gpu.Tensor.numpy
    with monkeypatch.context() as patch:
        if site in ("saved", "launch"):
            patch.setattr(gpu.Graph, "replay", failed_launch)
        else:
            patch.setattr(gpu.Tensor, "numpy", failed_readback)
        with pytest.raises(RuntimeError, match=str(code)):
            if site == "saved":
                if graph is None:
                    raise ValueError("Expected captured graph")
                graph.replay()
            elif site == "launch":
                if run is None:
                    raise ValueError("Expected captured run")
                run.launch(1)
            elif site == "result":
                if run is None:
                    raise ValueError("Expected captured run")
                run.result()
            else:
                sim.step()
    assert len(reads) == 1 and sim.failed and sim.time == 0
    actions: list[Callable[[], object]] = [sim.world.positions, sim.reset]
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


def test_nonfatal_cuda_error_does_not_invalidate_binding(
    monkeypatch: pytest.MonkeyPatch,
):
    sim = moving_box()
    sim.enable_graph()

    def fail_replay(graph: gpu.Graph) -> None:
        gpu.check_graph_result(1)

    with monkeypatch.context() as patch:
        patch.setattr(gpu.Graph, "replay", fail_replay)
        with pytest.raises(RuntimeError):
            sim.step()
    assert not sim.failed and sim.time == 0
    sim.step()
    assert sim.time == sim.dt


@pytest.mark.parametrize("path", ["copy", "strided", "bound"])
def test_graph_keeps_captured_storage_without_keeping_tensor(path: str):
    """Never submit a freed address, even when the source view has gone."""
    import weakref

    values = np.arange(32, dtype=np.float32).reshape(4, 8)
    graph = gpu.Graph()
    out = gpu.empty((4, 4))

    def record(graph: Graph):
        storage = gpu.tensor(values)
        src = storage[:, ::2] if path == "strided" else storage[:2].view(4, 4)
        launch = None
        if path == "bound":
            launch = gpu.BoundLaunch(
                gpu.storage_kernels()[values.itemsize][0],
                src.cute_pointer,
                out.cute_pointer,
                4,
                4,
                4,
                1,
                4,
                1,
            )

        def record_commands():
            if path == "bound":
                if launch is None:
                    raise ValueError("Expected bound launch")
                launch()
            else:
                out.copy_(src)

        graph.capture(record_commands)
        return weakref.ref(storage), weakref.ref(src.allocation)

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

    from enjade.backend.aot.dispatch import programs

    def capture(graph: Graph, abort: bool):
        counters = gpu.zeros((1, 8), dtype="int64")
        allocation = weakref.ref(counters.allocation)
        kernel = gpu.BoundLaunch(
            programs().interactions.contact.global_ccd_ops.kernel.begin,
            counters.as_cute(),
        )
        try:

            def record_commands():
                kernel()
                if abort:
                    raise ValueError("cancel")

            graph.capture(record_commands)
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


def test_native_scheduler_fault_propagates_to_simulation(
    monkeypatch: pytest.MonkeyPatch,
):
    import ctypes

    from enjade.backend.aot.dispatch import programs

    sim = moving_box()
    buffer = gpu.zeros((8,), dtype="int32").cute_flat
    control = gpu.BoundLaunch(
        programs().execution.scheduler.queues.kernel.clear, *([buffer] * 7), 1
    )
    status = ctypes.c_int32()

    def failed_launch(argv: object) -> None:
        status.value = 719

    monkeypatch.setattr(
        control, "_launch_args", lambda: (failed_launch, [None, None], status)
    )

    def fail_advance(self: Simulation) -> None:
        control()

    monkeypatch.setattr(Simulation, "_advance", fail_advance)
    with pytest.raises(
        gpu.CudaExecutionError, match="719.*AOT kernel launch"
    ) as failure:
        sim.step()
    assert failure.value.code == 719 and sim.failed
    with pytest.raises(RuntimeError, match="719.*AOT kernel launch.*Simulation.step"):
        sim.reset()


def test_fault_during_rod_download_blocks_contact_replay(
    monkeypatch: pytest.MonkeyPatch,
):
    from enjade import CosseratMaterial
    from enjade.api.rod import CudaRod

    q = np.linspace([0, 0, 0.2], [0.2, 0, 0.2], 21)
    rod = CudaRod(CosseratRod(q, material=CosseratMaterial()), 0.002, contact=True)
    original = gpu.Tensor.numpy

    def read(t: gpu.Tensor, *, expected: type[np.generic] | None = None):
        if t is rod.nodes:
            gpu.raise_cuda_error("rod download", 700)
        return original(t) if expected is None else original(t, expected=expected)

    with monkeypatch.context() as patch:
        patch.setattr(gpu.Tensor, "numpy", read)
        with pytest.raises(gpu.CudaExecutionError, match="700"):
            rod.download()
    simulation = rod.simulation
    if simulation is None:
        raise ValueError("Expected contact simulation")
    assert simulation.failed
    for action in (rod.step, rod.reset, simulation.step):
        with pytest.raises(RuntimeError, match="700.*CudaRod.download"):
            action()


@pytest.mark.parametrize(
    "code", [226, 700, 702, 710, 714, 715, 716, 717, 718, 719, 721, 810, 911]
)
def test_fatal_cuda_api_codes(code: int):
    """driver_types.h requires process restart after these execution failures."""
    with pytest.raises(gpu.CudaExecutionError, match=f"{code}.*cudaGraphLaunch"):
        gpu.check_graph_result(code, "cudaGraphLaunch")


def test_rod_graph_misalignment_invalidates_shared_owner(
    monkeypatch: pytest.MonkeyPatch,
):
    from enjade import CosseratMaterial
    from enjade.api.rod import CudaRod

    q = np.linspace([0, 0, 0.04], [0.2, 0, 0.04], 21)
    rod = CudaRod(CosseratRod(q, material=CosseratMaterial()), 0.002, ground=True)
    graph = rod.graph

    def fail_replay(self: gpu.Graph) -> None:
        gpu.check_graph_result(716, "cudaGraphLaunch")

    with monkeypatch.context() as patch:
        patch.setattr(gpu.Graph, "replay", fail_replay)
        with pytest.raises(gpu.CudaExecutionError, match="716.*cudaGraphLaunch"):
            rod.step()
    simulation = rod.simulation
    if simulation is None:
        raise ValueError("Expected contact simulation")
    assert rod.frames == 0 and simulation.failed
    actions = (
        rod.step,
        graph.replay,
        rod.reset,
        simulation.step,
        simulation.world.positions,
    )
    for action in actions:
        with pytest.raises(RuntimeError, match="716.*cudaGraphLaunch.*replay"):
            action()


@pytest.mark.parametrize("affine", [False, True])
def test_flow_rigid_rebind(affine: bool):
    from contracts.scenes import fluid_scene, slider

    scene = fluid_scene(None)
    scene.obstacles = (slider()[0][1],)
    water = scene.fluids["water"]
    water.velocities = np.tile([0.0, 0.0, -3.0], (len(np.asarray(water.positions)), 1))

    def options(affine: bool):
        return (
            SolverSettings.mesh_hybrid() if affine else SolverSettings(linesearch=False)
        )

    sim, control = [
        Simulation(scene, cfg=SimulationCfg(dt=0.002, solver=options(a)))
        for a in (not affine, affine)
    ]
    sim.graph = None
    sim.solver_options = options(affine)
    sim.enable_graph()
    for case in (sim, control):
        for _ in range(8):
            case.step()
    np.testing.assert_allclose(
        np.asarray(sim.positions("water"), dtype=np.float32),
        np.asarray(control.positions("water"), dtype=np.float32),
        atol=2e-6,
    )
    np.testing.assert_allclose(
        sim.world.body_pose.numpy(expected=np.float32),
        control.world.body_pose.numpy(expected=np.float32),
        atol=2e-6,
    )


def test_old_rod_cannot_change_reset_load():
    from contracts.scenes import pinned_strand_cfg

    from enjade import SceneCfg

    sim = Simulation(SceneCfg(rods={"rod": pinned_strand_cfg()}))
    old = sim.rod
    if old is None:
        raise ValueError("Expected rod")
    sim.world.model.contact.capacity = sim.world.cap + 1024
    sim.reset()
    with pytest.raises(RuntimeError, match="bindings changed"):
        old.set_load(gravity=(0, 0, 0))
    sim.reset()
    sim.step()
    assert sim.positions("rod")[0, -1, 2] < 0.1999
