"""CuTe Cosserat stepping and section-based Hybrid DAT contact."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from typing_extensions import disjoint_base

from enjade.api import _compile
from enjade.api.model import Model, ModelData, array
from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import fem_kernels
from enjade.core.layout.cosserat import ring_coordinates
from enjade.core.layout.mesh import MeshGeometryAlgo, tensor
from enjade.core.lifecycle import CaptureKey, StepGraph, ordered
from enjade.execution.settings import (
    SimulationCfg,
    SolverSettings,
    iteration_count,
    requires_section_lp,
)

if TYPE_CHECKING:
    from enjade.api.model import ContactSettings
    from enjade.core.layout.body_model import BodyModel
    from enjade.core.layout.cosserat import CosseratRod
    from enjade.core.layout.joints import JointModel
    from enjade.domains.mpm.particles import MPMAlgo

if TYPE_CHECKING:
    from enjade.api.simulation import Simulation


from enjade.domains.fem.rod import RodState


def compile_rod(
    self: RodState,
    mesh: Model | None,
    mpm: MPMAlgo | None,
    obstacles: Sequence[BodyModel],
    joints: Sequence[JointModel],
    ground: bool,
    plane_rows: ArrayLike | gpu.Tensor,
    contact: ContactSettings | None,
):
    n, k = self.n, self.k
    offsets = np.cumsum([0] + self.sizes)
    limits = gpu.tensor(
        np.column_stack(
            (offsets[:-1], offsets[1:], [r.material.radius for r in self.rods])
        )
    )
    basis = gpu.tensor(ring_coordinates(k, 1.0))
    self.ring = gpu.empty((n, k, 3), dtype="float64")
    faces = gpu.empty((2 * n * k - 4 * len(self.sizes), 3), dtype=gpu.int32)
    mass, thickness = gpu.empty(n * k), gpu.empty(n * k)
    flags = gpu.empty(n * k, dtype=gpu.int32)
    fem_kernels().rod.kernel.tube(
        limits.cute_flat,
        self.props.cute_flat,
        basis.cute_flat,
        self.ring.cute_flat,
        faces.cute_flat,
        mass.cute_flat,
        flags.cute_flat,
        thickness.cute_flat,
        k,
        self.budget.workers(n * k),
        gpu.current_stream().native_handle,
    )

    q = tensor(self.surface(), gpu.float32)
    data: ModelData[np.ndarray | gpu.Tensor] = ModelData(
        particle_mass=mass,
        collision_thickness=thickness,
        particle_flags=flags,
        tri_indices=faces,
        tri_materials=gpu.zeros((len(faces), 5)),
        tet_indices=gpu.empty((0, 4), dtype=gpu.int32),
        tet_materials=gpu.empty((0, 3)),
    )
    MeshGeometryAlgo(data).prepare(q)
    data.edge_bending_properties = gpu.zeros((len(data.edge_indices), 2))
    planes = array(
        [[0.0, 0.0, 1.0, 0.0]] if ground else plane_rows,
        4,
    )
    model = _compile.from_data(
        q, data, planes, mesh.contact if mesh is not None else contact
    )
    if mesh is not None:
        if (
            mesh.bodies
            or mesh.mpm
            or mesh.length_unit != "m"
            or mesh.data.surface_tri_indices is not None
        ):
            raise ValueError(
                "Supply an SI deformable mesh and pass rigid obstacles separately"
            )
        from enjade.core.layout.mesh import concatenate

        data = _compile.concatenate_data([model.data, mesh.data], [0, n * k])
        model = _compile.from_data(
            concatenate([model.rest, mesh.rest]),
            data,
            planes=model.planes if ground else mesh.planes,
            contact=mesh.contact,
        )
        model.object_ranges = mesh.object_ranges.copy()
        model.plasticity = mesh.plasticity
        model.initial_plastic_strain = mesh.initial_plastic_strain
    if not obstacles and mpm is None:
        model.validate()
    if obstacles:
        model = _compile.attach_bodies(model, obstacles, joints=joints)
    if mpm is not None:
        _compile.attach_mpm(model, mpm)
        self.offset = model.material_slice("mpm").stop
    assert self.ring is not None
    model.rod_sections = (n, k, self.ring, self.offset)
    model.strand_count = len(self.rods)
    return model


@disjoint_base
class CudaRod:
    """GPU-resident strand or bundle. Use download() to refresh host rods.

    With contact=True the rod mesh is a prefix of a native Hybrid DAT world.
    A supplied deformable mesh follows that prefix. Forces are world-space
    nodal forces and torques in SI.
    """

    def __init__(
        self,
        rod: CosseratRod | list[CosseratRod] | tuple[CosseratRod, ...],
        dt: float,
        *,
        iterations: int | None = None,
        mixed_precision: bool = False,
        contact: bool = False,
        ground: bool = False,
        sides: int = 8,
        mesh: Model | None = None,
        mpm: MPMAlgo | None = None,
        mesh_gravity: ArrayLike | None = None,
        obstacles: Sequence[BodyModel] = (),
        joints: Sequence[JointModel] = (),
        sweeps: int | None = None,
        inner: int | None = None,
        _planes: ArrayLike | gpu.Tensor = (),
        _contact: ContactSettings | None = None,
    ):
        state = RodState(
            rod,
            dt,
            _builder=compile_rod,
            iterations=iterations,
            mixed_precision=mixed_precision,
            contact=contact,
            ground=ground,
            sides=sides,
            mesh=mesh,
            mpm=mpm,
            mesh_gravity=mesh_gravity,
            obstacles=obstacles,
            joints=joints,
            sweeps=sweeps,
            inner=inner,
            _planes=_planes,
            _contact=_contact,
        )
        self.simulation: Simulation | None = None
        if not state.k:
            self._standalone = state
            state.bind()
        else:
            assert isinstance(state.model, Model)
            from enjade.api.domain_bindings import bind_rod
            from enjade.api.simulation import Simulation

            inner = 5 if inner is None else iteration_count("inner", inner)
            solver = (
                SolverSettings.mesh_hybrid(inner=inner)
                if requires_section_lp(state.model)
                else SolverSettings(hybrid_dat_coordinates="unit", inner=inner)
            )
            cfg = SimulationCfg(
                dt=dt,
                gravity=state.mesh_gravity,
                sweeps=5 if state.sweeps is None else state.sweeps,
                solver=solver,
            )
            sim = Simulation(state.model, cfg=cfg)
            bind_rod(sim, 0, state)
            sim.graph = sim.capture_step(sections=True)
            self.simulation = sim

    @property
    def state(self) -> RodState:
        state = (
            self._standalone if self.simulation is None else self.simulation.world.rod
        )
        assert state is not None
        return state

    @property
    def world(self):
        return self.simulation.world if self.simulation is not None else None

    @property
    def graph(self):
        if self.simulation is None:
            return self.state.graph
        graph = self.simulation.graph
        if not isinstance(graph, StepGraph) or not graph.sections:
            raise RuntimeError("Contact graph is unavailable to CudaRod")
        return graph

    @property
    def stream_order(self):
        return self.state.stream_order

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "state"), name)

    def check_bindings(self, *, resetting: bool = False):
        sim = self.simulation
        if sim is not None:
            graph = self.graph
            assert isinstance(graph, StepGraph)
            key = graph.key
            if not (key == CaptureKey.record(sim) if resetting else key.current(sim)):
                raise RuntimeError(
                    "Rod bindings changed. Reset or recapture the contact simulation."
                )
        self.state.check_bindings()

    @property
    def frames(self) -> int:
        return self.state.frames

    def _set_frame(self, frame: int):
        if self.simulation is None:
            self.state.frames = frame
        else:
            self.simulation.publish_frame(frame)

    def step(self):
        self.graph.replay()
        self._set_frame(self.state.frames + 1)

    @ordered
    def reset(self):
        if self.simulation is not None:
            if self.simulation.device_run is not None:
                raise RuntimeError("Device graph owns the rod contact simulation")
            self.simulation.reset()
            return
        state = self.state
        state.command_buffer.zero_()
        state.load.copy_(state.gravity_load)
        state.nodes.copy_(state.initial)
        state.rest.copy_(state.original)
        state.status.zero_()
        self._set_frame(0)

    @ordered
    def check(self):
        self.check_bindings()
        error = self.state.status_value()
        if error and self.simulation is not None:
            self.simulation.raise_status(np.int32(int(error)))

    @ordered
    def download(self):
        self.check()
        return self.state.download_state()
