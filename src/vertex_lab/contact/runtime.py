"""Runtime contact data and scheduling, independent of TileLang compilation."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.contact.data import ContactHistoryData, SearchData
from vertex_lab.model.mesh import arange

if TYPE_CHECKING:
    from vertex_lab.solver.runtime import World
    from vertex_lab.solver.data import IntegrationData, AssemblyData
    from vertex_lab.assembly.data import PlaneStateData
    from vertex_lab.model.rigid_data import RigidBodyStateData


class ContactRecoveryAlgo:
    integration: IntegrationData
    assembly: AssemblyData
    inputs: gpu.Tensor
    history: ContactHistoryData
    plane: PlaneStateData
    body: RigidBodyStateData
    area_weight: gpu.Tensor
    compliance: gpu.Tensor
    tangent_compliance: gpu.Tensor
    calls: tuple[Callable[[], object], ...]

    def __init__(self, contact, assembly, body):
        self.integration = contact.integration
        self.assembly = assembly
        self.inputs = contact.inputs
        self.history = contact.history
        self.plane = contact.plane_data
        self.body = body
        self.area_weight = contact.area_weight
        self.compliance = contact.compliance
        self.tangent_compliance = contact.tangent_compliance
        dofs = assembly.body_dofs if assembly.bodies else 0
        analytic = bool(dofs and contact.search_pages.world.model.analytic_collision)
        native = programs().contact.recovery
        self.calls = (
            *((native.bind_kernel_mesh(self, dofs, analytic),) if contact.mesh_contacts else ()),
            *((native.bind_kernel_planes(self, dofs, analytic),) if contact.plane_count else ()),
        )


class ContactAlgo:
    integration: IntegrationData
    search_pages: SearchData
    body: RigidBodyStateData
    assembly_data: AssemblyData
    history: ContactHistoryData
    plane_data: PlaneStateData
    world_group: list[World]
    mesh_contacts: bool
    area_enabled: bool
    finish: Callable[..., object]
    refresh_calls: list[tuple[Callable[..., object], ...]]
    area_call: Callable[..., object]
    compliance: gpu.Tensor
    tangent_compliance: gpu.Tensor
    response_calls: list[tuple[Callable[..., object], ...]]

    def __init__(
        self, worlds, integration, plane_data, *, cache_slack=0.001, cache_capacity=0
    ):
        self.integration = integration
        from vertex_lab.contact.data import SearchData

        self.search_pages = SearchData()
        data = self.search_pages
        w = data.world = worlds[0]
        self.world_group = worlds
        data.worlds = len(worlds)
        data.rest = w.rest.view(1, w.n, 3)
        data.trees = list(w.trees)
        data.slack, data.capacity = float(cache_slack), cache_capacity
        self.mesh_contacts = any(world.has_mesh_contact_pairs() for world in worlds)
        self.plane_data = plane_data
        self.plane_count = plane_data.table.shape[1]
        self.local_n, self.local_capacity = w.n, w.cap
        self.degrees = w.degrees.view(1, w.n + 1)
        self.cursor = w.cursor.view(1, w.n)
        for world in worlds:
            if world.contact_history is None:
                world.contact_history = ContactHistoryData.allocate(
                    None,
                    w.cap,
                    32 if w.model.analytic_collision else 16,
                    vertices=w.n,
                    outputs=24 if w.model.analytic_collision else 12,
                )
                h = world.contact_history
                h.response_heads[: 3 * w.cap].fill_(-1)
                h.response_heads[3 * w.cap : 4 * w.cap].copy_(arange(w.cap))
                h.response_geometry.view(gpu.int32)[:, 8:10].fill_(-1)
                h.free.copy_(arange(w.cap, reverse=True))
                h.free_count.fill_(w.cap)
                h.ids.fill_(-1)
                h.rows.fill_(-1)
                h.order_rank.fill_(-1)
        self.history = ContactHistoryData.stack(
            [world.contact_history for world in worlds]
        )
        for index, world in enumerate(worlds):
            world.contact_history = self.history.world(index)
        self.response = gpu.zeros((self.search_pages.worlds, 5, w.cap), device="cuda")
        self.inputs = gpu.empty((self.search_pages.worlds, w.cap, 20), device="cuda")
        self.compliance = gpu.zeros((self.search_pages.worlds, w.cap), device="cuda")
        self.tangent_compliance = gpu.zeros((self.search_pages.worlds, w.cap, 2), device="cuda")

    def bind(self, retire):
        w, worlds = self.search_pages.world, self.search_pages.worlds
        self.area_enabled = bool(w.header[Field.contact_area_enabled])
        self.area_weight = gpu.ones((1, 1))
        if self.area_enabled:
            self.area_weight = gpu.ones((worlds, w.cap), device="cuda")
            for index, world in enumerate(self.world_group):
                world.contact_slot_area_weight = self.area_weight[index]
            self.area_jobs = max(1, min((w.cap + 127) // 128, (w.n + 127) // 128))
            self.area_call = programs().contact.contact_area.bind_kernel_contact_area(
                self
            )
        analytic = w.model.analytic_collision
        self.response_calls = []
        self.trial_pose = self.body.trial if w.model.bodies else self.body.anchor
        self.birth_jobs = max(
            (w.n + 127) // 128, min((w.cap + 127) // 128, max(1, 128 // worlds))
        )
        self.jobs = max(1, self.birth_jobs)
        self.jobs_limit = max(1, 128 // worlds)
        self.history_jobs = max(1, min((w.cap + 127) // 128, 128 // worlds))
        self.publish_jobs = min((w.cap + 127) // 128, max(1, 128 // worlds))
        kernels = programs().contact
        clear = kernels.contact_area.bind_kernel_clear_reset(self)
        self.finish = kernels.contact_area.bind_kernel_finish(self, analytic)
        produce = kernels.contact_area.bind_kernel_response_geometry(self, analytic)
        birth = kernels.contact_area.bind_kernel_response_birth(self, analytic)
        self.refresh_calls = []
        for self.first in (0, 1):
            persistent = kernels.contact_area.bind_kernel_persistent_geometry(
                self, analytic
            )
            responses = ()
            if self.assembly_data.normal_form:
                dofs = self.assembly_data.body_dofs if w.model.bodies else 0
                native = programs().contact.contact_area
                responses = (
                    *((native.bind_kernel_evaluate_planes(self, dofs, analytic),) if self.plane_count else ()),
                    *((native.bind_kernel_evaluate_mesh(self, dofs, analytic),) if self.mesh_contacts else ()),
                )
            self.response_calls.append(responses)
            publish = kernels.contact_area.bind_kernel_response_publish_fused(
                self, analytic
            )
            self.refresh_calls.append(
                (
                    clear,
                    persistent,
                    produce,
                    publish,
                    retire,
                    birth,
                )
            )
