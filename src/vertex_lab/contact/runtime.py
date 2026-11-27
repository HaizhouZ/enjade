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
    integration: IntegrationData[gpu.Tensor]
    assembly: AssemblyData[gpu.Tensor]
    inputs: gpu.Tensor
    history: ContactHistoryData[gpu.Tensor]
    plane: PlaneStateData[gpu.Tensor]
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
        state, history, plane, body = self.integration, self.history, self.plane, self.body
        inputs, area_weight = self.inputs, self.area_weight
        if dofs not in (0, 6, 12):
            raise ValueError("Unsupported rigid degrees of freedom")

        def body_args():
            if not dofs:
                return None, None, None, None
            assert body.points is not None
            return (body.mode.as_cute(0), body.trial.as_cute(2), body.points.as_cute(2),
                    body.basis.as_cute(3) if dofs == 12 else None)

        def mesh_args():
            return (state.integers.as_cute(1), state.trial.as_cute(2), assembly.displacement.as_cute(2),
                    state.status.as_cute(1), history.rows.as_cute(1), history.state.as_cute(2),
                    history.data.as_cute(2), inputs.as_cute(2), area_weight.as_cute(1), *body_args())

        def plane_args():
            assert plane.compliance is not None and plane.tangent_compliance is not None
            assert not analytic or body.prior is not None
            return (state.integers.as_cute(1), state.trial.as_cute(2), assembly.displacement.as_cute(2),
                    state.scalars.as_cute(1), plane.table.as_cute(2), plane.active.as_cute(2),
                    plane.state.as_cute(3), plane.depth.as_cute(2), plane.compliance.as_cute(2),
                    plane.tangent_compliance.as_cute(3), plane.recovered.as_cute(3), *body_args(),
                    body.prior.as_cute(2) if analytic and body.prior is not None else None)

        calls = []
        if contact.mesh_contacts:
            calls.append(gpu.BoundLaunch.from_arguments(native.mesh(dofs, analytic), mesh_args))
        if contact.plane_count:
            calls.append(gpu.BoundLaunch.from_arguments(native.planes(dofs, analytic), plane_args))
        self.calls = tuple(calls)


class ContactAlgo:
    integration: IntegrationData[gpu.Tensor]
    search_pages: SearchData[gpu.Tensor]
    body: RigidBodyStateData
    assembly_data: AssemblyData[gpu.Tensor]
    history: ContactHistoryData[gpu.Tensor]
    plane_data: PlaneStateData[gpu.Tensor]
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
        histories: list[ContactHistoryData[gpu.Tensor]] = []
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
            histories.append(world.contact_history)
        self.history = ContactHistoryData.stack(histories)
        for index, world in enumerate(worlds):
            world.contact_history = self.history.world(index)
        self.inputs = gpu.empty((self.search_pages.worlds, w.cap, 20), device="cuda")
        self.compliance = gpu.zeros((self.search_pages.worlds, w.cap), device="cuda")
        self.tangent_compliance = gpu.zeros((self.search_pages.worlds, w.cap, 2), device="cuda")

    def bind(self, retire):
        w, worlds = self.search_pages.world, self.search_pages.worlds
        history, integration, body = self.history, self.integration, self.body
        assembly_data, search_pages, plane_data = self.assembly_data, self.search_pages, self.plane_data
        cursor, degrees, inputs = self.cursor, self.degrees, self.inputs
        compliance, tangent_compliance = self.compliance, self.tangent_compliance
        self.area_enabled = bool(w.header[Field.contact_area_enabled])
        self.area_weight = gpu.ones((1, 1))
        if self.area_enabled:
            self.area_weight = gpu.ones((worlds, w.cap), device="cuda")
            area_weight = self.area_weight
            for index, world in enumerate(self.world_group):
                world.contact_slot_area_weight = self.area_weight[index]
            self.area_jobs = max(1, min((w.cap + 127) // 128, (w.n + 127) // 128))
            self.area_call = gpu.BoundLaunch.from_arguments(programs().contact.contact_area.contact_area, lambda area_jobs=self.area_jobs: (area_weight.as_cute(1),
                assembly_data.contact_ends.as_cute(1),
                assembly_data.contact_sources.as_cute(1),
                history.ids.as_cute(2),
                history.numeric_slots.as_cute(1),
                history.rows.as_cute(1),
                history.state.as_cute(2),
                history.weights.as_cute(2),
                inputs.as_cute(2),
                integration.anchor.as_cute(2),
                integration.integers.as_cute(1),
                integration.scalars.as_cute(1),
                integration.status.as_cute(1),
                integration.trial.as_cute(2),
                area_jobs))
        analytic = w.model.analytic_collision
        self.trial_pose = self.body.trial if w.model.bodies else self.body.anchor
        area_weight, trial_pose = self.area_weight, self.trial_pose
        self.birth_jobs = max(
            (w.n + 127) // 128, min((w.cap + 127) // 128, max(1, 128 // worlds))
        )
        self.jobs = max(1, self.birth_jobs)
        self.jobs_limit = max(1, 128 // worlds)
        self.history_jobs = max(1, min((w.cap + 127) // 128, 128 // worlds))
        self.publish_jobs = min((w.cap + 127) // 128, max(1, 128 // worlds))
        clear = gpu.BoundLaunch.from_arguments(programs().contact.contact_area.clear_reset, lambda jobs=self.jobs: (cursor.as_cute(1),
            degrees.as_cute(1),
            history.control.as_cute(1),
            history.numeric_counts.as_cute(1),
            history.numeric_slots.as_cute(1),
            history.rows.as_cute(1),
            integration.integers.as_cute(1),
            integration.status.as_cute(1),
            integration.trial.as_cute(2), jobs))
        self.finish = gpu.BoundLaunch.from_arguments(programs().contact.contact_area.finish(analytic), lambda jobs=self.jobs: (history.control.as_cute(1),
            history.data.as_cute(2),
            history.ids.as_cute(2),
            history.previous.as_cute(1),
            history.rows.as_cute(1),
            history.state.as_cute(2),
            history.weights.as_cute(2),
            inputs.as_cute(2),
            integration.integers.as_cute(1),
            integration.settings.as_cute(1),
            integration.status.as_cute(1),
            integration.trial.as_cute(2),
            trial_pose.as_cute(2), jobs))
        responses: list[Callable[[], object]] = []
        plane_compliance = plane_data.compliance
        plane_tangent = plane_data.tangent_compliance
        if plane_compliance is None or plane_tangent is None:
            raise ValueError("Plane response requires compliance buffers")
        dofs = assembly_data.body_dofs if w.model.bodies else 0
        native = programs().contact.mpm_response if assembly_data.is_mpm else programs().contact.contact_area
        def mpm_args():
            if not assembly_data.is_mpm:
                return ()
            grid = assembly_data.mpm_grid
            return (grid.mapped.as_cute(1), assembly_data.mpm_weights.as_cute(1), grid.grid_ids.as_cute(0), grid.layout.as_cute(0))
        if self.plane_count:
            responses.append(gpu.BoundLaunch.from_arguments(native.evaluate_planes(dofs, analytic), lambda: (
                *mpm_args(),
                assembly_data.bulk_diagonal.as_cute(1),
                assembly_data.diagnostic.as_cute(1),
                body.basis.as_cute(3) if dofs == 12 else None,
                body.points.as_cute(2) if dofs == 12 else None,
                body.trial.as_cute(2) if dofs != 0 else None,
                integration.integers.as_cute(1),
                integration.trial.as_cute(2),
                plane_data.active.as_cute(2),
                plane_compliance.as_cute(2),
                plane_data.state.as_cute(3),
                plane_data.table.as_cute(2),
                plane_tangent.as_cute(3),
            )))
        if self.mesh_contacts:
            responses.append(gpu.BoundLaunch.from_arguments(native.evaluate_mesh(dofs, analytic), lambda: (
                area_weight.as_cute(1),
                *mpm_args(),
                assembly_data.bulk_diagonal.as_cute(1),
                assembly_data.diagnostic.as_cute(1),
                body.basis.as_cute(3) if dofs == 12 else None,
                body.points.as_cute(2) if dofs == 12 else None,
                body.trial.as_cute(2) if dofs != 0 else None,
                compliance.as_cute(1),
                history.data.as_cute(2),
                history.ids.as_cute(2),
                history.numeric_slots.as_cute(1),
                history.rows.as_cute(1),
                history.state.as_cute(2),
                history.weights.as_cute(2),
                inputs.as_cute(2),
                integration.integers.as_cute(1),
                integration.status.as_cute(1),
                integration.trial.as_cute(2),
                tangent_compliance.as_cute(2),
            )))
        response_calls = tuple(responses)
        self.response_calls = [response_calls, response_calls]
        self.refresh_calls = []
        for self.first in (0, 1):
            produce = gpu.BoundLaunch.from_arguments(programs().contact.contact_area.response_geometry(analytic), lambda jobs_limit=self.jobs_limit, first=self.first: (body.anchor.as_cute(2),
                history.data.as_cute(2),
                history.keys.as_cute(2),
                history.response_geometry.as_cute(2),
                history.response_heads.as_cute(1),
                integration.integers.as_cute(1),
                integration.positions.as_cute(2),
                integration.scalars.as_cute(1),
                integration.settings.as_cute(1),
                integration.status.as_cute(1),
                search_pages.Queue.as_cute(2),
                search_pages.Sizes.as_cute(1), jobs_limit, first))
            persistent = gpu.BoundLaunch.from_arguments(programs().contact.contact_area.persistent_geometry(analytic), lambda history_jobs=self.history_jobs, first=self.first: (body.anchor.as_cute(2),
                history.control.as_cute(1),
                history.data.as_cute(2),
                history.ids.as_cute(2),
                history.keys.as_cute(2),
                history.previous.as_cute(1),
                history.response_geometry.as_cute(2),
                history.response_heads.as_cute(1),
                history.state.as_cute(2),
                history.weights.as_cute(2),
                integration.integers.as_cute(1),
                integration.positions.as_cute(2),
                integration.scalars.as_cute(1),
                integration.settings.as_cute(1),
                integration.status.as_cute(1), history_jobs, first))
            birth = gpu.BoundLaunch.from_arguments(programs().contact.contact_area.response_birth(analytic), lambda birth_jobs=self.birth_jobs, first=self.first: (body.prior.as_cute(2) if analytic else None,
                degrees.as_cute(1),
                history.births.as_cute(1),
                history.control.as_cute(1),
                history.data.as_cute(2),
                history.free.as_cute(1),
                history.free_count.as_cute(0),
                history.ids.as_cute(2),
                history.keys.as_cute(2),
                history.numeric_slots.as_cute(1),
                history.response_geometry.as_cute(2),
                history.response_heads.as_cute(1),
                history.rows.as_cute(1),
                history.seen.as_cute(1),
                history.state.as_cute(2),
                history.weights.as_cute(2),
                inputs.as_cute(2),
                integration.integers.as_cute(1),
                integration.scalars.as_cute(1),
                integration.settings.as_cute(1),
                integration.status.as_cute(1),
                integration.trial.as_cute(2),
                trial_pose.as_cute(2), birth_jobs, first))
            publish = gpu.BoundLaunch.from_arguments(programs().contact.contact_area.response_publish_fused(analytic), lambda publish_jobs=self.publish_jobs, first=self.first: (body.prior.as_cute(2) if analytic else None,
                degrees.as_cute(1),
                history.births.as_cute(1),
                history.control.as_cute(1),
                history.data.as_cute(2),
                history.ids.as_cute(2),
                history.keys.as_cute(2),
                history.numeric_slots.as_cute(1),
                history.response_geometry.as_cute(2),
                history.response_heads.as_cute(1),
                history.rows.as_cute(1),
                history.seen.as_cute(1),
                history.state.as_cute(2),
                history.weights.as_cute(2),
                inputs.as_cute(2),
                integration.integers.as_cute(1),
                integration.scalars.as_cute(1),
                integration.settings.as_cute(1),
                integration.status.as_cute(1),
                integration.trial.as_cute(2),
                trial_pose.as_cute(2), publish_jobs, first))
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
