"""Runtime contact data and scheduling for native AOT kernels."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from operator import attrgetter
from typing import TYPE_CHECKING
from weakref import proxy

import cuda.bindings.driver as cuda
from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.contact.data import ContactHistoryData, ContactSites, SearchData
from enjade.model.mesh import arange, gather

if TYPE_CHECKING:
    from enjade.solver.runtime import World
    from enjade.solver.data import IntegrationData, AssemblyData
    from enjade.assembly.data import PlaneStateData
    from enjade.model.rigid_data import RigidBodyStateData


def tensor_views(*tensors):
    """Bind row-major contact buffers along their innermost dimension."""
    return tuple(t.as_cute() for t in tensors)


@lru_cache(maxsize=256)
def _field_layout(fields, disabled, settings_field):
    """Cache immutable AOT argument paths across worlds, never owners or tensor addresses."""
    paths = []
    for key in fields:
        if key.startswith("arg_"):
            field = key[4:]
            for group in ("assembly_data", "plane_data", "search_data", "search_pages",
                          "history", "body", "integration", "iteration", "candidates", "pages", "data"):
                if field.startswith(group + "_"):
                    field = group + "." + field[len(group) + 1:]
                    break
            paths.append(field)
    if settings_field is not None:
        paths[paths.index("integration.settings")] = settings_field
    omitted = tuple(i for i, path in enumerate(paths) if path in disabled)
    buffers = attrgetter(*(path for path in paths if path not in disabled))
    return buffers, omitted


def _bind_fields(owner, module, kernels, name, options, scalars, refresh=True, *, disabled=(), settings_field=None):
    """Resolve the AOT tensor order once, retaining live buffer lookups for graph rebinding."""
    kernel = getattr(kernels, name)
    if options:
        kernel = kernel(*options)
    buffers, omitted = _field_layout(getattr(module, name).arguments._fields, frozenset(disabled), settings_field)

    def arguments():
        tensors = tensor_views(*buffers(owner))
        for i in omitted:
            tensors = (*tensors[:i], None, *tensors[i:])
        return (*tensors, *scalars)

    if refresh:
        return gpu.BoundLaunch.from_arguments(kernel, arguments)
    return gpu.BoundLaunch(kernel, *arguments())


class ContactRecoveryAlgo:
    def __init__(self, contact, assembly, body, fb_kernels=None):
        self.body, self.assembly, self.inputs = body, assembly, contact.inputs
        state, history, plane = contact.integration, contact.history, contact.plane_data
        dofs = assembly.body_dofs if assembly.bodies else 0
        analytic = bool(dofs and contact.search_pages.world.model.analytic_collision)
        native = programs().contact.recovery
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
                    history.data.as_cute(2), contact.inputs.as_cute(2), contact.predictor.as_cute(2), contact.area_weight.as_cute(1),
                    *body_args(), recovery_jobs)

        def plane_args():
            assert plane.compliance is not None and plane.tangent_compliance is not None
            assert not analytic or body.prior is not None
            return (state.integers.as_cute(1), state.trial.as_cute(2), assembly.displacement.as_cute(2),
                    state.scalars.as_cute(1), plane.table.as_cute(2), plane.active.as_cute(2),
                    plane.state.as_cute(3), plane.depth.as_cute(2), plane.compliance.as_cute(2),
                    plane.tangent_compliance.as_cute(3), plane.recovered.as_cute(3),
                    contact.plane_vertices.as_cute(0), *body_args(),
                    body.prior.as_cute(2) if analytic and body.prior is not None else None)

        calls = []
        if contact.mesh_contacts:
            world = contact.search_pages.world
            limit = world.response_grid or max(8, 128 // state.status.shape[0])
            recovery_jobs = min((history.rows.shape[1] + 127) // 128, limit)
            calls.append(gpu.BoundLaunch.from_arguments(native.mesh(dofs, analytic), mesh_args))
        self.mesh_calls = tuple(calls)
        if contact.plane_count:
            planes = native.planes(dofs, analytic) if fb_kernels is None else fb_kernels.planes
            calls.append(gpu.BoundLaunch.from_arguments(planes, plane_args))
        self.calls = tuple(calls)
        self.plane_calls = self.calls[len(self.mesh_calls):]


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
    geometry_calls: list[tuple[Callable[..., object], ...]]
    publication_calls: list[tuple[Callable[..., object], ...]]
    area_call: Callable[..., object]
    compliance: gpu.Tensor
    tangent_compliance: gpu.Tensor
    response_calls: list[tuple[Callable[..., object], ...]]
    plane_calls: tuple[Callable[..., object], ...]

    def __init__(
        self, worlds, integration, plane_data, *, pdas=False, cache_slack=0.001
    ):
        self.integration = integration
        from enjade.contact.data import SearchData

        self.search_pages = SearchData()
        data = self.search_pages
        w = worlds[0]
        # world_group owns the worlds. The search schedule on the world
        # also retains SearchData, so its back-reference must be non-owning.
        data.world = proxy(w)
        self.world_group = worlds
        data.worlds = len(worlds)
        data.rest = w.rest.view(1, w.n, 3)
        data.trees = w.trees
        data.bounds = []
        data.slack, data.capacity = float(cache_slack), w.candidate_capacity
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
                    w.cap,
                    32 if w.model.analytic_collision else 16,
                    vertices=w.n,
                    outputs=24 if w.model.analytic_collision else 12,
                )
                world.contact_history.initialize()
            histories.append(world.contact_history)
        self.history = ContactHistoryData.stack(histories)
        for index, world in enumerate(worlds):
            world.contact_history = self.history.world(index)
        # SoA: three force components, four feature IDs, one validity plane.
        self.predictor = gpu.empty((len(worlds), 8, w.cap) if pdas and self.mesh_contacts else (1, 1, 1))
        self.predictor_flags = self.predictor[:, 7, :] if self.predictor.shape[1] == 8 else None
        self.plane_flags = plane_data.state[:, :, 11, 0] if pdas and self.plane_count else None
        self.inputs = w.scratch("contact_inputs", (data.worlds, w.cap, 20), sparse=w.cap >= 1 << 18)
        self.compliance = gpu.zeros((self.search_pages.worlds, w.cap), device="cuda")
        self.tangent_compliance = gpu.zeros((self.search_pages.worlds, w.cap, 2), device="cuda")

    def bind(self, retire, fb_kernels=None, *, rigid_schedule):
        w, worlds = self.search_pages.world, self.search_pages.worlds
        from enjade.contact import contact_area, mpm_response

        analytic = w.model.analytic_collision
        geometry = w.model.contact_geometry
        sites = ContactSites.shared(self.world_group)
        self.plane_vertices = sites.vertices if sites is not None else gpu.empty((0,), dtype=gpu.int32)
        assembly = self.assembly_data
        dofs = assembly.body_dofs if w.model.bodies else 0
        disabled = set()
        if not analytic:
            disabled.add("body.prior")
        if dofs != 12:
            disabled.update(("body.basis", "body.points"))
        if not dofs:
            disabled.add("body.trial")

        def bind(name, *scalars, options=(analytic,), module=contact_area):
            kernels = getattr(programs().contact, module.__name__.split(".")[-1])
            return _bind_fields(proxy(self), module, kernels, name, options, scalars, disabled=disabled)

        # Only these two geometry stages use the physical gap. Admission,
        # search and DAT keep the original settings tensor.
        if fb_kernels is None:
            publish = bind
        else:
            self.fb_kernels = fb_kernels
            self.force_settings = w._surface_settings().view(1, -1)

            def publish(name, *scalars):
                return _bind_fields(proxy(self), contact_area, fb_kernels, name, (), scalars,
                                    disabled=disabled, settings_field="force_settings")

        grid = w.contact_grid
        self.area_enabled = bool(w.header[Field.contact_area_enabled])
        if self.area_enabled:
            if worlds == 1 and hasattr(w, "contact_slot_area_weight"):
                self.area_weight = w.contact_slot_area_weight.view(1, w.cap)
            else:
                self.area_weight = gpu.ones((worlds, w.cap))
                for index, world in enumerate(self.world_group):
                    world.contact_slot_area_weight = self.area_weight[index]
            self.area_jobs = max(1, min((w.cap + 127) // 128, (w.n + 127) // 128))
            self.area_call = bind("contact_area", self.area_jobs, options=())
        else:
            self.area_weight = gpu.ones((1, 1))
        self.trial_pose = self.body.trial if w.model.bodies else self.body.anchor
        # Cached rigid and mesh worlds share the device budget. Grid-stride
        # loops still cover every row, including queues larger than the grid.
        limit = w.response_grid or max(1, 128 // worlds)
        history_jobs = max(1, min((w.cap + 127) // 128, limit))
        vertex_jobs = (w.n + 127) // 128
        if grid:
            # Four vertex contributions per contact. Clearing touches vertices.
            publish_jobs = birth_jobs = min((grid + 3) // 4, history_jobs)
            clear_jobs = min(grid, vertex_jobs)
        else:
            publish_jobs = history_jobs
            clear_jobs = birth_jobs = max(vertex_jobs, history_jobs)
        if self.mesh_contacts:
            clear = bind("clear_reset", clear_jobs, options=())
        self.finish = bind("finish", birth_jobs)
        if self.plane_data.compliance is None or self.plane_data.tangent_compliance is None:
            raise ValueError("Plane response requires compliance buffers")
        if assembly.is_mpm:
            mpm_grid = assembly.mpm_grid
            self.mpm_mapped, self.mpm_weights = mpm_grid.mapped, assembly.mpm_weights
            self.mpm_grid_ids, self.mpm_layout = mpm_grid.grid_ids, mpm_grid.layout
        response = mpm_response if assembly.is_mpm else contact_area
        calls = ()
        if self.plane_count:
            calls += (bind("evaluate_planes", options=(dofs, analytic), module=response),)
        self.plane_calls = calls
        if self.mesh_contacts:
            def mesh(jobs):
                return bind("evaluate_mesh", jobs, options=(dofs, analytic), module=response)
            calls += (gpu.by_contact_count(self.integration.status, mesh, limit, grid=grid),)
        # Keep per-phase lookup for callers that replace the first response.
        self.response_calls = [calls, calls]
        if not self.mesh_contacts:
            self.geometry_calls = [(), ()]
            self.publication_calls = [(), ()]
            return

        if rigid_schedule.flat_pairs and fb_kernels is None:
            self.geometry_calls = [
                (bind("round_history", first, options=(analytic, geometry[2])), bind("response_geometry", limit, first, options=geometry))
                for first in (0, 1)
            ]
            self.publication_calls = [(bind("round_publish", first),) for first in (0, 1)]
            return
        self.geometry_calls = [
            (clear, gpu.by_contact_count(self.history.control, lambda jobs, first=first: bind("persistent_geometry", jobs, first, options=geometry), history_jobs, grid=grid),
             bind("response_geometry", limit, first, options=geometry))
            for first in (0, 1)
        ]
        self.publication_calls = [
            (publish("response_publish_fused", publish_jobs, first), retire,
             publish("response_birth", birth_jobs, first))
            for first in (0, 1)
        ]


class TreeBuildAlgo:
    """Build the tree and expose its bottom-up refit levels."""

    def __init__(self, rest, primitives, *, kind=0, rows=None):
        from enjade.common.prepare import order

        primitives = primitives.contiguous()
        leaves = len(primitives)
        if not leaves:
            self.Tree = gpu.tensor([[-1, -1, 1, -1]], dtype=gpu.int32)
            self.levels = [gpu.empty(0, dtype=gpu.int32)]
            return
        height = (leaves - 1).bit_length()
        nodes = 2 * leaves - 1
        self.Tree = (gpu.empty((nodes, 4), dtype=gpu.int32) if rows is None else
                     rows(f"bvh_nodes_{kind}", (nodes, 4), gpu.int32))
        queue = gpu.full(((1 << height + 1) - 1, 3), -1, dtype=gpu.int32)
        centers = gpu.empty((leaves, 3))
        kernels = programs().contact.preparation
        stream = cuda.CUstream(gpu.current_stream().cuda_stream)
        kernels.centers(*tensor_views(rest, primitives, centers), stream)
        current = arange(leaves)
        keys = gpu.empty((leaves, 2), dtype=gpu.uint32)
        # Keep the binary preorder for splitting and escape indices. Only
        # the leaves and every third internal depth participate in BVH8 refit.
        shapes = [(-1, leaves)] + [
            (d, leaves - (1 << d) if d == height - 1 else 1 << d)
            for d in reversed(range(0, height, 3))
        ]
        size = sum(count for _, count in shapes)
        level_map = (gpu.empty(size, dtype=gpu.int32) if rows is None else
                     rows(f"bvh_levels_{kind}", (size,), gpu.int32))
        self.levels, offsets, cursor = ([], {}, 0)
        for level, count in shapes:
            self.levels.append(level_map[cursor : cursor + count])
            offsets[level] = cursor
            cursor += count
        for level in range(height + 1):
            local = leaves <= 128 * (1 << level)
            kernels.bvh_level(
                *tensor_views(primitives, centers, current, queue, self.Tree, level_map, keys),
                level, int(local), offsets.get(level, -1), height - 1, stream,
            )
            if not local:
                current = gather(current, order(keys))


class QueryPlanAlgo:
    def __init__(self, data, index, *, integration):
        from enjade.common.prepare import order

        world = data.world
        kind, nodes, lengths = world.tree_specs[index]
        count = world.n if kind == 0 else len(world.model.collision_surfaces()[1])
        self.result = gpu.empty((data.worlds, count + (8 if kind == 0 else 2), 2), dtype=gpu.int32)
        trees = data.trees[index][0].view(data.worlds, nodes, 4)
        leaves = data.trees[index][1][0].view(data.worlds, lengths[0])
        kernels = programs().contact.preparation
        stream = cuda.CUstream(gpu.current_stream().cuda_stream)
        indices = gpu.empty(count, dtype=gpu.int32)
        for w in range(data.worlds):
            integers = integration.integers[w]
            if kind == 0 and count:
                rest = data.rest.view(data.worlds, world.n, 3)[w]
                rank = gpu.full(world.n, lengths[0], dtype=gpu.int32)
                extent = gpu.empty(4, dtype="float32")
                keys = gpu.empty((count, 4), dtype=gpu.uint32)
                kernels.leaf_ranks(*tensor_views(integers, trees[w], leaves[w], rank), stream)
                kernels.query_extent(*tensor_views(integers, rest, extent), stream)
                kernels.query_keys(*tensor_views(integers, rest, rank, extent, keys, leaves[w], indices), stream)
                indices = order(keys)
            kernels.query_plan(kind)(*tensor_views(integers, trees[w], leaves[w], indices, self.result[w]), stream)
