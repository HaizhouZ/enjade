"""Runtime preparation using precompiled kernels."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu

if TYPE_CHECKING:
    import numpy as np
    from vertex_lab.assembly.plan import CompactMaterialData, MaterialConnectivityData

class OrderAlgo:
    def __init__(self, keys):
        n = keys.shape[0]
        self.packed = keys.ndim == 1
        self.values = keys.view(n, 1) if self.packed and n else keys
        self.result = gpu.empty(n, dtype=gpu.int32)
        passes = max(0, (n - 1).bit_length() - 7)
        self.scratch = gpu.empty_like(self.result) if passes else None
        kernels = programs().common.preparation
        self.call_block = kernels.bind_kernel_order_block(
            self, self.packed, bool(passes % 2)
        )
        if passes:
            self.call_merge_result = kernels.bind_kernel_order_merge(
                self, self.packed, False
            )
            self.call_merge_scratch = kernels.bind_kernel_order_merge(
                self, self.packed, True
            )

    def __call__(self):
        n = len(self.result)
        if n:
            self.call_block()
            scratch = bool(max(0, (n - 1).bit_length() - 7) % 2)
            for bit in range(7, (n - 1).bit_length()):
                merge = self.call_merge_scratch if scratch else self.call_merge_result
                merge(1 << bit)
                scratch = not scratch


class ScanAlgo:
    def __init__(self, values, *, inplace=False):
        if values.ndim not in (1, 2):
            raise ValueError("Scan accepts a vector or a matrix of independent rows")
        n = values.shape[-1]
        rows = 1 if values.ndim == 1 else values.shape[0]
        self.width = n
        self.multirow = values.ndim == 2
        self.values = values.view(-1) if self.multirow else values
        self.result = values if inplace else gpu.empty_like(values)
        self.flat_result = (
            self.values
            if inplace
            else self.result.view(-1)
            if self.multirow
            else self.result
        )
        shape = ((n + 127) // 128,) if rows == 1 else (rows, (n + 127) // 128)
        totals = gpu.empty(shape, dtype=gpu.int32) if n > 128 else None
        self.prefix = ScanAlgo(totals, inplace=True) if totals is not None else None
        self.totals = (
            self.prefix.values if self.prefix is not None else self.flat_result
        )
        kernels = programs().common.preparation
        self.call_local = kernels.bind_kernel_scan_local(self, self.multirow)
        if self.prefix is not None:
            self.call_add = kernels.bind_kernel_scan_add(self, self.multirow)

    def __call__(self) -> None:
        if self.width and self.values.numel():
            self.call_local()
            if self.prefix is not None:
                self.prefix()
                self.call_add()


def order(keys):
    plan = OrderAlgo(keys)
    plan()
    return plan.result


def scan(values, *, inplace=False):
    plan = ScanAlgo(values, inplace=inplace)
    plan()
    return plan.result


def unique(keys, metadata, offset, *, permutation=None, require_pairs=False):
    n = keys.shape[0]
    if not n:
        empty = keys.view("int32").view(0)
        return empty, empty
    representatives = gpu.empty(n, dtype=gpu.int32)
    inverse = gpu.empty_like(representatives)
    if permutation is None:
        permutation = order(keys)
    flags = gpu.empty_like(inverse)
    kernels = programs().common.preparation
    kernels.unique_flags(keys, permutation, flags)
    prefix = scan(flags)
    kernels.unique_publish(
        keys,
        permutation,
        prefix,
        representatives,
        inverse,
        metadata,
        offset,
        int(require_pairs),
    )
    return representatives, inverse


class InitializationAlgo:
    """One preparation transaction; immutable results shared, live state never shared."""

    inputs: dict[tuple, list[tuple[gpu.Tensor, int]]]
    input_templates: dict[int, tuple[gpu.Tensor, gpu.Tensor, np.ndarray]]
    trees: dict[int, tuple[gpu.Tensor, list[gpu.Tensor]]]
    query_plans: dict[tuple[tuple[int, ...], int], gpu.Tensor]
    wide_trees: dict[tuple[tuple[int, ...], int], gpu.Tensor]
    material_plans: dict[tuple[object, int, int], MaterialConnectivityData]
    compact_plans: dict[tuple, CompactMaterialData]
    serial: int
    statistics: Counter[str]

    def __init__(self):
        self.inputs = {}
        self.input_templates = {}
        self.trees = {}
        self.query_plans = {}
        self.wide_trees = {}
        self.material_plans = {}
        self.compact_plans = {}
        self.serial = 0
        self.statistics = Counter()

    def identify(self, model, q, dt, capacity):
        import numpy as np

        from vertex_lab.model.primitive import Primitive
        from vertex_lab.model.mesh import concatenate, tensor

        data = model.data
        model_data = (
            data.tri_indices,
            data.tet_indices,
            data.tri_poses,
            data.tri_areas,
            data.edge_indices,
            data.edge_rest_angle,
            data.edge_rest_length,
            data.tet_poses,
            data.particle_mass,
            data.collision_thickness,
            data.particle_flags,
            data.tri_materials,
            data.tet_materials,
            data.edge_bending_properties,
            data.surface_tri_indices,
            data.surface_edge_indices,
            data.vertex_body,
            data.collision_vertex_mask,
            data.dat_group,
            data.excluded_body_pairs,
        )
        present = tuple(
            index for index, value in enumerate(model_data) if value is not None
        )
        values = [q, model.rest, *(model_data[index] for index in present)]
        shapes = []
        for body in model.bodies:
            values.extend(
                (body.points, body.triangles, body.collision_surface, body.translation)
            )
            for shape in (*body.primitives, *body.convex_parts):
                if isinstance(shape, Primitive):
                    shapes.append(shape.kind)
                    values.extend((shape.size, shape.translation, shape.rotation))
                else:
                    shapes.append(tuple(len(face) for face in shape.faces))
                    values.extend((shape.vertices, *shape.faces))
        typed = []
        for value in values:
            dtype = (
                np.dtype(value.dtype)
                if isinstance(value, (np.ndarray, np.generic, gpu.Tensor))
                else np.asarray(value).dtype
            )
            value = tensor(value, "int32" if dtype.kind in "iu" else "float32")
            typed.append(value.contiguous().view("int32").view(-1))
        schema = tuple((tuple(value.shape), np.dtype(value.dtype)) for value in values)
        contact = model.contact
        key = (
            schema,
            present,
            tuple(shapes),
            dt,
            capacity,
            model.length_unit,
            tuple(contact.packed()),
            contact.capacity,
            contact.self_contact,
            contact.rigid_dat,
            contact.plane_radius,
            contact.plane_margin,
            contact.plane_friction,
            contact.plane_damping,
            contact.dat_epsilon,
            contact.dat_gamma,
            contact.dat_bound_push,
            contact.swept_prediction,
            contact.reference_area,
            contact.force_decay,
            contact.normal_form,
            tuple((j.parent, j.child, j.collide_connected) for j in model.joints),
        )
        words = concatenate(typed)
        return self._intern(key, words)

    def query_plan(self, batch, index, search_data):
        key = (tuple(world.input_key for world in batch.worlds), index)
        if key not in self.query_plans:
            from vertex_lab.contact.runtime_preparation import QueryPlanAlgo

            self.query_plans[key] = QueryPlanAlgo(
                search_data, index, integration=batch.integration
            ).result
            self.statistics["query-plan"] += 1
        return self.query_plans[key]

    def wide_tree(self, batch, index, tree):
        key = (tuple(world.input_key for world in batch.worlds), index)
        if key not in self.wide_trees:
            result = gpu.empty((*tree.shape[:2], 2, 8), dtype=gpu.int32)
            programs().contact.bvh.wide_children(tree, result)
            self.wide_trees[key] = result
            self.statistics["wide-children"] += 1
        return self.wide_trees[key]

    def material_plan(self, local, world):
        from vertex_lab.assembly.plan import MaterialPlanAlgo

        soft = world.model.soft_vertex_count
        key = (world.input_key, world.material_revision, soft)
        if key not in self.material_plans:
            self.material_plans[key] = MaterialPlanAlgo(local, world).data
            self.statistics["material-plan"] += 1
        return self.material_plans[key]

    def compact_plan(self, batch):
        from vertex_lab.assembly.plan import CompactMaterialPlanAlgo

        key = (
            tuple(world.input_key for world in batch.worlds),
            tuple(world.material_revision for world in batch.worlds),
        )
        if key not in self.compact_plans:
            self.compact_plans[key] = CompactMaterialPlanAlgo(batch).data
            self.statistics["compact-plan"] += 1
        return self.compact_plans[key]

    def tree(self, rest, primitives, kind):
        from vertex_lab.model.mesh import concatenate, tensor

        rest, primitives = tensor(rest, "float32"), tensor(primitives, "int32")
        words = concatenate(
            [rest.contiguous().view("int32").view(-1), primitives.contiguous().view(-1)]
        )
        key = (kind, rest.shape, primitives.shape)
        token = self._intern(key, words)
        if token not in self.trees:
            from vertex_lab.contact.runtime_preparation import TreeBuildAlgo

            build = TreeBuildAlgo(rest, primitives)
            self.trees[token] = build.Tree, build.levels
            self.statistics["bvh"] += 1
        return self.trees[token]

    def _intern(self, key, words):
        from vertex_lab.model.mesh import equal

        if key in self.inputs:
            for previous, token in self.inputs[key]:
                if equal(words, previous):
                    return token
        token = self.serial
        self.serial += 1
        if key not in self.inputs:
            self.inputs[key] = []
        self.inputs[key].append((words, token))
        return token

    def finish(self):
        self.inputs.clear()
        self.input_templates.clear()
        self.trees.clear()
        self.query_plans.clear()
        self.wide_trees.clear()
        self.material_plans.clear()
