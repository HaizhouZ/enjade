"""Runtime preparation using precompiled kernels."""

from __future__ import annotations

from weakref import WeakKeyDictionary
from collections import Counter
from typing import TYPE_CHECKING

import cuda.bindings.driver as cuda

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu

if TYPE_CHECKING:
    import numpy as np
    from enjade.contact.data import ContactSites
    from enjade.assembly.plan import CompactMaterialData, MaterialConnectivityData

class OrderAlgo:
    def __init__(self, keys, *, out=None, scratch=None):
        n = keys.shape[0]
        self.packed = keys.ndim == 1
        self.values = keys.view(n, 1) if self.packed and n else keys
        self.result = gpu.empty(n, dtype=gpu.int32) if out is None else out
        passes = max(0, (n - 1).bit_length() - 7)
        self.scratch = None
        if passes:
            self.scratch = (gpu.empty_like(self.result) if scratch is None else
                            scratch("sort_merge", (n,), gpu.int32))
        kernels = programs().common.preparation
        self.call_block = kernels.order_block(self.packed)
        if passes:
            self.call_merge = kernels.order_merge(self.packed)

    def __call__(self):
        n = len(self.result)
        if n:
            scratch = bool(max(0, (n - 1).bit_length() - 7) % 2)
            block_output = self.scratch if scratch else self.result
            assert block_output is not None
            self.call_block(self.values.cute_pointer,
                block_output.cute_pointer, n, self.values.shape[1],
                self.values.strides[0], self.values.strides[1], block_output.strides[0],
                cuda.CUstream(gpu.current_stream().cuda_stream))
            for bit in range(7, (n - 1).bit_length()):
                assert self.scratch is not None
                source = self.scratch if scratch else self.result
                target = self.result if scratch else self.scratch
                self.call_merge(self.values.cute_pointer,
                    source.cute_pointer, target.cute_pointer,
                    n, self.values.shape[1], self.values.strides[0], self.values.strides[1], source.strides[0],
                    target.strides[0], 1 << bit, cuda.CUstream(gpu.current_stream().cuda_stream))
                scratch = not scratch


class ScanAlgo:
    def __init__(self, values, *, inplace=False, scratch=None, level=0):
        if values.ndim not in (1, 2):
            raise ValueError("Scan accepts a vector or a matrix of independent rows")
        n = values.shape[-1]
        rows = 1 if values.ndim == 1 else values.shape[0]
        self.width = n
        self.rows = rows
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
        self.prefix = None
        if n > 128:
            totals = (gpu.empty(shape, dtype=gpu.int32) if scratch is None else
                      scratch(f"scan_totals_{level}", shape, gpu.int32))
            self.prefix = ScanAlgo(totals, inplace=True, scratch=scratch, level=level+1)
        self.totals = (
            self.prefix.values if self.prefix is not None else self.flat_result
        )
        kernels = programs().common.preparation
        self.call_local = kernels.scan_local
        if self.prefix is not None:
            self.call_add = kernels.scan_add

    def __call__(self) -> None:
        if self.width and self.values.numel():
            self.call_local(self.values.cute_pointer,
                self.flat_result.cute_pointer,
                self.totals.cute_pointer, self.rows, self.width,
                self.values.strides[0], self.flat_result.strides[0], self.totals.strides[0],
                cuda.CUstream(gpu.current_stream().cuda_stream))
            if self.prefix is not None:
                self.prefix()
                self.call_add(self.flat_result.cute_pointer,
                    self.totals.cute_pointer, self.rows, self.width,
                    self.flat_result.strides[0], self.totals.strides[0],
                    cuda.CUstream(gpu.current_stream().cuda_stream))


def order(keys, *, out=None, scratch=None):
    plan = OrderAlgo(keys, out=out, scratch=scratch)
    plan()
    return plan.result


def scan(values, *, inplace=False, scratch=None):
    plan = ScanAlgo(values, inplace=inplace, scratch=scratch)
    plan()
    return plan.result


def unique(keys, metadata, offset, *, permutation=None, require_pairs=False, scratch=None):
    n = keys.shape[0]
    if not n:
        empty = keys.view("int32").view(0)
        return empty, empty
    # With scratch, consume these views before the next unique operation.
    def rows(name):
        return gpu.empty(n, dtype=gpu.int32) if scratch is None else scratch(name, (n,), gpu.int32)
    representatives = rows("unique_representatives")
    inverse = rows("unique_inverse")
    if permutation is None:
        permutation = order(keys, out=rows("unique_order"), scratch=scratch)
    flags = rows("unique_flags")
    kernels = programs().common.preparation
    packed = keys.ndim == 1
    matrix = keys.view(n, 1) if packed else keys
    stream = cuda.CUstream(gpu.current_stream().cuda_stream)
    kernels.unique_flags(packed)(matrix.cute_pointer, permutation.cute_pointer, flags.cute_pointer, n,
        matrix.shape[1], matrix.strides[0], matrix.strides[1], permutation.strides[0], flags.strides[0], stream)
    prefix = scan(flags, inplace=True, scratch=scratch)
    kernels.unique_publish(packed)(matrix.cute_pointer, permutation.cute_pointer, prefix.cute_pointer,
        representatives.cute_pointer, inverse.cute_pointer, metadata.cute_pointer, n, matrix.shape[1],
        matrix.strides[0], matrix.strides[1], permutation.strides[0], prefix.strides[0], representatives.strides[0],
        inverse.strides[0], metadata.strides[0], offset, int(require_pairs), stream)
    return representatives, inverse


class InitializationAlgo:
    """One preparation transaction; immutable results shared, live state never shared."""

    inputs: dict[tuple, list[tuple[gpu.Tensor, int]]]
    input_templates: dict[int, tuple[gpu.Tensor, gpu.Tensor, np.ndarray, np.ndarray | None, ContactSites | None, gpu.Tensor, int]]
    trees: dict[int, tuple[gpu.Tensor, list[gpu.Tensor]]]
    query_plans: dict[tuple[tuple[int, ...], int], gpu.Tensor]
    wide_trees: dict[tuple[tuple[int, ...], int], gpu.Tensor]
    material_plans: dict[tuple[object, int, int], MaterialConnectivityData]
    compact_plans: dict[tuple, CompactMaterialData]
    spatial_surfaces: dict[tuple, tuple[gpu.Tensor, gpu.Tensor]]
    serial: int
    statistics: Counter[str]

    def __init__(self):
        self.inputs = {}
        self.input_templates = {}
        self.trees = {}
        self.query_plans = {}
        self.wide_trees = {}
        self.refit_levels = {}
        self.material_plans = {}
        self.compact_plans = {}
        self.spatial_surfaces = {}
        self.cloth_bases = WeakKeyDictionary()
        self.serial = 0
        self.statistics = Counter()

    def fork(self):
        """Start a rebuild with private cache indices and shared immutable data."""
        pending = InitializationAlgo()
        pending.serial = self.serial
        pending.statistics = self.statistics.copy()
        pending.compact_plans = self.compact_plans.copy()
        pending.cloth_bases = self.cloth_bases.copy()
        # A material edit may have interned a key since the last finish().
        pending.inputs = {k: v.copy() for k, v in self.inputs.items()}
        return pending

    def identify(self, model, q, dt):
        import numpy as np

        from enjade.model.primitive import Primitive
        from enjade.model.mesh import concatenate, tensor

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
            if body.collision_shapes and model.contact.self_contact:
                # Initial primitive validation depends on orientation as well as position.
                values.append(body.quaternion)
            for shape in body.collision_shapes:
                if isinstance(shape, Primitive):
                    shapes.append(shape.kind)
                    values.extend((shape.size, shape.translation, shape.rotation))
                else:
                    shapes.append(tuple(len(face) for face in shape.faces))
                    values.extend((shape.vertices, *shape.faces))
        # Upload adjacent host fields in one block, retaining the original
        # order and float32/int32 bit patterns used for exact comparisons.
        typed, host, schema = [], [], []
        for value in values:
            if not isinstance(value, gpu.Tensor):
                value = np.asarray(value)
            dtype = np.dtype(value.dtype)
            schema.append((tuple(value.shape), dtype))
            packed = "int32" if dtype.kind in "iu" else "float32"
            if isinstance(value, gpu.Tensor):
                if host:
                    typed.append(gpu.tensor(np.concatenate(host)))
                    host.clear()
                typed.append(tensor(value, packed).contiguous().view("int32").view(-1))
            else:
                host.append(np.ascontiguousarray(value, dtype=packed).reshape(-1).view(np.int32))
        if host:
            typed.append(gpu.tensor(np.concatenate(host)))
        contact = model.contact
        key = (
            tuple(schema),
            present,
            tuple(shapes),
            dt,
            model.length_unit,
            None if not model.rod_sections else model.rod_sections[:2] + model.rod_sections[3:],
            tuple(contact.packed()),
            contact.margin, contact.soft_contact_width,
            tuple(b.soft_contact_width for b in model.bodies),
            contact.capacity,
            contact.self_contact,
            contact.soft_self_contact,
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
            contact.freeze_friction_limit,
            tuple((j.parent, j.child, j.collide_connected) for j in model.joints),
        )
        words = concatenate(typed)
        return self._intern(key, words)

    def query_plan(self, batch, index, search_data):
        key = (tuple(world.input_key for world in batch.worlds), index)
        if key not in self.query_plans:
            from enjade.contact.runtime import QueryPlanAlgo

            self.query_plans[key] = QueryPlanAlgo(
                search_data, index, integration=batch.integration
            ).result
            self.statistics["query-plan"] += 1
        return self.query_plans[key]

    def wide_tree(self, batch, index, tree):
        import cuda.bindings.driver as cuda

        key = (tuple(world.input_key for world in batch.worlds), index)
        if key not in self.wide_trees:
            result = gpu.empty((*tree.shape[:2], 2, 8), dtype=gpu.int32)
            programs().contact.bvh.wide_children(
                tree.cute_pointer,
                result.cute_pointer,
                tree.shape[0], tree.shape[1], tree.strides[0], tree.strides[1], tree.strides[2], result.strides[0], result.strides[1], result.strides[2], result.strides[3],
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )
            self.wide_trees[key] = result
            self.statistics["wide-children"] += 1
        return self.wide_trees[key]

    def material_plan(self, local, world):
        from enjade.assembly.plan import MaterialPlanAlgo

        soft = world.model.soft_vertex_count
        key = (world.input_key, world.material_revision, soft)
        if key not in self.material_plans:
            self.material_plans[key] = MaterialPlanAlgo(local, world).data
            self.statistics["material-plan"] += 1
        return self.material_plans[key]

    @staticmethod
    def _compact_key(batch):
        return (
            tuple(world.input_key for world in batch.worlds),
            tuple(world.material_revision for world in batch.worlds),
        )

    def compact_plan(self, batch):
        from enjade.assembly.plan import CompactMaterialPlanAlgo

        # Plastic rest metrics and angles are private episode state.
        if batch.worlds[0].model.plasticity is not None or batch.worlds[0].model.fem_spares:
            return CompactMaterialPlanAlgo(batch).data
        key = self._compact_key(batch)
        if key not in self.compact_plans:
            self.compact_plans[key] = CompactMaterialPlanAlgo(batch).data
            self.statistics["compact-plan"] += 1
        return self.compact_plans[key]

    def tree(self, rest, primitives, kind, *, previous=None, rows=None):
        from enjade.model.mesh import concatenate, tensor

        # Connectivity and leaf permutation depend only on the leaf count
        # for correctness. Every traversal refits bounds from the live geometry.
        if previous is not None and len(previous[1][0]) == len(primitives):
            return previous
        rest, primitives = tensor(rest, "float32"), tensor(primitives, "int32")
        if rows is not None:
            token = self.new_key()
        else:
            words = concatenate(
                [rest.contiguous().view("int32").view(-1), primitives.contiguous().view(-1)]
            )
            token = self._intern((kind, rest.shape, primitives.shape), words)
        if token not in self.trees:
            from enjade.contact.runtime import TreeBuildAlgo

            build = TreeBuildAlgo(rest, primitives, kind=kind, rows=rows)
            self.trees[token] = build.Tree, build.levels
            self.statistics["bvh"] += 1
        return self.trees[token]

    def new_key(self):
        """A single-world edit has no sibling template to deduplicate."""
        self.serial += 1
        return self.serial - 1

    def _intern(self, key, words):
        from enjade.model.mesh import equal

        if key in self.inputs:
            for previous, token in self.inputs[key]:
                if equal(words, previous):
                    return token
        token = self.new_key()
        if key not in self.inputs:
            self.inputs[key] = []
        self.inputs[key].append((words, token))
        return token

    def finish(self, batches):
        # Prune by key. A solver may have replaced its local plan with a
        # transformed copy (PD), which must never enter the base cache.
        active = {self._compact_key(batch) for batch in batches}
        self.compact_plans = {k: plan for k, plan in self.compact_plans.items() if k in active}
        self.inputs.clear()
        self.input_templates.clear()
        self.trees.clear()
        self.query_plans.clear()
        self.wide_trees.clear()
        self.refit_levels.clear()
        self.material_plans.clear()
        self.spatial_surfaces.clear()
