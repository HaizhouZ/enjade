"""Runtime preparation using precompiled kernels."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import core_kernels

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike

    from enjade.api.model import Model
    from enjade.api.world import RuntimeBatch
    from enjade.core.layout.contact_data import ContactSites, SearchData
    from enjade.core.layout.plan import (
        CompactMaterialData,
        MaterialConnectivityData,
        MaterialPlanInput,
    )
    from enjade.solver.assembly.local_step import CompactLocalData


class InitializationAlgo:
    """One preparation transaction; immutable results shared, live state never shared."""

    inputs: dict[tuple[object, ...], list[tuple[gpu.Tensor, int]]]
    input_templates: dict[
        int,
        tuple[gpu.Tensor, gpu.Tensor, np.ndarray, ContactSites | None, gpu.Tensor, int],
    ]
    trees: dict[int, tuple[gpu.Tensor, list[gpu.Tensor]]]
    query_plans: dict[tuple[tuple[int | None, ...], int], gpu.Tensor]
    wide_trees: dict[tuple[tuple[int | None, ...], int], gpu.Tensor]
    material_plans: dict[tuple[object, int, int], MaterialConnectivityData[gpu.Tensor]]
    compact_plans: dict[tuple[object, ...], CompactMaterialData[gpu.Tensor, int]]
    spatial_surfaces: dict[tuple[object, ...], tuple[gpu.Tensor, gpu.Tensor]]
    refit_levels: dict[
        tuple[int, tuple[gpu.Tensor, ...]], tuple[gpu.Tensor, gpu.Tensor]
    ]
    cloth_bases: WeakKeyDictionary[Model, tuple[tuple[gpu.Tensor, ...], gpu.Tensor]]
    serial: int
    statistics: Counter[str]

    def __init__(self) -> None:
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

    def fork(self) -> InitializationAlgo:
        """Start a rebuild with private cache indices and shared immutable data."""
        pending = InitializationAlgo()
        pending.serial = self.serial
        pending.statistics = self.statistics.copy()
        pending.compact_plans = self.compact_plans.copy()
        pending.cloth_bases = self.cloth_bases.copy()
        # A material edit may have interned a key since the last finish().
        pending.inputs = {k: v.copy() for k, v in self.inputs.items()}
        return pending

    def identify(self, model: Model, q: gpu.Tensor, dt: float):
        import numpy as np

        from enjade.core.layout.mesh import concatenate, tensor
        from enjade.core.layout.primitive import Primitive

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
        values: list[gpu.Tensor | ArrayLike] = [
            q,
            model.rest,
            *(v for v in model_data if v is not None),
        ]
        shapes: list[object] = []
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
        typed: list[gpu.Tensor] = []
        host: list[np.ndarray] = []
        schema: list[tuple[tuple[int, ...], np.dtype]] = []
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
                host.append(
                    np.ascontiguousarray(value, dtype=packed).reshape(-1).view(np.int32)
                )
        if host:
            typed.append(gpu.tensor(np.concatenate(host)))
        contact = model.contact
        key = (
            tuple(schema),
            present,
            tuple(shapes),
            dt,
            model.length_unit,
            None
            if not model.rod_sections
            else model.rod_sections[:2] + model.rod_sections[3:],
            tuple(contact.packed()),
            contact.margin,
            contact.soft_contact_width,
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

    def query_plan(
        self, batch: RuntimeBatch, index: int, search_data: SearchData[gpu.Tensor]
    ):
        key = (tuple(world.input_key for world in batch.worlds), index)
        if key not in self.query_plans:
            from enjade.interactions.contact.runtime import QueryPlanAlgo

            self.query_plans[key] = QueryPlanAlgo(
                search_data, index, integration=batch.integration
            ).result
            self.statistics["query-plan"] += 1
        return self.query_plans[key]

    def wide_tree(self, batch: RuntimeBatch, index: int, tree: gpu.Tensor):

        key = (tuple(world.input_key for world in batch.worlds), index)
        if key not in self.wide_trees:
            result = gpu.empty((*tree.shape[:2], 2, 8), dtype=gpu.int32)
            core_kernels().geometry.wide_bvh.kernel.wide_children(
                tree.cute_pointer,
                result.cute_pointer,
                tree.shape[0],
                tree.shape[1],
                tree.strides[0],
                tree.strides[1],
                tree.strides[2],
                result.strides[0],
                result.strides[1],
                result.strides[2],
                result.strides[3],
                gpu.current_stream().native_handle,
            )
            self.wide_trees[key] = result
            self.statistics["wide-children"] += 1
        return self.wide_trees[key]

    def material_plan(
        self,
        local: CompactLocalData[gpu.Tensor, int, CompactMaterialData[gpu.Tensor, int]],
        world: MaterialPlanInput,
    ):
        from enjade.core.layout.plan import MaterialPlanAlgo

        soft = world.model.soft_vertex_count
        key = (world.input_key, world.material_revision, soft)
        if key not in self.material_plans:
            self.material_plans[key] = MaterialPlanAlgo(local.plan, world).data
            self.statistics["material-plan"] += 1
        return self.material_plans[key]

    @staticmethod
    def _compact_key(batch: RuntimeBatch):
        return (
            tuple(world.input_key for world in batch.worlds),
            tuple(world.material_revision for world in batch.worlds),
        )

    def compact_plan(self, batch: RuntimeBatch):

        # Plastic rest metrics and angles are private episode state.
        if batch.worlds[0].model.plasticity is not None:
            return batch.prepare_materials()
        key = self._compact_key(batch)
        if key not in self.compact_plans:
            self.compact_plans[key] = batch.prepare_materials()
            self.statistics["compact-plan"] += 1
        return self.compact_plans[key]

    def tree(
        self, rest: gpu.Tensor, primitives: gpu.Tensor, kind: int
    ) -> tuple[gpu.Tensor, list[gpu.Tensor]]:
        from enjade.core.layout.mesh import concatenate, tensor

        rest, primitives = tensor(rest, "float32"), tensor(primitives, "int32")
        words = concatenate(
            [rest.contiguous().view("int32").view(-1), primitives.contiguous().view(-1)]
        )
        token = self._intern((kind, rest.shape, primitives.shape), words)
        if token not in self.trees:
            from enjade.interactions.contact.runtime import TreeBuildAlgo

            build = TreeBuildAlgo(rest, primitives)
            self.trees[token] = build.Tree, build.levels
            self.statistics["bvh"] += 1
        return self.trees[token]

    def _intern(self, key: tuple[object, ...], words: gpu.Tensor):
        from enjade.core.layout.mesh import equal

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

    def finish(self, batches: list[RuntimeBatch]):
        # Prune by key. A solver may have replaced its local plan with a
        # transformed copy (PD), which must never enter the base cache.
        active = {self._compact_key(batch) for batch in batches}
        self.compact_plans = {
            k: plan for k, plan in self.compact_plans.items() if k in active
        }
        self.inputs.clear()
        self.input_templates.clear()
        self.trees.clear()
        self.query_plans.clear()
        self.wide_trees.clear()
        self.refit_levels.clear()
        self.material_plans.clear()
        self.spatial_surfaces.clear()
