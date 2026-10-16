# ruff: noqa: E741
"""Continuous deformable simulation. Numerical device work is TileLang.

Native TVM owns storage and transfers; the execution owner manages CUDA graphs.
"""

import copy
import time
from collections import defaultdict

import numpy as np
from vertex_lab.common import runtime as gpu

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.fields import Field
from vertex_lab.common.launch import bind
from vertex_lab.common.packing import FLOAT, pack
from vertex_lab.contact.preparation import build_tree
from vertex_lab.model.model import Model
from vertex_lab.model.preparation import (
    tensor,
    gather,
    equal,
    validate_array,
    operation,
    concatenate,
)
from vertex_lab.solver.runtime_batch import RuntimeBatch, layout


def device(x, dtype=None):
    return tensor(x, dtype)


def prepare_inputs(model, q, dt, capacity):
    a = dict(model.data)
    a["surface_tri_indices"] = tensor(model.collision_triangles, gpu.int32)
    a["surface_edge_indices"] = tensor(model.collision_edges, gpu.int32)
    a["collision_vertex_mask"] = model.data.get(
        "collision_vertex_mask", gpu.ones(len(model.rest), dtype=gpu.int32)
    )
    a["_bodies"], a["_soft"] = len(model.bodies), model.soft_vertex_count
    if model.contact.reference_area > 0:
        from vertex_lab.contact.contact_state import build_contact_areas

        area, component = build_contact_areas(model)
        a.update(
            contact_area=area,
            contact_component=component,
            contact_area_enabled=True,
        )
    a.update(
        reference=q.clone(),
        old_q=q.clone(),
        inertia=q.clone(),
        dt=np.float32(dt),
        length_scale=np.float32(model.units_per_meter),
        dat_eps=np.float32(model.contact.dat_epsilon),
        dat_gamma=np.float32(model.contact.dat_gamma),
        dat_candidates=gpu.zeros((capacity, 5), dtype=gpu.int32),
        contact_ids=gpu.zeros((capacity, 4), dtype=gpu.int32),
        contact_weights=gpu.zeros((capacity, 4), dtype=gpu.float32),
        contact_normals=gpu.zeros((capacity, 3), dtype=gpu.float32),
        contact_params=gpu.zeros((capacity, 7), dtype=gpu.float32),
        contact_slip_offset=gpu.zeros((capacity, 3), dtype=gpu.float32),
    )
    exclusions = model.data.get("excluded_body_pairs", ())
    if model.joints or len(exclusions):
        mask = gpu.zeros((len(model.bodies), len(model.bodies)), dtype=gpu.int32)
        ids = tensor(
            [[j.parent, j.child, int(j.collide_connected)] for j in model.joints],
            gpu.int32,
        )
        if model.joints:
            operation("collision_filter")(ids, mask)
        if len(exclusions):
            pairs = tensor(exclusions, gpu.int32)
            disabled = gpu.zeros((len(pairs), 3), dtype=gpu.int32)
            disabled[:, :2].copy_(pairs)
            operation("collision_filter")(disabled, mask)
        a["body_collision_filter"] = mask
    ints, floats = pack(a)
    if model.analytic_collision:
        from vertex_lab.model.primitive import pack_geometry

        ints, floats = pack_geometry(model, ints, floats)
        feature_base = (
            len(model.rest)
            + len(model.collision_edges)
            + len(model.collision_triangles)
        )
        shape_count = sum(len(b.primitives) + len(b.convex_parts) for b in model.bodies)
        if feature_base + shape_count >= 2**31:
            raise ValueError("Contact feature IDs exceed int32")
    ints[Field.rigid_dat_disabled] = int(not model.contact.rigid_dat)
    ints.header[Field.rigid_dat_disabled] = int(not model.contact.rigid_dat)
    ints[2:4] = 0
    ints.header[2:4] = 0
    return ints, floats


class World:
    def __init__(
        self,
        model: Model,
        positions=None,
        velocities=None,
        dt=1 / 240,
        gravity=None,
        vertex_order="original",
        preparation=None,
    ):
        from vertex_lab.common.preparation import Initialization

        self.preparation = preparation if preparation is not None else Initialization()
        self.initial_dt = dt
        self.material_revision = 0
        self.model = model.clone()
        self.model.validate()
        from vertex_lab.common.packing import reorder_model

        self.vertex_order = vertex_order
        model, self.storage_order, self.public_order = reorder_model(
            model, vertex_order
        )
        self.n = len(model.rest)
        self.cap = model.contact_capacity
        q_public = tensor(
            self.model.rest if positions is None else positions, gpu.float32
        )
        v_public = (
            gpu.zeros_like(q_public)
            if velocities is None
            else tensor(velocities, gpu.float32)
        )
        if q_public.shape != (self.n, 3) or v_public.shape != q_public.shape:
            raise ValueError("Invalid initial state")
        validate_array(q_public)
        validate_array(v_public)
        if model.bodies and (
            not equal(q_public, tensor(self.model.rest, gpu.float32))
            or not equal(v_public, gpu.zeros_like(v_public))
        ):
            raise ValueError(
                "Set rigid initial poses/velocities in BodyModel, not proxy arrays"
            )
        q, vel = (
            gather(q_public, self.storage_order),
            gather(v_public, self.storage_order),
        )
        self.input_key = self.preparation.identify(model, q, dt, self.cap)
        template_i, template_f = self.preparation.get(
            "inputs", self.input_key, lambda: prepare_inputs(model, q, dt, self.cap)
        )
        ints, floats = template_i.clone(), template_f.clone()
        ints.header = template_i.header.copy()
        self.header = ints.header.copy()
        self.ni, self.nf = (len(ints), len(floats))
        self.args = [
            device(ints),
            device(floats),
            device(q),
            gpu.zeros((self.n, 3), device="cuda"),
            gpu.ones(self.n, device="cuda"),
            gpu.zeros((self.cap, 3), device="cuda"),
            gpu.zeros(self.cap, device="cuda"),
        ]
        self.velocity = device(vel)
        self.force = gpu.zeros_like(self.velocity)
        self.target = device(q)
        self.gravity = device(
            (0, 0, -9.81 * model.units_per_meter) if gravity is None else gravity,
            dtype=gpu.float32,
        )
        self.rest = device(model.rest)
        self.planes = device(
            model.planes if len(model.planes) else np.zeros((1, 4), np.float32)
        )
        c = model.contact
        self.settings = device(
            [
                c.radius,
                c.margin,
                c.friction,
                c.damping,
                c.alpha,
                c.beta,
                c.gamma,
                c.stiffness,
                c.rest_exclusion,
                c.radius if c.plane_radius < 0 else c.plane_radius,
                c.margin if c.plane_margin < 0 else c.plane_margin,
                c.friction if c.plane_friction < 0 else c.plane_friction,
                c.damping if c.plane_damping < 0 else c.plane_damping,
                float(c.plane_frozen),
            ],
            dtype=gpu.float32,
        )
        self.count = gpu.zeros(3, dtype=gpu.int32, device="cuda")
        self.keys = gpu.full((self.cap, 2), -1, dtype=gpu.int32, device="cuda")
        self.degrees = gpu.zeros(self.n + 1, dtype=gpu.int32, device="cuda")
        self.cursor = gpu.zeros(self.n, dtype=gpu.int32, device="cuda")
        self.state_kernels = {
            s: bind(
                load_kernel("solver.integration.state_program", s, 256),
                views=dict(
                    enumerate(
                        ((1, self.ni), (1, self.nf))
                        + ((1, self.n, 3),) * 5
                        + ((1, self.n), (1, 3))
                    )
                ),
            )
            for s in ("predict", "reference", "velocity", "drive")
        }
        self.trees = []
        self.tree_specs = []
        if c.self_contact:
            for kind, primitives in enumerate(
                (model.collision_triangles, model.collision_edges[:, 2:])
            ):
                if not len(primitives):
                    continue
                tree, levels = self.preparation.tree(
                    self.rest,
                    primitives,
                    kind,
                    lambda: build_tree(self.rest, primitives),
                )
                nn = len(tree)
                nodes = tree
                bounds = gpu.empty((nn, 2, 3), device="cuda")
                refits = [(None, ids) for ids in levels]
                query = None
                self.trees.append((nodes, bounds, refits, query))
                self.tree_specs.append((kind, nn, tuple((len(ids) for ids in levels))))
        self.initial = (q_public.clone(), v_public.clone())

    def state(self, mode):
        if mode == "drive":
            # Targets are consumed inside DAT, never published ahead of it.
            return
        I, F, Q, D, Factors, _, _ = self.args
        self.state_kernels[mode](
            I, F, Q, D, self.velocity, self.force, self.target, Factors, self.gravity
        )

    def set_body_target(self, body, translation, quaternion):
        """Set a kinematic goal; DAT still owns its accepted pose."""
        if (
            not 0 <= body < len(self.model.bodies)
            or self.model.bodies[body].mode != "kinematic"
        ):
            raise ValueError("Body target requires a kinematic body ID")
        if not hasattr(self, "body_target"):
            raise RuntimeError(
                "Install dual-state local PCG before setting body targets"
            )
        pose = np.r_[
            np.asarray(translation).reshape(3), np.asarray(quaternion).reshape(4)
        ].astype(np.float32)
        if not np.isfinite(pose).all() or not np.isclose(
            np.linalg.norm(pose[3:]), 1.0, rtol=0, atol=1e-6
        ):
            raise ValueError(
                "Body target requires a finite position and unit quaternion (w,x,y,z)"
            )
        self.body_target[body].copy_(device(pose))

    def set_joint_control(
        self, joint, *, target=None, velocity=None, effort=None, kp=None, kd=None
    ):
        """Live scalar drive inputs; no limits or implicit effort saturation."""
        if not 0 <= joint < len(self.model.joints) or self.model.joints[
            joint
        ].kind not in ("revolute", "prismatic"):
            raise ValueError("Control requires a revolute/prismatic joint ID")
        if not hasattr(self, "joint_control"):
            raise RuntimeError(
                "Install dual-state local PCG before setting joint controls"
            )
        values = (target, velocity, effort, kp, kd)
        for col, value in enumerate(values):
            if value is not None:
                if not np.isfinite(value) or (col >= 3 and value < 0):
                    raise ValueError(
                        "Control values must be finite and gains nonnegative"
                    )
        for col, value in enumerate(values):
            if value is not None:
                self.joint_control[joint, col] = float(value)

    def joint_snapshot(self):
        """Accepted coordinates plus separate trial/anchor constraint diagnostics."""
        if not self.model.joints:
            return {}
        if not hasattr(self, "joint_state"):
            raise RuntimeError("Install dual-state local PCG before exporting joints")
        from vertex_lab.model.joint_model import joint_geometry

        poses = self.body_snapshot()
        result = {
            name: getattr(self, "joint_" + name).numpy().copy()
            for name in ("state", "control", "multiplier", "error")
        }
        for state in ("trial", "anchor"):
            result[state + "_residual"] = np.array(
                [joint_geometry(j, poses[state])[0] for j in self.model.joints]
            )
        return result

    def body_snapshot(self):
        """Explicit host export; no synchronization in the solver path."""
        if not self.model.bodies:
            return {}
        if not hasattr(self, "body_pose"):
            raise RuntimeError(
                "Install dual-state local PCG before exporting body state"
            )
        return {
            name: getattr(self, "body_" + name).numpy().copy()
            for name in ("pose", "trial", "anchor", "velocity", "rotation_rate")
        }

    def contact_snapshot(self):
        """Explicit diagnostic export; no compatibility rows in the GPU sweep."""
        from vertex_lab.common.packing import INT

        integers = self.args[0].numpy()
        floats = self.args[1].numpy()
        count = int(integers[3])
        if hasattr(self, "contact_slot_control"):
            # DAT reuses/clears the public search counts after the last contact
            # update. Stable slots own the retained force rows independently.
            count = int(self.contact_slot_control[1].item())

        def field(name, width, integer=False):
            start = self.header[(INT if integer else FLOAT)[name]]
            values = integers if integer else floats
            return values[start : start + count * width].reshape(count, width).copy()

        out = dict(
            keys=self.keys[:count].numpy().copy(),
            ids=field("contact_ids", 4, True),
            weights=field("contact_weights", 4),
            normals=field("contact_normals", 3),
            params=field("contact_params", 7),
            slip=field("contact_slip_offset", 3),
            lam=self.args[5][:count].numpy().copy(),
            stiffness=self.args[6][:count].numpy().copy(),
        )
        if hasattr(self, "contact_slot_rows"):
            slots = self.contact_slot_rows[:count].numpy().astype(np.int64)

            def selected(name):
                return getattr(self, "contact_slot_" + name).numpy()[:, slots].T.copy()

            data = selected("data")
            state = self.contact_slot_state.numpy()[slots].copy()
            out.update(
                keys=selected("keys"),
                ids=selected("ids"),
                weights=selected("weights"),
                normals=state[:, 4:7],
                lam=state[:, :3],
                stiffness=state[:, 3],
            )
            settings = self.settings.numpy()
            params = out["params"]
            params[:, 0] = settings[7]
            params[:, 1] = settings[2]
            params[:, 2] = settings[3]
            params[:, 4] = settings[4]
            params[:, 5] = data[:, 15]
            params[:, 6] = settings[5]
            start = self.header[FLOAT["old_q"]]
            prior = floats[start : start + self.n * 3].reshape(self.n, 3)
            depth = data[:, 15].copy()
            for corner in range(4):
                ids = out["ids"][:, corner]
                valid = ids >= 0
                for k in range(3):
                    depth[valid] -= (
                        out["normals"][valid, k]
                        * out["weights"][valid, corner]
                        * prior[ids[valid], k]
                    )
            analytic = (
                out["keys"][:, 0] >= integers[integers[Field.contact_features] + 2]
            )
            depth[analytic] = data[analytic, 15] - np.einsum(
                "ij,ij->i", out["normals"][analytic], data[analytic, :3]
            )
            params[:, 3] = np.maximum(depth, 0)
            out["slip"].fill(0)
            if self.model.contact.reference_area > 0:
                area = self.contact_slot_area_weight.numpy()[slots]
                out["lam"] *= area[:, None]
                out["stiffness"] *= area
                params[:, [0, 2, 6]] *= area[:, None]
        if hasattr(self, "plane_state"):
            active = self.plane_active.numpy()
            planes, vertices = np.nonzero(active)
            total = len(vertices)
            table = self.plane_table.numpy()
            state = self.plane_state.numpy()
            depth = self.plane_depth.numpy()
            ids = np.full((total, 4), -1, np.int32)
            ids[:, 0] = vertices
            weights = np.zeros((total, 4), np.float32)
            weights[:, 0] = 1.0
            params = np.zeros((total, 7), np.float32)
            params[:, 0] = table[planes, 13]
            params[:, 1] = table[planes, 8]
            params[:, 2] = table[planes, 9] * float(
                self.args[1][self.header[FLOAT["dt"]]]
            )
            params[:, 3] = depth[planes, vertices]
            params[:, 4] = table[planes, 10]
            params[:, 5] = table[planes, 3]
            params[:, 6] = table[planes, 11]
            added = dict(
                keys=np.column_stack((-1 - planes, vertices)).astype(np.int32),
                ids=ids,
                weights=weights,
                normals=table[planes, :3],
                params=params,
                slip=np.zeros((total, 3), np.float32),
                lam=state[planes, vertices, :3],
                stiffness=state[planes, vertices, 3],
            )
            if self.model.contact.reference_area > 0:
                start = self.header[FLOAT["contact_area"]]
                area = floats[start + vertices]
                added["lam"] *= area[:, None]
                added["stiffness"] *= area
                added["params"][:, [0, 2, 6]] *= area[:, None]
            out = {
                key: np.concatenate((value, added[key]), axis=0)
                for key, value in out.items()
            }
        # Export logical identities, not the scheduling-dependent slot order.
        # This also fixes the accumulation order of diagnostic force totals.
        order = np.lexsort(out["keys"].T[::-1])
        return {key: value[order] for key, value in out.items()}

    def positions(self):
        return self.args[2].numpy()[self.public_order.numpy()].copy()

    def velocities(self):
        return self.velocity.numpy()[self.public_order.numpy()].copy()

    def set_kinematics(self, positions, velocities):
        """Set public-ID state before stepping; internal device arrays use storage IDs."""
        q, v = tensor(positions, gpu.float32), tensor(velocities, gpu.float32)
        if q.shape != (self.n, 3) or v.shape != q.shape:
            raise ValueError("Invalid kinematics")
        validate_array(q)
        validate_array(v)
        self.args[2].copy_(gather(q, self.storage_order))
        self.velocity.copy_(gather(v, self.storage_order))

    def set_forces(self, forces):
        x = tensor(forces, gpu.float32)
        if x.shape != (self.n, 3):
            raise ValueError("Invalid external force")
        validate_array(x)
        self.force.copy_(gather(x, self.storage_order))

    def set_targets(self, positions):
        x = tensor(positions, gpu.float32)
        if x.shape != (self.n, 3):
            raise ValueError("Invalid targets")
        validate_array(x)
        self.target.copy_(gather(x, self.storage_order))

    def update_contact(self, **values):
        """Update coefficients in place; capacity/topology changes require replacement."""
        allowed = {
            "radius",
            "margin",
            "friction",
            "damping",
            "alpha",
            "beta",
            "gamma",
            "stiffness",
            "rest_exclusion",
        }
        if not set(values) <= allowed:
            raise ValueError("Capacity/self-contact changes require replace_world")
        contact = copy.deepcopy(self.model.contact)
        for key, value in values.items():
            setattr(contact, key, float(value))
        contact.validate()
        self.settings.copy_(
            device(
                [
                    contact.radius,
                    contact.margin,
                    contact.friction,
                    contact.damping,
                    contact.alpha,
                    contact.beta,
                    contact.gamma,
                    contact.stiffness,
                    contact.rest_exclusion,
                    contact.radius
                    if contact.plane_radius < 0
                    else contact.plane_radius,
                    contact.margin
                    if contact.plane_margin < 0
                    else contact.plane_margin,
                    contact.friction
                    if contact.plane_friction < 0
                    else contact.plane_friction,
                    contact.damping
                    if contact.plane_damping < 0
                    else contact.plane_damping,
                    float(contact.plane_frozen),
                ],
                dtype=gpu.float32,
            )
        )
        self.model.contact = contact

    def update_material(self, key, values):
        allowed = {
            "tri_materials",
            "tet_materials",
            "edge_bending_properties",
            "tri_poses",
            "tet_poses",
            "edge_rest_angle",
            "edge_rest_length",
            "tri_areas",
        }
        if key not in allowed:
            raise ValueError(
                "Topology changes require replace_world; unsupported material field"
            )
        x = tensor(values, gpu.float32)
        if x.shape != self.model.data[key].shape:
            raise ValueError("Invalid material field shape/value")
        lower = (
            float("-inf")
            if key in ("tri_poses", "tet_poses", "edge_rest_angle")
            else 0.0
        )
        validate_array(x, lower=lower)
        if key in ("tri_poses", "tet_poses") and len(x):
            error = gpu.zeros(1, dtype=gpu.int32)
            operation("validate_matrices")(x, error)
            if int(error.numpy()[0]):
                raise ValueError("Reference matrices must have positive determinant")
        start = int(self.header[FLOAT[key]])
        self.args[1][start : start + x.numel()].copy_(x.view(-1))
        self.model.data[key] = x.clone()
        self.material_revision += 1
        self.input_key = self.preparation.identify(
            self.model, self.args[2], self.initial_dt, self.cap
        )


class Simulation:
    def __init__(
        self,
        models,
        dt=1 / 240,
        sweeps=10,
        substeps=1,
        gravity=None,
        group_size=8,
        cache_slack=None,
        cache_capacity=0,
        batch_execution="serial",
        solver_options=None,
    ):
        models = list(models)
        if not models:
            raise ValueError("Need at least one world")
        if batch_execution not in ("serial", "concurrent"):
            raise ValueError("batch_execution must be serial or concurrent")
        self.batch_execution = batch_execution
        if len({m.length_unit for m in models}) != 1:
            raise ValueError("Simulation models must use the same length unit")
        self.length_unit = models[0].length_unit
        scale = models[0].units_per_meter
        gravity = (0, 0, -9.81 * scale) if gravity is None else gravity
        cache_slack = 0.001 * scale if cache_slack is None else cache_slack
        if not np.isfinite(dt) or dt <= 0 or min(sweeps, substeps, group_size) < 1:
            raise ValueError("Invalid step budget")
        if not np.isfinite(cache_slack) or cache_slack < 0 or cache_capacity < 0:
            raise ValueError("Invalid search cache settings")
        self.pipeline = "bsr-pcg"
        self.vertex_order = "original"
        self.cache_slack, self.cache_capacity = (
            float(cache_slack),
            int(cache_capacity),
        )
        self.dt, self.sweeps, self.substeps = (float(dt), int(sweeps), int(substeps))
        self.gravity, self.group_size = (gravity, int(group_size))
        from vertex_lab.common.preparation import Initialization

        self.preparation = Initialization()
        self.worlds = [
            World(m, dt=self.dt, gravity=gravity, preparation=self.preparation)
            for m in models
        ]
        if not self.worlds:
            raise ValueError("Need at least one world")
        self.time, self.failed = (0.0, False)
        self.graph = None
        from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg

        install_dual_state_local_pcg(self, **(solver_options or {}))
        self.preparation.finish()

    def _rebuild_solver(self):
        self.device_run = None
        from vertex_lab.solver.dual_state_local_pcg import rebuild_solver

        rebuild_solver(self)
        self.preparation.finish()

    def _group(self):
        from types import SimpleNamespace

        from vertex_lab.assembly.local import CompactLocal, PlaneStore
        from vertex_lab.contact.contact_state import ContactSlots
        from vertex_lab.solver.vertex_complete import VertexComplete

        buckets = defaultdict(list)
        for w in self.worlds:
            names = ["tri_indices", "edge_indices", "tet_indices"]
            if w.model.bodies:
                names += ["surface_tri_indices", "surface_edge_indices", "vertex_body"]
            if "excluded_body_pairs" in w.model.data:
                names.append("excluded_body_pairs")
            topology = concatenate(
                [tensor(w.model.data[name], gpu.int32).view(-1) for name in names]
            )
            signature = (
                tuple(b.mode for b in w.model.bodies),
                tuple(
                    (j.parent, j.child, j.kind, j.collide_connected)
                    for j in w.model.joints
                ),
            )
            key = layout(w) + signature
            candidates = buckets[key]
            for representative, group in candidates:
                if equal(topology, representative):
                    group.append(w)
                    break
            else:
                candidates.append((topology, [w]))
        self.graph = None
        self.groups, self.runtime_batches = ([], [])
        for worlds in (
            group for candidates in buckets.values() for _, group in candidates
        ):
            start = 0
            while start < len(worlds):
                size = (
                    1 << min(self.group_size, len(worlds) - start, 8).bit_length() - 1
                )
                group = worlds[start : start + size]
                start += size
                args = [gpu.stack([w.args[i] for w in group]) for i in range(7)]
                for i, w in enumerate(group):
                    w.args = [a[i] for a in args]
                batch = RuntimeBatch(
                    group,
                    args,
                    self.cache_slack,
                    self.cache_capacity,
                )
                if len(group[0].model.planes):
                    batch.plane_store = PlaneStore(batch)
                batch.contact_slots = ContactSlots(batch)
                local = CompactLocal(
                    group,
                    args,
                    batch.storage["count"],
                    plane_store=batch.plane_store,
                    contact_slots=batch.contact_slots,
                )
                batch.contact_slots.attach(local)
                batch.compact_local = local
                stages = dict(
                    local=local,
                    material_prepare=local.prepare,
                )
                batch.nonlocal_step = SimpleNamespace(
                    stages=stages, complete=VertexComplete(batch, local)
                )
                self.groups.append((group, args, stages))
                self.runtime_batches.append(batch)
        self._batch_streams = (
            [gpu.Stream() for _ in self.runtime_batches]
            if len(self.runtime_batches) > 1
            else []
        )

    def _advance(self):
        if any(w.model.contact.reference_area > 0 for w in self.worlds) and any(
            not hasattr(b.nonlocal_step, "trial") for b in self.runtime_batches
        ):
            raise RuntimeError("Area-weighted contact requires dual-state local PCG")
        if any(w.model.bodies for w in self.worlds) and any(
            not hasattr(b.nonlocal_step, "bodies") for b in self.runtime_batches
        ):
            raise RuntimeError(
                "Rigid models require install_dual_state_local_pcg before stepping"
            )
        if self.batch_execution == "serial" or len(self.runtime_batches) == 1:
            for _ in range(self.substeps):
                for (_, args, stages), batch in zip(self.groups, self.runtime_batches):
                    batch.nonlocal_step.advance(args, self.sweeps)
        else:
            caller = gpu.current_stream()
            # Join only after every independent chain has been enqueued. Each
            # chain owns its state, reductions and internal material streams.
            for (_, args, stages), batch, stream in zip(
                self.groups, self.runtime_batches, self._batch_streams
            ):
                stream.wait_stream(caller)
                with gpu.stream(stream):
                    for _ in range(self.substeps):
                        batch.nonlocal_step.advance(args, self.sweeps)
            for stream in self._batch_streams:
                caller.wait_stream(stream)

    def step(self):
        if getattr(self, "device_run", None) is not None:
            raise RuntimeError("Device graph owns this simulation; reset before step")
        if self.failed:
            raise RuntimeError("Simulation invalid after failed step; reset required")
        if any(
            (
                batch.compact_local.material_revisions
                != tuple((w.material_revision for w in batch.worlds))
                for batch in self.runtime_batches
            )
        ):
            if any(
                "dual_state_trial" in batch.storage for batch in self.runtime_batches
            ):
                raise RuntimeError(
                    "Reinstall dual-state local PCG after material changes"
                )
            recapture = self.graph is not None
            self._rebuild_solver()
            if recapture:
                self.enable_graph()
        begin = time.perf_counter()
        for batch in self.runtime_batches:
            batch.storage["count"][:, 2:].zero_()
        if self.graph is None:
            self._advance()
        else:
            self.graph.replay()
        gpu.current_stream().synchronize()
        elapsed = time.perf_counter() - begin
        statuses = np.concatenate(
            [batch.storage["count"].numpy()[:, 2] for batch in self.runtime_batches]
        )
        for status in statuses:
            if status & 32:
                self.failed = True
                raise RuntimeError(
                    "DAT reference geometry is not separating; anchor step rejected"
                )
            if status & 16:
                self.failed = True
                raise RuntimeError(
                    "Local PCG diagnostic failure; dual-state step rejected"
                )
            if status & 4:
                self.failed = True
                raise RuntimeError(
                    "Search cache capacity overflow; result invalid. Increase cache_capacity and reset."
                )
            if status & 1:
                self.failed = True
                raise RuntimeError(
                    "Contact/candidate capacity overflow; result invalid. Increase capacity and reset."
                )
            if status & 2:
                self.failed = True
                raise FloatingPointError("Nonfinite dynamic state; result invalid")
        self.time += self.dt * self.substeps
        return {
            "advance_seconds": elapsed,
            "complete_seconds": time.perf_counter() - begin,
            "world_substeps": len(self.worlds) * self.substeps,
            "physical_time": self.time,
        }

    def capture_run(self, *, controller=None, record=0):
        """Prepare an asynchronous device-owned multi-step graph."""
        from vertex_lab.solver.run import DeviceRun

        return DeviceRun(self, controller=controller, record=record)

    def capture_tensors(self):
        """Mutable state restored after graph preparation."""
        tensors = []
        for w in self.worlds:
            tensors.extend(
                w.args
                + [
                    w.velocity,
                    w.count,
                    w.keys,
                    w.degrees,
                    w.cursor,
                ]
            )
        for batch in self.runtime_batches:
            tensors.extend(
                (
                    value
                    for name, value in batch.storage.items()
                    if name.startswith(
                        ("plane_", "contact_slot_", "dual_state_", "outer_gate_")
                    )
                    or name
                    in {
                        "live_bsr_" + field
                        for field in (
                            "bits",
                            "degrees",
                            "rowptr",
                            "metadata",
                            "destinations",
                            "contact_sources",
                            "contact_ends",
                            "reserve",
                            "arena",
                            "bsr_arena",
                        )
                    }
                )
            )
            tensors.extend(
                (
                    value
                    for name, value in batch.storage.items()
                    if name.startswith(("grouped_", "search_"))
                )
            )
            cache = batch.nonlocal_step.retained_dat.batch.search_cache
            tensors.extend(
                [
                    cache.anchor,
                    cache.saved_settings,
                    cache.control,
                    cache.vertex_dirty,
                    cache.node_dirty,
                    cache.guard_partial,
                ]
            )
        return tensors

    def enable_graph(self):
        """Capture complete fixed steps without changing persistent state."""
        if getattr(self, "device_run", None) is not None:
            raise RuntimeError("Device graph already owns this simulation")
        tensors = self.capture_tensors()
        from vertex_lab.common.packing import snapshot_storages

        saved = snapshot_storages(tensors)
        stream = gpu.Stream()
        stream.wait_stream(gpu.current_stream())
        with gpu.stream(stream):
            self._advance()
        gpu.current_stream().wait_stream(stream)
        for t, x in saved:
            t.copy_(x)
        gpu.current_stream().synchronize()
        graph = gpu.Graph()
        with graph.capture():
            self._advance()
        for t, x in saved:
            t.copy_(x)
        self.graph = graph

    def replace_world(self, index, model, positions, velocities):
        """Explicit topology/material replacement; history cold-starts in that world."""
        if model.length_unit != self.length_unit:
            raise ValueError("Replacement model must preserve Simulation length unit")
        self.worlds[index] = World(
            model,
            positions,
            velocities,
            self.dt,
            self.gravity,
            vertex_order=self.vertex_order,
            preparation=self.preparation,
        )
        self._rebuild_solver()

    def reset(self):
        from vertex_lab.common.preparation import Initialization

        old = self.worlds
        self.preparation = Initialization()
        self.worlds = [
            World(
                w.model,
                *w.initial,
                self.dt,
                self.gravity,
                vertex_order=self.vertex_order,
                preparation=self.preparation,
            )
            for w in old
        ]
        self._rebuild_solver()
        self.failed = False
        self.time = 0.0
