# ruff: noqa: E741
"""Continuous deformable simulation. Numerical device work is TileLang.

Torch owns storage/transfers and stream submission only. No Newton/Warp runtime.
"""

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field

from collections import defaultdict
import copy
import time
import numpy as np
import torch
from vertex_lab.common.packing import pack, FLOAT
from vertex_lab.model.model import Model
from vertex_lab.contact.morton import build_tree
from vertex_lab.solver.runtime_batch import RuntimeBatch, layout


def device(x, dtype=None):
    return torch.as_tensor(np.array(x), dtype=dtype, device="cuda")


class World:
    def __init__(
        self,
        model: Model,
        positions=None,
        velocities=None,
        dt=1 / 240,
        gravity=None,
        sparse_apply=False,
        compact_assembly=False,
        vertex_order="original",
    ):
        self.sparse_apply = bool(sparse_apply)
        self.material_revision = 0
        self.model = model.clone()
        self.model.validate()
        from vertex_lab.common.packing import reorder_model

        self.vertex_order = vertex_order
        model, self.storage_order, self.public_order = reorder_model(
            model, vertex_order
        )
        self.n = len(model.rest)
        self.nc = int(model.data["particle_colors"].max()) + 1
        self.cap = model.contact_capacity
        self.blocks = max(
            1,
            (np.bincount(model.data["particle_colors"]).max() + 39) // 40,
            (self.n + 319) // 320,
        )
        q_public = np.array(
            self.model.rest if positions is None else positions, dtype=np.float32
        )
        v_public = (
            np.zeros_like(q_public)
            if velocities is None
            else np.array(velocities, dtype=np.float32)
        )
        if (
            q_public.shape != (self.n, 3)
            or v_public.shape != q_public.shape
            or (not np.isfinite(q_public).all())
            or (not np.isfinite(v_public).all())
        ):
            raise ValueError("Invalid initial state")
        if model.bodies and (
            not np.array_equal(q_public, self.model.rest) or np.any(v_public)
        ):
            raise ValueError(
                "Set rigid initial poses/velocities in BodyModel, not proxy arrays"
            )
        q = q_public[self.storage_order].copy()
        vel = v_public[self.storage_order].copy()
        a = copy.deepcopy(model.data)
        a["surface_tri_indices"] = model.collision_triangles.copy()
        a["surface_edge_indices"] = model.collision_edges.copy()
        a["collision_vertex_mask"] = model.collision_vertex_mask
        if model.contact.reference_area > 0:
            from vertex_lab.contact.contact_state import build_contact_areas

            area, component = build_contact_areas(model)
            a.update(
                contact_area=area,
                contact_component=component,
                contact_area_enabled=True,
            )
        a.update(
            reference=q.copy(),
            old_q=q.copy(),
            inertia=q.copy(),
            dt=np.float32(dt),
            length_scale=np.float32(model.units_per_meter),
            dat_eps=np.float32(model.contact.dat_epsilon),
            dat_gamma=np.float32(model.contact.dat_gamma),
            dat_candidates=np.zeros((self.cap, 5), np.int32),
            contact_ids=np.zeros((self.cap, 4), np.int32),
            contact_weights=np.zeros((self.cap, 4), np.float32),
            contact_normals=np.zeros((self.cap, 3), np.float32),
            contact_params=np.zeros((self.cap, 7), np.float32),
            contact_slip_offset=np.zeros((self.cap, 3), np.float32),
        )
        if model.joints:
            mask = np.zeros((len(model.bodies), len(model.bodies)), np.int32)
            for joint in model.joints:
                if joint.parent >= 0 and not joint.collide_connected:
                    mask[joint.parent, joint.child] = mask[
                        joint.child, joint.parent
                    ] = 1
            a["body_collision_filter"] = mask
        ints, floats = pack(a, tet_state=compact_assembly)
        if model.analytic_collision:
            from vertex_lab.model.primitive import pack_geometry

            ints, floats = pack_geometry(model, ints, floats)
            from vertex_lab.common.fields import ShapeField

            feature_base = int(ints[ints[Field.contact_features] + 2])
            shape_count = int(ints[ints[Field.shape_geometry] + ShapeField.count])
            if feature_base + shape_count >= 2**31:
                raise ValueError("Contact feature IDs exceed int32")
        ints[2:4] = 0
        self.header = ints[:65].copy()
        self.ni, self.nf = (len(ints), len(floats))
        self.args = [
            device(ints),
            device(floats),
            device(q),
            torch.zeros((self.n, 3), device="cuda"),
            torch.ones(self.n, device="cuda"),
            torch.zeros((self.cap, 3), device="cuda"),
            torch.zeros(self.cap, device="cuda"),
        ]
        self.velocity = device(vel)
        self.force = torch.zeros_like(self.velocity)
        self.target = device(q)
        self.gravity = device(
            (0, 0, -9.81 * model.units_per_meter) if gravity is None else gravity,
            dtype=torch.float32,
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
            dtype=torch.float32,
        )
        self.count = torch.zeros(3, dtype=torch.int32, device="cuda")
        self.keys = torch.full((self.cap, 2), -1, dtype=torch.int32, device="cuda")
        self.degrees = torch.zeros(self.n + 1, dtype=torch.int32, device="cuda")
        self.cursor = torch.zeros(self.n, dtype=torch.int32, device="cuda")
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
                tree, levels = build_tree(model.rest, primitives)
                nn = len(tree)
                nodes = device(tree)
                bounds = torch.empty((nn, 2, 3), device="cuda")
                refits = [
                    (
                        bind(
                            load_kernel(
                                "contact.spatial.refit_program", kind, i == 0, 128
                            ),
                            views={
                                0: (1, self.ni),
                                1: (1, self.nf),
                                2: (1, self.n, 3),
                                3: (1, nn, 4),
                                4: (1, len(ids)),
                                5: (1, nn, 2, 3),
                            },
                        ),
                        device(ids),
                    )
                    for i, ids in enumerate(levels)
                ]
                query = None
                self.trees.append((nodes, bounds, refits, query))
                self.tree_specs.append((kind, nn, tuple((len(ids) for ids in levels))))
        self.initial = (q_public.copy(), vel[self.public_order].copy())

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
            name: getattr(self, "joint_" + name).detach().cpu().numpy().copy()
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
            name: getattr(self, "body_" + name).detach().cpu().numpy().copy()
            for name in ("pose", "trial", "anchor", "velocity", "rotation_rate")
        }

    def contact_snapshot(self):
        """Explicit diagnostic export; no compatibility rows in the GPU sweep."""
        from vertex_lab.common.packing import INT

        integers = self.args[0].cpu().numpy()
        floats = self.args[1].cpu().numpy()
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
            keys=self.keys[:count].cpu().numpy().copy(),
            ids=field("contact_ids", 4, True),
            weights=field("contact_weights", 4),
            normals=field("contact_normals", 3),
            params=field("contact_params", 7),
            slip=field("contact_slip_offset", 3),
            lam=self.args[5][:count].cpu().numpy().copy(),
            stiffness=self.args[6][:count].cpu().numpy().copy(),
        )
        if hasattr(self, "contact_slot_rows"):
            slots = self.contact_slot_rows[:count].long()

            def selected(name):
                return (
                    getattr(self, "contact_slot_" + name)[:, slots]
                    .T.cpu()
                    .numpy()
                    .copy()
                )

            data = selected("data")
            state = self.contact_slot_state[slots].cpu().numpy().copy()
            out.update(
                keys=selected("keys"),
                ids=selected("ids"),
                weights=selected("weights"),
                normals=state[:, 4:7],
                lam=state[:, :3],
                stiffness=state[:, 3],
            )
            settings = self.settings.cpu().numpy()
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
                area = self.contact_slot_area_weight[slots].cpu().numpy()
                out["lam"] *= area[:, None]
                out["stiffness"] *= area
                params[:, [0, 2, 6]] *= area[:, None]
        if hasattr(self, "plane_state"):
            active = self.plane_active.cpu().numpy()
            planes, vertices = np.nonzero(active)
            total = len(vertices)
            table = self.plane_table.cpu().numpy()
            state = self.plane_state.cpu().numpy()
            depth = self.plane_depth.cpu().numpy()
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
        return self.args[2].detach().cpu().numpy()[self.public_order].copy()

    def velocities(self):
        return self.velocity.detach().cpu().numpy()[self.public_order].copy()

    def set_kinematics(self, positions, velocities):
        """Set public-ID state before stepping; internal device arrays use storage IDs."""
        q, v = (np.asarray(positions, np.float32), np.asarray(velocities, np.float32))
        if (
            q.shape != (self.n, 3)
            or v.shape != q.shape
            or (not np.isfinite(q).all())
            or (not np.isfinite(v).all())
        ):
            raise ValueError("Invalid kinematics")
        self.args[2].copy_(device(q[self.storage_order]))
        self.velocity.copy_(device(v[self.storage_order]))

    def set_forces(self, forces):
        x = np.asarray(forces, dtype=np.float32)
        if x.shape != (self.n, 3) or not np.isfinite(x).all():
            raise ValueError("Invalid external force")
        self.force.copy_(device(x[self.storage_order]))

    def set_targets(self, positions):
        x = np.asarray(positions, dtype=np.float32)
        if x.shape != (self.n, 3) or not np.isfinite(x).all():
            raise ValueError("Invalid targets")
        self.target.copy_(device(x[self.storage_order]))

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
                dtype=torch.float32,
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
        x = np.asarray(values, np.float32)
        if x.shape != self.model.data[key].shape or not np.isfinite(x).all():
            raise ValueError("Invalid material field shape/value")
        if key in ("tri_poses", "tet_poses") and np.any(np.linalg.det(x) <= 0):
            raise ValueError("Reference matrices must have positive determinant")
        if key not in ("tri_poses", "tet_poses", "edge_rest_angle") and np.any(x < 0):
            raise ValueError("Negative material coefficient")
        start = int(self.header[FLOAT[key]])
        self.args[1][start : start + x.size].copy_(device(x.ravel()))
        self.model.data[key] = x.copy()
        self.material_revision += 1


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
        self.pipeline = "compact2"
        self.contact_storage = "slots"
        self.nonlocal_pipeline = True
        self.search_reuse = self.local_dat = self.fused_history = True
        self.sparse_apply = self.dat_fused = False
        self.vertex_order = "original"
        self.local_schedule = "contiguous"
        self.cache_slack, self.cache_capacity = (
            float(cache_slack),
            int(cache_capacity),
        )
        self.dt, self.sweeps, self.substeps = (float(dt), int(sweeps), int(substeps))
        self.gravity, self.group_size = (gravity, int(group_size))
        self.worlds = [
            World(
                m, dt=self.dt, gravity=gravity, sparse_apply=True, compact_assembly=True
            )
            for m in models
        ]
        if not self.worlds:
            raise ValueError("Need at least one world")
        if any((not w.trees for w in self.worlds)):
            raise ValueError("Baseline requires self-contact search topology")
        self.time, self.failed = (0.0, False)
        self._group()

    def _group(self):
        import hashlib
        from vertex_lab.assembly.local import CompactLocal
        from vertex_lab.contact.contact_state import ContactSlots
        from vertex_lab.assembly.local import PlaneStore
        from vertex_lab.contact.pipeline import LocalDAT
        from vertex_lab.contact.pipeline import NonlocalPipeline
        from vertex_lab.contact.contact_state import NonlocalRefresh

        buckets = defaultdict(list)
        for w in self.worlds:
            if not w.trees:
                raise ValueError("Baseline requires self-contact search topology")
            digest = hashlib.sha256()
            for name in (
                "tri_indices",
                "edge_indices",
                "tet_indices",
                "particle_colors",
            ):
                digest.update(w.model.data[name].tobytes())
            if w.model.bodies:
                for name in (
                    "surface_tri_indices",
                    "surface_edge_indices",
                    "vertex_body",
                ):
                    digest.update(w.model.data[name].tobytes())
                digest.update(str([b.mode for b in w.model.bodies]).encode())
                digest.update(
                    str(
                        [
                            (j.parent, j.child, j.kind, j.collide_connected)
                            for j in w.model.joints
                        ]
                    ).encode()
                )
            buckets[layout(w) + (digest.digest(),)].append(w)
        self.graph = None
        self.groups, self.runtime_batches = ([], [])
        for key, worlds in buckets.items():
            n, ni, nf, cap, nc = key[:5]
            start = 0
            while start < len(worlds):
                size = (
                    1 << min(self.group_size, len(worlds) - start, 8).bit_length() - 1
                )
                group = worlds[start : start + size]
                start += size
                args = [torch.stack([w.args[i] for w in group]) for i in range(7)]
                for i, w in enumerate(group):
                    w.args = [a[i] for a in args]
                batch = RuntimeBatch(
                    group,
                    args,
                    True,
                    self.cache_slack,
                    self.cache_capacity,
                    compact_assembly=True,
                    nonlocal_pipeline=True,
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
                    contact_prepare=local.refresh,
                    dat=LocalDAT(len(group), n, ni, nf, cap),
                    apply=local.apply,
                    prediction_apply=local.prediction_apply,
                )
                batch.search_cache.grouped.build_geometry(
                    stages["dat"].geometry, batch.contact_slots
                )
                stages["dat"].prepared = True
                batch.nonlocal_step = NonlocalPipeline(batch, stages)
                batch.nonlocal_refresh = NonlocalRefresh(batch)
                self.groups.append((group, args, stages, nc))
                self.runtime_batches.append(batch)
        self._batch_streams = (
            [torch.cuda.Stream() for _ in self.runtime_batches]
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
                for (_, args, stages, nc), batch in zip(
                    self.groups, self.runtime_batches
                ):
                    batch.nonlocal_step.advance(args, nc, self.sweeps)
        else:
            caller = torch.cuda.current_stream()
            # Join only after every independent chain has been enqueued. Each
            # chain owns its state, reductions and internal material streams.
            for (_, args, stages, nc), batch, stream in zip(
                self.groups, self.runtime_batches, self._batch_streams
            ):
                stream.wait_stream(caller)
                with torch.cuda.stream(stream):
                    for _ in range(self.substeps):
                        batch.nonlocal_step.advance(args, nc, self.sweeps)
            for stream in self._batch_streams:
                caller.wait_stream(stream)

    def step(self):
        if self.failed:
            raise RuntimeError("Simulation invalid after failed step; reset required")
        if self.pipeline == "compact2" and any(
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
            self._group()
            if recapture:
                self.enable_graph()
        begin = time.perf_counter()
        for batch in self.runtime_batches:
            batch.storage["count"][:, 2:].zero_()
        if self.graph is None:
            self._advance()
        else:
            self.graph.replay()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        statuses = np.concatenate(
            [
                batch.storage["count"].cpu().numpy()[:, 2]
                for batch in self.runtime_batches
            ]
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

    def enable_graph(self):
        """Capture fixed-capacity complete steps; preserve state during warmup/capture."""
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
                    if name.startswith(("plane_", "contact_slot_", "dual_state_"))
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
            if self.nonlocal_pipeline:
                tensors.extend(
                    (
                        value
                        for name, value in batch.storage.items()
                        if name.startswith(("grouped_", "search_"))
                    )
                )
                cache = batch.search_cache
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
        from vertex_lab.common.packing import snapshot_storages

        saved = snapshot_storages(tensors)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._advance()
        torch.cuda.current_stream().wait_stream(stream)
        for t, x in saved:
            t.copy_(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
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
            sparse_apply=True,
            compact_assembly=True,
            vertex_order=self.vertex_order,
        )
        self._group()

    def reset(self):
        old = self.worlds
        self.worlds = [
            World(
                w.model,
                *w.initial,
                self.dt,
                self.gravity,
                sparse_apply=True,
                compact_assembly=True,
                vertex_order=self.vertex_order,
            )
            for w in old
        ]
        self._group()
        self.failed = False
        self.time = 0.0
