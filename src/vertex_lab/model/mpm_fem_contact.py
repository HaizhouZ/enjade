"""MPM hexahedra and embedded surfaces in the existing joint FEM/rigid solve."""

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field

import numpy as np
import torch
from vertex_lab.model.model import Model, ContactSettings
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def refine_surface(vertices, triangles, spacing):
    """Resolve the supplied piecewise-linear surface at the grid length scale."""
    while True:
        edges = np.stack(
            [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]], axis=1
        )
        edges, inverse = np.unique(
            np.sort(edges.reshape(-1, 2), axis=1), axis=0, return_inverse=True
        )
        if np.linalg.norm(
            vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1
        ).max() <= spacing * (1 + 1e-6):
            return vertices, triangles
        ab, bc, ca = (inverse.reshape(-1, 3) + len(vertices)).T
        a, b, c = triangles.T
        triangles = np.concatenate(
            [np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]]
        ).astype(np.int32)
        vertices = np.concatenate(
            [vertices, (vertices[edges[:, 0]] + vertices[edges[:, 1]]) * 0.5]
        )


class MPMFEMContact:
    def __init__(
        self,
        mpm,
        surface_vertices,
        surface_triangles,
        bodies,
        *,
        fem=None,
        joints=(),
        contact=None,
        inner=5,
    ):
        raise NotImplementedError(
            "Condensed MPM coupling requires BSR assembly; native PCG has been removed"
        )
        if mpm.steps or mpm.graph is not None:
            raise ValueError("Attach FEM contact before stepping or capture")
        cfg = mpm.settings
        nn = cfg.nodes
        self.mpm = mpm
        self.nodes = nodes = nn**3
        from vertex_lab.model.mpm_lite import MPMLiquid, MPMSand

        self.particle_contacts = surface_vertices is None and surface_triangles is None
        if self.particle_contacts:
            if not isinstance(mpm.material, (MPMLiquid, MPMSand)):
                raise ValueError(
                    "Elastic MPM requires a closed material collision surface"
                )
            if fem is None and not bodies:
                raise ValueError(
                    "Particle contact requires FEM or rigid collision geometry"
                )
            vertices = mpm.x.detach().cpu().numpy().copy()
            triangles = np.empty((0, 3), np.int32)
        else:
            vertices = np.asarray(surface_vertices, np.float32).reshape(-1, 3)
            triangles = np.asarray(surface_triangles, np.int32).reshape(-1, 3)
            if not len(vertices) or not len(triangles):
                raise ValueError("A material collision surface is required")
            if (
                not np.isfinite(vertices).all()
                or np.any(triangles < 0)
                or np.any(triangles >= len(vertices))
            ):
                raise ValueError("Invalid collision surface")
            if (vertices < 0.5 * cfg.spacing).any() or (
                vertices >= (nn - 1.5) * cfg.spacing
            ).any():
                raise ValueError("Collision surface stencil leaves the grid")
            edges = np.sort(
                np.concatenate(
                    [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
                ),
                axis=1,
            )
            if np.any(np.unique(edges, axis=0, return_counts=True)[1] != 2):
                raise ValueError("Require a closed manifold elastic surface")
            vertices, triangles = refine_surface(vertices, triangles, cfg.spacing)
        self.surface_triangles = triangles.copy()
        self.surface = surface = len(vertices)
        coords = (
            np.indices((nn, nn, nn)).reshape(3, -1).T.astype(np.float32) * cfg.spacing
        )
        auxiliary_mass = mpm.material.density * cfg.spacing**3 / 8
        base = Model.mesh(
            np.concatenate([coords, vertices]),
            triangles + nodes,
            mass=auxiliary_mass,
            membrane=(0, 0, 0),
            bending=(0, 0),
            contact=contact
            or ContactSettings(
                radius=0.0005, margin=0.004, stiffness=1e4, beta=1e5, capacity=8192
            ),
            name="mpm_lite_fem_contact",
        )
        # Surface triangles are collision geometry, never a membrane material.
        sf, se = base.surface_triangles.copy(), base.surface_edges.copy()
        for name, width in (
            ("tri_indices", 3),
            ("tet_indices", 4),
            ("edge_indices", 4),
        ):
            base.data[name] = np.empty((0, width), np.int32)
        for name in (
            "tri_poses",
            "tri_materials",
            "tri_areas",
            "tet_poses",
            "tet_materials",
            "edge_bending_properties",
            "edge_rest_angle",
            "edge_rest_length",
        ):
            base.data[name] = base.data[name][:0].copy()
        base.data["particle_colors"][:] = 0
        self.fem_offset = nodes + surface
        self.fem_count = 0
        if fem is not None:
            fem.validate()
            if fem.length_unit != "m" or fem.bodies or fem.joints or len(fem.planes):
                raise ValueError(
                    "Attached FEM must be an independent metre-unit mesh without bodies, joints or planes"
                )
            if "surface_tri_indices" in fem.data or "dat_group" in fem.data:
                raise ValueError(
                    "Attached FEM must use its material boundary and independent vertices"
                )
            self.fem_count = len(fem.rest)
            base.rest = np.concatenate([base.rest, fem.rest])
            for key in tuple(base.data):
                value = fem.data[key].copy()
                if key in ("tri_indices", "tet_indices", "edge_indices"):
                    value[value >= 0] += self.fem_offset
                base.data[key] = np.concatenate([base.data[key], value])
            base.validate()
        model = base.with_bodies(bodies).with_joints(joints)
        model.data["surface_tri_indices"] = np.concatenate(
            [sf, model.surface_triangles]
        )
        model.data["surface_edge_indices"] = np.concatenate([se, model.surface_edges])
        model.data["collision_vertex_mask"] = np.r_[
            np.zeros(nodes, np.int32), np.ones(len(model.rest) - nodes, np.int32)
        ]
        model.data["dat_group"] = np.r_[
            np.zeros(nodes + surface, np.int32),
            np.arange(nodes + surface, len(model.rest), dtype=np.int32),
        ]
        self.simulation = Simulation(
            [model],
            dt=cfg.dt,
            sweeps=cfg.sweeps,
            gravity=cfg.gravity,
            cache_capacity=131072,
        )
        install_dual_state_local_pcg(
            self.simulation, inner=inner, residual_forwarding=False
        )
        self.world = w = self.simulation.worlds[0]
        self.batch = b = self.simulation.runtime_batches[0]
        self.pcg = pcg = b.compact_local.pcg
        self.ids = torch.empty((surface, 27), device="cuda", dtype=torch.int32)
        self.weights = torch.empty((surface, 27), device="cuda")
        self.diagonal = torch.zeros((nodes, 3, 3), device="cuda")
        self.cache = torch.empty(((nn - 1) ** 3, 90), device="cuda")
        self.surface_initial = torch.empty((surface, 3), device="cuda")
        self.proxy_mass = torch.full((surface,), auxiliary_mass, device="cuda")
        self.q = w.args[2]
        self.surface_positions = self.q[nodes : nodes + surface]
        self.fem_positions = self.q[self.fem_offset : self.fem_offset + self.fem_count]
        self.embedding = bind(
            load_kernel("model.mpm_fem.embedding_program"), scalars=(nn, cfg.spacing)
        )
        mu, lam = mpm.material.lame
        self.tangent = bind(
            load_kernel("model.mpm_fem.hex_tangent_program"),
            scalars=(nn, cfg.spacing, mu, lam),
        )
        self.condense = {
            mode: bind(
                load_kernel("model.mpm_fem.surface_condense_program", mode == "action"),
                scalars=(cfg.dt,),
            )
            for mode in ("init", "action")
        }
        self.accumulate = {
            mode: bind(
                load_kernel("model.mpm_fem.hex_accumulate_program", mode == "action"),
                scalars=(nn, cfg.spacing),
            )
            for mode in ("init", "action")
        }
        self.lift = bind(
            load_kernel("model.mpm_fem.lift_direction_program"), scalars=(nodes,)
        )
        self.products = load_kernel("model.mpm_fem.products_program")
        self.step_fraction = torch.ones(1, device="cuda")
        self.step_bound = bind(
            load_kernel("model.mpm_fem.hex_step_bound_program"),
            scalars=(nn, cfg.spacing),
        )
        self.scale_step = load_kernel("model.mpm_fem.scale_step_program")
        self.states = {
            mode: bind(
                load_kernel("model.mpm_fem.bridge_state_program", mode == "finish"),
                scalars=(
                    nn,
                    cfg.spacing,
                    cfg.dt,
                    cfg.boundary,
                    tuple(cfg.gravity)[0],
                    tuple(cfg.gravity)[1],
                    tuple(cfg.gravity)[2],
                ),
            )
            for mode in ("begin", "finish")
        }
        self.state_args = (
            w.args[0],
            w.args[1],
            self.q,
            w.velocity,
            w.target,
            mpm.grid_mass,
            mpm.grid_v,
            mpm.target,
            self.ids,
            self.weights,
            self.surface_initial,
            mpm.status,
            b.storage["count"],
        )
        pcg.extra_operator = self
        # Contact products are fully recomputed after elimination; native reduction
        # retains its allocated extent, which is at least the contiguous dot count.
        if (pcg.n + 127) // 128 > pcg.products_count:
            raise ValueError("Insufficient product extent for condensed operator")

    def _condense(self, mode):
        p, w = self.pcg, self.world
        target = w.args[1][
            w.header[Field.inertia] : w.header[Field.inertia] + 3 * w.n
        ].view(w.n, 3)
        self.condense[mode](
            self.ids,
            self.weights,
            p.residual if mode == "init" else p.action,
            p.inverse,
            p.direction,
            self.diagonal,
            self.proxy_mass,
            self.q[: p.n],
            target[: p.n],
            p.local.values["ContactH"],
        )
        self.accumulate[mode](
            w.args[0],
            self.mpm.stretch,
            self.cache,
            p.residual if mode == "init" else p.action,
            p.inverse,
            p.direction,
            self.diagonal,
        )
        self.products(
            p.direction, p.residual if mode == "init" else p.action, p.products
        )

    def initialize(self):
        self.diagonal.zero_()
        self.tangent(
            self.q, self.mpm.stretch, self.mpm.centers, self.cache, self.mpm.status
        )
        self._condense("init")

    def lift_direction(self):
        self.lift(self.ids, self.weights, self.pcg.direction)

    def action(self):
        self._condense("action")

    def limit_step(self):
        self.step_fraction.fill_(1)
        self.step_bound(
            self.q, self.world.args[3], self.mpm.centers, self.step_fraction
        )
        self.scale_step(self.world.args[3], self.pcg.displacement, self.step_fraction)

    def step(self):
        self.mpm.unload_grid()
        self.embedding(self.surface_positions, self.ids, self.weights, self.mpm.status)
        self.states["begin"](*self.state_args)
        self.simulation._advance()
        self.states["finish"](*self.state_args)
        m = self.mpm
        m.load_centers(m.grid_v, m.loaded)
        m.load(m.x, m.v, m.F, m.G, m.loaded, m.status)
        m.relax_material()
        if self.particle_contacts:
            # The accepted samples ARE particle positions. Both formulas are B*u;
            # publish one canonical result instead of accumulating FP32 drift.
            m.x.copy_(self.surface_positions)

    def state_tensors(self):
        b = self.batch
        tensors = list(self.world.args) + [self.world.velocity, self.world.target]
        tensors += [v for v in b.storage.values() if isinstance(v, torch.Tensor)]
        for obj in (
            b.search_cache,
            b.nonlocal_step,
            b.nonlocal_step.retained_dat,
            b.nonlocal_step.retained_dat.batch.search_cache,
            self,
        ):
            tensors += [v for v in vars(obj).values() if isinstance(v, torch.Tensor)]
        return tensors
