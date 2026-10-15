"""MPM hexahedra and embedded collision surfaces in the sole BSR joint solve."""

from vertex_lab.aot.dispatch import kernel
from vertex_lab.common import preparation as device
from vertex_lab.common import runtime as gpu
from vertex_lab.common.launch import arguments_for, bind
from vertex_lab.model.model import ContactSettings, Model
from vertex_lab.model.mpm_data import MpmSurface
from vertex_lab.model.preparation import (
    arange,
    broadcast,
    concatenate,
    mesh_geometry,
    offset_indices,
    operation,
    tensor,
    validate_array,
)
from vertex_lab.solver.runtime import Simulation


def refine_surface(vertices, triangles, spacing):
    """GPU subdivision; only allocation counts and validation flags reach host."""
    while True:
        metadata = gpu.zeros(3, dtype=gpu.int32)
        keys = gpu.empty((3 * len(triangles), 2), dtype=gpu.uint32)
        dummy = gpu.empty(0, dtype=gpu.int32)
        operation("mesh_edges", "keys")(
            triangles,
            keys,
            dummy,
            gpu.empty(3 * len(triangles), dtype=gpu.int32),
            dummy,
            gpu.empty((0, 2), dtype=gpu.int32),
            gpu.empty((0, 4), dtype=gpu.int32),
            gpu.zeros(1, dtype=gpu.int32),
        )
        representatives, inverse = device.unique(keys, metadata, 0)
        edges = int(metadata[:1].numpy()[0])
        fields = MpmSurface(
            positions=vertices,
            triangles=triangles,
            keys=keys,
            representatives=representatives[:edges],
            inverse=inverse,
            counts=gpu.zeros(edges, dtype=gpu.int32),
            metadata=metadata,
            output_positions=gpu.empty((0, 3)),
            output_triangles=gpu.empty((0, 3), dtype=gpu.int32),
        )
        for mode in ("counts", "inspect"):
            program = kernel("model.mpm_preparation.surface_program", mode)
            program(*arguments_for(program, fields, dict(spacing=spacing)))
        split, invalid = metadata[1:].numpy()
        if invalid:
            raise ValueError("Require a closed manifold elastic collision surface")
        if not split:
            return vertices, triangles
        fields.output_positions = gpu.empty((len(vertices) + edges, 3))
        fields.output_triangles = gpu.empty((4 * len(triangles), 3), dtype=gpu.int32)
        program = kernel("model.mpm_preparation.surface_program", "split")
        program(*arguments_for(program, fields, dict(spacing=spacing)))
        vertices, triangles = fields.output_positions, fields.output_triangles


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
        if mpm.steps or mpm.graph is not None:
            raise ValueError("Attach FEM contact before stepping or capture")
        from vertex_lab.model.mpm_lite import MPMLiquid, MPMSand

        cfg = mpm.settings
        self.mpm = mpm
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
            vertices = mpm.x.clone()
            triangles = gpu.empty((0, 3), dtype=gpu.int32)
        else:
            if surface_vertices is None or surface_triangles is None:
                raise ValueError("Provide both surface positions and triangles")
            vertices = tensor(surface_vertices, gpu.float32).view(-1, 3)
            triangles = tensor(surface_triangles, gpu.int32).view(-1, 3)
            if not len(vertices) or not len(triangles):
                raise ValueError("A material collision surface is required")
            validate_array(
                vertices, lower=0.5 * cfg.spacing, upper=(cfg.nodes - 1.5) * cfg.spacing
            )
            # Validate connectivity before any device dereference.
            error = gpu.zeros(1, dtype=gpu.int32)
            operation("validate_indices")(triangles, error, len(vertices), 0)
            if int(error.numpy()[0]):
                raise ValueError("Invalid collision surface indices")
            vertices, triangles = refine_surface(vertices, triangles, cfg.spacing)
        self.surface_triangles = triangles.clone()
        self.surface = surface = len(vertices)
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
        self.fem_count = 0 if fem is None else len(fem.rest)
        properties = gpu.device_properties(mpm.x.device)
        blocks = properties.multi_processor_count * min(
            3, properties.max_threads_per_sm // 288
        )
        available = 94 * blocks - self.fem_count - 2 * len(bodies) - 2
        if available < 1:
            raise ValueError(
                "Independent FEM and rigid DOFs exceed cooperative PCG capacity"
            )
        self.nodes = nodes = min(cfg.nodes**3, 64 * len(mpm.x), available)
        auxiliary_mass = mpm.parameters[3:4]
        base = Model.mesh(
            concatenate([gpu.zeros((nodes, 3)), vertices]),
            mass=broadcast(auxiliary_mass, nodes + surface).view(nodes + surface),
            contact=contact
            or ContactSettings(
                radius=0.0005, margin=0.004, stiffness=1e4, beta=1e5, capacity=8192
            ),
            name="mpm_lite_fem_contact",
        )
        surface_edges = mesh_geometry(
            vertices, triangles, gpu.empty((0, 4), dtype=gpu.int32)
        )["edge_indices"]
        sf, se = offset_indices(triangles, nodes), offset_indices(surface_edges, nodes)
        self.fem_offset = nodes + surface
        if fem is not None:
            base.rest = concatenate([base.rest, fem.rest])
            for name in tuple(base.data):
                value = tensor(fem.data[name])
                if name in ("tri_indices", "tet_indices", "edge_indices"):
                    value = offset_indices(value, self.fem_offset)
                base.data[name] = concatenate([base.data[name], value])
        model = base.with_bodies(bodies).with_joints(joints)
        model.data["surface_tri_indices"] = concatenate([sf, model.surface_triangles])
        model.data["surface_edge_indices"] = concatenate([se, model.surface_edges])
        model.data["collision_vertex_mask"] = concatenate(
            [
                gpu.zeros(nodes, dtype=gpu.int32),
                gpu.ones(len(model.rest) - nodes, dtype=gpu.int32),
            ]
        )
        model.data["dat_group"] = concatenate(
            [
                gpu.zeros(nodes + surface, dtype=gpu.int32),
                offset_indices(
                    arange(len(model.rest) - nodes - surface).view(-1, 1),
                    nodes + surface,
                ).view(-1),
            ]
        )
        self.ids = gpu.empty((surface, 4), dtype=gpu.int32)
        self.weights = gpu.empty((surface, 4))
        self.cache = gpu.empty(((cfg.nodes - 1) ** 3, 90))
        self.surface_initial = gpu.empty((surface, 3))
        self.embedding = bind(
            kernel("model.mpm_fem.embedding_program"), scalars=(cfg.nodes, cfg.spacing)
        )
        self.simulation = Simulation(
            [model],
            dt=cfg.dt,
            sweeps=cfg.sweeps,
            gravity=cfg.gravity,
            cache_capacity=131072,
            solver_options=dict(
                inner=inner,
                residual_forwarding=False,
                assembly_factory=self.build_assembly,
            ),
        )
        self.load = mpm.load
        self.load_args = (mpm.x, mpm.v, mpm.F, mpm.G, mpm.loaded, mpm.status)
        if self.particle_contacts:
            self.load = bind(
                kernel(
                    "model.mpm_kernels.load_program",
                    isinstance(mpm.material, MPMLiquid),
                    True,
                ),
                scalars=(cfg.nodes - 1, cfg.spacing, cfg.dt),
            )
            self.load_args += (self.surface_positions,)

    def build_assembly(self, pcg):
        from vertex_lab.model.mpm_solver import MpmBSR

        self.pcg = pcg
        self.batch = pcg.batch
        self.world = pcg.batch.worlds[0]
        self.q = self.world.args[2]
        self.surface_positions = self.q[self.nodes : self.nodes + self.surface]
        self.fem_positions = self.q[self.fem_offset : self.fem_offset + self.fem_count]
        self.operator = MpmBSR(self)
        return self.operator

    def step(self):
        m = self.mpm
        with gpu.trace("stage/mpm/transfer_in"):
            m.unload_grid()
            self.embedding(self.surface_positions, self.ids, self.weights, m.status)
            self.operator.begin()
        self.simulation._advance()
        with gpu.trace("stage/mpm/transfer_out"):
            self.operator.finish()
            m.load_centers(m.grid_v, m.loaded)
            self.load(*self.load_args)
            m.relax_material()
            self.operator.call("status")

    def state_tensors(self):
        return [*self.simulation.capture_tensors(), *self.operator.tensors]
