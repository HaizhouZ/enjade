"""Direct grid BSR against independent projected contact and Q1 Jacobians."""

# ruff: noqa: E402, E741
import sys

sys.path[:0] = ["src", "examples", "tests/performance", "tests/body"]
import numpy as np
import trimesh
from vertex_lab.model.mpm_lite import MPMLite, MPMSettings
from vertex_lab.model.body_model import BodyModel
from vertex_lab.model.model import ContactSettings, Model
from check_bsr_only import seed_contact_inputs
from vertex_lab.common.fields import Field

h = 0.1
nn = 8
particles = np.array(
    [[x, y, z] for x in (0.28, 0.32) for y in (0.28, 0.32) for z in (0.28, 0.32)],
    np.float32,
)
m = MPMLite(
    particles,
    0.04**3,
    settings=MPMSettings(
        nodes=nn, spacing=h, dt=1 / 240, sweeps=2, boundary=1, gravity=(0, 0, 0)
    ),
)
surf = trimesh.creation.box(extents=(0.08, 0.08, 0.08))
surf.apply_translation((0.3, 0.3, 0.3))
box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
body = BodyModel(
    box.vertices, box.faces, 0.1, np.eye(3) * 0.0002, translation=(0.3, 0.3, 0.15)
)
b = m.attach_fem_contact(
    surf.vertices,
    surf.faces,
    [body],
    fem=Model.mesh([[0.22, 0.24, 0.25]], mass=0.02),
    contact=ContactSettings(capacity=256),
    inner=5,
)
p = b.pcg
o = b.operator
s = o.data
m.unload_grid()
b.embedding(b.surface_positions, b.ids, b.weights, m.status)
o.begin()
# Uniform affine strain, including dependent vertices, at a frozen derivative point.
q = b.q.numpy()
full = s.grid_ids.numpy()
active = np.flatnonzero(full >= 0)
coords = (
    np.stack((full[active] // nn**2, full[active] // nn % nn, full[active] % nn), 1) * h
)
F = np.array([[1.01, 0.02, 0], [0, 0.99, 0.01], [0, 0, 1.02]])
q[active] = coords @ F.T
mapped = s.mapped.numpy()
weights = b.weights.numpy()
initial = b.surface_positions.numpy()
for point in range(b.surface):
    valid = mapped[point] >= 0
    q[b.nodes + point] = initial[point] + (
        (q[mapped[point, valid]] - coords[mapped[point, valid]])
        * weights[point, valid, None]
    ).sum(0)
b.q.copy_(q)
# One proxy-proxy and one proxy/body contact exercise B^T H_st B and cross blocks.
slots = b.batch.contact_slots.tensors
ids = np.array(
    [
        [b.nodes, b.nodes + 1, -1, -1],
        [b.nodes + 2, p.soft, -1, -1],
        [b.nodes + 3, b.fem_offset, -1, -1],
    ],
    np.int32,
)
ws = np.tile(np.array([1, -1, 0, 0], np.float32), (len(ids), 1))
slots["rows"][0, : len(ids)] = np.arange(len(ids), dtype=np.int32)
slots["ids"][0, :, : len(ids)] = ids.T.copy()
slots["weights"][0, :, : len(ids)] = ws.T.copy()
slots["keys"][0, 0, : len(ids)] = 1
slots["keys"][0, 1, : len(ids)] = np.arange(len(ids), dtype=np.int32)
slots["control"][0] = np.array([1, len(ids), len(ids), 1], np.int32)
slots["seen"][0, : len(ids)] = 1
b.batch.storage["count"][0, 1] = len(ids)
b.batch.storage["degrees"][0].copy_(
    np.r_[0, np.bincount(ids[ids >= 0], minlength=p.geometry_n)].astype(np.int32)
)
p.refresh_contacts()
for k in range(len(ids)):
    p.local.values["ContactResponse"][0, :, k] = np.array(
        [0.01, -0.02, 0.03, 2, 11], np.float32
    )
    p.local.values["ContactData"][0, 6:12, k] = np.array([1, 0, 0, 0, 0, 0], np.float32)
seed_contact_inputs(p)
p.local.contact_response_ready = True
p.initialize()
active_grid, soft, nodes = s.layout.numpy()
assert active_grid == len(active)
assert nodes == active_grid + b.fem_count + 2
bounds = p.operator.bounds.numpy()
assert bounds[-1] == 3 * nodes
assert np.all(np.diff(bounds) <= 288)
assert np.all(bounds % 3 == 0)
assert not hasattr(o, "source")
assert "coefficients" not in p.arrays
ndofs = 3 * nodes
expected = np.zeros((ndofs, ndofs))
force = np.zeros(ndofs)
integers = b.world.args[0].numpy()
scalars = b.world.args[1].numpy()
inertia = scalars[integers[Field.inertia] :][: 3 * b.world.n].reshape(-1, 3)
masses = m.grid_mass.numpy()[full[active]] / np.float32(m.settings.dt) ** 2
for node, mass in enumerate(masses):
    expected[3 * node : 3 * node + 3, 3 * node : 3 * node + 3] += mass * np.eye(3)
    force[3 * node : 3 * node + 3] += mass * (inertia[node] - q[node])
mass = (
    float(b.world.model.data["particle_mass"].numpy()[b.fem_offset])
    if "particle_mass" in b.world.model.data
    else 0.02
)
block = slice(3 * active_grid, 3 * active_grid + 3)
expected[block, block] += mass / np.float32(m.settings.dt) ** 2 * np.eye(3)
force[block] += (
    mass / np.float32(m.settings.dt) ** 2 * (inertia[b.fem_offset] - q[b.fem_offset])
)
body_mass = p.body_owner.mass_matrix.numpy()[0, :, 0]
expected[-6:-3, -6:-3] += body_mass[0] * np.eye(3)
expected[-3:, -3:] += body_mass[1:].reshape(3, 3)
pose = b.world.body_trial.numpy()[0]
force[-6:-3] += body_mass[0] * (p.body_owner.inertia.numpy()[0, 0, :3] - pose[:3])
for contact_ids, contact_weights in zip(ids, ws):
    J = np.zeros((3, ndofs))
    for vertex, weight in zip(contact_ids, contact_weights):
        if vertex < 0:
            continue
        if vertex == b.fem_offset:
            J[:, 3 * active_grid : 3 * active_grid + 3] += weight * np.eye(3)
        elif vertex < p.soft:
            point = vertex - b.nodes
            for part in range(4):
                node = mapped[point, part]
                if node >= 0:
                    J[:, 3 * node : 3 * node + 3] += (
                        weight * weights[point, part] * np.eye(3)
                    )
        else:
            lever = q[vertex] - pose[:3]
            x, y, z = lever
            J[:, -6:-3] += weight * np.eye(3)
            J[:, -3:] += weight * np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])
    expected += J.T @ np.diag([13.0, 2.0, 2.0]) @ J
    force += J.T @ np.array([0.01, -0.02, 0.03])
dofs = np.arange(ndofs)
variables = np.r_[active, [b.fem_offset], np.arange(p.soft, p.nodes)]
# Independent Q1 Jacobians, using the separately tested constitutive cache.

cache = b.cache.numpy()
stretch = m.stretch.numpy().reshape(-1, 3, 3)
gmap = s.grid_map.numpy()
centers = m.centers.numpy()
for cell in range((nn - 1) ** 3):
    if centers[cell, 1] <= 0:
        continue
    x, y, z = cell // (nn - 1) ** 2, cell // (nn - 1) % (nn - 1), cell % (nn - 1)
    J = np.zeros((9, len(dofs)))
    for corner in range(8):
        bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
        grid = ((x + bx) * nn + y + by) * nn + z + bz
        node = gmap[grid]
        if node < 0:
            continue
        col = np.flatnonzero(variables == node)[0]
        gradient = (
            stretch[cell].T @ np.array([2 * bx - 1, 2 * by - 1, 2 * bz - 1]) / (4 * h)
        )
        for k in range(3):
            J[3 * k : 3 * k + 3, 3 * col + k] = gradient
    expected += J.T @ cache[cell, 9:].reshape(9, 9) @ J
    force -= J.T @ cache[cell, :9]
from operator_oracle import matrix

actual = matrix(p).toarray()
rhs = o.data.rhs.numpy()[:ndofs]
print(
    "relative",
    np.linalg.norm(actual - expected) / np.linalg.norm(expected),
    "rhs",
    np.linalg.norm(rhs - force) / max(np.linalg.norm(force), 1e-15),
    "sym",
    np.max(abs(actual - actual.T)),
    flush=True,
)
np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=0.003)
np.testing.assert_allclose(rhs, force, rtol=3e-4, atol=1e-4)
assert not m.status.numpy().any()
print(
    "PASS direct projected operator and RHS, no proxy or empty solve rows", flush=True
)

# Exercise the actual GPU partitioner at its row limit and with highly skewed
# block counts. A rigid six-DOF unit must never straddle two CTAs.
from vertex_lab.aot.dispatch import kernel
from vertex_lab.common import runtime as gpu
from vertex_lab.common.launch import arguments_for

finish = kernel("model.mpm_bsr.finish_program")
for grid_count in (0, 1, 27, b.nodes - 1, b.nodes):
    soft_count = grid_count + b.fem_count
    node_count = soft_count + 2 * p.bodies
    s.layout.copy_(np.array([grid_count, soft_count, node_count], np.int32))
    for mode in ("uniform", "first", "last", "middle"):
        degrees = np.ones(node_count, dtype=np.int32)
        if mode != "uniform":
            at = {"first": 0, "last": node_count - 1, "middle": node_count // 2}[mode]
            degrees[at] = 1000000
        prefix = np.zeros(o.nodes + 1, np.int32)
        prefix[1 : node_count + 1] = degrees.cumsum()
        s.offsets.copy_(prefix)
        precondition = np.zeros((o.nodes, 3, 6), np.float32)
        precondition[:, :, 3:] = np.eye(3)
        p.operator.inverse.copy_(precondition.reshape(-1, 6))
        s.rhs.zero_()
        blocks = max(1, (node_count + 93) // 94)
        bounds = gpu.empty(blocks + 1, dtype=gpu.int32)
        values = s.named_values() | p.operator.named_values() | {"Bounds": bounds}
        finish(*arguments_for(finish, values))
        boundaries = bounds.numpy()
        assert boundaries[0] == 0 and boundaries[-1] == 3 * node_count
        assert np.all((np.diff(boundaries) >= 0) & (np.diff(boundaries) <= 288))
        assert np.all(boundaries % 3 == 0)
        rigid = boundaries[boundaries > 3 * soft_count]
        assert np.all((rigid - 3 * soft_count) % 6 == 0)
        assert not s.error.numpy().any()
print(
    "PASS GPU partitions cover every row, stay within CTA capacity and preserve rigid units"
)
