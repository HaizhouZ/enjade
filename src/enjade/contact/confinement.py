"""Optional feasibility check on the current linearized normal contact rows."""

import warnings

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack

from enjade.common.fields import Field
from enjade.model.body_model import rotation


def certificate(jacobian, required_mm):
    """Find y >= 0 with J.T y = 0, sum(y) = 1 and y.T required > 0."""
    if not np.any(required_mm > 1e-6):
        return None
    count = len(required_mm)
    equality = vstack((jacobian.T, np.ones((1, count))), format="csr")
    equality.eliminate_zeros()
    equality = equality[np.diff(equality.indptr) != 0]
    result = linprog(-required_mm, A_eq=equality,
                     b_eq=np.r_[np.zeros(equality.shape[0]-1), 1.],
                     method="highs-ds", options={"primal_feasibility_tolerance": 1e-9})
    # An infeasible dual means there is no nonzero combination cancelling motion.
    if result.status == 2:
        return None
    if not result.success:
        warnings.warn(f"Contact feasibility check inconclusive: {result.message}", RuntimeWarning)
        return None
    y = np.maximum(0., result.x)
    if y @ required_mm > 1e-6 and np.max(abs(jacobian.T @ y), initial=0.) < 1e-8:
        return y
    return None


def contact_rows(world, cloth_only=False):
    """Collect live mesh and plane witnesses at committed positions, in millimetres."""
    model = world.model
    scale = 1000. / model.units_per_meter
    n = model.soft_vertex_count
    start = world.header[Field.particle_flags]
    free = (world.integers[start:start+n].numpy() & 1) != 0
    points = world.positions().astype(float)
    bodies = model.bodies
    dofs = world.body_dofs
    if bodies:
        start = world.header[Field.vertex_body]
        owner = world.integers[start:start+world.n].numpy()
        poses = world.body_pose.numpy().astype(float)
        basis = [p[3:].reshape(3, 3).T if dofs == 12 else rotation(p[3:]) for p in poses]
    mesh_width, plane_width = model.contact.widths()
    terms, required, labels = [], [], []

    def add(vertices, weights, normal, limit, label, local=None):
        row = len(required)
        for corner, (v, weight) in enumerate(zip(vertices, weights)):
            if v < 0 or weight == 0:
                continue
            axis = weight * normal
            point = points[v]
            if v < n:
                if free[v]:
                    terms.append((row, 3*v, axis))
            else:
                body = owner[v]
                center = poses[body, :3]
                if local is not None and corner in local:
                    point = center + basis[body] @ local[corner]
                if bodies[body].mode == "dynamic":
                    col = 3*n + dofs*body
                    terms.append((row, col, axis))
                    arm = (point-center)*scale
                    if dofs == 12:
                        # Affine increments span all linear maps of the current arm.
                        terms.append((row, col+3, np.outer(arm, axis).ravel()))
                    else:
                        terms.append((row, col+3, np.cross(arm, axis)))
            limit -= axis @ point
        required.append(limit*scale)
        labels.append(label)

    history = world.contact_history
    if history is not None:
        count = int(history.control[1].item())
        slots = history.rows[:count].numpy()
        slots = slots[slots >= 0]
        ids = history.ids.numpy()[:, slots].T
        weights = history.weights.numpy()[:, slots].T.astype(float)
        normals = history.state.numpy()[slots, 4:7].astype(float)
        data = history.data.numpy()[:, slots].T
        for vertices, w, normal, record in zip(ids, weights, normals, data):
            live = vertices[(vertices >= 0) & (w != 0)]
            if not len(live) or not np.any(normal):
                continue
            width = mesh_width
            if np.any(live < n) and np.any(live >= n):
                width = max(bodies[owner[v]].soft_contact_width for v in live if v >= n) or width
            local = None
            if model.analytic_collision:
                local = {j: record[20+3*j:23+3*j] for j in range(4) if record[16+j] > 0}
            if cloth_only and np.all(live >= n):
                width = 0.
            add(vertices, w, normal, float(record[15])-width, tuple(map(int, live)), local)

    if world.plane_history is not None:
        planes = world.plane_table.numpy().astype(float)
        start = world.header[Field.collision_thickness]
        thickness = world.scalars[start:start+world.n].numpy()
        state = world.plane_history.state.numpy() if model.analytic_collision else None
        for p, v in zip(*np.nonzero(world.plane_history.active.numpy())):
            local = None
            if state is not None and v >= n and state[p, v, 7] > 0:
                local = {0: state[p, v, 4:7]}
            boundary = planes[p, 3] + thickness[v]
            if cloth_only and v < n:
                boundary += .0005
            width = 0. if cloth_only and v >= n else plane_width
            add([v], [1.], planes[p, :3], boundary-width,
                (f"plane {p}", int(v)), local)

    rows, cols, values = [], [], []
    for i, start, block in terms:
        rows.extend([i]*len(block))
        cols.extend(range(start, start+len(block)))
        values.extend(block)
    J = coo_matrix((values, (rows, cols)), shape=(len(required), 3*n+dofs*len(bodies))).tocsr()
    return J, np.asarray(required), labels


class ConfinementMonitor:
    def __init__(self):
        self.previous = {}

    def check(self, index, world, cloth_only):
        J, required, labels = contact_rows(world, cloth_only)
        y = certificate(J, required)
        if y is None:
            self.previous.pop(index, None)
            return
        support = frozenset(labels[i] for i in np.flatnonzero(y > 1e-9))
        if self.previous.get(index) != support:
            self.previous[index] = support
            warnings.warn(
                f"Infeasible linearized contact constraints in world {index}: "
                f"minimum required relaxation {y @ required:.5g} mm after compliance. "
                f"Conflicting contacts {sorted(support, key=str)[:8]} ({len(support)} total).",
                RuntimeWarning, stacklevel=3,
            )
