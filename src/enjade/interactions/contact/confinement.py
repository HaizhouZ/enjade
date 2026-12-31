"""Optional feasibility check on the current linearized normal contact rows."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from kCuteDSL.core import allow_host_comm
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack

from enjade.core.fields.spec import Field
from enjade.core.layout.body_model import rotation

if TYPE_CHECKING:
    from enjade.core.capabilities import ConfinementWorld

type ContactLabel = tuple[int, ...] | tuple[str, int]


def certificate(
    jacobian: csr_matrix[np.float64], required_mm: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Find y >= 0 with J.T y = 0, sum(y) = 1 and y.T required > 0."""
    if not np.any(required_mm > 1e-6):
        return None
    count = len(required_mm)
    equality = vstack((jacobian.T, csr_matrix(np.ones((1, count)))), format="csr")
    equality.eliminate_zeros()
    equality = equality[np.diff(equality.indptr) != 0]
    result = linprog(
        -required_mm,
        A_eq=equality,
        b_eq=np.r_[np.zeros(equality.shape[0] - 1), 1.0],
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-9},
    )
    # An infeasible dual means there is no nonzero combination cancelling motion.
    if result.status == 2:
        return None
    if not result.success:
        warnings.warn(
            f"Contact feasibility check inconclusive: {result.message}", RuntimeWarning
        )
        return None
    assert result.x is not None
    y = np.maximum(0.0, result.x)
    if (
        y @ required_mm > 1e-6
        and np.max(np.abs(np.asarray(jacobian.T @ y, dtype=np.float64)), initial=0.0)
        < 1e-8
    ):
        return y
    return None


def contact_rows(
    world: ConfinementWorld, cloth_only: bool = False
) -> tuple[csr_matrix[np.float64], NDArray[np.float64], list[ContactLabel]]:
    """Collect live mesh and plane witnesses at committed positions, in millimetres."""
    model = world.model
    scale = 1000.0 / model.units_per_meter
    n = model.soft_vertex_count
    start = world.header[Field.particle_flags]
    with allow_host_comm(
        reason="Reconstruct contact rows for host confinement diagnostics"
    ):
        free = (world.integers[start : start + n].numpy(expected=np.int32) & 1) != 0
    points = world.positions().astype(np.float64)
    bodies = model.bodies
    dofs = world.body_dofs
    owner = np.empty((0,), dtype=np.int32)
    poses = np.empty((0, 0), dtype=np.float64)
    basis: list[NDArray[np.float32 | np.float64]] = []
    if bodies:
        start = world.header[Field.vertex_body]
        with allow_host_comm(
            reason="Reconstruct contact rows for host confinement diagnostics"
        ):
            owner = world.integers[start : start + world.n].numpy(expected=np.int32)
            poses = world.body_pose.numpy(expected=np.float32).astype(np.float64)
        basis = [
            p[3:].reshape(3, 3).T if dofs == 12 else rotation(p[3:]) for p in poses
        ]
    mesh_width, plane_width = model.contact.widths()
    terms: list[tuple[int, int, NDArray[np.float64]]] = []
    required: list[float] = []
    labels: list[ContactLabel] = []

    def add(
        vertices: Sequence[int] | NDArray[np.int32],
        weights: Sequence[float] | NDArray[np.float64],
        normal: NDArray[np.float64],
        limit: float,
        label: ContactLabel,
        local: Mapping[int, NDArray[np.float32] | NDArray[np.float64]] | None = None,
    ) -> None:
        row = len(required)
        for corner, (v, weight) in enumerate(zip(vertices, weights)):
            if v < 0 or weight == 0:
                continue
            axis = weight * normal
            point = points[v]
            if v < n:
                if free[v]:
                    terms.append((row, 3 * v, axis))
            else:
                body = int(owner[v])
                center = poses[body, :3]
                if local is not None and corner in local:
                    point = center + basis[body] @ local[corner]
                if bodies[body].mode == "dynamic":
                    col = 3 * n + dofs * body
                    terms.append((row, col, axis))
                    arm = (point - center) * scale
                    if dofs == 12:
                        # Affine increments span all linear maps of the current arm.
                        terms.append((row, col + 3, np.outer(arm, axis).ravel()))
                    else:
                        terms.append(
                            (
                                row,
                                col + 3,
                                np.asarray(np.cross(arm, axis), dtype=np.float64),
                            )
                        )
            limit -= axis @ point
        required.append(limit * scale)
        labels.append(label)

    history = world.contact_history
    if history is not None:
        with allow_host_comm(
            reason="Reconstruct contact rows for host confinement diagnostics"
        ):
            count = int(history.control[1].item())
            slots = history.rows[:count].numpy(expected=np.int32)
        slots = slots[slots >= 0]
        with allow_host_comm(
            reason="Reconstruct contact rows for host confinement diagnostics"
        ):
            ids = history.ids.numpy(expected=np.int32)[:, slots].T
            weights = history.weights.numpy(expected=np.float32)[:, slots].T.astype(
                np.float64
            )
            normals = history.state.numpy(expected=np.float32)[slots, 4:7].astype(
                np.float64
            )
            data = history.data.numpy(expected=np.float32)[:, slots].T
        for vertices, w, normal, record in zip(ids, weights, normals, data):
            live: NDArray[np.int32] = vertices[(vertices >= 0) & (w != 0)]
            if not len(live) or not np.any(normal):
                continue
            width = mesh_width
            if np.any(live < n) and np.any(live >= n):
                width = (
                    max(
                        bodies[int(owner[v])].soft_contact_width
                        for v in map(int, live)
                        if v >= n
                    )
                    or width
                )
            local = None
            if model.analytic_collision:
                local = {
                    j: record[20 + 3 * j : 23 + 3 * j]
                    for j in range(4)
                    if record[16 + j] > 0
                }
            if cloth_only and np.all(live >= n):
                width = 0.0
            add(
                vertices,
                w,
                normal,
                float(record[15]) - width,
                tuple(map(int, live)),
                local,
            )

    if world.plane_history is not None:
        with allow_host_comm(
            reason="Reconstruct contact rows for host confinement diagnostics"
        ):
            planes = world.plane_table.numpy(expected=np.float32).astype(np.float64)
        start = world.header[Field.collision_thickness]
        with allow_host_comm(
            reason="Reconstruct contact rows for host confinement diagnostics"
        ):
            thickness = world.scalars[start : start + world.n].numpy(
                expected=np.float32
            )
            state = (
                world.plane_history.state.numpy(expected=np.float32)
                if model.analytic_collision
                else None
            )
        with allow_host_comm(
            reason="Reconstruct contact rows for host confinement diagnostics"
        ):
            plane_indices, vertex_indices = np.nonzero(
                world.plane_history.active.numpy(expected=np.int32)
            )
        for p, v in zip(plane_indices, vertex_indices, strict=True):
            local = None
            if state is not None and v >= n and state[p, v, 7] > 0:
                local = {0: state[p, v, 4:7]}
            boundary = planes[p, 3] + thickness[v]
            if cloth_only and v < n:
                boundary += 0.0005
            width = 0.0 if cloth_only and v >= n else plane_width
            add(
                [int(v)],
                [1.0],
                planes[p, :3],
                boundary - width,
                (f"plane {p}", int(v)),
                local,
            )

    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    for i, start, block in terms:
        rows.extend([i] * len(block))
        cols.extend(range(start, start + len(block)))
        values.extend(block)
    J = coo_matrix(
        (np.asarray(values), (np.asarray(rows), np.asarray(cols))),
        shape=(len(required), 3 * n + dofs * len(bodies)),
    ).tocsr()
    return J, np.asarray(required), labels


class ConfinementMonitor:
    def __init__(self):
        self.previous: dict[int, frozenset[ContactLabel]] = {}

    def check(self, index: int, world: ConfinementWorld, cloth_only: bool) -> None:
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
                RuntimeWarning,
                stacklevel=3,
            )
