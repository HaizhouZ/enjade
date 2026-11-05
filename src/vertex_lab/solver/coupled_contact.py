"""Opt-in FP32 eager contact-step comparison; see the experiment contract.

Host solves are deliberate reference work, never part of captured production.
The contact step uses an experimental radial extension of FBA friction.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.model.data import TransitionPhase
from vertex_lab.solver.dual_state_step import DualStateSolve


def disk(values: np.ndarray, friction: np.ndarray) -> None:
    limit = friction * np.maximum(values[:, 0], 0)
    length = np.linalg.norm(values[:, 1:], axis=1)
    clipped = length > limit
    values[clipped, 1:] *= (limit[clipped] / length[clipped])[:, None]


def primal_schur(
    bulk: np.ndarray, rhs: np.ndarray, jacobian: np.ndarray,
    weights: np.ndarray, diagonal: np.ndarray, contact_rhs: np.ndarray,
    pcg: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """One primal solve of B x - J.T U p=r, U J x + D p=t.

    All contact coefficients are inputs. This component never constructs a
    bulk inverse or Schur compliance and never globally corrects its iterate.
    Inexact PCG residual remains the first equation's residual; the second
    equation is satisfied by local back-substitution, to rounding accuracy.
    """
    if np.any(diagonal <= 0):
        raise ValueError("Primal elimination requires a positive contact diagonal")
    scaled = weights / diagonal
    matrix = bulk + jacobian.T @ ((weights * scaled)[:, None] * jacobian)
    vector = rhs + jacobian.T @ (scaled * contact_rhs)
    displacement = pcg(matrix, vector)
    multiplier = (contact_rhs - weights * (jacobian @ displacement)) / diagonal
    return displacement, multiplier


def fb_coefficients(compliance: np.ndarray, free_gap: np.ndarray,
                    multipliers: np.ndarray, weights: np.ndarray,
                    friction: np.ndarray, dt: np.float32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Original FB/radial linearization, shared by both Schur eliminations."""
    dt = np.float32(dt)
    gap = (free_gap + dt * dt * (compliance @ (weights * multipliers).ravel())).reshape(-1, 3)
    diagonal = np.maximum(abs(np.diag(compliance)), np.float32(1e-12)).reshape(-1, 3)
    return fb_at_state(gap, diagonal, multipliers, friction, dt)


def fb_at_state(gap: np.ndarray, diagonal: np.ndarray,
                multipliers: np.ndarray, friction: np.ndarray,
                dt: np.float32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Existing FB/radial coefficient law at an explicit state and row scale."""
    dt = np.float32(dt)
    dt2 = dt * dt
    lam = multipliers
    precond = diagonal * np.array([dt2, dt, dt], np.float32)
    plam = precond[:, 0] * lam[:, 0]
    root = np.hypot(gap[:, 0], plam)
    valid = root >= np.float32(1e-30)
    omega = np.zeros_like(lam)
    c = np.empty_like(lam)
    h = np.zeros_like(lam)
    omega[valid, 0] = 1 - gap[valid, 0] / root[valid]
    c[:, 0] = diagonal[:, 0]
    c[valid, 0] *= 1 - plam[valid] / root[valid]
    h[valid, 0] = -(gap[valid, 0] + plam[valid] - root[valid]) + omega[valid, 0] * gap[valid, 0]
    active = lam[:, 0] > 0
    speed = np.linalg.norm(gap[:, 1:], axis=1) / dt
    length = np.linalg.norm(lam[:, 1:], axis=1)
    p = precond[:, 1:].mean(axis=1)
    slack = p * (friction * lam[:, 0] - length)
    root_t = np.hypot(speed, slack)
    denominator = speed + friction * p * lam[:, 0] - root_t
    ct = np.full(len(lam), 1 / dt, np.float32)
    valid_t = active & (abs(denominator) >= np.float32(1e-30))
    ct[valid_t] = (root_t[valid_t] - slack[valid_t]) / denominator[valid_t] * p[valid_t] / dt
    omega[:, 1:] = active[:, None]
    c[:, 1:] = ct[:, None]
    h[:, 1:] = np.where(active[:, None], -dt2 * ct[:, None] * lam[:, 1:], -dt * lam[:, 1:])
    return omega, c, h


def primal_contact_coefficients(gap: np.ndarray, scale: np.ndarray,
                                multipliers: np.ndarray, friction: np.ndarray,
                                dt: np.float32,
                                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local rows for A=diag(w)J, A dx + D p=t; no global operator input.

    Existing assembly consumes row curvature w*w/D and row force w*t/D.
    Local recovery uses p=(t-w*Jdx)/D from the same displacement increment.
    """
    dt = np.float32(dt)
    omega, c, h = fb_at_state(gap, scale, multipliers, friction, dt)
    w = omega.ravel()
    diagonal = np.float32(1.01)*c.ravel()+np.float32(.01)*w*w*scale.ravel()
    target = h.ravel()-w*gap.ravel()+dt*dt*diagonal*multipliers.ravel()
    return omega, diagonal, target


def primal_contact(bulk: np.ndarray, rhs: np.ndarray, jacobian: np.ndarray,
                   gap: np.ndarray, multipliers: np.ndarray,
                   friction: np.ndarray, dt: np.float32,
                   pcg: Callable[[np.ndarray, np.ndarray], np.ndarray],
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Current-state FB, contact diagonal elimination, one PCG, local dual.

    Row scaling uses only reciprocal bulk diagonal entries. It approximates
    the reference compliance diagonal; no bulk inverse or equilibrium point
    is constructed. The returned displacement is used without force recovery.
    """
    dt = np.float32(dt)
    dt2 = dt * dt
    diagonal = np.diag(bulk)
    if np.any(diagonal <= 0):
        raise ValueError("Primal contact requires a positive bulk diagonal")
    scale = np.maximum(np.einsum('ij,j,ij->i', jacobian, 1 / diagonal, jacobian),
                       np.float32(1e-12)).reshape(-1, 3)
    omega, D, t = primal_contact_coefficients(gap, scale, multipliers, friction, dt)
    w = omega.ravel()
    dx, p = primal_schur(bulk, rhs, jacobian, w, D, t, pcg)
    lam = (p / dt2).reshape(-1, 3)
    disk(lam, friction)
    force = dt2 * omega * lam
    if not np.isfinite(dx).all() or not np.isfinite(force).all():
        raise FloatingPointError("Nonfinite primal contact step")
    contact_residual = w * (jacobian @ dx) + D * (dt2 * lam.ravel()) - t
    return dx, force, lam, omega, float(abs(contact_residual).max(initial=0))


def contact_newton(compliance: np.ndarray, free_gap: np.ndarray,
                   multipliers: np.ndarray, weights: np.ndarray,
                   friction: np.ndarray, dt: np.float32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One FB/radial Newton step; preserve the internal lambda/omega chart."""
    if not len(multipliers):
        return multipliers.copy(), multipliers.copy(), weights.copy()
    dt = np.float32(dt)
    dt2 = dt * dt
    lam = multipliers.copy()
    omega, c, h = fb_coefficients(compliance, free_gap, multipliers, weights, friction, dt)
    weights = omega.ravel()
    matrix = weights[:, None] * compliance * weights[None, :]
    matrix.flat[::len(matrix) + 1] += c.ravel()
    matrix.flat[::len(matrix) + 1] *= np.float32(1.01)
    rhs = (h.ravel() - weights * (free_gap + dt2 * (compliance @ (weights * lam.ravel())))) / dt2
    # Symmetrically Jacobi-preconditioned conjugate residual, same CR budget.
    inverse = 1 / np.diag(matrix)
    delta = np.zeros_like(rhs)
    residual = rhs.copy()
    z = inverse * residual
    direction = z.copy()
    image = matrix @ direction
    rho = z @ image
    tolerance = np.float32(1e-20) * (rhs @ rhs)
    for _ in range(min(10, len(rhs))):
        if residual @ residual <= tolerance:
            break
        preimage = inverse * image
        denominator = image @ preimage
        chart_norm = direction @ (direction / inverse)
        if not (denominator > 0 and direction @ image > np.float32(1e-6)*chart_norm):
            break
        alpha = rho / denominator
        delta += alpha * direction
        residual -= alpha * image
        z -= alpha * preimage
        az = matrix @ z
        next_rho = z @ az
        beta = next_rho / rho
        direction = z + beta * direction
        image = az + beta * image
        rho = next_rho
    lam += delta.reshape(-1, 3)
    disk(lam, friction)
    result = dt2 * omega * lam
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite coupled contact step")
    return result, lam, omega


@dataclass
class ContactRowData:
    """Contact linearization pinned at its first appearance in this step."""
    ids: np.ndarray
    support: np.ndarray
    normal: np.ndarray
    parameters: np.ndarray
    jacobian: np.ndarray
    frame: np.ndarray
    multipliers: np.ndarray
    omega: np.ndarray


class CoupledContactSolve(DualStateSolve):
    """Original outer lifecycle with a measured contact update intervention."""
    contact_rows: dict[tuple[int, int, int], ContactRowData]
    slots: np.ndarray
    plane_pairs: np.ndarray
    normals: np.ndarray
    friction: np.ndarray
    previous_episode: np.ndarray
    contact_force: np.ndarray
    candidate: np.ndarray
    matrix: np.ndarray
    rhs: np.ndarray
    metrics: list[tuple[int, float, float, float]]
    vertex_body: np.ndarray

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        model = self.contact.search_pages.world.model
        if (self.integration.positions.shape[0] != 1 or self.joint is not None
                or self.assembly.data.is_mpm or self.assembly.data.body_dofs != 6
                or model.analytic_collision or model.contact.reference_area
                or self.assembly.data.body_basis is not None):
            raise ValueError("Coupled comparison supports one mesh FEM/6D world without joints or area weighting")
        self.contact_rows = {}
        self.metrics = []
        self.vertex_body = np.repeat(np.arange(len(model.bodies)), [len(b.points) for b in model.bodies])

    def advance(self, sweeps, initial_dat=True):
        # Pin rows and continue internal Newton variables within this integration step.
        self.contact_rows.clear()
        super().advance(sweeps, initial_dat=initial_dat)

    def dense_operator(self):
        data = self.assembly.data
        rows, metadata = data.rows.numpy(), data.metadata.numpy()
        coefficients, inverse = data.coefficients.numpy(), data.inverse.numpy()
        matrix = np.zeros((self.pcg.nodes * 3, self.pcg.nodes * 3), np.float32)
        for i in range(self.pcg.nodes):
            for column, ref in metadata[rows[4*i]:rows[4*i+1]]:
                offset = int(ref) >> 2
                block = (coefficients[offset:offset+6][np.array([[0,1,2],[1,3,4],[2,4,5]])]
                         if ref & 2 else coefficients[offset:offset+9].reshape(3, 3))
                matrix[3*i:3*i+3, 3*column:3*column+3] += block.T if ref & 1 else block
        free = np.zeros(len(matrix), bool)
        for i in range(data.soft):
            lo = 3*i
            matrix[lo:lo+3, lo:lo+3] += inverse[lo:lo+3, 3:6]
            free[lo:lo+3] = np.diag(inverse[lo:lo+3, :3]) > 0
        for i in range(data.bodies):
            lo = 3*data.soft+6*i
            free[lo:lo+6] = np.diag(inverse[lo:lo+6, :6]) > 0
        return matrix, free

    def plane_rows(self, q):
        plane = self.plane.data
        self.plane_pairs = np.argwhere(plane.active.numpy()[:, :, 0] != 0)
        state, table = plane.state.numpy()[:, :, :, 0], plane.table.numpy()[0]
        prior_depth = plane.depth.numpy()[:, :, 0]
        start = int(self.integration.integers.numpy()[0, Field.old_q])
        old_q = self.integration.scalars.numpy()[0, start:start+q.size].reshape(q.shape)
        rows = np.zeros((len(self.plane_pairs), 20), np.float32)
        history = np.zeros((len(rows), 8), np.float32)
        data = np.zeros((len(rows), 16), np.float32)
        for row, (pi, vi) in enumerate(self.plane_pairs):
            normal, lam, kn = table[pi, :3], state[pi, vi, :3], state[pi, vi, 3]
            slip = q[vi] - old_q[vi]
            depth = table[pi, 3] - normal @ q[vi]
            offset = table[pi, 10] * prior_depth[pi, vi]
            effective = depth if depth < 0 else depth-offset
            fn = max(np.float32(0), normal @ lam + kn*effective)
            ns = normal @ slip
            tangent = lam-normal*(normal @ lam)-kn*(slip-normal*ns)
            length, limit = np.linalg.norm(tangent), table[pi, 8]*fn
            if length > limit and length > 0:
                tangent *= limit/length
            force = normal*fn+tangent
            on = normal @ force > 0
            alpha = kn if on and table[pi, 8] > 0 else np.float32(0)
            beta = kn if on and table[pi, 8] <= 0 else np.float32(0)
            if on and ns < 0:
                beta += table[pi, 9]
                force -= table[pi, 9]*ns*normal
            gram = alpha*np.eye(3, dtype=np.float32)+beta*np.outer(normal, normal)
            rows[row, :4] = np.array([vi, -1, -1, -1], np.int32).view(np.float32)
            rows[row, 4], rows[row, 8:11], rows[row, 11:17] = 1, force, gram[np.triu_indices(3)]
            history[row, :3], history[row, 3], history[row, 4:7], history[row, 7] = lam, kn, normal, 1
            data[row, :3], data[row, 12], data[row, 14], data[row, 15] = old_q[vi], table[pi, 8], offset, table[pi, 3]
        return rows, history, data

    def coupled_step(self):
        self.matrix, free = self.dense_operator()
        self.rhs = self.assembly.data.rhs.numpy().reshape(-1)
        q = self.integration.trial.numpy()[0]
        history = self.contact.history
        count = int(self.integration.status.numpy()[0, 1])
        self.slots = history.rows.numpy()[0, :count].astype(np.int32)
        rows = self.contact.inputs.numpy()[0, self.slots]
        states = history.state.numpy()[0, self.slots]
        data = history.data.numpy()[0][:, self.slots].T
        keys = [(0, int(a), int(b)) for a, b in history.keys.numpy()[0][:, self.slots].T]
        self.previous_episode = states[:, 7].copy()
        plane_rows, plane_states, plane_data = self.plane_rows(q)
        rows = np.concatenate((rows, plane_rows))
        states = np.concatenate((states, plane_states))
        data = np.concatenate((data, plane_data))
        keys += [(1, int(a), int(b)) for a, b in self.plane_pairs]
        ids, weights = rows[:, :4].copy().view(np.int32), rows[:, 4:8]
        Jw = np.zeros((len(rows), 3, len(self.rhs)), np.float32)
        soft = self.assembly.data.soft
        centers = self.body_transition.data.trial.numpy()[0, :, :3] if len(self.vertex_body) else np.empty((0, 3), np.float32)
        eye = np.eye(3, dtype=np.float32)
        for i, (vertices, coefficients) in enumerate(zip(ids, weights)):
            for vi, weight in zip(vertices, coefficients):
                if vi < 0 or weight == 0:
                    continue
                if vi < soft:
                    Jw[i, :, 3*vi:3*vi+3] += weight*eye
                else:
                    body = self.vertex_body[vi-soft]
                    x, y, z = q[vi]-centers[body]
                    column = 3*soft+6*body
                    Jw[i, :, column:column+3] += weight*eye
                    Jw[i, :, column+3:column+6] -= weight*np.array([[0,-z,y],[z,0,-x],[-y,x,0]], np.float32)
        Jw = Jw[:, :, free]
        K = rows[:, 11:17][:, np.array([[0,1,2],[1,3,4],[2,4,5]])]
        bulk = self.matrix[np.ix_(free, free)]-np.einsum('mai,mab,mbj->ij', Jw, K, Jw, optimize=True)
        bulk = (bulk+bulk.T)*np.float32(.5)
        rhs = self.rhs[free]-np.einsum('mai,ma->i', Jw, rows[:, 8:11])
        # Strip AL with its live rows above. The replacement solve retains its
        # admitted rows until the step boundary, independently of native slots.
        live_keys = keys
        self.admit_rows(live_keys, ids, weights, states, data, Jw)
        keys = list(self.contact_rows)
        retained = list(self.contact_rows.values())
        count = len(retained)
        ids = np.asarray([row.ids for row in retained], np.int32).reshape(count, 4)
        weights = np.asarray([row.support for row in retained], np.float32).reshape(count, 4)
        normals = np.asarray([row.normal for row in retained], np.float32).reshape(count, 3)
        data = np.asarray([row.parameters for row in retained], np.float32).reshape(count, 16)
        Jw = np.asarray([row.jacobian for row in retained], np.float32).reshape(count, 3, int(free.sum()))
        friction = data[:, 12]
        frame = np.asarray([row.frame for row in retained], np.float32).reshape(count, 3, 3)
        J = np.einsum('mab,mbd->mad', frame, Jw).reshape(3*count, int(free.sum()))
        relative = np.sum(q[np.maximum(ids, 0)]*weights[:, :, None]*(ids >= 0)[:, :, None], axis=1)
        gap = np.einsum('mab,mb->ma', frame, relative-data[:, :3])
        gap[:, 0] = np.sum(normals*relative, axis=1)-data[:, 15]+data[:, 14]
        multipliers = np.asarray([row.multipliers for row in retained], np.float32).reshape(count, 3)
        omega = np.asarray([row.omega for row in retained], np.float32).reshape(count, 3)
        dt_index = int(self.integration.integers.numpy()[0, Field.dt])
        dt = self.integration.scalars.numpy()[0, dt_index]
        dx, force, multipliers, omega, gap_error = self.contact_direction(
            bulk, rhs, J, gap, multipliers, omega, friction, dt)
        for i, row in enumerate(retained):
            row.multipliers = multipliers[i].copy()
            row.omega = omega[i].copy()
        physical = np.einsum('mab,ma->mb', frame, force)
        lookup = {key: i for i, key in enumerate(keys)}
        live = np.asarray([lookup[key] for key in live_keys], np.int32)
        self.contact_force = physical[live]
        self.normals = normals[live]
        self.friction = friction[live]
        self.candidate = np.zeros_like(self.rhs)
        self.candidate[free] = dx
        balance = np.linalg.norm(bulk @ dx-rhs-J.T @ force.ravel())
        self.metrics.append((count, float(balance), float(gap_error), float(dt)))

    def admit_rows(self, keys, ids, weights, states, data, jacobian):
        """Pin newly admitted contact geometry for this integration step."""
        eye = np.eye(3, dtype=np.float32)
        for i, key in enumerate(keys):
            if key not in self.contact_rows:
                normal = states[i, 4:7].copy()
                tangent = np.cross(normal, eye[np.argmin(abs(normal))])
                tangent /= np.linalg.norm(tangent)
                frame = np.stack((normal, tangent, np.cross(normal, tangent)))
                self.contact_rows[key] = ContactRowData(
                    ids[i].copy(), weights[i].copy(), normal,
                    data[i].copy(), jacobian[i].copy(), frame,
                    np.zeros(3, np.float32), np.zeros(3, np.float32),
                )

    def contact_direction(self, bulk, rhs, J, gap, multipliers, omega, friction, dt):
        """Dual reference; primal experiments override only this linear step."""
        factor = cho_factor(bulk, lower=True)
        free_step = cho_solve(factor, rhs)
        response = cho_solve(factor, J.T)
        compliance = J @ response
        free_gap = gap.ravel() + J @ free_step
        force, multipliers, omega = contact_newton(
            compliance, free_gap, multipliers, omega, friction, dt)
        dx = free_step + response @ force.ravel()
        error = np.max(abs(gap.ravel() + J @ dx -
                           (free_gap + compliance @ force.ravel())), initial=0)
        return dx, force, multipliers, omega, float(error)

    def solve_outer(self):
        if gpu.is_current_stream_capturing():
            raise ValueError("Coupled contact reference requires eager execution")
        self.coupled_step()
        data = self.assembly.data
        data.displacement.copy_(self.candidate.reshape(data.displacement.shape))
        data.residual.copy_((self.rhs-self.matrix @ self.candidate).reshape(data.residual.shape))
        self.pcg.soft_result[:data.soft].copy_(self.candidate[:3*data.soft].reshape(-1, 3))
        self.finish_outer()

    def finish_outer(self):
        for stage in self.transitions[TransitionPhase.TRIAL]:
            stage()
        for stage in self.dual_calls:
            stage()
        state = self.contact.history.state.numpy()
        plane = self.plane.data.state.numpy()
        replacement = self.contact_force
        normal_force = np.sum(replacement*self.normals, axis=1)
        size = len(self.slots)
        state[0, self.slots, :3] = replacement[:size]
        state[0, self.slots, 7] = np.where(normal_force[:size] > 0, 1, self.previous_episode*np.float32(.9))
        plane[self.plane_pairs[:, 0], self.plane_pairs[:, 1], :3, 0] = replacement[size:]
        self.contact.history.state.copy_(state)
        self.plane.data.state.copy_(plane)
        self.accept(False)
