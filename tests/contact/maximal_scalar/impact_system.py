"""Read the assembled sandwich PCG system before its native solve."""

import numpy as np
from scipy.sparse import save_npz
from run_bulk_inverse import matrix
from vertex_lab.common.fields import Field


def capture(s, out):
    d = s.assembly.data
    A, M, free = matrix(d)
    save_npz(out / "matrix.npz", A)
    save_npz(out / "preconditioner.npz", M)
    g = s.integration
    layout = g.integers.numpy()[0]
    scalars = g.scalars.numpy()[0]
    ns = d.soft
    inertia = scalars[layout[Field.inertia] : layout[Field.inertia] + ns * 3].reshape(
        ns, 3
    )
    mass = scalars[layout[Field.particle_mass] : layout[Field.particle_mass] + ns]
    elements = s.assembly.local.plan
    np.savez_compressed(
        out / "system.npz",
        free=free,
        rhs=d.rhs.numpy(),
        history=s.pcg.history.numpy(),
        forces=d.forces.numpy(),
        offsets=s.assembly.material.offsets.numpy(),
        incidence=s.assembly.material.incidence.numpy(),
        nt=elements.tri_count,
        ns=ns,
        mass=mass,
        inertia=inertia,
        positions=g.positions.numpy()[0, :ns],
        plane_active=s.plane.data.active.numpy(),
        inputs=s.contact.inputs.numpy(),
        row_state=s.contact.history.state.numpy(),
        row_ids=s.contact.history.ids.numpy(),
        row_weights=s.contact.history.weights.numpy(),
        contact_control=s.contact.history.control.numpy(),
        rows=s.contact.history.rows.numpy(),
        basis=d.body_basis.numpy(),
        dt=s.assembly.initial_dt,
    )


def capture_contact_rows(s, frame, outer):
    """Freeze current material-pair kinematics and published forces near vertex 95."""
    c = s.contact
    h = c.history
    n = int(s.integration.status.numpy()[0, 1])
    slots = h.rows.numpy()[0, :n]
    ids = h.ids.numpy()[0].T[slots]
    weights = h.weights.numpy()[0].T[slots]
    slots = slots[((ids == 95) & (weights != 0)).any(axis=1)]
    ids = h.ids.numpy()[0].T[slots]
    weights = h.weights.numpy()[0].T[slots]
    trial = s.integration.trial.numpy()[0]
    anchor = s.integration.anchor.numpy()[0]
    old_offset = int(s.integration.integers.numpy()[0, Field.old_q])
    old = s.integration.scalars.numpy()[
        0, old_offset : old_offset + trial.size
    ].reshape(trial.shape)
    data = h.data.numpy()[0].T[slots]
    state = h.state.numpy()[0, slots]
    packets = c.inputs.numpy()[0, slots]
    area = c.area_weight.numpy()[0, slots] if c.area_enabled else np.ones(len(slots))
    sc = c.compliance.numpy()[0, slots]
    st = c.tangent_compliance.numpy()[0, slots]
    rows = []
    for i, vertices in enumerate(ids):
        v = np.maximum(vertices, 0)
        rows.append(
            dict(
                frame=frame,
                outer=outer,
                ids=vertices.tolist(),
                w=weights[i].tolist(),
                trial=trial[v].tolist(),
                anchor=anchor[v].tolist(),
                old=old[v].tolist(),
                ref=data[i, :3].tolist(),
                normal=state[i, 4:7].tolist(),
                history=state[i, :3].tolist(),
                episode=float(state[i, 7]),
                area=float(area[i]),
                compliance=float(sc[i]),
                tangent_compliance=st[i].tolist(),
                depth_target=float(data[i, 15]),
                mu=float(data[i, 12]),
                force=packets[i, 8:11].tolist(),
                curvature=packets[i, 11:17].tolist(),
            )
        )
    return rows


def clear_pair_tangent(s, gpu):
    """Remove tangential history once on the two identified geometric pairs."""
    h = s.contact.history
    slots = h.rows.numpy()[0, : int(s.integration.status.numpy()[0, 1])]
    ids = h.ids.numpy()[0].T[slots]
    state = h.state.numpy()
    for pair in ((95, 125, 127, 128), (84, 95, 131, 132)):
        (slot,) = slots[(ids == pair).all(axis=1)]
        row = state[0, slot]
        n = row[4:7].astype(float)
        row[:3] = n * (row[:3] @ n) / (n @ n)
        h.state[0, int(slot), :3].copy_(gpu.tensor(row[:3].copy()))


def replay_contact_history(s, gpu, rows, ids, *, accepted_increment=False):
    """Replay one frozen row at the selected tangent displacement at impact."""
    (prev,) = (
        r for r in rows if r["frame"] == 12 and r["outer"] == 18 and r["ids"] == ids
    )
    h = s.contact.history
    active = h.rows.numpy()[0, : int(s.integration.status.numpy()[0, 1])]
    (slot,) = active[(h.ids.numpy()[0].T[active] == ids).all(axis=1)]
    old_n = np.array(prev["normal"])
    force = np.array(prev["force"])
    weight = np.array(prev["w"])
    initial = np.array(prev["trial"])
    K = np.array(prev["curvature"])[[[0, 1, 2], [1, 3, 4], [2, 4, 5]]]
    state = h.state.numpy()[0, slot]
    n = state[4:7].astype(float)
    fn = state[:3] @ n
    assert prev["area"] == prev["episode"] == 1 and fn > 0

    def tangent_at(points):
        frozen = force - K @ (weight @ (points[np.maximum(ids, 0)] - initial))
        old_fn = frozen @ old_n
        ft = frozen - old_n * old_fn
        ft *= min(1.0, prev["mu"] * max(0.0, old_fn) / max(np.linalg.norm(ft), 1e-30))
        ft -= n * (ft @ n)
        return ft * min(1.0, prev["mu"] * fn / max(np.linalg.norm(ft), 1e-30))

    np.testing.assert_allclose(
        tangent_at(s.integration.trial.numpy()[0]), state[:3] - n * fn, atol=0.015
    )
    anchor = s.integration.anchor.numpy()[0]
    if accepted_increment:
        trial = s.integration.trial.numpy()[0]
        vertices = np.maximum(ids, 0)
        change = (anchor[vertices] - np.array(prev["anchor"])) - (trial[vertices] - initial)
        # Keep the original normal step, change only this iteration's tangent step.
        change -= np.outer(change @ old_n, old_n) / (old_n @ old_n)
        points = trial.astype(float)
        points[vertices] += change
        tangent = tangent_at(points)
    else:
        tangent = tangent_at(anchor)
    h.state[0, int(slot), :3].copy_(gpu.tensor((n * fn + tangent).astype("float32")))


def probe_tangent(dat, model, out, frame, outer):
    """Apply native point DAT to copies of the scalar step and published factors."""
    from vertex_lab.aot.dispatch import programs
    from shared_scenes import gpu

    ns = model.soft_vertex_count
    c, g = dat.candidates, dat.integration
    header = c.I.numpy()[0]
    count = int(header[Field.candidate_count])
    start = header[Field.dat_candidates]
    rows = header[start : start + count * 5].reshape(-1, 5)
    selected = (rows[:, 1:] == 95).any(axis=1)
    all_normals = c.Geometry[0, :count, :3].numpy()
    normals = all_normals[selected]
    status = gpu.tensor(g.status.numpy())
    before = g.displacement.numpy()
    alpha = g.factors.numpy()
    delta, factors = gpu.tensor(before), gpu.tensor(alpha)
    heads = gpu.empty((1, ns), dtype="int32")
    links = gpu.empty((1, c.Geometry.shape[1], 4), dtype="int32")
    gpu.BoundLaunch(
        programs().contact.point_dat.project,
        c.I.as_cute(1),
        c.Geometry.as_cute(2),
        dat.plane_data.table.as_cute(2),
        heads.as_cute(1),
        links.as_cute(2),
        delta[:, :ns, :].as_cute(2),
        factors.as_cute(1),
        dat.iteration.Caps.as_cute(1),
        status.as_cute(1),
        8e-7 * model.units_per_meter,
    )()
    np.testing.assert_array_equal(status.numpy(), g.status.numpy())
    scalar = before[0, :ns] * alpha[0, :ns, None]
    point = delta.numpy()[0, :ns] * factors.numpy()[0, :ns, None]
    np.savez_compressed(
        out / f"point-{frame}-{outer}.npz",
        trial=before[0, :ns],
        scalar=scalar,
        point=point,
        alpha=alpha[0, :ns],
        rows95=rows[selected],
        coefficients95=c.Coefficients[0, :count].numpy()[selected],
        vertex_body=model.data.vertex_body,
        published=dat.iteration.Next.numpy()[0],
        gamma=g.scalars.numpy()[0, header[Field.dat_gamma]],
        normals95=normals,
        candidate_ids=rows[:, 1:],
        candidate_normals=all_normals,
        candidate_kind=rows[:, 0],
        candidate_coefficients=c.Coefficients[0, :count].numpy(),
        caps=dat.iteration.Caps.numpy()[0, :ns],
        planes=dat.plane_data.table.numpy()[0, :, :3],
        anchor=g.anchor.numpy()[0, :ns],
    )


def capture_bulk_stiffness(s, out):
    """Snapshot the native factor blocks; decompose stiffness offline."""
    np.savez_compressed(out / "elements.npz", elements=s.assembly.local.plan.elements.numpy(),
                        factors=s.assembly.data.factors.numpy())
