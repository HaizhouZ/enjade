"""Internal single-world hybrid DAT implementation."""


import numpy as np

from vertex_lab.common import runtime as gpu
from .rows import joint_tables
from vertex_lab.common.fields import Field
from .spatial import bind_final_dual


def model_metadata(model):
    return dict(bodies=[dict(mass=b.mass, inertia=b.inertia) for b in model.bodies],
                joints=[j.to_dict() for j in model.joints])


def _bind_local(j, meta):
    """Tighten contact bounds once, then solve only the moving body columns."""
    desc, frames, _ = joint_tables(meta)
    j.local_frames = gpu.tensor(np.asarray(frames, dtype=np.float64))
    j.local_parents = gpu.tensor(np.asarray(desc, dtype=np.int32)[:, 0].copy())
    ns = j.soft_count
    caps = j.iteration.Caps[0, :ns]
    saved = gpu.empty(ns)
    upper = gpu.empty(9 + ns)
    original = gpu.empty(1, dtype="int32")
    c = j.candidates
    header = c.I.numpy()[0]
    params = j.integration.scalars.numpy()[0]
    from vertex_lab.contact.dat_joint import bind_local_rows
    append, prepare = bind_local_rows(j, original, upper, header, params[header[Field.dat_gamma]])

    def solve():
        original.copy_(j.Rows.view(-1))
        append()
        saved.copy_(caps)
        upper[:9].fill_(1.)
        upper[9:].copy_(caps)
        prepare()
        caps.copy_(upper[9:])
        j.soft1[0].copy_(caps)
        type(j).solve(j)
        caps.copy_(saved)
    return solve


def bind_local_jacobi(j, model):
    import cutlass
    from vertex_lab.aot.dispatch import programs

    desc, frames, _ = joint_tables(model_metadata(model))
    j.local_desc = gpu.tensor(np.asarray(desc, dtype=np.int32).reshape(-1))
    j.local_frames = gpu.tensor(np.asarray(frames, dtype=np.float64))
    kernel = programs().solver._hybrid_dat.local_jacobi.append_scalar
    sizes = tuple(map(cutlass.Int32, (j.Raw.shape[1], len(desc), j.Raw.shape[-1])))
    desc_view, frames_view, columns = (
        t.view(-1).as_cute(0) for t in (j.local_desc, j.local_frames, j._body_columns)
    )

    def bind_world(w):
        def flat(t):
            return t[w:w + 1].view(-1).as_cute(0)

        return gpu.BoundLaunch(
            kernel, flat(j.rigid.anchor), flat(j.rigid.trial), desc_view, j.Local[w].as_cute(1),
            flat(j.Scale), flat(j.Budget), frames_view, columns, j.Raw[w].as_cute(1),
            *map(flat, (j.Bound, j.Soft, j.SoftId, j.Rows, j.integration.status)), *sizes,
        )

    launches = tuple(map(bind_world, range(j.Local.shape[0])))

    def solve():
        for append in launches:
            append()
        type(j).solve(j)

    j.solve = solve


def bind(solver, model, coordinates, record_stats, *, jacobi_sweeps=0, final_ubt=False):
    if (len(model.bodies) != 10 or len(model.joints) != 9 or model.bodies[0].mode != "static"
            or any(j.child != i or j.kind != ("revolute" if i <= 7 else "prismatic") or not 0 <= j.parent < i
                   for i, j in enumerate(model.joints, 1))):
        raise ValueError("Franka hybrid DAT requires one fixed base, seven arm joints and two finger joints")
    if not solver.point_calls or not solver.point_publish:
        raise ValueError("Hybrid DAT requires point projection")
    metadata = model_metadata(model)
    j = solver.joint_acceptance
    if jacobi_sweeps:
        if jacobi_sweeps > j.rounds:
            raise ValueError("Jacobi sweeps exceed the configured DAT budget")
        j.rounds = jacobi_sweeps
    j.solve = _bind_local(j, metadata)
    dual = bind_final_dual(solver, model, metadata,
                           ratio_probe=3 if coordinates == "unit" else 0,
                           final_ubt=final_ubt)

    def report():
        result = dict(dat_solver="maximal joint Jacobi + point DAT, final spatial dual",
                      final_simplex_backend="cute",
                      intermediate_inequality_elimination=True, lp_coordinates=coordinates,
                      lp_objective="displacement", final_dual_scheduler=True,
                      hybrid_dat_backend="cute", intermediate_block_jacobi_sweeps=j.rounds,
                      local_upper_bound_pass=True,
                      explicit_final_upper_bound_pass=final_ubt)
        if record_stats:
            from .bounded_admission import Admission
            result["final_dual"] = dual.device.stats.numpy().tolist()
            state = dual.admission.admission_state.numpy()
            result["final_route"] = Admission(int(state[0])).name
            result["final_rows"] = int(dual.packed_rows[0].numpy()[0])
            result["selected_endpoints"] = int(dual.selected_count.numpy()[0])
        return result
    return report
