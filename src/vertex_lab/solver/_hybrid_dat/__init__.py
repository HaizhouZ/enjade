"""Internal single-world Franka hybrid DAT implementation."""
import ctypes as C

import numpy as np

from vertex_lab.aot.dispatch import artifact_directory
from .rows import joint_tables
from .simplex import Input, P, gpu, kernel, pointers
from vertex_lab.common.fields import Field
from .spatial import bind_final_dual


def model_metadata(model):
    return dict(bodies=[dict(mass=b.mass, inertia=b.inertia) for b in model.bodies],
                joints=[j.to_dict() for j in model.joints])


class Extra(C.Structure):
    _fields_ = [(s,P) for s in ('qa','qt','displacement','softmass','native_caps','inertia','frame_data',
                                'parents','caps_cost','raw','bound','soft','ids','rows','status')] + [
                                    ('stride',C.c_int),('ns',C.c_int)]


def _native_local(j, meta):
    """Tighten contact bounds once, then solve only the moving body columns."""
    lib = C.CDLL(str(artifact_directory("hybrid_dat") / "libjacobi_box.so"))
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
    q = Input(*pointers(j.Raw, j.Soft, j.Bound, j.iteration.Caps, c.Coefficients, j.SoftId),
              c.I.data_ptr() + 4 * int(header[Field.dat_candidates]), c.Active.data_ptr(),
              j.Raw.shape[-1], ns, j.Rows.data_ptr(), c.ActiveCount.data_ptr(), 0, 0,
              float(params[header[Field.dat_gamma]]))
    data = Extra(j.rigid.anchor.data_ptr(), j.rigid.trial.data_ptr(), None, None, None, None,
                 *pointers(j.local_frames, j.local_parents), None,
                 *pointers(j.Raw, j.Bound, j.Soft, j.SoftId, j.Rows, j.integration.status),
                 j.Raw.shape[-1], ns)
    append = kernel(lib, "append_local_joints", [Extra], [data])
    prepare = kernel(lib, "prepare_jacobi_box", [Input, Extra] + [P]*5,
                     [q, data, *pointers(original, upper, j.Local, j.Scale, j.Budget)])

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


def _cute_local(j, meta):
    from .cute_library import hybrid_programs
    import cutlass
    desc, frames, _ = joint_tables(meta)
    j.local_desc = gpu.tensor(np.asarray(desc, dtype=np.int32).reshape(-1))
    j.local_frames = gpu.tensor(np.asarray(frames, dtype=np.float64))
    tensors = (j.rigid.anchor, j.rigid.trial, j.local_desc, j.Local, j.Scale, j.Budget,
               j.local_frames, j._body_columns, j.Raw, j.Bound, j.Soft, j.SoftId,
               j.Rows, j.integration.status)
    launches = []
    for w in range(j.Local.shape[0]):
        args = []
        for t in tensors:
            if t is j.Raw or t is j.Local:
                args.append(t[w].as_cute(1))
            elif t is j.local_desc or t is j.local_frames or t is j._body_columns:
                args.append(t.view(-1).as_cute(0))
            else:
                args.append(t[w:w+1].view(-1).as_cute(0))
        launches.append(gpu.BoundLaunch(hybrid_programs().assembly.append_scalar, *args,
                        cutlass.Int32(j.Raw.shape[1]), cutlass.Int32(len(desc)),
                        cutlass.Int32(j.Raw.shape[-1])))

    def solve():
        for append in launches:
            append()
        type(j).solve(j)
    return solve


def bind_local_jacobi(j, model):
    j.solve = _cute_local(j, model_metadata(model))


def bind(solver, model, coordinates, record_stats, *, backend="native", jacobi_sweeps=0, final_ubt=False):
    if backend not in ("native", "cute_experimental"):
        raise ValueError("Unknown hybrid DAT backend")
    if backend == "cute_experimental" and record_stats:
        raise ValueError("Experimental CuTe hybrid DAT does not yet support DAT statistics")
    if backend == "cute_experimental" and model.analytic_collision:
        raise ValueError("Experimental CuTe hybrid DAT does not yet support analytic collision shapes")
    scalar_lib = spatial_lib = None
    if backend == "native":
        directory = artifact_directory("hybrid_dat")
        spatial_lib = directory / "libspatial_simplex.so"
        if (len(model.bodies) != 10 or len(model.joints) != 9 or model.bodies[0].mode != "static"
                or any(j.child != i or j.kind != ("revolute" if i <= 7 else "prismatic") or not 0 <= j.parent < i
                       for i, j in enumerate(model.joints, 1))):
            raise ValueError("Franka hybrid DAT requires one fixed base, seven arm joints and two finger joints")
    elif (not model.joints or any(j.kind not in ("revolute", "prismatic") or
            not (-1 <= j.parent < len(model.bodies) and 0 <= j.child < len(model.bodies))
            for j in model.joints)):
        raise ValueError("Experimental CuTe hybrid DAT requires revolute or prismatic tree joints")
    if not solver.point_calls or not solver.point_publish:
        raise ValueError("Franka hybrid DAT requires point projection")
    metadata = model_metadata(model)
    j = solver.joint_acceptance
    if jacobi_sweeps:
        if jacobi_sweeps > j.rounds:
            raise ValueError("Jacobi sweeps exceed the configured DAT budget")
        j.rounds = jacobi_sweeps
    j.solve = _native_local(j, metadata) if backend == "native" else _cute_local(j, metadata)
    dual = bind_final_dual(solver, model, metadata, scalar_lib, spatial_lib,
                           displacement_objective=coordinates == "mm", ratio_probe=3 if coordinates == "unit" else 0,
                           cute_experimental=backend == "cute_experimental", final_ubt=final_ubt)

    def report():
        result = dict(dat_solver="maximal joint Jacobi + point DAT, final spatial dual (mm)",
                      intermediate_inequality_elimination=True, lp_coordinates=coordinates,
                      lp_objective="mm", final_dual_scheduler=backend == "native",
                      hybrid_dat_backend=backend, intermediate_block_jacobi_sweeps=j.rounds,
                      local_upper_bound_pass=backend == "native",
                      explicit_final_upper_bound_pass=final_ubt)
        if record_stats:
            result["final_dual"] = dual.device.stats.numpy().tolist()
        return result
    return report
