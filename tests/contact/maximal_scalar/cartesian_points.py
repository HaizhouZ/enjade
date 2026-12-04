"""Cartesian cloth unknowns for the joint-free, horizontal-plane mesh experiment."""

import ctypes as C
from pathlib import Path
import numpy as np
from franka_shared_simplex import DeviceSimplex, Input, P
from shared_scenes import ROOT, Field, gpu, kernel, pointers, programs

LIBRARY = ROOT / "build/checks/point-support/libcartesian_simplex.so"


HERE = Path(__file__).parent
SOURCES = [__file__, HERE / "cartesian_points.cu", HERE / "cartesian_blocks.cuh", HERE.parent / "franka_shared_simplex.cu",
           HERE.parent / "franka_shared_simplex.py", HERE / "CMakeLists.txt"]


class CartesianInput(Input):
    _fields_ = [(name, P) for name in ("normal", "delta", "weight", "owner")] + [
        ("soft_points", C.c_int), ("geometry_stride", C.c_int), ("presolved_caps", P)
    ]


class CartesianPoints:
    def __init__(self, solver, model, library=LIBRARY):
        dat = solver.dat
        g = solver.integration
        cand = dat.candidates
        header = cand.I.numpy()[0]
        self.soft = ns = model.soft_vertex_count
        n = g.displacement.shape[1]
        nb = len(model.bodies)
        assert g.displacement.shape == (1, n, 3) and not model.joints
        assert not model.analytic_collision and not header[Field.dat_group]
        assert not header[Field.rigid_dat_disabled]
        plane = np.asarray(model.planes)
        assert np.all(plane[:, :2] == 0), "This experiment uses horizontal planes"
        owner = np.asarray(model.data.vertex_body, dtype=np.int32)
        assert (owner[:ns] == -1).all() and (owner[ns:] >= 0).all()
        self.body_xyz=library.name=="libbody_cartesian.so"
        self.owner = gpu.tensor(owner)
        self.box, self.weight, self.alpha = (gpu.empty((3 * ns + (3 if self.body_xyz else 1)*nb,)) for _ in range(3))
        self.presolved_caps = gpu.empty_like(self.box)
        self.zero = gpu.zeros((1,), dtype="int32")
        self.unused = gpu.empty((9,))
        cap = int(dat.search_data.capacity)
        self.active = gpu.tensor(np.arange(cap, dtype=np.int32))
        settings = g.scalars.numpy()[0]
        q = CartesianInput(
            0, 0, 0, self.box.data_ptr(), cand.Coefficients.data_ptr(), 0,
            cand.I.data_ptr() + 4 * int(header[Field.dat_candidates]), self.active.data_ptr(),
            0, self.alpha.shape[0], self.zero.data_ptr(),
            cand.I.data_ptr() + 4 * Field.candidate_count, 0, 0,
            float(settings[header[Field.dat_gamma]]),
            *pointers(cand.Geometry, g.displacement, self.weight, self.owner),
            ns, cand.Geometry.shape[-1], self.presolved_caps.data_ptr(),
        )
        self.simplex = DeviceSimplex(library, q, 4 * cap, self.unused, self.alpha,
                                     g.status, 8e-7 * float(settings[header[Field.length_scale]]))
        self.header = gpu.BoundLaunch(programs().contact.dat_refine.header,
                                      cand.I.as_cute(1), g.status.as_cute(1), cap)
        self.prepare = kernel(self.simplex.lib, "prepare_points",
                              [P, P, C.c_int, C.c_int, C.c_int, P, P],
                              [*pointers(g.displacement, dat.iteration.Caps), ns, n, nb,
                               *pointers(self.box, self.weight)])
        self.publish_points = kernel(self.simplex.lib, "publish_points",
                              [P, P, P, C.c_int, C.c_int, C.c_int, P],
                              [*pointers(g.displacement, dat.iteration.Next, self.alpha),
                               ns, n, nb, g.status.data_ptr()])

        if self.body_xyz:
            bodies=solver.body_transition.data
            moments=[]
            for body in model.bodies:
                inertia=np.array(body.inertia)
                moments.append(np.r_[body.mass,(np.eye(3)*inertia.trace()/2-inertia).ravel()])
            self.moments=gpu.tensor(np.asarray(moments,dtype=np.float64))
            self.cost=kernel(self.simplex.lib,"body_progress",[P,P,P,C.c_int,P],
                [*pointers(bodies.anchor,bodies.trial,self.moments),nb,self.weight[3*ns:].data_ptr()])
            self.publish_bodies=kernel(self.simplex.lib,"accept_body_motion",[P,P,C.c_int,C.c_int,P],
                [*pointers(bodies.motion,self.alpha),ns,nb,g.status.data_ptr()])

    def publish(self):
        self.publish_points()
        if self.body_xyz:
            self.publish_bodies()

    def solve(self):
        self.header()
        self.prepare()
        if self.body_xyz:
            self.cost()
        self.simplex.solve()

    def refine(self):
        self.solve()
        self.publish()

    def audit(self, solver, directory, outer, *, return_system=False):
        """Independently assemble FP64 endpoint inequalities on the unmodified scalar trajectory."""
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix
        g, dat = solver.integration, solver.dat
        cand = dat.candidates
        header = cand.I.numpy()[0]
        count = int(header[Field.candidate_count])
        offset = header[Field.dat_candidates]
        pairs = header[offset:offset + 5 * count].reshape(-1, 5)
        normal = cand.Geometry.numpy()[0, :count, :3].astype(float)
        coeff = cand.Coefficients.numpy()[0, :count].astype(float)
        delta = g.displacement.numpy()[0].astype(float)
        ns = self.soft
        body = self.owner.numpy()
        alpha = self.alpha.numpy().astype(float)
        ee = pairs[:, 0] != 0
        e, h = np.where(ee[:, None] | (np.arange(4) < 3))
        rows, cols, values = [], [], []
        for endpoint, sign in ((np.where(ee[e], h // 2, 0), -1.),
                               (np.where(ee[e], 2 + h % 2, 1 + h), 1.)):
            v = pairs[e, 1 + endpoint]
            soft = v < ns
            for k in range(3):
                rows.append(np.flatnonzero(soft))
                cols.append(3 * v[soft] + k)
                values.append(sign * normal[e[soft], k] * delta[v[soft], k])
            if self.body_xyz:
                for k in range(3):
                    rows.append(np.flatnonzero(~soft))
                    cols.append(3*(ns+body[v[~soft]])+k)
                    values.append(sign*normal[e[~soft],k]*delta[v[~soft],k])
            else:
                rows.append(np.flatnonzero(~soft))
                cols.append(3 * ns + body[v[~soft]])
                values.append(-coeff[e[~soft], 4 + endpoint[~soft]])
        A = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(len(h), len(alpha))).tocsr()
        b = self.simplex.q.gamma * coeff[e, h]
        caps = self.box.numpy().astype(float)
        weight = self.weight.numpy().astype(float)
        if return_system:
            return A, b, caps, weight
        scale = np.asarray(abs(A).max(axis=1).toarray()).ravel() if len(h) else np.empty(0)
        scale[scale == 0] = 1.
        full = A @ caps <= b
        reference = weight @ caps
        if not full.all():
            ref = linprog(-weight, A_ub=A.multiply((1/scale)[:, None]), b_ub=b/scale,
                          bounds=np.column_stack((np.zeros_like(caps), caps)), method="highs-ds")
            if not ref.success:
                raise RuntimeError(ref.message)
            reference = -ref.fun
        excess = max((A @ alpha - b).max(initial=0.), (-alpha).max(), (alpha - caps).max())
        gap = reference - weight @ alpha
        if abs(gap) > 1e-4 or excess > 1e-7:
            raise ValueError(f"outer {outer}: objective gap {gap}, excess {excess}, "
                             f"simplex {self.simplex.stats.numpy().tolist()}, "
                             f"status {g.status.numpy().tolist()}")
        if directory is not None:
            np.savez(directory / f"matched-{outer}.npz", alpha=alpha, delta=delta, box=caps,
                     scalar=dat.iteration.Next.numpy()[0], candidates=count, rows=len(h),
                     objective_gap=gap, excess=excess, bounds=b, row_candidate=e, pairs=pairs,
                     row_endpoint=h, normals=normal, cost=weight, csr_data=A.data,
                     csr_indices=A.indices, csr_indptr=A.indptr)
        return not full.all(), excess, abs(gap)
