# ruff: noqa: E741
"""Time integration and dynamic contact dataflow in TileLang."""

from vertex_lab.aot.declarations import variants
import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.contact.contact import norm, edge_st
from vertex_lab.contact.contact import triangle_contact_geometry




@variants(("predict", 256), ("reference", 256), ("velocity", 256), ("drive", 256))
def state_program(mode, tile=256):
    worlds, n, ni, nf = (T.dynamic(x) for x in ("worlds", "n", "ni", "nf"))

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgAllF: T.Tensor((worlds, nf), "float32"),
        ArgAllQ: T.Tensor((worlds, n, 3), "float32"),
        ArgAllD: T.Tensor((worlds, n, 3), "float32"),
        ArgAllV: T.Tensor((worlds, n, 3), "float32"),
        ArgAllForce: T.Tensor((worlds, n, 3), "float32"),
        ArgAllTarget: T.Tensor((worlds, n, 3), "float32"),
        ArgAllFactors: T.Tensor((worlds, n), "float32"),
        ArgAllgravity: T.Tensor((worlds, 3), "float32"),
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(ArgAllF.access_ptr("rw"), (worlds * nf,), "float32")
        AllQ = T.make_tensor(ArgAllQ.access_ptr("rw"), (worlds * n, 3), "float32")
        AllD = T.make_tensor(ArgAllD.access_ptr("rw"), (worlds * n, 3), "float32")
        AllV = T.make_tensor(ArgAllV.access_ptr("rw"), (worlds * n, 3), "float32")
        AllForce = T.make_tensor(
            ArgAllForce.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllTarget = T.make_tensor(
            ArgAllTarget.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllFactors = T.make_tensor(
            ArgAllFactors.access_ptr("rw"), (worlds * n,), "float32"
        )
        Allgravity = T.make_tensor(
            ArgAllgravity.access_ptr("rw"), (worlds * 3,), "float32"
        )
        with T.Kernel(T.ceildiv(n, tile), worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            D = T.make_tensor(
                AllD.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            V = T.make_tensor(
                AllV.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            Force = T.make_tensor(
                AllForce.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            Target = T.make_tensor(
                AllTarget.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            Factors = T.make_tensor(
                AllFactors.access_ptr("rw", offset=world * n), (n,), "float32"
            )
            gravity = T.make_tensor(
                Allgravity.access_ptr("rw", offset=world * 3), (3,), "float32"
            )
            for j in T.Parallel(tile):
                v = bx * tile + j
                if v < n:
                    if mode == "predict" or mode == "reference":
                        Factors[v] = 1.0
                    for k in T.unroll(3):
                        dt = F[I[Field.dt]]
                        if mode == "predict":
                            F[I[Field.old_q] + v * 3 + k] = Q[v, k]
                            F[I[Field.reference] + v * 3 + k] = Q[v, k]
                            value = T.alloc_var("float32", init=Target[v, k])
                            mass = F[I[Field.particle_mass] + v]
                            if I[I[Field.particle_flags] + v] & 1 != 0 and mass > 0:
                                value = (
                                    Q[v, k]
                                    + dt * V[v, k]
                                    + dt * dt * (gravity[k] + Force[v, k] / mass)
                                )
                            F[I[Field.inertia] + v * 3 + k] = value
                            D[v, k] = value - Q[v, k]
                        elif mode == "reference":
                            F[I[Field.reference] + v * 3 + k] = Q[v, k]
                            D[v, k] = 0.0
                        elif mode == "velocity":
                            V[v, k] = (Q[v, k] - F[I[Field.old_q] + v * 3 + k]) / dt

    return main


@T.macro
def pair_geometry(kind, x, weights, normal, distance, normalize=True):
    a = T.alloc_local((3,), "float32")
    b = T.alloc_local((3,), "float32")
    c = T.alloc_local((3,), "float32")
    d = T.alloc_local((3,), "float32")
    point = T.alloc_local((3,), "float32")
    bary = T.alloc_local((3,), "float32")
    st = T.alloc_local((2,), "float32")
    for k in T.unroll(3):
        # Keep the small separation independent of the absolute scene origin.
        a[k] = 0.0
        b[k] = x[1, k] - x[0, k]
        c[k] = x[2, k] - x[0, k]
        d[k] = x[3, k] - x[0, k]
    if kind == 0:
        triangle_contact_geometry(b, c, d, a, point, bary)
        weights[0] = 1.0
        for j in T.unroll(3):
            weights[j + 1] = -bary[j]
    else:
        edge_st(a, b, c, d, st)
        weights[0] = 1.0 - st[0]
        weights[1] = st[0]
        weights[2] = -(1.0 - st[1])
        weights[3] = -st[1]
    for k in T.unroll(3):
        if kind == 0:
            normal[k] = a[k] - point[k]
        else:
            normal[k] = st[0] * b[k] - (c[k] + st[1] * (d[k] - c[k]))
    if normalize:
        magnitude = T.alloc_var("float32", init=norm(normal))
        distance[0] = magnitude
        for k in T.unroll(3):
            normal[k] /= T.max(magnitude, 1e-30)


@variants((True, 128), (False, 128))
def prediction_membership_program(clear=False, tile=128):
    worlds,ni = T.dynamic("worlds ni")
    @T.prim_func
    def main(I:T.Tensor((worlds,ni),"int32"), Counts:T.Tensor((worlds,3),"int32"), cap:T.int32, jobs:T.int32):
        with T.Kernel(jobs,worlds,threads=tile) as (block,w):
            if clear:
                for step in T.serial(T.ceildiv(I[w,Field.vertex_count],jobs*tile)):
                    for lane in T.Parallel(tile):
                        vertex=(step*jobs+block)*tile+lane
                        if vertex<I[w,Field.vertex_count]:
                            I[w,I[w,Field.dat_mask]+vertex]=0
                if block==0:
                    I[w,Field.dat_vertex_count]=0
                    I[w,Field.candidate_count]=T.min(Counts[w,0],cap)
                    I[w,Field.contact_count]=0
            else:
                for step in T.serial(T.ceildiv(T.min(Counts[w,0],cap),jobs*tile)):
                    for lane in T.Parallel(tile):
                        row=(step*jobs+block)*tile+lane
                        if row<T.min(Counts[w,0],cap):
                            for h in T.unroll(4):
                                vertex=I[w,I[w,Field.dat_candidates]+5*row+h+1]
                                prior=T.atomic_max(I[w,I[w,Field.dat_mask]+vertex],1,return_prev=True)
                                if prior==0:
                                    offset=T.atomic_add(I[w,Field.dat_vertex_count],1,return_prev=True)
                                    I[w,I[w,Field.dat_vertices]+offset]=vertex
    return main


@variants((256,))
def health_program(tile=256):
    worlds, n, cap = (T.dynamic(x) for x in ("worlds", "n", "cap"))

    @T.prim_func
    def main(
        ArgAllQ: T.Tensor((worlds, n, 3), "float32"),
        ArgAllV: T.Tensor((worlds, n, 3), "float32"),
        ArgAllLam: T.Tensor((worlds, cap, 3), "float32"),
        ArgAllK: T.Tensor((worlds, cap), "float32"),
        ArgAllCount: T.Tensor((worlds, 3), "int32"),
    ):
        AllQ = T.make_tensor(ArgAllQ.access_ptr("rw"), (worlds * n, 3), "float32")
        AllV = T.make_tensor(ArgAllV.access_ptr("rw"), (worlds * n, 3), "float32")
        AllLam = T.make_tensor(ArgAllLam.access_ptr("rw"), (worlds * cap, 3), "float32")
        AllK = T.make_tensor(ArgAllK.access_ptr("rw"), (worlds * cap,), "float32")
        AllCount = T.make_tensor(ArgAllCount.access_ptr("rw"), (worlds * 3,), "int32")
        with T.Kernel(T.ceildiv(T.max(n, cap), tile), worlds) as (bx, world):
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            V = T.make_tensor(
                AllV.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            Lam = T.make_tensor(
                AllLam.access_ptr("rw", offset=world * (cap * 3)), (cap, 3), "float32"
            )
            K = T.make_tensor(
                AllK.access_ptr("rw", offset=world * cap), (cap,), "float32"
            )
            Count = T.make_tensor(
                AllCount.access_ptr("rw", offset=world * 3), (3,), "int32"
            )
            for j in T.Parallel(tile):
                i = bx * tile + j
                if i < n:
                    for k in T.unroll(3):
                        if not T.abs(Q[i, k]) < T.infinity("float32") or not T.abs(
                            V[i, k]
                        ) < T.infinity("float32"):
                            T.atomic_or(Count[2], 2)
                if i < T.min(Count[1], cap):
                    if not T.abs(K[i]) < T.infinity("float32"):
                        T.atomic_or(Count[2], 2)
                    for k in T.unroll(3):
                        if not T.abs(Lam[i, k]) < T.infinity("float32"):
                            T.atomic_or(Count[2], 2)

    return main
