# ruff: noqa: E741
"""Time integration and dynamic contact dataflow in TileLang."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.fields import Field
from vertex_lab.solver.data import IntegrationState


@variants(("predict", 256), ("reference", 256), ("velocity", 256), ("drive", 256))
def state_program(mode, tile=256):
    worlds, n, ni, nf = T.dynamic("worlds n ni nf")

    dimensions = dict(worlds=worlds, n=n, ni=ni, nf=nf)

    @T.prim_func
    def main():
        state = IntegrationState.declare(dimensions)
        AllI = T.make_tensor(state.integers.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(state.scalars.access_ptr("rw"), (worlds * nf,), "float32")
        AllQ = T.make_tensor(
            state.positions.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllD = T.make_tensor(
            state.displacement.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllV = T.make_tensor(
            state.velocity.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllForce = T.make_tensor(
            state.force.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllTarget = T.make_tensor(
            state.target.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllFactors = T.make_tensor(
            state.factors.access_ptr("rw"), (worlds * n,), "float32"
        )
        Allgravity = T.make_tensor(
            state.gravity.access_ptr("rw"), (worlds * 3,), "float32"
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


@variants((256,))
def health_program(tile=256):
    worlds, n, cap = T.dynamic("worlds n cap")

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
