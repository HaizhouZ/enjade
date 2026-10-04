# ruff: noqa: E741
"""Explicitly installed two-stage moving-plane experiment; production unchanged."""

import torch
import tilelang.language.common as T
from vertex_lab.tile_backend import grouped_jit
from vertex_lab.fields import Field
from vertex_lab.retained_dat.tile_relative_accept import unknown
from vertex_lab.retained_dat.relative_accept import RelativeAcceptance

IDENTITY = "dat-moving-plane-two-stage-experiment"


@grouped_jit
def make_shift(worlds, n, bodies, ni, nf, cap):
    extent = n + bodies

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        Coefficients: T.Tensor((worlds, cap, 8), "float64"),
        Previous: T.Tensor((worlds, extent), "float32"),
        Next: T.Tensor((worlds, extent), "float32"),
        Caps: T.Tensor((worlds, extent), "float32"),
        Active: T.Tensor((worlds, cap), "int32"),
        ActiveCount: T.Tensor((worlds,), "int32"),
        Factors: T.Tensor((worlds, n), "float32"),
        BodyFactors: T.Tensor((worlds, max(1, bodies)), "float32"),
        Status: T.Tensor((worlds, 3), "int32"),
    ):
        with T.Kernel(worlds, threads=256) as w:
            baseline = T.alloc_shared((extent,), "float32")
            accepted = T.alloc_shared((extent,), "float32")
            I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            F = T.make_tensor(AllF.access_ptr("rw", offset=w * nf), (nf,), "float32")
            for v in T.Parallel(extent):
                baseline[v] = Next[w, v]
                accepted[v] = Caps[w, v]
            T.sync_threads()
            for step in T.serial(T.ceildiv(ActiveCount[w], 256)):
                for lane in T.Parallel(256):
                    row = step * 256 + lane
                    if row < ActiveCount[w]:
                        e = Active[w, row]
                        kind = I[I[Field.dat_candidates] + 5 * e]
                        ids = T.alloc_local((4,), "int32")
                        owners = T.alloc_local((4,), "int32")
                        z = T.alloc_local((4,), "float64")
                        c = T.alloc_local((4,), "float64")
                        for h in T.unroll(4):
                            ids[h] = I[I[Field.dat_candidates] + 5 * e + 1 + h]
                            idx = T.alloc_local((1,), "int32")
                            unknown(ids[h], I, n, bodies, idx)
                            owners[h] = idx[0]
                            c[h] = T.float64(Coefficients[w, e, 4 + h])
                        front0 = T.alloc_var("float64", init=T.infinity("float64"))
                        back0 = T.alloc_var("float64", init=-T.infinity("float64"))
                        need_a = T.alloc_var("float64", init=0)
                        need_b = T.alloc_var("float64", init=0)
                        front = T.alloc_var("float64", init=T.infinity("float64"))
                        back = T.alloc_var("float64", init=-T.infinity("float64"))
                        scale = Coefficients[w, e, 3]
                        z[0] = 0
                        for h in T.unroll(1, 4):
                            z[h] = Coefficients[w, e, h - 1]
                        for h in T.unroll(4):
                            if T.if_then_else(kind == 0, h == 0, h < 2):
                                front0 = T.min(front0, z[h])
                                need_a = T.max(
                                    need_a,
                                    T.max(-c[h], 0.0)
                                    * (1.0 - T.float64(baseline[owners[h]])),
                                )
                                front = T.min(
                                    front, z[h] + c[h] * T.float64(baseline[owners[h]])
                                )
                            else:
                                back0 = T.max(back0, z[h])
                                need_b = T.max(
                                    need_b,
                                    T.max(-c[h], 0.0)
                                    * (1.0 - T.float64(baseline[owners[h]])),
                                )
                                back = T.max(
                                    back, z[h] - c[h] * T.float64(baseline[owners[h]])
                                )
                        if front < back - 8e-7 * scale:
                            T.atomic_or(Status[w, 2], 32)
                        margin = (
                            0.5
                            * (1.0 - T.float64(F[I[Field.dat_gamma]]))
                            * T.max(0.0, front0 - back0)
                        )
                        fraction = T.if_then_else(
                            need_a + need_b > 0,
                            need_b / T.max(need_a + need_b, 1e-300),
                            0.5,
                        )
                        plane = (back + margin) + fraction * T.max(
                            0.0, front - back - 2.0 * margin
                        )
                        for h in T.unroll(4):
                            if c[h] < 0:
                                sign = T.if_then_else(
                                    T.if_then_else(kind == 0, h == 0, h < 2), 1.0, -1.0
                                )
                                base = T.float64(baseline[owners[h]])
                                slack = T.max(
                                    0.0,
                                    T.float64(sign) * (z[h] - plane)
                                    + c[h] * base
                                    - margin,
                                )
                                limit = T.min(1.0, base + slack / (-c[h]))
                                bound = T.alloc_var("float32", init=T.float32(limit))
                                if T.float64(bound) > limit:
                                    bound = T.call_extern(
                                        "float32", "nextafterf", bound, 0.0
                                    )
                                bound = T.max(bound, baseline[owners[h]])
                                if bound < 1.0:
                                    T.atomic_min(accepted[owners[h]], bound)
            T.sync_threads()
            for v in T.Parallel(extent):
                Previous[w, v] = baseline[v]
                Next[w, v] = accepted[v]
                if v < n:
                    Factors[w, v] = accepted[v]
                else:
                    BodyFactors[w, v - n] = accepted[v]

    return main


class MovingPlaneAcceptance(RelativeAcceptance):
    def __init__(self, owner):
        w = owner.batch.worlds[0]
        bodies = len(w.model.bodies)
        if w.n + bodies > 8192:
            raise ValueError(
                "Moving-plane experiment supports at most 8192 unknowns/world"
            )
        super().__init__(owner, passes=2, coefficient_dtype=torch.float64)
        self.cached_projection = True
        self.shift = make_shift(
            worlds=owner.batch.size,
            n=w.n,
            bodies=bodies,
            ni=owner.dat_ni,
            nf=w.nf,
            cap=owner.dat_capacity,
        )

    def __call__(self):
        with torch.cuda.nvtx.range("stage/dat_anchor/moving_plane"):
            self.shift(*self.relax_args, self.owner.batch.storage["count"])


def install():
    from vertex_lab.retained_dat import owner

    owner.RelativeAcceptance = MovingPlaneAcceptance
