# ruff: noqa: E741
"""One world block joins adjacent vertex/body publications at DAT boundaries."""

import tilelang.language.common as T
from vertex_lab.solver.tile_dual_local_pcg import dual_state_point
from vertex_lab.model.tile_body_state import body_state_point, body_point


from vertex_lab.aot.kernel_api import (
    make_dual_transition as make_dual_transition,
)


def dual_transition_program(mode, threads):
    worlds, n, ni, nf, bodies, size, proxies, plane_storage = (
        T.dynamic(x)
        for x in (
            "worlds",
            "n",
            "ni",
            "nf",
            "bodies",
            "size",
            "proxies",
            "plane_storage",
        )
    )
    soft_n = n - proxies
    body_mode = dict(
        trial_step="trial",
        anchor_bind="motion",
        anchor_accept="anchor",
        commit="commit",
    )[mode]

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Q32: T.Tensor((n, worlds, 4), "float32"),
        Trial: T.Tensor((worlds, n, 3), "float32"),
        Anchor: T.Tensor((worlds, n, 3), "float32"),
        Target: T.Tensor((worlds, n, 3), "float32"),
        Velocity: T.Tensor((worlds, n, 3), "float32"),
        Status: T.Tensor((worlds, 3), "int32"),
        Diagnostic: T.Tensor((worlds, 3), "int32"),
        PlaneTable: T.Tensor((worlds, plane_storage, 22), "float32"),
        Mode: T.Tensor((bodies,), "int32"),
        Committed: T.Tensor((worlds, bodies, 7), "float32"),
        Prior: T.Tensor((worlds, bodies, 7), "float32"),
        BodyTrial: T.Tensor((worlds, bodies, 7), "float32"),
        BodyAnchor: T.Tensor((worlds, bodies, 7), "float32"),
        BodyTarget: T.Tensor((worlds, bodies, 7), "float32"),
        BodyVelocity: T.Tensor((worlds, bodies, 3), "float32"),
        Rdot: T.Tensor((worlds, bodies, 3, 3), "float32"),
        Inertia: T.Tensor((worlds, bodies, 12), "float32"),
        Motion: T.Tensor((worlds, bodies, 6), "float32"),
        BodyFactor: T.Tensor((worlds, bodies), "float32"),
        Gravity: T.Tensor((worlds, 3), "float32"),
        Force: T.Tensor((worlds, bodies, 3), "float32"),
        Params: T.Tensor((worlds, bodies, 10), "float32"),
        Displacement: T.Tensor((size, 3, worlds), "float32"),
        Local: T.Tensor((proxies, 3, worlds), "float32"),
        Curve: T.Tensor((worlds, n, 5), "float32"),
        planes: T.int32,
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(worlds, threads=threads) as w:
            for v in T.Parallel(threads):
                if v < n:
                    dual_state_point(
                        I,
                        F,
                        Q,
                        D,
                        Factors,
                        Q32,
                        Trial,
                        Anchor,
                        Target,
                        Velocity,
                        Status,
                        Diagnostic,
                        PlaneTable,
                        layout,
                        mode,
                        planes,
                        v,
                        w,
                    )
            # Status writes from vertex publication precede pose validity checks.
            T.sync_threads()
            for body in T.Parallel(threads):
                if body < bodies:
                    body_state_point(
                        F,
                        Mode,
                        Committed,
                        Prior,
                        BodyTrial,
                        BodyAnchor,
                        BodyTarget,
                        BodyVelocity,
                        Rdot,
                        Inertia,
                        Motion,
                        BodyFactor,
                        Gravity,
                        Force,
                        Params,
                        Displacement,
                        Status,
                        Diagnostic,
                        layout,
                        body_mode,
                        soft_n,
                        body,
                        w,
                    )
            T.sync_threads()
            if mode != "commit":
                for p in T.Parallel(threads):
                    if p < n - soft_n:
                        if mode == "trial_step":
                            body_point(
                                I,
                                F,
                                BodyTrial,
                                Local,
                                Motion,
                                Curve,
                                Q,
                                Q32,
                                D,
                                Trial,
                                layout,
                                "publish",
                                soft_n,
                                p,
                                w,
                            )
                        elif mode == "anchor_accept":
                            body_point(
                                I,
                                F,
                                BodyAnchor,
                                Local,
                                Motion,
                                Curve,
                                Q,
                                Q32,
                                D,
                                Anchor,
                                layout,
                                "publish",
                                soft_n,
                                p,
                                w,
                            )
                        else:
                            body_point(
                                I,
                                F,
                                BodyAnchor,
                                Local,
                                Motion,
                                Curve,
                                Q,
                                Q32,
                                D,
                                Anchor,
                                layout,
                                "curve",
                                soft_n,
                                p,
                                w,
                            )

    return main
