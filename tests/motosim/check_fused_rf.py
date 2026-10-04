"""Compare fused per-world RF recurrence with the existing staged recurrence."""

import sys

sys.path.insert(0, "src")
import torch
from vertex_lab.tile_local_rf import (
    make_rf_update,
    make_rf_reduce,
    make_rf_vectors,
    make_rf_update_fused,
)
from vertex_lab.tile_local_pcg import make_local_reduce


def main():
    torch.manual_seed(62)
    for worlds in (1, 8):
        for bodies in (0, 2):
            n, geometry_n, count = 121 + 2 * bodies, 121 + 8 * bodies, 130
            tiles = (n - bodies + 128 // worlds - 1) // (128 // worlds)
            inv = torch.zeros((n, 6, worlds), device="cuda")
            inv[:, (0, 3, 5)] = 0.7
            bi = (
                torch.eye(6, device="cuda")
                .reshape(1, 6, 6, 1)
                .repeat(bodies, 1, 1, worlds)
                if bodies
                else torch.zeros((1, 1, 1, 1), device="cuda")
            )
            oldupdate = make_rf_update(n, worlds, bodies)
            oldreduce = make_rf_reduce(worlds, tiles, "update", bodies)
            curvature = make_local_reduce(worlds, count, count, "action")
            for finish in (False, True):
                fused = make_rf_update_fused(
                    n, worlds, bodies, count, geometry_n, finish
                )
                vector = make_rf_vectors(
                    n,
                    worlds,
                    "direction_finish" if finish else "direction",
                    bodies,
                    geometry_n,
                )
                for case in ("normal", "zero", "negative", "converged"):
                    state = dict(
                        x=torch.randn((n, 3, worlds), device="cuda"),
                        r=torch.randn((n, 3, worlds), device="cuda"),
                        p=torch.randn((n, 3, worlds), device="cuda"),
                        a=torch.randn((n, 3, worlds), device="cuda"),
                        image=torch.randn((n, 3, worlds), device="cuda"),
                        parts=torch.zeros((3, tiles, worlds), device="cuda"),
                        scalars=torch.ones((3, worlds), device="cuda"),
                        diagnostic=torch.zeros(
                            (worlds, 3), dtype=torch.int32, device="cuda"
                        ),
                        history=torch.randn((n, 3, worlds), device="cuda"),
                        rf=torch.ones((5, worlds), device="cuda"),
                        output=torch.zeros((worlds, geometry_n, 3), device="cuda"),
                        products=torch.rand((1, count, worlds), device="cuda"),
                    )
                    state["rf"][3] = 1e-12
                    if case == "zero":
                        state["r"].zero_()
                        state["scalars"][0] = 0
                    if case == "negative":
                        state["products"].neg_()
                    if case == "converged":
                        state["rf"][3] = 1e20
                    ref = {k: v.clone() for k, v in state.items()}

                    def update_args(s):
                        return (
                            inv,
                            s["x"],
                            s["r"],
                            s["p"],
                            s["a"],
                            s["image"],
                            s["parts"],
                            s["scalars"],
                            s["diagnostic"],
                            bi,
                        )

                    curvature(ref["products"], ref["scalars"], 0)
                    oldupdate(*update_args(ref), 0)
                    oldreduce(
                        ref["parts"], ref["scalars"], ref["rf"], ref["diagnostic"], 0
                    )
                    vector(
                        inv,
                        ref["output"],
                        ref["x"],
                        ref["r"],
                        ref["p"],
                        ref["a"],
                        ref["history"],
                        ref["image"],
                        ref["parts"],
                        ref["scalars"],
                        ref["rf"],
                        bi,
                        0,
                    )
                    fused(
                        *update_args(state),
                        state["history"],
                        state["rf"],
                        state["output"],
                        state["products"],
                        0,
                    )
                    for key in (
                        "x",
                        "r",
                        "p",
                        "a",
                        "scalars",
                        "diagnostic",
                        "rf",
                        "output",
                        "history",
                    ):
                        if key == "diagnostic":
                            assert torch.equal(state[key], ref[key])
                        else:
                            error = torch.linalg.vector_norm(state[key] - ref[key])
                            scale = torch.linalg.vector_norm(ref[key]).clamp_min(1)
                            assert error <= 2e-6 * scale, (
                                worlds,
                                bodies,
                                finish,
                                case,
                                key,
                                error.item(),
                                scale.item(),
                            )

    print(
        "PASS: fused/staged RF, W1/W8, soft/body, finite/zero/negative/converged, final output/history"
    )


if __name__ == "__main__":
    main()
