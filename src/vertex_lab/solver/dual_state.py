# ruff: noqa: E741
"""State transitions for dual-state local PCG; no material/solver arithmetic."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import argument
from vertex_lab.common.fields import Field
from vertex_lab.model.body_dat import curve_fraction
from vertex_lab.model.body_state import (
    body_point,
    body_state_point,
    declare_update,
    update_block,
)
from vertex_lab.model.data import BODY_TRANSITION_NAMES, BodyState, BodySurface
from vertex_lab.solver.data import SoftState


@T.macro
def dual_state_point(state, layout, mode, planes, v, w):
    valid = T.alloc_var("bool", init=state.status[w, 2] == 0)
    if mode == "anchor_accept":
        if (
            valid
            and (
                layout[Field.collision_vertex_mask] == 0
                or state.integers[w, layout[Field.collision_vertex_mask] + v] != 0
            )
            and (layout[Field.body_count] == 0 or v < layout[Field.soft_vertex_count])
        ):
            # Intersect analytic half-spaces with the mesh DAT
            # fraction before the same endpoint publication.
            for plane in T.serial(planes):
                budget = T.alloc_var(
                    "float64", init=-T.float64(state.plane_table[w, plane, 7])
                )
                closing = T.alloc_var("float64", init=0)
                for k in T.unroll(3):
                    normal = T.float64(state.plane_table[w, plane, k])
                    budget += normal * T.float64(
                        state.scalars[w, layout[Field.reference] + 3 * v + k]
                    )
                    closing -= normal * T.float64(state.displacement[w, v, k])
                fraction = T.alloc_local((1,), "float32")
                curve_fraction(
                    T.float32(closing),
                    0.0,
                    T.float32(budget),
                    state.scalars[w, layout[Field.dat_gamma]],
                    fraction,
                )
                state.factors[w, v] = T.min(state.factors[w, v], fraction[0])
    if mode == "trial_step":
        # Every block sees the same completed PCG diagnostics.
        # Do not rely on one block's status write to gate others.
        valid = (
            valid
            and state.diagnostic[w, 0] == 0
            and state.diagnostic[w, 1] == 0
            and state.diagnostic[w, 2] == 0
        )
        if v == 0 and (
            state.diagnostic[w, 0] != 0
            or state.diagnostic[w, 1] != 0
            or state.diagnostic[w, 2] != 0
        ):
            T.atomic_or(state.status[w, 2], 16)
    packed = T.alloc_local((4,), "float32")
    for k in T.unroll(3):
        value = T.alloc_var("float32", init=state.positions[w, v, k])
        if mode == "trial_step":
            if valid:
                value = state.trial[w, v, k] + state.displacement[w, v, k]
                if (
                    state.integers[w, layout[Field.particle_flags] + v] & 1 == 0
                    or state.scalars[w, layout[Field.particle_mass] + v] == 0
                ):
                    value = state.target[w, v, k]
                state.trial[w, v, k] = value
        elif mode == "trial_bind":
            value = state.trial[w, v, k]
        elif mode == "anchor_bind" or mode == "commit":
            value = state.anchor[w, v, k]
        elif mode == "anchor_accept":
            value = state.anchor[w, v, k]
            if valid and (
                layout[Field.body_count] == 0 or v < layout[Field.soft_vertex_count]
            ):
                value = T.ieee_fmaf(
                    state.displacement[w, v, k],
                    state.factors[w, v],
                    state.scalars[w, layout[Field.reference] + 3 * v + k],
                )
                state.anchor[w, v, k] = value
        state.positions[w, v, k] = value
        if mode in ("trial_bind", "commit"):
            packed[k] = value
        state.scalars[w, layout[Field.reference] + 3 * v + k] = value
        state.displacement[w, v, k] = 0.0
        if mode == "anchor_bind":
            state.displacement[w, v, k] = state.trial[w, v, k] - value
        if mode == "commit":
            state.velocity[w, v, k] = (
                value - state.scalars[w, layout[Field.old_q] + 3 * v + k]
            ) / state.scalars[w, layout[Field.dt]]
        if T.reinterpret(value, "uint32") & T.uint32(0x7F800000) == T.uint32(
            0x7F800000
        ):
            T.atomic_or(state.status[w, 2], 2)
    state.factors[w, v] = 1.0
    if mode in ("trial_bind", "commit"):
        packed[3] = 0.0
        for k in T.vectorized(4):
            state.aligned[v, w, k] = packed[k]


@variants(
    ("trial_step", 128),
    ("trial_bind", 128),
    ("anchor_bind", 128),
    ("anchor_accept", 128),
    ("commit", 128),
)
def dual_state_program(mode, tile=128):
    worlds, n, ni, nf, plane_storage = T.dynamic("worlds n ni nf plane_storage")

    dimensions = dict(worlds=worlds, n=n, ni=ni, nf=nf, plane_storage=plane_storage)

    @T.prim_func
    def main():
        state = SoftState.declare(dimensions)
        planes = argument("planes", T.int32)
        layout = T.make_tensor(state.integers.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(T.ceildiv(n, tile), worlds) as (block, w):
            for lane in T.Parallel(tile):
                v = block * tile + lane
                if v < n:
                    dual_state_point(
                        state,
                        layout,
                        mode,
                        planes,
                        v,
                        w,
                    )

    return main


@variants(
    ("trial_step", 256),
    ("anchor_bind", 256),
    ("anchor_accept", 256),
    ("commit", 256),
    ("trial_step", 32),
    ("anchor_bind", 32),
    ("anchor_accept", 32),
    ("commit", 32),
    ("trial_step", 64),
    ("anchor_bind", 64),
    ("anchor_accept", 64),
    ("commit", 64),
    ("trial_step", 128),
    ("anchor_bind", 128),
    ("anchor_accept", 128),
    ("commit", 128),
    ("trial_step", 512),
    ("anchor_bind", 512),
    ("anchor_accept", 512),
    ("commit", 512),
    ("trial_step", 1024),
    ("anchor_bind", 1024),
    ("anchor_accept", 1024),
    ("commit", 1024),
)
def dual_transition_program(mode, threads):
    worlds, n, ni, nf, bodies, size, proxies, plane_storage = T.dynamic(
        "worlds n ni nf bodies size proxies plane_storage"
    )
    soft_n = n - proxies
    body_mode = dict(
        trial_step="trial",
        anchor_bind="motion",
        anchor_accept="anchor",
        commit="commit",
    )[mode]

    dimensions = dict(
        worlds=worlds, n=n, ni=ni, nf=nf, plane_storage=plane_storage, bodies=bodies
    )

    @T.prim_func
    def main():
        state = SoftState.declare(dimensions)
        body_state = BodyState.declare(dimensions, names=BODY_TRANSITION_NAMES)
        Displacement = argument("Displacement", T.Tensor((size, 3, worlds), "float32"))
        Local = argument("Local", T.Tensor((proxies, 3, worlds), "float32"))
        Curve = argument("Curve", T.Tensor((worlds, n, 5), "float32"))
        planes = argument("planes", T.int32)
        layout = T.make_tensor(state.integers.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(worlds, threads=threads) as w:
            soft_threads = T.ceildiv(n, 32) * 32
            for lane in T.Parallel(threads):
                if lane < soft_threads:
                    if lane < n:
                        dual_state_point(state, layout, mode, planes, lane, w)
                else:
                    body = lane - soft_threads
                    if body < bodies:
                        # Both work groups gate directly on completed PCG diagnostics.
                        body_state_point(
                            body_state,
                            state.scalars,
                            Displacement,
                            state.status,
                            state.diagnostic,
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
                                BodySurface.at(
                                    state,
                                    body_state,
                                    Local,
                                    Curve,
                                    body_state.trial,
                                    state.trial,
                                ),
                                layout,
                                "publish",
                                soft_n,
                                p,
                                w,
                            )
                        elif mode == "anchor_accept":
                            body_point(
                                BodySurface.at(
                                    state,
                                    body_state,
                                    Local,
                                    Curve,
                                    body_state.anchor,
                                    state.anchor,
                                ),
                                layout,
                                "publish",
                                soft_n,
                                p,
                                w,
                            )
                        else:
                            body_point(
                                BodySurface.at(
                                    state,
                                    body_state,
                                    Local,
                                    Curve,
                                    body_state.anchor,
                                    state.anchor,
                                ),
                                layout,
                                "curve",
                                soft_n,
                                p,
                                w,
                            )

    return main


@variants(
    *(
        (mode,)
        for mode in ("trial_step", "anchor_bind", "anchor_accept", "commit")
    )
)
def parallel_transition_program(mode):
    worlds, n, ni, nf, plane_storage = T.dynamic("worlds n ni nf plane_storage")
    dimensions = dict(worlds=worlds, n=n, ni=ni, nf=nf, plane_storage=plane_storage)
    body_mode = dict(
        trial_step="trial",
        anchor_bind="motion",
        anchor_accept="anchor",
        commit="commit",
    )[mode]

    @T.prim_func
    def main():
        state = SoftState.declare(dimensions)
        update = declare_update(
            dimensions,
            body_mode,
            state.scalars,
            state.status,
            state.diagnostic,
        )
        planes = argument("planes", T.int32)
        layout = T.make_tensor(state.integers.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(update.jobs + T.ceildiv(n, 128), worlds, threads=128) as (
            block,
            w,
        ):
            if block < update.jobs:
                update_block(
                    update, layout, body_mode, layout[Field.soft_vertex_count], w, block
                )
            else:
                for lane in T.Parallel(128):
                    vertex = (block - update.jobs) * 128 + lane
                    if vertex < n:
                        dual_state_point(state, layout, mode, planes, vertex, w)

    return main
