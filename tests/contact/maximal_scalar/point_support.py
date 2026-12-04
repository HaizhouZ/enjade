"""Native BVH supports for the isolated W1 flat-cloth, horizontal-plane experiment."""

from contextlib import contextmanager
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import patch

import cutlass
from cutlass import cute
from vertex_lab.common.fields import Field
from vertex_lab.contact import bvh, dat_search
from vertex_lab.contact.geometry import search_bound

original_diagonal = bvh.diagonal_bounds
use_horizontal_plane = True
use_coordinate_box = False
include_rigid_box = False


@cute.jit
def extent(motion, v, a, b, sign, start, end, side):
    # b == a with sign zero encodes a coordinate axis; otherwise e_a +/- e_b.
    layout, step, w = motion.integers, motion.displacement, motion.world
    dx, dy, dz = step[w, v, 0], step[w, v, 1], step[w, v, 2]
    mask = layout[Field.collision_vertex_mask]
    has_plane = cutlass.Boolean(True)
    if mask != 0:
        has_plane = layout[mask + v] != 0
    radius = step[w, v, 3]  # outward-rounded proposal length from coverage()
    component = step[w, v, a] + sign * step[w, v, b]
    axis_norm2 = cutlass.Float32(1 + sign * sign)
    if cutlass.const_expr(use_horizontal_plane) and has_plane:
        radius = cute.math.sqrt(cute.math.fma(dx, dx, dy * dy))
        z = cutlass.Float32(a == 2) + sign * cutlass.Float32(b == 2)
        component -= z * dz
        axis_norm2 -= z * z
    spread = cute.math.sqrt(max(0.0, axis_norm2)) * radius
    # Cache slack is handled by the existing tree. Round this support outward
    # for projector rank tolerance and FP32 endpoint arithmetic.
    rounding = 2e-6 * (abs(start) + abs(end) + step[w, v, 3]) + 1e-6
    result = min(start, end, start + 0.5 * (component - spread)) - rounding
    if side != 0:
        result = max(start, end, start + 0.5 * (component + spread)) + rounding
    if cutlass.const_expr(use_coordinate_box):
        first = step[w, v, a]
        second = sign * step[w, v, b]
        result = min(end, start + min(0., first) + min(0., second)) - rounding
        if side != 0:
            result = max(end, start + max(0., first) + max(0., second)) + rounding
    return result


@cute.jit
def coordinate(motion, vertex, axis, side, start, end):
    value = search_bound(motion, vertex, axis, side, start, end)
    if cutlass.const_expr(include_rigid_box) or vertex < motion.integers[Field.soft_vertex_count]:
        value = extent(motion, vertex, axis, axis, 0, start, end, side)
    return value


@cute.jit
def diagonal(motion, Q, F, vertex, axis, predict, result):
    original_diagonal(motion, Q, F, vertex, axis, predict, result)
    if cutlass.const_expr(include_rigid_box) or vertex < motion.integers[Field.soft_vertex_count]:
        a, b = (0 if axis < 4 else 1), (1 if axis < 2 else 2)
        sign = 1 - 2 * (axis % 2)
        start = Q[vertex, a] + sign * Q[vertex, b]
        d = motion.displacement
        end = start + d[motion.world, vertex, a] + sign * d[motion.world, vertex, b]
        if cutlass.const_expr(F is not None):
            if predict != 0:
                at = motion.integers[Field.inertia] + 3 * vertex
                end = F[at + a] + sign * F[at + b]
        for side in cutlass.range_constexpr(2):
            result[side] = extent(motion, vertex, a, b, sign, start, end, side)


def variants():
    for kind in (0, 1):
        yield "refit", (kind, True, 128, True, False)
        yield "group_query", (kind, True, False)
        yield "query_grow_small", (kind, True, False)


def symbol(name, choices):
    return name + "_" + str(choices[0])


def export(directory):
    dat_search.search_bound = coordinate
    dat_search.diagonal_bounds = bvh.diagonal_bounds = diagonal
    for name, choices in variants():
        fn = getattr(dat_search, name)
        cute.compile(
            fn,
            *dat_search.aot_arguments(fn, choices),
            options="--gpu-arch sm_89 --opt-level 2",
        ).export_to_c(str(directory), symbol(name, choices))


@contextmanager
def search_kernels(directory, name):
    from cutlass.cute.runtime import load_module
    from vertex_lab.contact import runtime_dat

    lib = load_module(str(directory / (name + ".so")))
    progs = runtime_dat.programs()
    search = progs.contact.dat_search
    overrides = {}
    for name, choices in variants():
        orig = getattr(search, name)(*choices)
        (attr,) = [f.name for f in fields(search) if getattr(search, f.name) is orig]
        overrides[attr] = lib[symbol(name, choices)]
    table = replace(
        progs, contact=replace(progs.contact, dat_search=replace(search, **overrides))
    )
    with patch.object(runtime_dat, "programs", return_value=table):
        yield


def bind_coverage(s, model):
    from vertex_lab.contact.runtime_dat import SearchCoverageAlgo

    from shared_scenes import gpu, programs

    dat = s.dat
    assert not model.joints and not model.analytic_collision and model.data.dat_group is None
    ns = model.soft_vertex_count
    assert dat.search_data.coverage.shape[1] >= model.rest.shape[0]
    # Bound the projected cloth step during search only. The rigid
    # curvature buffer is also read by the LP coefficient assembly.
    pages = dat.search_data
    pages.coverage = gpu.zeros_like(dat.body.curve)
    guard = SearchCoverageAlgo(pages, integration=s.integration, history=s.contact.history, body=dat.body)
    for reset, calls in dat.search.items():
        dat.search[reset] = (guard._bind_search("dat_guard_tiles", 256, True, False, float(pages.slack), int(reset), guard.dynamic_radius), *calls[1:])
    dat.initializers += (lambda: pages.coverage.copy_(dat.body.curve), gpu.BoundLaunch(
        programs().contact.point_dat.coverage, s.integration.displacement.as_cute(2),
        dat.search_data.coverage.as_cute(2), ns,
    ),)


def record_queue(s, directory):
    """Compare emitted finite-primitive pairs on exactly matched solver states."""
    import numpy as np

    g, dat = s.integration, s.dat
    before, delta, after, pairs = [], [], [], []
    offsets = [0]
    accept, refine = s.accept, dat._refine
    pages = dat.search_data
    table = g.integers.numpy()[0]
    scalars = g.settings.numpy()[0]

    def snapshot():
        before.append(g.positions.numpy()[0])
        delta.append(g.displacement.numpy()[0])
        vt, ee = map(int, pages.Sizes.numpy()[0])
        # VT is (point, face), EE is (edge, edge); both queues share storage.
        aa = pages.Queue[0, :vt].numpy().reshape(-1, 2)
        bb = (
            pages.Queue[0, -ee:].numpy().reshape(-1, 2)
            if ee
            else np.empty((0, 2), np.int32)
        )
        bb = np.sort(bb, axis=1)
        assert np.all((aa >= 0) & (aa < 65536)) and np.all((bb >= 0) & (bb < 65536))
        keys = np.unique(
            np.r_[aa[:, 0] * 65536 + aa[:, 1], -1 - (bb[:, 0] * 65536 + bb[:, 1])]
        )
        pairs.append(keys)
        offsets.append(offsets[-1] + len(keys))
        refine()

    def accepted(reset):
        accept(reset)
        after.append(g.anchor.numpy()[0])

    dat._refine = snapshot
    s.accept = accepted

    def finish():
        assert len(before) == len(after)
        mask = table[Field.collision_vertex_mask]
        np.savez_compressed(
            directory / "support-queue.npz",
            start=before,
            step=delta,
            end=after,
            pairs=np.concatenate(pairs),
            offsets=offsets,
            margin=scalars[1],
            plane_mask=table[mask : mask + before[0].shape[0]]
            if mask
            else np.ones(len(before[0]), int),
        )

    return finish


if __name__ == "__main__":
    import sys

    use_horizontal_plane = sys.argv[2] == "point_support"
    include_rigid_box = sys.argv[2] == "body_box_support"
    use_coordinate_box = include_rigid_box or sys.argv[2] == "box_support"
    export(Path(sys.argv[1]))
